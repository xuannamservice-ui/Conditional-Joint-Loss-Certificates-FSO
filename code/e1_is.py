"""E1-2 and E1-3 (preregistration_E1.md): tightness of the bound at low loss probabilities by importance sampling.

Unbiased two-stage estimator of the MMSE loss probability P = E_C[P(L | C)], using L_MMSE subset of L_ZF:
  stage 1: in each chunk of B screens, U_j = U_K(C_j) (two-sided upper value) is computed for every screen,
           and n_c screens are drawn with probability U_j / S_c, S_c = sum_j U_j;
  stage 2: for a drawn screen, a bin of X is drawn with probability m_i h(x_i) / U_j (bin 0 = [0, x_1] with
           weight p_1), X is drawn from F_X restricted to the bin, the failure pattern of the protected set is
           drawn from its Poisson-binomial law conditioned on a ZF loss, and Y_n from F_Y truncated to the
           failing or surviving range; the other modes draw Y_n from F_Y.
The weight is a = h(X) / h_bin in [0, 1], and (S_c / B) * mean(a * 1{MMSE loss}) is unbiased for the chunk mean of
P(L | C_j); (S_c / B) * mean(a) is unbiased for the ZF loss probability, and S_c / B is the certified bound.
Chunks are i.i.d.; replicate groups of `chunks_per_rep` chunks give the replicate standard errors.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import scipy
import torch
from scipy import special

import gpu_channel as gc
import certlib as cl
from e1_mc import SETS

FAMILY = ("T8R8", "T8R9", "T8R10", "T8R11", "T8R13", "T6R6", "T6R8", "T6R11")
TIGHT_SETS = ("(-1,+1)", "(-2,+2)", "Q rep", "Q MDS(4,2)", "Q MDS(4,3)", "S rep", "S MDS(6,2)", "S MDS(6,3)")
PAIR_SETS = ("(-1,+1)", "(-2,+2)", "Q rep")          # all configurations (E1-2)
MDS_CFGS = ("T8R11", "T6R11", "T8R8")                  # MDS sets on these only (E1-3)


def cond_pattern(p, k, gen):
    """Draw failure patterns of n modes with independent probabilities p (S, n), conditioned on at least k
    failures. Returns a bool tensor (S, n)."""
    S, n = p.shape
    # f[:, j, s] = P(at least s failures among modes j..n-1), s = 0..n
    f = torch.zeros((S, n + 1, n + 2), dtype=p.dtype, device=p.device)
    f[:, n, 0] = 1.0
    f[:, :, 0] = 1.0
    for j in range(n - 1, -1, -1):
        for s in range(1, n + 1):
            f[:, j, s] = p[:, j] * f[:, j + 1, s - 1] + (1 - p[:, j]) * f[:, j + 1, s]
    need = torch.full((S,), k, dtype=torch.long, device=p.device)
    out = torch.zeros((S, n), dtype=torch.bool, device=p.device)
    ar = torch.arange(S, device=p.device)
    for j in range(n):
        nd = torch.clamp(need, min=0)
        num = p[:, j] * f[ar, j + 1, torch.clamp(nd - 1, min=0)]
        den = f[ar, j, nd]
        pr = torch.where(nd > 0, num / torch.clamp(den, min=1e-300), p[:, j])
        b = torch.rand(S, generator=gen, dtype=p.dtype, device=p.device) < pr
        out[:, j] = b
        need = need - b.long()
    return out


def run(s2, grid, n_chunks, B, n_c, seed, out, chunks_per_rep, resume=False):
    t0 = time.time()
    F = gc.Field(s2)
    nodes = cl.Nodes(F.alpha)
    al, be, gth = F.alpha, F.beta, gc.GTH
    plo = np.concatenate(([0.0], nodes.p))                  # bin i: [plo_i, phi_i], bin 0 = [0, p_1]
    phi = np.concatenate((nodes.p, [1.0]))
    gen = torch.Generator(device=gc.DEV)
    keys = [(cfg, snr, s) for cfg, snrs in grid.items() for snr in snrs for s in TIGHT_SETS
            if all(m in gc.rm.CFG[cfg][0] for m in SETS[s][0]) and (s in PAIR_SETS or cfg in MDS_CFGS)]
    acc = {k: {f: np.zeros(n_chunks) for f in ("bound", "mmse", "zf", "lower", "hits", "zf_check_fail")} for k in keys}
    start = 0
    if resume:      # chunks are seeded individually, so a resumed run reproduces the remaining chunks exactly
        old = np.load(out + ".npz")
        for (c, s_, n), a in acc.items():
            for f, v in a.items():
                prev = old[f"{c}|{s_}|{n}|{f}"]
                v[:prev.size] = prev
                start = prev.size
        print("resumed at chunk", start, flush=True)
    for ch in range(start, n_chunks):
        gen.manual_seed(seed * 1000003 + ch)
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=gc.DEV)
        Call = F.coupling(z)
        rng = np.random.default_rng([seed, ch])
        for cfg, snrs in grid.items():
            tx = gc.rm.CFG[cfg][0]
            rows, cols = gc.cfg_index(cfg)
            C = Call[:, rows][:, :, cols]
            M = len(tx)
            d2 = gc.delta2(C)
            d2 = torch.where(torch.isfinite(d2) & (d2 > 1e-300), d2, torch.full_like(d2, 1e-300))
            for snr_db in snrs:
                snr = 10 ** (snr_db / 10)
                t = torch.sqrt(gth / (snr * d2))                                       # (B, M)
                P = cl.F_Y(t[:, None, :] / nodes.x[None, :, None], be)                  # (B, K, M)
                for sname in TIGHT_SETS:
                    key = (cfg, snr_db, sname)
                    if key not in acc:
                        continue
                    modes, k = SETS[sname]
                    idx = [tx.index(m) for m in modes]
                    hK = cl.tail_at_least(P[:, :, idx], k)                              # (B, K)
                    wb = torch.cat((torch.full((B, 1), nodes.p1, dtype=hK.dtype, device=hK.device),
                                    hK * nodes.m[None, :]), dim=1)                     # (B, K+1)
                    Uj = wb.sum(1)
                    Lj = (hK[:, 1:] * nodes.m[None, :-1]).sum(1)
                    Sc = Uj.sum().item()
                    a = acc[key]
                    a["bound"][ch] = Sc / B
                    a["lower"][ch] = Lj.sum().item() / B
                    j = torch.multinomial(Uj, n_c, replacement=True, generator=gen)       # screens
                    ib = torch.multinomial(wb[j], 1, generator=gen).squeeze(1)            # bins
                    ibn = ib.cpu().numpy()
                    u = plo[ibn] + rng.random(n_c) * (phi[ibn] - plo[ibn])
                    X = special.gammaincinv(al, u) / al
                    X = np.maximum(X, 1e-300)
                    Xt = torch.tensor(X, dtype=torch.float64, device=gc.DEV)
                    hbar = torch.where(ib == 0, torch.ones_like(Uj[j]), hK[j, torch.clamp(ib - 1, min=0)])
                    tR = t[j][:, idx]                                                    # (n_c, |R|)
                    pR = cl.F_Y(tR / Xt[:, None], be)
                    hX = cl.tail_at_least(pR, k)
                    w = (hX / hbar).clamp(max=1.0)
                    pat = cond_pattern(pR, k, gen)                                       # (n_c, |R|)
                    pRn = pR.cpu().numpy()
                    v = rng.random(pRn.shape)
                    patn = pat.cpu().numpy()
                    uy = np.where(patn, v * pRn, pRn + v * (1 - pRn))
                    uy = np.clip(uy, 1e-300, 1 - 1e-16)
                    YR = special.gammaincinv(be, uy) / be
                    Y = rng.gamma(be, 1.0 / be, size=(n_c, M))
                    Y[:, idx] = YR
                    I = torch.tensor(X[:, None] * Y, dtype=torch.float64, device=gc.DEV)
                    G = C[j] * I[:, None, :]
                    g = gc.sinr_mmse(G, snr)
                    lm = (g[:, idx] < gth).sum(1) >= k
                    lz = (snr * I[:, idx] ** 2 * d2[j][:, idx] < gth).sum(1) >= k
                    a["mmse"][ch] = Sc / B * (w * lm).mean().item()
                    a["zf"][ch] = Sc / B * w.mean().item()
                    a["hits"][ch] = lm.sum().item()
                    a["zf_check_fail"][ch] = (~lz).sum().item()
                del P
        if ch % 10 == 0 or ch == n_chunks - 1:
            print(f"s2={s2} chunk {ch + 1}/{n_chunks} {time.time() - t0:.0f}s", flush=True)
            save(acc, out, s2, grid, n_chunks, ch + 1, B, n_c, seed, chunks_per_rep, nodes, t0)
    print("done", time.time() - t0, flush=True)


def save(acc, out, s2, grid, n_chunks, done, B, n_c, seed, cpr, nodes, t0):
    flat = {f"{c}|{s}|{n}|{f}": v[:done] for (c, s, n), a in acc.items() for f, v in a.items()}
    np.savez_compressed(out + ".npz", **flat)
    meta = {"s2": s2, "grid_dB": grid, "chunks_planned": n_chunks, "chunks_done": done, "screens_per_chunk": B,
            "is_samples_per_chunk": n_c, "seed": seed, "chunks_per_rep": cpr, "K_nodes": nodes.K,
            "sets": {k: [list(SETS[k][0]), SETS[k][1]] for k in TIGHT_SETS},
            "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__, "runtime_s": time.time() - t0}
    with open(out + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)


def pilot(s2, n_screens, seed, out):
    """ZF bound versus SNR (30..110 dB) for all configurations and sets, to choose the IS grid."""
    F = gc.Field(s2)
    nodes = cl.Nodes(F.alpha)
    gen = torch.Generator(device=gc.DEV).manual_seed(seed)
    snrs = np.arange(30, 112.5, 2.5)
    res = {}
    for cfg in FAMILY:
        res[cfg] = {s: [0.0] * snrs.size for s in TIGHT_SETS}
    nb = n_screens // 10000
    for c in range(nb):
        z = torch.randn((10000, F.J), generator=gen, dtype=torch.float64, device=gc.DEV)
        Call = F.coupling(z)
        for cfg in FAMILY:
            tx = gc.rm.CFG[cfg][0]
            rows, cols = gc.cfg_index(cfg)
            d2 = gc.delta2(Call[:, rows][:, :, cols])
            for i, sdb in enumerate(snrs):
                t = torch.sqrt(gc.GTH / (10 ** (sdb / 10) * d2))
                P = cl.F_Y(t[:, None, :] / nodes.x[None, :, None], F.beta)
                for s in TIGHT_SETS:
                    modes, k = SETS[s]
                    if not all(m in tx for m in modes):
                        continue
                    U, _ = cl.two_sided(cl.tail_at_least(P[:, :, [tx.index(m) for m in modes]], k), nodes)
                    res[cfg][s][i] += U.mean().item() / nb
    with open(out, "w") as fh:
        json.dump({"s2": s2, "snr_dB": snrs.tolist(), "bound": res, "screens": n_screens}, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--grid", help="json file {cfg: [snr_dB, ...]}")
    ap.add_argument("--chunks", type=int, default=1000)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--nc", type=int, default=400)
    ap.add_argument("--cpr", type=int, default=100)
    ap.add_argument("--seed", type=int, default=9201)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        pilot(a.s2, 200000, a.seed + 7, a.out)
    else:
        with open(a.grid) as fh:
            grid = json.load(fh)
        run(a.s2, grid, a.chunks, a.B, a.nc, a.seed, a.out, a.cpr, a.resume)
