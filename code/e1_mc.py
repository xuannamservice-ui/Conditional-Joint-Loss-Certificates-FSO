"""E1-0, E1-1, E1-3 (preregistration_E1.md): direct Monte Carlo validity check of the certified bounds.

For one Rytov variance, every chunk draws B phase screens (GPU) and n_draw scintillation draws per screen
(CPU, NumPy), shared by all configurations and SNR offsets (common random numbers). Per configuration,
SNR offset and protected set it accumulates, per chunk:
  sum of the two-sided ZF bound (U, L), sum of the capped bounds (U, per cap), MMSE and ZF loss counts,
  the number of screens with at least one MMSE loss, and the per-stream inclusion check
  (MMSE fails but ZF does not; must be zero).
Chunks are i.i.d. groups of screens, so standard errors and bootstrap intervals are taken over chunks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import scipy

import gpu_channel as gc
import certlib as cl

SETS = {  # name: (modes, k = number of failed modes that loses the layer)
    "(-1,+1)": ((-1, 1), 2), "(-2,+2)": ((-2, 2), 2), "(-2,+1)": ((-2, 1), 2),
    "Q rep": ((-2, -1, 1, 2), 4), "Q MDS(4,2)": ((-2, -1, 1, 2), 3), "Q MDS(4,3)": ((-2, -1, 1, 2), 2),
    "S rep": ((-3, -2, -1, 1, 2, 3), 6), "S MDS(6,2)": ((-3, -2, -1, 1, 2, 3), 5),
    "S MDS(6,3)": ((-3, -2, -1, 1, 2, 3), 4),
}
CAPS = (2.0, 2.5, 3.0, 3.5)
YLOW = (0.3, 0.5, 0.7)
SUB = 4      # capped/lower bounds on chunks ch % SUB == 0 (paired with the MC of the same chunks)   # Proposition 4: lower cap on the scintillation of the interferers outside R


def capped_d(lam_vec, mu, W):
    """[(I + lam G)^{-1}]_mm for all lam in lam_vec, from the eigen-decomposition G = V diag(mu) V^T,
    W = V*V: returns (B, K, M)."""
    den = 1.0 / (1.0 + lam_vec[None, :, None] * mu[:, None, :])            # (B, K, M_eig)
    return torch.einsum("bmk,bik->bim", W, den)


def run(s2, cfgs, offs, n_chunks, B, n_draw, seed, out):
    t0 = time.time()
    F = gc.Field(s2)
    nodes = cl.Nodes(F.alpha)
    beta = F.beta
    gth = gc.GTH
    gen = torch.Generator(device=gc.DEV)
    acc = {}
    incl = {}
    keys = []
    for cfg in cfgs:
        tx = gc.rm.CFG[cfg][0]
        for off in offs:
            for sname, (modes, k) in list(SETS.items()) + [("system", (tuple(tx), 1))]:
                if all(m in tx for m in modes):
                    keys.append((cfg, off, sname))
    fields = ["U", "L", "mmse", "zf", "scr_mmse"] + [f"Ucap{c}" for c in CAPS] + [f"Lmmse{y}" for y in YLOW]
    for key in keys:
        acc[key] = {f: np.zeros(n_chunks) for f in fields}
    for cfg in cfgs:
        for off in offs:
            incl[(cfg, off)] = np.zeros(n_chunks, dtype=np.int64)
    for ch in range(n_chunks):
        gen.manual_seed(seed * 100003 + ch)
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=gc.DEV)
        Call = F.coupling(z)
        rng = np.random.default_rng([seed, ch])
        X = rng.gamma(F.alpha, 1.0 / F.alpha, size=(B, n_draw))
        Y = rng.gamma(beta, 1.0 / beta, size=(B, n_draw, 8))
        Ig = torch.tensor(X[:, :, None] * Y, dtype=torch.float64, device=gc.DEV)    # (B, D, 8)
        for cfg in cfgs:
            tx = gc.rm.CFG[cfg][0]
            rows, cols = gc.cfg_index(cfg)
            C = Call[:, rows][:, :, cols]                                          # (B, Nr, M)
            M = len(tx)
            Gram = C.transpose(1, 2) @ C
            mu, V = torch.linalg.eigh(Gram)
            mu = torch.clamp(mu, min=0.0)
            W = V * V
            d2 = 1.0 / torch.diagonal(torch.linalg.inv(Gram), dim1=1, dim2=2)       # (B, M)
            I = Ig[:, :, cols]                                                      # (B, D, M)
            G = C[:, None, :, :] * I[:, :, None, :]                                 # (B, D, Nr, M)
            sub = (ch % SUB == 0)              # capped and lower bounds on every SUB-th chunk only
            low_eig = {}
            if sub:
                for sname, (modes, k) in SETS.items():
                    if all(m in tx for m in modes):
                        idx = [tx.index(m) for m in modes]
                        out_idx = [i for i in range(M) if i not in idx]
                        Aout = C[:, :, out_idx]
                        nu, Ub = torch.linalg.eigh(Aout @ Aout.transpose(1, 2))
                        low_eig[sname] = (torch.clamp(nu, min=0.0), (Ub.transpose(1, 2) @ C[:, :, idx]) ** 2, len(out_idx))
            for off in offs:
                snr = gc.snr0(M) * 10 ** (off / 10)
                # direct Monte Carlo
                g = gc.sinr_mmse(G.reshape(-1, len(rows), M), snr).reshape(B, n_draw, M)
                fm = g < gth
                fz = snr * I * I * d2[:, None, :] < gth
                incl[(cfg, off)][ch] += int((fm & ~fz).sum().item())
                # ZF failure probabilities at all nodes, all modes
                t = torch.sqrt(gth / (snr * d2))
                P = cl.F_Y(t[:, None, :] / nodes.x[None, :, None], beta)            # (B, K, M)
                # capped thresholds, all modes, all caps
                Pc = {}
                for yc in (CAPS if sub else ()):
                    lam = snr * nodes.x * nodes.x * yc * yc
                    d = capped_d(lam, mu, W)
                    q = (1.0 / d - 1.0) / lam[None, :, None]
                    q = torch.where(torch.isfinite(q) & (q >= d2[:, None, :]), q, d2[:, None, :].expand_as(q))
                    S = torch.sqrt(gth / (snr * (nodes.x * nodes.x)[None, :, None] * q))
                    Pc[yc] = cl.F_Y(S, beta)
                for sname, (modes, k) in list(SETS.items()) + [("system", (tuple(tx), 1))]:
                    key = (cfg, off, sname)
                    if key not in acc:
                        continue
                    idx = [tx.index(m) for m in modes]
                    hK = cl.tail_at_least(P[:, :, idx], k)
                    U, L = cl.two_sided(hK, nodes)
                    a = acc[key]
                    a["U"][ch] = U.sum().item()
                    a["L"][ch] = L.sum().item()
                    for yc in (CAPS if sub else ()):
                        tail = 1.0 - float(scipy.stats.gamma.cdf(yc, beta, scale=1.0 / beta)) ** M
                        Uc, _ = cl.two_sided(cl.tail_at_least(Pc[yc][:, :, idx], k), nodes)
                        a[f"Ucap{yc}"][ch] = Uc.sum().item() + B * tail
                    if sub and sname != "system":
                        # certified LOWER bound on the MMSE loss (Proposition 4): on {Y_n >= y_l, n outside R},
                        # gamma_m <= snr X^2 Y_m^2 c_m^T (I + snr X^2 y_l^2 sum_{n out} c_n c_n^T)^{-1} c_m.
                        nu, bq, n_out = low_eig[sname]
                        for yl in YLOW:
                            lam = snr * nodes.x * nodes.x * yl * yl                       # (K,)
                            den = 1.0 / (1.0 + lam[None, :, None] * nu[:, None, :])      # (B, K, Nr)
                            qlow = torch.einsum("bik,bkm->bim", den, bq) * (1 + 1e-9)     # (B, K, |R|)
                            Sl = torch.sqrt(gth / (snr * (nodes.x * nodes.x)[None, :, None] * qlow))
                            _, Llow = cl.two_sided(cl.tail_at_least(cl.F_Y(Sl, beta), k), nodes)
                            pout = (1.0 - float(scipy.stats.gamma.cdf(yl, beta, scale=1.0 / beta))) ** n_out
                            a[f"Lmmse{yl}"][ch] = Llow.sum().item() * pout
                    for f_ in ([f"Ucap{c}" for c in CAPS] + [f"Lmmse{y}" for y in YLOW]) if not sub else ():
                        a[f_][ch] = np.nan
                    lm = fm[:, :, idx].sum(-1) >= k
                    lz = fz[:, :, idx].sum(-1) >= k
                    a["mmse"][ch] = lm.sum().item()
                    a["zf"][ch] = lz.sum().item()
                    a["scr_mmse"][ch] = lm.any(1).sum().item()
                del P, Pc
        if ch % 20 == 0 or ch == n_chunks - 1:
            print(f"s2={s2} chunk {ch + 1}/{n_chunks} {time.time() - t0:.0f}s", flush=True)
    meta = {"s2": s2, "alpha": F.alpha, "beta": beta, "cfgs": cfgs, "offs_dB": offs, "n_chunks": n_chunks,
            "screens_per_chunk": B, "draws_per_screen": n_draw, "seed": seed, "K_nodes": nodes.K,
            "caps": CAPS, "ylow": YLOW, "sub_every": SUB, "sets": {k: [list(v[0]), v[1]] for k, v in SETS.items()},
            "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "runtime_s": time.time() - t0}
    flat = {}
    for (cfg, off, sname), a in acc.items():
        for f, v in a.items():
            flat[f"{cfg}|{off}|{sname}|{f}"] = v
    for (cfg, off), v in incl.items():
        flat[f"{cfg}|{off}|incl_violations"] = v
    np.savez_compressed(out + ".npz", **flat)
    with open(out + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, required=True)
    ap.add_argument("--cfgs", default="T6R11,T8R11,T8R8")
    ap.add_argument("--offs", default="0,-5,-10,-15")
    ap.add_argument("--chunks", type=int, default=400)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--draws", type=int, default=25)
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.s2, a.cfgs.split(","), [float(x) for x in a.offs.split(",")], a.chunks, a.B, a.draws, a.seed, a.out)
