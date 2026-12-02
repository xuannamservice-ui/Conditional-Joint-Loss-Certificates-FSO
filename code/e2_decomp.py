"""E2-17 (preregistration_E2.md, section 4b): decomposition of the conservatism of the PAC certificate at tau_c = 2.5 ms.

Diagnostic only, no pass/fail criterion. Variants (b)-(g) are NOT valid certificates and are never a method.
States: the 2000 states of E2-5 (seed 12501, offset 0 dB, tau = 1, sigma_e = 0.01), read from the stored oracle file
(Chat, I8 are the observations the certificates of E2-5 were computed from; z is the exact state used by the oracle).
  (a) frozen PAC certificate (stored table; must reproduce the stored `cert`)
  (b) point estimate k/n of P(r < c | bin) instead of the Clopper-Pearson upper limit (frozen counts)
  (c) Clopper-Pearson at level 1 - zeta (no Bonferroni over the 14,858 cells; frozen counts)
  (d) thresholds at the midpoint of the bin instead of its lower edge; midpoint = pilot-sample quantile at the middle
      probability of the bin, (q_S + q_{S+1}) / 2 (defined for bin 0 and for the unbounded last bin); the table is
      recounted for r = min_n delta_n^2(C_t) / mid on the regenerated calibration chains (seed 12021), Bonferroni as
      frozen (14,858 cells)
  (e) twice finer c grid: the 17 levels plus the 16 midpoints (33 levels), lower-edge thresholds, Clopper-Pearson with
      Bonferroni over 19 x 46 x 33 cells
  (g) extra: (b) + (d) + (e) together (point estimate, midpoint thresholds, 33 levels)
  (f) exact conditional geometry law: E[ B_obs(delta^2(C_t)) | z_{t-1} ] with B_obs the known-geometry conditional ZF
      bound (GIG posterior from the 8 observed powers, the scintillation engine of the certificate) at the per-mode
      thresholds t_n = sqrt(gamma_th / (snr delta_n^2(C_t))), C_t drawn by the oracle's conditional sampler
      z_t = rho_z z_{t-1} + sqrt(1 - rho_z^2) W (independent seeds keyed (12501, state, 17)); Monte Carlo mean and SE.
Stages (each resumable, intermediate files under results/e2/e2_17_work/):
  pilot   regenerate the pilot sample of the bin edges (pac.pilot_edges stream), check edges, write bin midpoints
  calib   regenerate the calibration chains of the frozen table (pac.calibrate stream, sigma_e = 0.01, tau = 1 only),
          check the counts against the stored ones, count r < c for lower-edge and midpoint thresholds at 33 levels
  cert    scintillation bounds Btil(c) at the 33 levels for lower-edge and midpoint thresholds, every state x candidate
  f       Monte Carlo of variant (f) (exact on the worst draws, stratified subsample of the others; see stage_f);
          --fmode min: extra diagnostic f_min (all modes of R at the minimum, the structure of the PAC certificate)
  analyse tables of every variant, ratios to the oracle, allocation (Q = 1, V = 10, 'ours' rule of e2_oracle.py)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from scipy import stats

import alloc_common as ac
import e2_oracle as eo
import gpu_channel as gc
import pac
import rtcert as rt
from e1_delay import MODESETS, SIG_E, rho_of, rho_z, sub

DT = torch.float64
SE = 0.01
TAU = 1
LEV17 = tuple(pac.LEVELS)
LEV33 = tuple(sorted(set(LEV17) | {round((a + b) / 2, 6) for a, b in zip(LEV17[:-1], LEV17[1:])}, reverse=True))
I17 = [LEV33.index(c) for c in LEV17]
QB = np.array(pac.QB)
NB = len(QB) - 1
ZETA = pac.ZETA
EPS = (1e-2, 1e-3)
Q_SEL = 1.0
ROW0 = eo.ROW0


def tag_of(ms, modes):
    return f"{ms}|{','.join(map(str, modes))}"


def coupling_chunked(F, z, chunk):
    """F.coupling on row chunks (bounded GPU memory); the random numbers are drawn by the caller with the full shape."""
    return torch.cat([F.coupling(z[i:i + chunk]) for i in range(0, z.shape[0], chunk)], 0)


def work_dir(a):
    d = os.path.join(a.results, "e2_17_work")
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------------------------ pilot
def stage_pilot(a):
    """Same random stream as pac.pilot_edges(s2, 2e5, 2e4, seed): edges (checked) and quantile midpoints of the bins."""
    t0 = time.time()
    dev = gc.DEV
    F = gc.Field(a.s2)
    gen = torch.Generator(device=dev)
    sets = pac.all_sets()
    vals = {}
    B = a.pilot_B
    for b in range(max(1, a.pilot // B)):
        gen.manual_seed(a.pilot_seed * 7907 + b)
        z = torch.randn((B, F.J), generator=gen, dtype=DT, device=dev)
        C = coupling_chunked(F, z, a.chunk)
        for ms, tx in MODESETS.items():
            Cs = sub(C, tx)
            for se in SIG_E:
                if se == 0:
                    continue
                W = torch.randn(Cs.shape, generator=gen, dtype=DT, device=dev)
                if se != SE:
                    continue                               # drawn only to keep the stream of pac.pilot_edges
                d2h = gc.delta2(torch.clamp(Cs * (1 + se * W), min=0.0))
                for modes, idx in sets[ms]:
                    vals.setdefault(tag_of(ms, modes), []).append(d2h[:, idx].min(1).values.cpu().numpy())
        print(f"pilot batch {b + 1}/{a.pilot // B} {time.time() - t0:.0f}s", flush=True)
    tabd = np.load(a.pac)
    qmid = (QB[:-1] + QB[1:]) / 2
    out, chk = {}, {}
    for tag, v in vals.items():
        v = np.concatenate(v)
        e = np.quantile(v, QB)
        e[0], e[-1] = 0.0, np.inf
        e = np.maximum.accumulate(e)
        ref = tabd[f"{tag}|{SE}|edges"]
        fin = np.isfinite(ref) & (ref > 0)
        chk[tag] = {"max_rel_diff_edges": float(np.max(np.abs(e[fin] - ref[fin]) / ref[fin])),
                    "identical": bool(np.array_equal(e, ref))}
        mid = np.quantile(v, qmid)
        mid = np.clip(mid, ref[:-1], ref[1:])              # stays inside the frozen bin
        out[tag + "|mid"] = mid
        out[tag + "|edges_regen"] = e
    np.savez(os.path.join(work_dir(a), f"pilot_{a.law}.npz"), **out)
    json.dump({"edge_check": chk, "runtime_s": time.time() - t0, "pilot": a.pilot, "seed": a.pilot_seed},
              open(os.path.join(work_dir(a), f"pilot_{a.law}.json"), "w"), indent=1)
    print("pilot done; max rel edge diff", max(c["max_rel_diff_edges"] for c in chk.values()),
          "all identical", all(c["identical"] for c in chk.values()), flush=True)


# ------------------------------------------------------------------------------------------------------------ calib
def stage_calib(a):
    """Same random stream as pac.calibrate(s2, tau_c, 4e6, 2e4, 12021, ...); only sigma_e = 0.01 and tau = 1 counted."""
    t0 = time.time()
    dev = gc.DEV
    F = gc.Field(a.s2)
    rz = rho_z(F, a.tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=DT, device=dev) ** 2)
    gen = torch.Generator(device=dev)
    sets = pac.all_sets()
    tabd = np.load(a.pac)
    mids = np.load(os.path.join(work_dir(a), f"pilot_{a.law}.npz"))
    cs = torch.tensor(LEV33, dtype=DT, device=dev)
    cnt, blo, bmi = {}, {}, {}
    B = a.calib_B
    nbat = a.chains // B
    taus_all = (1, 2, 5)                                    # e1_delay.TAUS: steps whose draws define the stream
    for b in range(nbat):
        gen.manual_seed(a.calib_seed * 7919 + b)
        z = torch.randn((B, F.J), generator=gen, dtype=DT, device=dev)
        C0 = coupling_chunked(F, z, a.chunk)
        C1 = None
        for step in range(1, max(taus_all) + 1):
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=DT, device=dev)
            if step == TAU:
                C1 = coupling_chunked(F, z, a.chunk)
        for ms, tx in MODESETS.items():
            d2t = gc.delta2(sub(C1, tx))
            Cs = sub(C0, tx)
            d2h = None
            for se in SIG_E:
                if se == 0:
                    continue
                W = torch.randn(Cs.shape, generator=gen, dtype=DT, device=dev)
                if se == SE:
                    d2h = gc.delta2(torch.clamp(Cs * (1 + se * W), min=0.0))
            for modes, idx in sets[ms]:
                tag = tag_of(ms, modes)
                e = torch.tensor(tabd[f"{tag}|{SE}|edges"], dtype=DT, device=dev)
                m = torch.tensor(mids[tag + "|mid"], dtype=DT, device=dev)
                f = d2h[:, idx].min(1).values
                bi = torch.clamp(torch.searchsorted(e, f, right=True) - 1, 0, NB - 1)
                ell, mid = e[bi], m[bi]
                num = d2t[:, idx].min(1).values
                r = torch.where(ell > 0, num / torch.clamp(ell, min=1e-300), torch.full_like(num, float("inf")))
                rm = num / mid
                bn = bi.cpu().numpy()
                if tag not in cnt:
                    cnt[tag] = np.zeros(NB, np.int64)
                    blo[tag] = np.zeros((NB, len(LEV33)), np.int64)
                    bmi[tag] = np.zeros((NB, len(LEV33)), np.int64)
                cnt[tag] += np.bincount(bn, minlength=NB)
                lt = (r[:, None] < cs[None, :]).cpu().numpy()
                ltm = (rm[:, None] < cs[None, :]).cpu().numpy()
                for k in range(len(LEV33)):
                    blo[tag][:, k] += np.bincount(bn, weights=lt[:, k], minlength=NB).astype(np.int64)
                    bmi[tag][:, k] += np.bincount(bn, weights=ltm[:, k], minlength=NB).astype(np.int64)
        if b % 10 == 0 or b == nbat - 1:
            print(f"calib batch {b + 1}/{nbat} {time.time() - t0:.0f}s", flush=True)
    chk = {}
    for tag in cnt:
        rc = tabd[f"{tag}|{SE}|{TAU}|count"]
        rb = tabd[f"{tag}|{SE}|{TAU}|below"]
        chk[tag] = {"count_absdiff_sum": int(np.abs(cnt[tag] - rc).sum()),
                    "below_absdiff_sum": int(np.abs(blo[tag][:, I17] - rb).sum()), "n": int(rc.sum())}
    out = {}
    for tag in cnt:
        out[tag + "|count"], out[tag + "|below_low33"], out[tag + "|below_mid33"] = cnt[tag], blo[tag], bmi[tag]
    np.savez(os.path.join(work_dir(a), f"calib_{a.law}.npz"), **out)
    full = a.chains == 4000000
    json.dump({"count_check_vs_frozen": chk, "chains": a.chains, "full": full, "runtime_s": time.time() - t0},
              open(os.path.join(work_dir(a), f"calib_{a.law}.json"), "w"), indent=1)
    print("calib done; count diffs", sum(c["count_absdiff_sum"] for c in chk.values()),
          "below diffs", sum(c["below_absdiff_sum"] for c in chk.values()), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------------- cert
def setup(a):
    dev = gc.DEV
    F = gc.Field(a.s2)
    lev = rt.Levels(dev)
    tabs = (rt.Tables(F.alpha, F.beta, dev), rt.ObsTables(F.alpha, F.beta, dev), lev.grids)
    cands, fb = ac.candidates(0.0)
    o = np.load(a.oracle)
    n = min(a.states, o["Chat"].shape[0])
    return F, tabs, lev, cands, fb, o, n


def stage_cert(a):
    """Btil at the 33 levels for lower-edge (--which lo) or midpoint (--which mid) thresholds; CPU or GPU."""
    t0 = time.time()
    dev = gc.DEV
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    F, (tab, otab, grids), lev, cands, fb, o, n = setup(a)
    grid = grids[lev.Ks[-1]]
    rho_tau = rho_of(a.tau_c) ** TAU
    tabd = np.load(a.pac)
    mids = np.load(os.path.join(work_dir(a), f"pilot_{a.law}.npz")) if a.which == "mid" else None
    nc, K = len(cands), len(LEV33)
    path = os.path.join(work_dir(a), f"cert_{a.which}_{a.law}_n{n}.npz")
    if os.path.exists(path):
        d = np.load(path)
        Bv, BI, done = d["B"], d["bin"], d["done"]
    else:
        Bv, BI, done = np.full((n, nc, K), np.nan), np.zeros((n, nc), np.int16), np.zeros(n, bool)
    Chat = torch.as_tensor(o["Chat"][:n], dtype=DT, device=dev)
    I8 = torch.as_tensor(o["I8"][:n], dtype=DT, device=dev)
    for b0 in range(0, n, a.cert_batch):
        sl = slice(b0, min(n, b0 + a.cert_batch))
        if done[sl].all():
            continue
        C, I = Chat[sl], I8[sl]
        d2 = {ms: gc.delta2(C[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
        prep = rt.obs_prepare(otab, I, F.alpha, F.beta, 16)
        for ci, c in enumerate(cands):
            tag = tag_of(c["ms"], c["modes"])
            f = d2[c["ms"]][:, c["ridx"]].min(1).values
            e = torch.tensor(tabd[f"{tag}|{SE}|edges"], dtype=DT, device=dev)
            bi = torch.clamp(torch.searchsorted(e, f, right=True) - 1, 0, NB - 1)
            IR = I[:, [gc.TX8.index(m) for m in c["modes"]]]
            nR = IR.shape[1]
            if a.which == "lo":
                ell = e[bi]
                t = torch.where(ell > 0, torch.sqrt(gc.GTH / (c["snr"] * torch.clamp(ell, min=1e-300))),
                                torch.full_like(ell, 1e150))
            else:
                mid = torch.tensor(mids[tag + "|mid"], dtype=DT, device=dev)[bi]
                t = torch.sqrt(gc.GTH / (c["snr"] * mid))
            t = t[:, None].expand(-1, nR).contiguous()
            Bv[sl, ci] = ac.strat_levels(tab, otab, grid, t, c["k"], IR, prep, rho_tau, LEV33,
                                         max_elems=a.max_elems).cpu().numpy()
            BI[sl, ci] = bi.cpu().numpy()
        done[sl] = True
        np.savez(path + ".tmp.npz", B=Bv, bin=BI, done=done)
        os.replace(path + ".tmp.npz", path)
        pk = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
        print(f"cert {a.which} {int(done.sum())}/{n} states {time.time() - t0:.0f}s GPU peak {pk:.2f} GiB", flush=True)
    print("cert done", f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------- f
class Coupling32:
    """float32 copy of Field.coupling, used ONLY to rank the draws of (f) (stratification); every draw whose bound is
    evaluated is recomputed with the float64 Field.coupling from its stored float64 z."""

    def __init__(self, F):
        self.A, self.Z = F.A.float(), F.Z.float()
        self.Qr, self.Qi = F.Qr.float(), F.Qi.float()
        self.eta = None if F.eta is None else F.eta.float()

    def __call__(self, z):
        Phi = (z.float() @ self.A) @ self.Z
        c, s = torch.cos(Phi), torch.sin(Phi)
        hr = c @ self.Qr - s @ self.Qi
        hi = c @ self.Qi + s @ self.Qr
        P = (hr * hr + hi * hi).reshape(z.shape[0], len(gc.RX_ALL), len(gc.TX8))
        return (P if self.eta is None else P * self.eta).double()


def delta2_rank(C):
    """delta_n^2 = 1 / [(C^T C)^{-1}]_nn by Gauss-Jordan without pivoting (C^T C is symmetric positive definite);
    vectorised over the batch, used only to rank the draws of (f)."""
    A = C.transpose(-1, -2) @ C
    M = A.shape[-1]
    inv = torch.eye(M, dtype=A.dtype, device=A.device).expand_as(A).clone()
    for k in range(M):
        p = A[:, k, k].clone()[:, None]
        ra, ri = A[:, k, :] / p, inv[:, k, :] / p
        f = A[:, :, k].clone()[:, :, None]
        A = A - f * ra[:, None, :]
        inv = inv - f * ri[:, None, :]
        A[:, k, :], inv[:, k, :] = ra, ri
    return 1.0 / torch.diagonal(inv, dim1=-2, dim2=-1)


def f_candidates(cands, which, done_vals=None, eps=1e-3):
    """Candidates of (f): 'hi' = the rate >= 6 candidates (all on M8; they precede every other candidate in the
    allocator order); 'rest' = all the others."""
    hi = [i for i, c in enumerate(cands) if c["rate"] >= 6]
    return hi if which == "hi" else [i for i in range(len(cands)) if i not in hi]


def stage_f(a):
    """Monte Carlo of (f) with N draws of C_t per state (the oracle's conditional sampler, float64 z). Per protected set
    R the draws are ranked by min_{n in R} delta_n^2(C_t) (float32 coupling, ranking only); the m lowest are evaluated
    exactly, the others are split into strata of geometrically growing size [m, 2m), [2m, 4m), ... and r draws of each
    stratum (uniform, without replacement) are evaluated. Every evaluated draw uses the float64 coupling. Stratified
    estimate of the N-draw sum of B_obs; variance = plain MC variance of the N-draw mean (from the stratified second
    moment) + subsampling variance of the strata."""
    t0 = time.time()
    dev = gc.DEV
    torch.backends.cuda.matmul.allow_tf32 = False
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    F, (tab, otab, grids), lev, cands, fb, o, n = setup(a)
    F32 = Coupling32(F)
    grid = grids[a.fK] if a.fK in grids else grids[lev.Ks[-1]]
    Kn = int(grid[0].numel())
    rho_tau = rho_of(a.tau_c) ** TAU
    rz = torch.as_tensor(rho_z(F, a.tau_c), dtype=DT, device=dev) ** TAU
    sz = torch.sqrt(1 - rz * rz)
    nc, N, m, rs = len(cands), a.nmc, a.mtop, a.per_stratum
    bounds = [m]
    while bounds[-1] < N:
        bounds.append(min(2 * bounds[-1], N))
    strata = list(zip(bounds[:-1], bounds[1:]))
    assert all(hi - lo > rs for lo, hi in strata), "every stratum must be larger than the subsample"
    ns = len(strata)
    wts = torch.cat((torch.ones(m, dtype=DT, device=dev),
                     torch.tensor([(hi - lo) / rs for lo, hi in strata], dtype=DT, device=dev).repeat_interleave(rs)))
    ng = torch.tensor([hi - lo for lo, hi in strata], dtype=DT, device=dev)
    path = os.path.join(work_dir(a), f"f_{a.law}_n{n}_mc{N}_K{Kn}{'_min' if a.fmode == 'min' else ''}.npz")
    names = ("S", "S2", "Vsub", "Stop")
    if os.path.exists(path):
        d = np.load(path)
        acc = {k: d[k] for k in names}
        ev = d["ev"]
    else:
        acc = {k: np.zeros((n, nc)) for k in names}
        ev = np.zeros((n, nc), bool)
    clist = f_candidates(cands, a.fpass)
    if a.fpass == "hi":
        slist = list(range(n))
    else:                       # states in which no rate >= 6 candidate has an (f) estimate <= f_need_eps
        hi = f_candidates(cands, "hi")
        assert ev[:, hi].all(), "run --fpass hi first"
        slist = [s for s in range(n) if not (acc["S"][s, hi] / N <= a.f_need_eps).any()]
    print(f"(f) pass {a.fpass}: {len(clist)} candidates, {len(slist)} states", flush=True)
    I8 = torch.as_tensor(o["I8"][:n], dtype=DT, device=dev)
    z0 = torch.as_tensor(o["z"][:n], dtype=DT, device=dev)
    prep_all = rt.obs_prepare(otab, I8, F.alpha, F.beta, 16)
    groups = {}
    for ci in clist:
        c = cands[ci]
        groups.setdefault((c["ms"], tuple(c["modes"])), {}).setdefault(c["k"], []).append(ci)
    cols = {ms: [gc.TX8.index(x) for x in tx] for ms, tx in MODESETS.items()}
    lo_s = torch.tensor([lo for lo, hi in strata], device=dev)
    mss = sorted({key[0] for key in groups}, key=list(MODESETS).index)
    todo = [s for s in slist if not ev[s, clist].all()]
    Zbuf = torch.empty((N, F.J), dtype=DT, device=dev)
    for j, s in enumerate(todo):
        g = torch.Generator(device=dev)
        g.manual_seed(eo.seed_int(a.seed_states, s, 17))
        d2a = {ms: torch.empty((N, len(MODESETS[ms])), dtype=DT, device=dev) for ms in mss}
        for c0 in range(0, N, a.mc_chunk):
            b = min(a.mc_chunk, N - c0)
            z = rz * z0[s][None, :] + sz * torch.randn((b, F.J), generator=g, dtype=DT, device=dev)
            Zbuf[c0:c0 + b] = z
            C11 = F32(z)[:, ROW0:ROW0 + 11]
            for ms in mss:
                d2a[ms][c0:c0 + b] = delta2_rank(C11[:, :, cols[ms]])
        picks = {}
        for key in groups:
            ms, modes = key
            ridx = [MODESETS[ms].index(x) for x in modes]
            order = torch.argsort(d2a[ms][:, ridx].min(1).values)
            sub_ = torch.stack([torch.randperm(hi - lo, generator=g, device=dev)[:rs] for lo, hi in strata])
            picks[key] = torch.cat((order[:m], order[(lo_s[:, None] + sub_).reshape(-1)]))
        uniq = torch.unique(torch.cat(list(picks.values())))
        Cx = torch.cat([F.coupling(Zbuf[uniq[i:i + a.mc_chunk]]) for i in range(0, uniq.numel(), a.mc_chunk)])
        Cx = Cx[:, ROW0:ROW0 + 11]
        d2x = {ms: gc.delta2(Cx[:, :, cols[ms]]) for ms in mss}
        res = {k: torch.zeros(nc, dtype=DT, device=dev) for k in names}
        for key, byk in groups.items():
            ms, modes = key
            ridx = [MODESETS[ms].index(x) for x in modes]
            D = d2x[ms][torch.searchsorted(uniq, picks[key])][:, ridx]           # (R, |R|), float64
            if a.fmode == "min":        # extra diagnostic f_min: every mode of R at min_n delta_n^2(C_t)
                D = D.min(1, keepdim=True).values.expand_as(D).contiguous()
            nr = D.shape[0]
            IRr = I8[s][[gc.TX8.index(x) for x in modes]][None, :]
            for k, cis in byk.items():
                snr = torch.tensor([cands[ci]["snr"] for ci in cis], dtype=DT, device=dev)
                t = torch.sqrt(gc.GTH / (snr[:, None, None] * D[None])).reshape(len(cis) * nr, -1)
                Us = []
                for r0 in range(0, t.shape[0], a.bound_rows):
                    tt = t[r0:r0 + a.bound_rows]
                    idx = torch.full((tt.shape[0],), s, dtype=torch.long, device=dev)
                    Us.append(rt.obs_bound_prepared(tab, otab, grid, tt, k, IRr.expand(tt.shape[0], -1),
                                                    ac.prep_sub(prep_all, idx), rho_tau)[0])
                U = torch.cat(Us).reshape(len(cis), nr)
                ci_t = torch.tensor(cis, device=dev)
                res["S"][ci_t] = (U * wts).sum(1)
                res["S2"][ci_t] = (U * U * wts).sum(1)
                res["Stop"][ci_t] = U[:, :m].sum(1)
                us = U[:, m:].reshape(len(cis), ns, rs)
                res["Vsub"][ci_t] = (ng * ng * (1 - rs / ng) * us.var(2, unbiased=True) / rs).sum(1)
        for k in names:
            acc[k][s, clist] = res[k].cpu().numpy()[clist]
        ev[s, clist] = True
        if (j + 1) % a.ckpt_every == 0 or j == len(todo) - 1:
            np.savez(path + ".tmp.npz", ev=ev, nmc=N, K=Kn, mtop=m, per_stratum=rs, strata=np.array(strata), **acc)
            os.replace(path + ".tmp.npz", path)
            el = time.time() - t0
            pk = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            print(f"f pass {a.fpass} {j + 1}/{len(todo)} states {el:.0f}s ({el / (j + 1):.2f} s/state) GPU peak {pk:.2f} GiB",
                  flush=True)
    print("f done", f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------- analyse
def cp_table(k, n, lev, bin0_one=True):
    up = np.where(k >= n, 1.0, stats.beta.ppf(lev, k + 1, np.maximum(n - k, 1)))
    up = np.where(n == 0, 1.0, up)
    if bin0_one:
        up[0, :] = 1.0
    return np.maximum.accumulate(up[:, ::-1], axis=1)[:, ::-1]


def point_table(k, n, bin0_one=True):
    up = np.where(n == 0, 1.0, k / np.maximum(n, 1))
    if bin0_one:
        up[0, :] = 1.0
    return np.maximum.accumulate(up[:, ::-1], axis=1)[:, ::-1]


def combine_np(Bc, G):
    Bc = np.minimum(Bc, 1.0)
    Bn = np.concatenate((Bc[..., 1:], np.ones_like(Bc[..., :1])), -1)
    return np.minimum(Bc[..., 0] + (G * np.maximum(Bn - Bc, 0.0)).sum(-1), 1.0)


def qstats(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
            "p10": float(np.quantile(x, 0.1))}


def stage_analyse(a):
    t0 = time.time()
    cands, fb = ac.candidates(0.0)
    nc = len(cands)
    o = np.load(a.oracle)
    n = min(a.states, o["Chat"].shape[0])
    wd = work_dir(a)
    cl = np.load(os.path.join(wd, f"cert_lo_{a.law}_n{n}.npz"))
    assert cl["done"].all()
    Blo, BI = cl["B"], cl["bin"].astype(int)
    pm = os.path.join(wd, f"cert_mid_{a.law}_n{n}.npz")
    have_mid = os.path.exists(pm) and bool(np.load(pm)["done"].all())
    if have_mid:
        cm = np.load(pm)
        assert np.array_equal(cl["bin"], cm["bin"])
        Bmi = cm["B"]
    else:
        print("midpoint bounds incomplete: variants d and g skipped (preliminary analysis)", flush=True)
    tabd = np.load(a.pac)
    cal = np.load(os.path.join(wd, f"calib_{a.law}.npz"))
    calj = json.load(open(os.path.join(wd, f"calib_{a.law}.json")))
    pil = json.load(open(os.path.join(wd, f"pilot_{a.law}.json")))
    n_sets = sum(len(v) for v in pac.all_sets().values())
    lev17 = 1.0 - ZETA / (n_sets * NB * len(LEV17))
    lev33 = 1.0 - ZETA / (n_sets * NB * len(LEV33))
    tables = {k: {} for k in ("a", "b", "c", "d", "e", "g")}
    for c in cands:
        tag = tag_of(c["ms"], c["modes"])
        if tag in tables["a"]:
            continue
        kf, nf_ = tabd[f"{tag}|{SE}|{TAU}|below"], tabd[f"{tag}|{SE}|{TAU}|count"][:, None]
        tables["a"][tag] = tabd[f"{tag}|{SE}|{TAU}|G"]
        tables["b"][tag] = point_table(kf, nf_)
        tables["c"][tag] = cp_table(kf, nf_, 1.0 - ZETA)
        nn = cal[tag + "|count"][:, None]
        tables["d"][tag] = cp_table(cal[tag + "|below_mid33"][:, I17], nn, lev17, bin0_one=False)
        tables["e"][tag] = cp_table(cal[tag + "|below_low33"], nn, lev33)
        tables["g"][tag] = point_table(cal[tag + "|below_mid33"], nn, bin0_one=False)
        # sanity: the frozen table from the regenerated counts
        if calj.get("full"):
            g_re = cp_table(cal[tag + "|below_low33"][:, I17], nn, lev17)
            tables.setdefault("a_regen", {})[tag] = g_re
    vals = {}
    srcB = {"a": (Blo, I17), "b": (Blo, I17), "c": (Blo, I17), "e": (Blo, list(range(len(LEV33))))}
    if have_mid:
        srcB.update({"d": (Bmi, I17), "g": (Bmi, list(range(len(LEV33))))})
    if "a_regen" in tables:
        srcB["a_regen"] = (Blo, I17)
    for v, (Bsrc, ii) in srcB.items():
        out = np.empty((n, nc))
        for ci, c in enumerate(cands):
            G = tables[v][tag_of(c["ms"], c["modes"])][BI[:, ci]]           # (n, K)
            out[:, ci] = combine_np(Bsrc[:, ci][:, ii], G)
        vals[v] = out
    fpath = [p for p in sorted(os.listdir(wd)) if p.startswith(f"f_{a.law}_n{n}_mc{a.nmc}_") and p.endswith(".npz")
             and ".tmp" not in p and "_min" not in p]
    fse = None
    finfo = None
    if fpath:
        fz = np.load(os.path.join(wd, fpath[-1]))
        ev = fz["ev"]
        hi = f_candidates(cands, "hi")
        if ev[:, hi].all():
            m = int(fz["nmc"])
            mu = np.where(ev, fz["S"] / m, np.nan)
            var_mc = np.maximum(fz["S2"] / m - mu * mu, 0.0) / max(m - 1, 1)
            fse = np.sqrt(var_mc + fz["Vsub"] / m / m)
            vals["f"] = np.minimum(mu, 1.0)
            ftop = fz["Stop"] / np.maximum(fz["S"], 1e-300)
            need = ~(np.where(ev[:, hi], fz["S"][:, hi] / m, np.inf) <= a.f_need_eps).any(1)
            rest_ok = bool(ev[need].all())
            finfo = {"file": fpath[-1], "nmc": m, "K": int(fz["K"]), "mtop": int(fz["mtop"]),
                     "per_stratum": int(fz["per_stratum"]), "strata": fz["strata"].tolist(),
                     "evaluated_pairs": int(ev.sum()), "states_with_all_candidates": int(ev.all(1).sum()),
                     "states_needing_rest_pass": int(need.sum()), "rest_pass_complete": rest_ok}
    # reproduction check of (a)
    cert = o["cert"][:n]
    d = np.abs(vals["a"] - cert)
    rel = d / np.maximum(np.abs(cert), 1e-300)
    repro = {"max_abs_diff": float(d.max()), "max_rel_diff": float(rel.max()),
             "identical_fraction": float((vals["a"] == cert).mean()),
             "certified_set_identical": {str(e): bool(np.array_equal(vals["a"] <= e, cert <= e)) for e in EPS}}
    if "a_regen" in vals:
        d2_ = np.abs(vals["a_regen"] - cert)
        repro["a_from_regenerated_counts_max_abs_diff"] = float(d2_.max())
        repro["a_from_regenerated_counts_max_rel_diff"] = float((d2_ / np.maximum(cert, 1e-300)).max())
    L = o["losses"][:n].astype(float)
    nf = float(o["nf"])
    ph = L / nf
    ocp = o["oracle_cp95"][:n]
    rate = np.array([c["rate"] for c in cands], float)
    res = {}
    # oracle-selected candidate (oracle_cp rule of e2_oracle.py, Q = 1)
    osel = {e: eo.select(ocp, e, Q_SEL, cands, fb)[0] for e in EPS}
    ar = np.arange(n)
    m10 = L >= 10
    mcp = ocp <= 1e-2
    hic = np.zeros(nc, bool)
    hic[f_candidates(cands, "hi")] = True
    mhi = np.broadcast_to(hic, L.shape)
    order = sorted(vals, key=lambda k: ("abcdegf".index(k[0]) if k[0] in "abcdegf" else 9, k))
    for v in order:
        val = vals[v]
        ok = np.isfinite(val)
        r = {"pairs_L_ge_10_value_over_p": qstats(val[m10 & ok] / ph[m10 & ok]),
             "pairs_cp95_le_1e-2_value_over_cp95": qstats(val[mcp & ok] / ocp[mcp & ok]),
             "pairs_cp95_le_1e-2_pooled_sum_value_over_sum_p": float(val[mcp & ok].sum() / ph[mcp & ok].sum()),
             "hi_pairs_L_ge_10_value_over_p": qstats(val[m10 & mhi & ok] / ph[m10 & mhi & ok]),
             "hi_pairs_cp95_le_1e-2_value_over_cp95": qstats(val[mcp & mhi & ok] / ocp[mcp & mhi & ok]),
             "hi_pairs_cp95_le_1e-2_pooled_sum_value_over_sum_p":
                 float(val[mcp & mhi & ok].sum() / ph[mcp & mhi & ok].sum())}
        if "f" in vals:
            fv = vals["f"]
            pos = np.isfinite(fv) & (fv > 0) & ok
            r["hi_pairs_cp95_le_1e-2_value_over_f"] = qstats(val[mcp & mhi & pos] / fv[mcp & mhi & pos])
            r["hi_pairs_L_ge_10_value_over_f"] = qstats(val[m10 & mhi & pos] / fv[m10 & mhi & pos])
        for e in EPS:
            sel, acc = eo.select(val, e, Q_SEL, cands, fb)
            pv = eo.binom_pv(L[ar, sel], nf, e)
            vo = val[ar, osel[e]]
            okv = np.isfinite(vo)
            r[f"eps={e:g}"] = {
                "rate_mean_incl_fallback": float(rate[sel].mean()),
                "rate_mean_accepted": float(rate[sel][acc].mean()) if acc.any() else None,
                "states_no_certified_candidate": int((~acc).sum()),
                "certified_pairs": int((val <= e).sum()),
                "accepted_states_p_oracle_gt_eps": int((acc & (ph[ar, sel] > e)).sum()),
                "accepted_states_significant_violation_pv_lt_0.01": int((acc & (pv < eo.ALPHA_TEST)).sum()),
                "oracle_selected_candidate_value_over_cp95": qstats(vo[okv] / ocp[ar, osel[e]][okv]),
                "oracle_selected_candidate_certified": int((vo <= e).sum())}
        res[v] = r
    ref = {}
    for e in EPS:
        sel, acc = eo.select(ocp, e, Q_SEL, cands, fb)
        ref[f"oracle_cp_rate_eps={e:g}"] = float(rate[sel].mean())
        sel, acc = eo.select(o["cert"][:n], e, Q_SEL, cands, fb)
        ref[f"stored_cert_rate_eps={e:g}"] = float(rate[sel].mean())
    fextra = None
    if fse is not None:
        fv = vals["f"]
        pos = np.isfinite(fv) & (fv > 0)
        rse = np.where(pos, fse / np.where(pos, fv, 1.0), np.nan)
        fextra = dict(finfo)
        fextra["rse_hi_pairs_L_ge_10"] = qstats(rse[m10 & mhi & pos])
        fextra["rse_hi_pairs_cp95_le_1e-2"] = qstats(rse[mcp & mhi & pos])
        fextra["rse_pairs_f_in_1e-4_1e-2"] = qstats(rse[pos & (fv > 1e-4) & (fv < 1e-2)])
        for e in EPS:
            sel, acc = eo.select(np.nan_to_num(fv, nan=np.inf), e, Q_SEL, cands, fb)
            fextra[f"rse_selected_eps={e:g}"] = qstats(rse[ar, sel][acc & pos[ar, sel]])
            fextra[f"rse_oracle_selected_eps={e:g}"] = qstats(rse[ar, osel[e]][pos[ar, osel[e]]])
        fextra["fraction_from_exact_top_draws_hi_pairs_cp95_le_1e-2"] = qstats(ftop[mcp & mhi & pos])
        fextra["fraction_from_exact_top_draws_hi_pairs_L_ge_10"] = qstats(ftop[m10 & mhi & pos])
    fmin_block = None
    pmin = [p for p in sorted(os.listdir(wd)) if p.startswith(f"f_{a.law}_n") and p.endswith("_min.npz")]
    if pmin and fse is not None:
        fm = np.load(os.path.join(wd, pmin[-1]))
        hi_ = f_candidates(cands, "hi")
        ns_ = fm["ev"].shape[0]
        if fm["ev"][:, hi_].all():
            mm = int(fm["nmc"])
            vmin = np.full((n, nc), np.nan)
            vmin[:ns_, hi_] = np.minimum(fm["S"][:, hi_] / mm, 1.0)
            sub = np.zeros(n, bool)
            sub[:ns_] = True
            msk = mhi & sub[:, None]
            fmin_block = {"file": pmin[-1], "states": ns_,
                          "definition": "extra diagnostic (not preregistered): (f) with every mode of R at "
                          "min_n delta_n^2(C_t), same draws and strata as (f); rate >= 6 candidates of the first "
                          f"{ns_} states", "variants": {}}
            for v in [k for k in ("a", "b", "c", "d", "e", "g", "f") if k in vals] + ["f_min"]:
                val = vmin if v == "f_min" else vals[v]
                okk = msk & np.isfinite(val)
                blk = {"hi_pairs_L_ge_10_value_over_p": qstats(val[okk & m10] / ph[okk & m10]),
                       "hi_pairs_cp95_le_1e-2_value_over_cp95": qstats(val[okk & mcp] / ocp[okk & mcp]),
                       "hi_pairs_cp95_le_1e-2_pooled_sum_value_over_sum_p":
                           float(val[okk & mcp].sum() / ph[okk & mcp].sum())}
                pos_ = okk & (vals["f"] > 0)
                blk["hi_pairs_L_ge_10_value_over_f"] = qstats(val[pos_ & m10] / vals["f"][pos_ & m10])
                for e in EPS:
                    blk[f"eps={e:g}_states_with_certified_rate_ge_6_candidate"] = \
                        int((np.where(msk, val, np.inf)[:ns_] <= e).any(1).sum())
                fmin_block["variants"][v] = blk
    out = {"experiment": "E2-17 decomposition of PAC conservatism (diagnostic; variants b-g are not certificates)",
           "law": a.law, "tau_c": a.tau_c, "states": n, "oracle_file": a.oracle, "pac_table": a.pac,
           "levels17": LEV17, "levels33": LEV33, "cp_level_frozen": lev17, "cp_level_e": lev33,
           "midpoint_definition": "pilot-sample quantile at (q_S + q_{S+1}) / 2 of bin S (regenerated pilot stream)",
           "pilot_check": pil, "calib_check": calj, "reproduction_a": repro, "reference_rates": ref,
           "f_mc": fextra, "variants": res, "extra_f_min_subset": fmin_block,
           "ratio_definitions": {
               "pairs_L_ge_10_value_over_p": "pairs (state, candidate) with >= 10 oracle losses in 1e5 draws; value / p_hat",
               "pairs_cp95_le_1e-2_value_over_cp95": "pairs with oracle one-sided 95% CP upper limit <= 1e-2 (includes "
               "p_hat = 0); value / CP95 (a lower bound of value / p in probability)",
               "oracle_selected_candidate_value_over_cp95": "per state, candidate chosen by the oracle_cp rule (Q=1, V=10)",
               "hi_pairs": "only the 18 candidates of rate >= 6 (M8, |R| = 2 r = 1 and |R| = 4 r = 2), the common pair set "
               "on which (f) is evaluated for every state; (f) is evaluated on all 66 candidates only in the states where "
               "no rate >= 6 candidate has f <= 1e-3 (the allocator order puts every rate >= 6 candidate first, so the "
               "selection at eps = 1e-3 and 1e-2 is exact)"},
           "runtime_analyse_s": time.time() - t0}
    p = os.path.join(a.results, f"e2_17_decomp_{a.law}{a.suffix}.json")
    json.dump(eo.clean(out), open(p, "w"), indent=1)
    print("written", p, flush=True)
    print("repro (a):", json.dumps(repro), flush=True)
    print("reference:", json.dumps(ref), flush=True)
    for v in order:
        r = res[v]
        print(f"{v:9s} L>=10 med {r['pairs_L_ge_10_value_over_p'].get('median', float('nan')):9.3g} "
              f"p90 {r['pairs_L_ge_10_value_over_p'].get('p90', float('nan')):9.3g} | "
              + " | ".join(f"eps={e:g} rate {r[f'eps={e:g}']['rate_mean_incl_fallback']:.3f} "
                           f"nocert {r[f'eps={e:g}']['states_no_certified_candidate']}" for e in EPS), flush=True)
    if fextra:
        print("f mc:", json.dumps(eo.clean(fextra)), flush=True)
    if fmin_block:
        for v, b in fmin_block["variants"].items():
            print(f"subset {v:6s} hi L>=10 value/p med {b['hi_pairs_L_ge_10_value_over_p'].get('median', float('nan')):8.3g} "
                  f"p90 {b['hi_pairs_L_ge_10_value_over_p'].get('p90', float('nan')):8.3g} value/f med "
                  f"{b['hi_pairs_L_ge_10_value_over_f'].get('median', float('nan')):8.3g} | states with rate>=6 certified "
                  + " ".join(str(b[f'eps={e:g}_states_with_certified_rate_ge_6_candidate']) for e in EPS), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("pilot", "calib", "cert", "f", "analyse"))
    ap.add_argument("--law", required=True, choices=("gg", "wo"), help="tag; the law itself is selected by LAW")
    ap.add_argument("--tau_c", type=float, default=2.5)
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--results", default=os.path.expanduser("~/jsac_paper1/results/e2"))
    ap.add_argument("--pac", default=None)
    ap.add_argument("--oracle", default=None)
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--seed_states", type=int, default=12501)
    ap.add_argument("--pilot", type=int, default=200000)
    ap.add_argument("--pilot_B", type=int, default=20000)
    ap.add_argument("--pilot_seed", type=int, default=None, help="12011 (gg) / 12012 (wo)")
    ap.add_argument("--chains", type=int, default=4000000)
    ap.add_argument("--calib_B", type=int, default=20000)
    ap.add_argument("--calib_seed", type=int, default=12021)
    ap.add_argument("--chunk", type=int, default=4000, help="rows per coupling evaluation (GPU memory)")
    ap.add_argument("--cert_batch", type=int, default=25)
    ap.add_argument("--which", choices=("lo", "mid"), default="lo", help="cert stage: lower-edge or midpoint thresholds")
    ap.add_argument("--max_elems", type=float, default=3e7)
    ap.add_argument("--nmc", type=int, default=100000, help="draws of C_t per state for (f)")
    ap.add_argument("--mc_chunk", type=int, default=5000)
    ap.add_argument("--mtop", type=int, default=128, help="draws per protected set evaluated exactly in (f)")
    ap.add_argument("--per_stratum", type=int, default=16, help="draws evaluated per stratum in (f)")
    ap.add_argument("--fpass", choices=("hi", "rest"), default="hi", help="(f): rate >= 6 candidates of every state, "
                    "or the other candidates of the states where no rate >= 6 candidate has f <= f_need_eps")
    ap.add_argument("--f_need_eps", type=float, default=1e-3)
    ap.add_argument("--fmode", choices=("exact", "min"), default="exact",
                    help="(f) per-mode delta_n^2(C_t) (exact) or the extra diagnostic with all modes at the minimum")
    ap.add_argument("--bound_rows", type=int, default=288, help="rows per B_obs evaluation in (f) (GPU memory)")
    ap.add_argument("--fK", type=int, default=0, help="node set of (f): 25/50/100 or 0 = finest")
    ap.add_argument("--ckpt_every", type=int, default=20)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    a.pac = a.pac or os.path.join(a.results, f"pac_{a.law}_tc{a.tau_c:g}.npz")
    a.oracle = a.oracle or os.path.join(a.results, f"e2_oracle_{a.law}_tc{a.tau_c:g}.npz")
    a.pilot_seed = a.pilot_seed or {"gg": 12011, "wo": 12012}[a.law]
    assert (os.environ.get("LAW", "gg") == "gg") == (a.law == "gg"), "LAW env does not match --law"
    {"pilot": stage_pilot, "calib": stage_calib, "cert": stage_cert, "f": stage_f, "analyse": stage_analyse}[a.stage](a)
