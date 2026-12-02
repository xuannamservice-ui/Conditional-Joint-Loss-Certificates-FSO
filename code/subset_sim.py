"""E2-2 (fix spec D7): small-ball probabilities and exponents of the coupling geometry by subset simulation (SuS) with
preconditioned Crank-Nicolson (pCN) moves in the standard-normal Zernike coordinates z (dimension F.J = 432).

Quantity, for a configuration and a set F of transmitted modes (as in E1-9, e1_smallball.py):
    P(g(z) <= eps),  g = max_{n in F} delta_n(C(z))  (tag "delta")  or  max_{n in F} delta'_n(C(z))  (tag "deltap"),
z ~ N(0, I_J), C(z) = gpu_channel.Field(s2).coupling(z) restricted to the ports and modes of the configuration
(gpu_channel.select), delta_n = distance of column n from the span of all other columns of the configuration
(delta_n^2 = 1/[(C^T C)^{-1}]_nn = gpu_channel.delta2) and delta'_n = distance of column n from the span of the columns
outside F (e1_smallball.dist_to_span).

Algorithm (one run = one configuration, set, tag and repetition):
  level 0: N independent draws of z;
  level l -> l+1: b_{l+1} = Ns-th smallest g among the N samples of level l (Ns = p0 N, p0 = 0.1); the Ns samples
    with the smallest g are the seeds; each seed grows a chain of N/Ns states (the seed included) by pCN proposals
    z' = sqrt(1 - s^2) z + s w, w ~ N(0, I), accepted iff g(z') <= b_{l+1}. pCN is reversible with respect to N(0, I),
    so the chain leaves the law of z conditioned on g(z) <= b_{l+1} invariant;
  P_0 = 1, P_{l+1} = P_l #{level-l samples with g <= b_{l+1}} / N;
  CDF on the eps grid: for b_{l+1} <= eps < b_l, P(g <= eps) = P_l x (fraction of the level-l samples with g <= eps);
    below the last threshold, the fraction in the last level;
  stop at level l when b_{l+1} <= eps_min (1e-10) or P_{l+1} <= 2 p_min (p_min = 1e-12; the factor 2 absorbs ties from
    rejected moves, and the last level still resolves P down to ~p0 P_{l+1} < p_min), when no sample of the level moved
    below the current threshold ("stalled"), or after max_levels levels.
  Step size: one s per run. At a new level, s is multiplied by (b_{l+1} / b_l)^s_gamma (s_gamma = 1: near the small-ball
    set, {g <= b} is a slab or tube whose width is proportional to b, and the pCN step must shrink with it); within a
    level, s is multiplied after every pCN step by exp(log(acc / 0.4) / sqrt(k)) (k = step in the level, factor clipped
    to [0.1, 2.7]) whenever the acceptance rate acc of the step lies outside [0.3, 0.5]; s is clamped to [1e-14, 1].
  Diagnostics per level: acceptance rates, s, fraction of chains that moved, mean displacement |z_end - z_seed| of the
    chains (64 per run), and the number of distinct level-0 ancestors of the seeds (genealogical narrowing).
R independent repetitions per (configuration, set, tag) give the standard errors of the CDF and of the local slopes.
All chains of all repetitions, sets and tags of one configuration are advanced together as one GPU batch.

Numerics: delta_n and delta'_n come from one Householder QR (R factor only) of the columns ordered [outside F, F]. With
R_FF the trailing |F| x |F| block, delta'_n = norm of column n of R_FF and delta_n = 1/(norm of row n of R_FF^{-1}).
These are exactly the quantities of gpu_channel.delta2 and e1_smallball.dist_to_span, with a rounding error of order
cond(C) u instead of cond(C)^2 u for the Gram inverse (which matters at the small eps reached here), and several hundred
times faster than dist_to_span (which forms Q). A self-test compares both on random draws, and the Ns smallest samples of
the last level of every run are re-evaluated with the reference formulas (field "ref_check").

usage:
  python3 subset_sim.py --cfgs T8R8 T6R11 --sets "(-1,+1)" --N 2000 --R 2 --out <prefix>        (smoke test)
  python3 subset_sim.py --N 20000 --R 10 --out <prefix>                                         (full run)
  python3 subset_sim.py --analyze --out <prefix> [--e19 <e1_smallball npz>]                     (analysis only)
  python3 subset_sim.py --bench --cfgs T8R11 --N 20000 --R 10                                   (one full-size step)
Outputs: <prefix>.npz (per key cfg|set|tag: cdf, cnt, lev of shape (R, len(eps))), <prefix>.json (settings, per-run
level records, timing), <prefix>_summary.json (CDF mean/SE, local slopes with SE, validation against E1-9).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

import gpu_channel as gc
from e1_smallball import CFGS, FSETS, dist_to_span

EPS = np.logspace(-10, 0, 201)                 # 20 points per decade; contains the E1-9 grid logspace(-6, 0, 121)
PER_DECADE = 20
TAGS = ("delta", "deltap")
ACC_LO, ACC_HI, ACC_TARGET = 0.3, 0.5, 0.4
P_TARGETS = (1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
DT = torch.float64
E19 = os.path.expanduser("~/jsac_paper1/results/e1_smallball_s2.5.npz")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Geometry:
    """Coupling of one configuration (columns of gpu_channel.Field.coupling restricted to its ports and modes) and the
    small-ball statistics of its mode sets."""

    def __init__(self, F, AZ, cfg):
        rows, cols = gc.cfg_index(cfg)
        self.cfg, self.tx = cfg, tuple(gc.rm.CFG[cfg][0])
        self.Nr, self.M, self.J = len(rows), len(cols), F.J
        sel = torch.tensor([r * len(gc.TX8) + c for r in rows for c in cols], device=AZ.device)
        self.AZ = AZ                                                  # A @ Z: z -> phase on the grid
        self.Qr = F.Qr[:, sel].contiguous()
        self.Qi = F.Qi[:, sel].contiguous()
        self.eta = None if F.eta is None else F.eta[cols]

    def coupling(self, z):
        """Same arithmetic as gpu_channel.Field.coupling followed by gpu_channel.select; (B, Nr, M)."""
        Phi = z @ self.AZ
        c, s = torch.cos(Phi), torch.sin(Phi)
        hr = c @ self.Qr - s @ self.Qi
        hi = c @ self.Qi + s @ self.Qr
        P = (hr * hr + hi * hi).reshape(z.shape[0], self.Nr, self.M)
        return P if self.eta is None else P * self.eta

    def split(self, fset):
        idx = [self.tx.index(m) for m in fset]
        return idx, [i for i in range(self.M) if i not in idx]

    def stat(self, C, fset, tag):
        """g = max_{n in F} delta_n ('delta') or max_{n in F} delta'_n ('deltap'), from the R factor of [C_out, C_F]."""
        idx, out = self.split(fset)
        R = torch.linalg.qr(C[:, :, out + idx], mode="r")[1]
        RF = R[:, len(out):, len(out):]
        if tag == "deltap":
            d = torch.linalg.vector_norm(RF, dim=1)                   # column norms: distance from span(C_out)
        else:
            I = torch.eye(len(idx), dtype=C.dtype, device=C.device).expand(RF.shape[0], -1, -1)
            X = torch.linalg.solve_triangular(RF, I, upper=True)      # R_FF^{-1}
            d = 1.0 / torch.linalg.vector_norm(X, dim=2)              # 1/row norms: distance from all other columns
        return d.max(1).values

    def stat_ref(self, C, fset, tag):
        """Reference formulas of E1-9: gpu_channel.delta2 (Gram inverse) and e1_smallball.dist_to_span (QR with Q)."""
        idx, out = self.split(fset)
        if tag == "deltap":
            return dist_to_span(C, idx, out).max(1).values
        return torch.sqrt(gc.delta2(C))[:, idx].max(1).values

    def g(self, z, fset, tag):
        """Statistic of z; non-finite values (never observed in practice) become +inf, i.e. they are never accepted."""
        v = self.stat(self.coupling(z), fset, tag)
        bad = ~torch.isfinite(v)
        if bool(bad.any()):
            v = torch.where(bad, torch.full_like(v, float("inf")), v)
        return v, int(bad.sum())


def self_test(F, geo, sets, gen, n=256):
    """Max relative differences: fast coupling vs Field.coupling + select; QR statistics vs reference formulas."""
    z = torch.randn((n, F.J), generator=gen, dtype=DT, device=geo.AZ.device)
    ref = gc.select(F.coupling(z), geo.cfg)
    C = geo.coupling(z)
    out = {"coupling_normwise": float((C - ref).abs().max() / ref.abs().max())}
    for fs in sets:
        for tag in TAGS:
            a, b = geo.stat(C, FSETS[fs], tag), geo.stat_ref(C, FSETS[fs], tag)
            out[f"{fs}|{tag}"] = float(((a - b).abs() / b.abs()).max())
    return out


def type_blocks(runs):
    """Contiguous blocks of runs with the same (set, tag): list of (set name, tag, first, last + 1)."""
    out = []
    for i, r in enumerate(runs):
        if out and out[-1][0] == r[0] and out[-1][1] == r[1]:
            out[-1][3] = i + 1
        else:
            out.append([r[0], r[1], i, i + 1])
    return out


def merge(Zb, Gb, Ab, Zc, Gc, Ac):
    """Keep in the buffer (Zb, Gb, Ab) the Ns samples with the smallest g among the buffer and the current states
    (in place); Ab/Ac are the indices of the level-0 ancestors."""
    nA, Ns = Gb.shape
    cand = torch.cat((Gb, Gc), 1)
    idx = torch.topk(cand, Ns, dim=1, largest=False, sorted=False).indices
    sel = torch.zeros(cand.shape, dtype=torch.bool, device=cand.device).scatter_(1, idx, True)
    ev = (~sel[:, :Ns]).nonzero()                    # evicted buffer slots, row-major (run, slot)
    en = sel[:, Ns:].nonzero()                       # entering current states, row-major; same count per run
    if ev.shape[0]:
        Zb[ev[:, 0], ev[:, 1]] = Zc[en[:, 0], en[:, 1]]
        Gb[ev[:, 0], ev[:, 1]] = Gc[en[:, 0], en[:, 1]]
        Ab[ev[:, 0], ev[:, 1]] = Ac[en[:, 0], en[:, 1]]


def draw_step(geo, blocks, Zc, Gc, chunk, gen):
    """Level 0: fresh N(0, I) draws for all runs; returns the number of non-finite statistics."""
    nA, Ns, J = Zc.shape
    Zf, Gf = Zc.view(nA * Ns, J), Gc.view(-1)
    nbad = 0
    for fs, tag, r0, r1 in blocks:
        for a in range(r0 * Ns, r1 * Ns, chunk):
            b = min(a + chunk, r1 * Ns)
            Zf[a:b] = torch.randn((b - a, J), generator=gen, dtype=DT, device=Zc.device)
            Gf[a:b], k = geo.g(Zf[a:b], FSETS[fs], tag)
            nbad += k
    return nbad


def pcn_step(geo, blocks, Zc, Gc, thr, s, chunk, gen):
    """One pCN move of every chain, accepted iff g(z') <= thr of its run; updates (Zc, Gc) in place.
    Returns the acceptance indicators (nA, Ns) and the number of non-finite statistics."""
    nA, Ns, J = Zc.shape
    Zf, Gf = Zc.view(nA * Ns, J), Gc.view(-1)
    srow = s.repeat_interleave(Ns)
    crow = torch.sqrt(1.0 - srow * srow)
    trow = thr.repeat_interleave(Ns)
    acc = torch.zeros(nA * Ns, dtype=torch.bool, device=Zc.device)
    nbad = 0
    for fs, tag, r0, r1 in blocks:
        for a in range(r0 * Ns, r1 * Ns, chunk):
            b = min(a + chunk, r1 * Ns)
            W = torch.randn((b - a, J), generator=gen, dtype=DT, device=Zc.device)
            Zp = crow[a:b, None] * Zf[a:b] + srow[a:b, None] * W
            gp, k = geo.g(Zp, FSETS[fs], tag)
            nbad += k
            ok = gp <= trow[a:b]
            Zf[a:b] = torch.where(ok[:, None], Zp, Zf[a:b])
            Gf[a:b] = torch.where(ok, gp, Gf[a:b])
            acc[a:b] = ok
    return acc.view(nA, Ns), nbad


def ref_check(geo, z, fset, tag):
    """Statistic from the QR formula and from the reference formulas (gpu_channel.delta2, dist_to_span) on the same
    samples: relative differences (non-finite reference values count as infinite differences)."""
    C = geo.coupling(z)
    a, b = geo.stat(C, fset, tag), geo.stat_ref(C, fset, tag)
    rel = ((a - b).abs() / a.abs()).cpu().numpy()
    rel = np.where(np.isfinite(rel), rel, np.inf)
    a = a.cpu().numpy()
    return {"n": int(a.size), "g_min": float(a.min()), "g_max": float(a.max()), "maxrel": float(rel.max()),
            "medrel": float(np.median(rel)), "frac_rel_gt_1e-6": float((rel > 1e-6).mean()),
            "g_max_rel_gt_1e-6": float(a[rel > 1e-6].max()) if (rel > 1e-6).any() else None}


def run_group(geo, runs, a, gen):
    """Subset simulation of all runs (set, tag, rep) of one configuration, advanced level by level in lockstep.
    Returns one record per run and group-level information."""
    N, p0 = a.N, a.p0
    Ns = int(round(p0 * N))
    Lc = N // Ns
    assert Ns * Lc == N, "N must be a multiple of 1/p0"
    J, dev = geo.J, geo.AZ.device
    eps_t = torch.tensor(EPS, dtype=DT, device=dev)
    nj = min(64, Ns)                                       # chains whose displacement is recorded
    rec = [{"b": [], "b_next": [], "n_below": [], "logP": [0.0], "acc": [], "s": [], "cnt": [], "evals": 0,
            "ancestors": [], "jump": [], "moved": [], "stop": None} for _ in runs]
    info = {"nonfinite_by_level": [], "seconds_by_level": []}
    act = list(range(len(runs)))
    s = torch.full((len(runs),), a.s0, dtype=DT, device=dev)
    thr = torch.full((len(runs),), float("inf"), dtype=DT, device=dev)
    Zb = Gb = Ab = None
    level, t0 = 0, time.time()
    while act:
        nA = len(act)
        blocks = type_blocks([runs[i] for i in act])
        Gall = torch.empty((nA, N), dtype=DT, device=dev)
        acc_steps, s_steps, nbad = [], [], 0
        jump = moved = None
        if level == 0:
            Zc = torch.empty((nA, Ns, J), dtype=DT, device=dev)
            Gc = torch.empty((nA, Ns), dtype=DT, device=dev)
            for k in range(Lc):
                nbad += draw_step(geo, blocks, Zc, Gc, a.chunk, gen)
                Ac = (k * Ns + torch.arange(Ns, device=dev)).expand(nA, -1).contiguous()
                Gall[:, k * Ns:(k + 1) * Ns] = Gc
                if k == 0:
                    Zb, Gb, Ab = Zc.clone(), Gc.clone(), Ac
                else:
                    merge(Zb, Gb, Ab, Zc, Gc, Ac)
        else:
            Zc, Gc, Ac = Zb.clone(), Gb.clone(), Ab.clone()    # seeds = first state of every chain
            Z0 = Zc[:, :nj].clone()
            mv = torch.zeros((nA, Ns), dtype=torch.bool, device=dev)
            Gall[:, :Ns] = Gc
            for k in range(1, Lc):
                s_steps.append(s.clone())
                acc, nb = pcn_step(geo, blocks, Zc, Gc, thr, s, a.chunk, gen)
                nbad += nb
                mv |= acc
                Gall[:, k * Ns:(k + 1) * Ns] = Gc
                merge(Zb, Gb, Ab, Zc, Gc, Ac)
                rate = acc.to(DT).mean(1)
                acc_steps.append(rate)
                off = (rate < ACC_LO) | (rate > ACC_HI)
                f = torch.log(rate.clamp(min=0.02) / ACC_TARGET).clamp(-2.3, 1.0) / math.sqrt(k)
                s = torch.where(off, s * torch.exp(f), s).clamp(a.s_min, 1.0)
            jump = torch.linalg.vector_norm(Zc[:, :nj] - Z0, dim=2).mean(1).cpu().numpy()
            moved = mv.to(DT).mean(1).cpu().numpy()
            del Z0, mv
        del Zc, Gc, Ac
        # end of level: next threshold, conditional fraction, counts on the eps grid, distinct ancestors of the seeds
        b_next = Gb.max(1).values                          # Ns-th smallest g of the level
        n_below = (Gall <= b_next[:, None]).sum(1)
        cnt = torch.searchsorted(torch.sort(Gall, 1).values, eps_t.expand(nA, -1).contiguous(), right=True)
        sa = torch.sort(Ab, 1).values
        anc = (1 + (sa[:, 1:] != sa[:, :-1]).sum(1)).cpu().numpy()
        b_next_c, n_below_c, cnt_c = b_next.cpu().numpy(), n_below.cpu().numpy(), cnt.cpu().numpy()
        thr_c = thr.cpu().numpy()
        acc_c = torch.stack(acc_steps, 1).cpu().numpy() if acc_steps else None
        s_c = torch.stack(s_steps, 1).cpu().numpy() if s_steps else None
        keep = []
        for i, o in enumerate(act):
            r = rec[o]
            r["b"].append(None if level == 0 else float(thr_c[i]))   # conditioning threshold of the level
            r["b_next"].append(float(b_next_c[i]))
            r["n_below"].append(int(n_below_c[i]))
            r["cnt"].append(cnt_c[i])
            r["acc"].append(None if acc_c is None else acc_c[i].tolist())
            r["s"].append(None if s_c is None else s_c[i].tolist())
            r["ancestors"].append(int(anc[i]))
            r["jump"].append(None if jump is None else float(jump[i]))
            r["moved"].append(None if moved is None else float(moved[i]))
            r["evals"] += N if level == 0 else N - Ns
            logP_next = r["logP"][-1] + math.log(n_below_c[i] / N)
            if b_next_c[i] <= a.eps_min:
                r["stop"] = "eps_min"
            elif logP_next <= math.log(a.p_slack * a.p_min) + 1e-9:
                r["stop"] = "p_min"
            elif level >= 1 and b_next_c[i] >= thr_c[i]:
                r["stop"] = "stalled"                      # no sample moved below the current threshold
            elif level + 1 >= a.max_levels:
                r["stop"] = "max_levels"
            if r["stop"] is None:
                r["logP"].append(logP_next)
                keep.append(i)
            else:
                r["logP_end"] = logP_next
                fs, tag = runs[o][0], runs[o][1]
                r["ref_check"] = ref_check(geo, Zb[i, :min(Ns, a.check_n)], FSETS[fs], tag)
        info["nonfinite_by_level"].append(nbad)
        info["seconds_by_level"].append(time.time() - t0)
        rate_txt = "" if acc_c is None else (f" acc {np.mean(acc_c):.2f} [{np.min(acc_c.mean(1)):.2f},"
                                             f"{np.max(acc_c.mean(1)):.2f}] moved {np.mean(moved):.2f}"
                                             f" jump {np.median(jump):.2g}")
        log(f"{geo.cfg} level {level}: runs {nA}, b_next median {np.median(b_next_c):.3e} "
            f"[{b_next_c.min():.2e},{b_next_c.max():.2e}]{rate_txt} s [{float(s.min()):.2g},{float(s.max()):.2g}]"
            f" ancestors [{anc.min()},{anc.max()}] nonfinite {nbad} {time.time() - t0:.1f}s")
        if keep:
            kt = torch.tensor(keep, device=dev)
            Zb, Gb, Ab = Zb[kt].contiguous(), Gb[kt].contiguous(), Ab[kt].contiguous()
            if level >= 1:                                 # the next domain is smaller: shrink s with the threshold
                s = (s[kt] * (b_next[kt] / thr[kt]) ** a.s_gamma).clamp(a.s_min, 1.0)
            else:
                s = s[kt]
            thr = b_next[kt]
        act = [act[i] for i in keep]
        del Gall
        level += 1
    return rec, info


def compose(r, N):
    """CDF on the eps grid from the level records of one run: P_l x fraction of level-l samples with g <= eps."""
    b = np.array(r["b"][1:], dtype=float)                # conditioning thresholds b_1..b_L (decreasing)
    lev = (b[None, :] > EPS[:, None]).sum(1) if b.size else np.zeros(EPS.size, int)
    cnt_l = np.stack(r["cnt"])                           # (L+1, n_eps)
    logP = np.array(r["logP"])
    cnt = cnt_l[lev, np.arange(EPS.size)]
    cdf = np.exp(logP[lev]) * cnt / N
    return cdf, cnt, lev


def save(path, a, results, meta):
    arrays = {"eps": EPS}
    for key, lst in results.items():
        arrays[key + "|cdf"] = np.stack([x[0] for x in lst])
        arrays[key + "|cnt"] = np.stack([x[1] for x in lst]).astype(np.int64)
        arrays[key + "|lev"] = np.stack([x[2] for x in lst]).astype(np.int16)
    np.savez_compressed(path + ".npz", **arrays)
    with open(path + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)


def run(a):
    t_start = time.time()
    F = gc.Field(a.s2)
    if F.law != "gg":
        log(f"WARNING: LAW={F.law}: the coupling includes the column scaling eta; E1-9 used the plain coupling")
    AZ = F.A @ F.Z
    gen = torch.Generator(device=gc.DEV)
    meta = {"experiment": "E2-2 subset simulation", "s2": a.s2, "law": F.law, "N": a.N, "p0": a.p0, "R": a.R,
            "eps_min": a.eps_min, "p_min": a.p_min, "p_slack": a.p_slack, "max_levels": a.max_levels, "s0": a.s0,
            "s_min": a.s_min,
            "s_gamma": a.s_gamma, "seed": a.seed,
            "chunk": a.chunk, "acc_band": [ACC_LO, ACC_HI], "acc_target": ACC_TARGET, "eps_grid": [-10, 0, 201],
            "torch": torch.__version__, "device": str(gc.DEV), "groups": {}, "runs": {}}
    results = {}
    for cfg in a.cfgs:
        tx = gc.rm.CFG[cfg][0]
        sets = [fs for fs in a.sets if all(m in tx for m in FSETS[fs])]
        if not sets:
            continue
        geo = Geometry(F, AZ, cfg)
        gen.manual_seed(a.seed * 1000003 + list(gc.rm.CFG).index(cfg))      # one stream per configuration
        st = self_test(F, geo, sets, gen)
        log(f"{cfg} self-test (max rel. diff.): {st}")
        if st["coupling_normwise"] > 1e-9:
            raise RuntimeError("fast coupling differs from gpu_channel.Field.coupling")
        runs = [(fs, tag, rep) for fs in sets for tag in a.tags for rep in range(a.R)]
        if gc.DEV.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rec, info = run_group(geo, runs, a, gen)
        if gc.DEV.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        evals = sum(r["evals"] for r in rec)
        meta["groups"][cfg] = {"runs": len(runs), "seconds": dt, "evals": evals, "evals_per_s": evals / dt,
                               "self_test": st, "nonfinite_by_level": info["nonfinite_by_level"],
                               "seconds_by_level": info["seconds_by_level"],
                               "peak_mem_GB": (torch.cuda.max_memory_allocated() / 1e9) if gc.DEV.type == "cuda" else None}
        log(f"{cfg}: {len(runs)} runs, {evals} evaluations in {dt:.1f}s ({evals / dt:.0f}/s)")
        for (fs, tag, rep), r in zip(runs, rec):
            key = f"{cfg}|{fs}|{tag}"
            results.setdefault(key, []).append(compose(r, a.N))
            meta["runs"].setdefault(key, []).append(
                {"rep": rep, "levels": len(r["b"]), "stop": r["stop"], "evals": r["evals"],
                 "b": r["b"], "b_next": r["b_next"], "n_below": r["n_below"],
                 "logP": r["logP"], "logP_end": r.get("logP_end"),
                 "acc_mean": [None if x is None else float(np.mean(x)) for x in r["acc"]],
                 "acc": r["acc"], "s": r["s"], "ancestors": r["ancestors"], "jump": r["jump"],
                 "moved": r["moved"], "ref_check": r.get("ref_check")})
        meta["runtime_s"] = time.time() - t_start
        save(a.out, a, results, meta)
    meta["runtime_s"] = time.time() - t_start
    save(a.out, a, results, meta)
    log(f"done in {meta['runtime_s']:.1f}s")


def ols_slope(x, Y):
    """Least-squares slope of each row of Y against x."""
    xc = x - x.mean()
    return ((Y - Y.mean(1, keepdims=True)) * xc).sum(1) / (xc * xc).sum()


def acc_by_level(runs):
    """Mean pCN acceptance rate per level (levels >= 1) over the repetitions."""
    L = max(r["levels"] for r in runs)
    out = []
    for l in range(1, L):
        v = [r["acc_mean"][l] for r in runs if l < len(r["acc_mean"]) and r["acc_mean"][l] is not None]
        out.append(float(np.mean(v)) if v else None)
    return out


def per_level(runs, field):
    """Mean over the repetitions of a per-level diagnostic (levels a repetition did not reach are skipped)."""
    L = max(len(r[field]) for r in runs)
    out = []
    for l in range(L):
        v = [r[field][l] for r in runs if l < len(r[field]) and r[field][l] is not None]
        out.append(float(np.mean(v)) if v else None)
    return out


def analyze(prefix, e19=E19, win=0.5, min_mc=30, res_frac=0.1, targets=P_TARGETS):
    d = np.load(prefix + ".npz")
    meta = json.load(open(prefix + ".json"))
    N, p0 = meta["N"], meta["p0"]
    eps = d["eps"]
    le = np.log10(eps)
    w_pts = int(round(win * PER_DECADE))
    res_min = max(1, int(round(res_frac * p0 * N)))      # a grid point is resolved if its level count >= res_min
    mc = np.load(e19) if (e19 and os.path.exists(e19) and meta.get("law", "gg") == "gg") else None
    out = {"settings": {"N": N, "p0": p0, "R": meta["R"], "window_decades": win, "resolved_min_count": res_min,
                        "mc_min_events": min_mc, "e19": e19 if mc is not None else None}, "keys": {}}
    if mc is not None:
        emc = mc["eps"]
        jm = np.array([int(np.argmin(np.abs(le - np.log10(e)))) for e in emc])
        assert np.allclose(eps[jm], emc, rtol=1e-9), "E1-9 grid is not a subset of the SuS grid"
        n_mc = float(mc["n"])
        out["settings"]["mc_screens"] = n_mc
    for key in sorted(k[:-4] for k in d.files if k.endswith("|cdf")):
        cdf, cnt = d[key + "|cdf"], d[key + "|cnt"]
        R = cdf.shape[0]
        mean = cdf.mean(0)
        se = cdf.std(0, ddof=1) / math.sqrt(R) if R > 1 else np.full(eps.size, np.nan)
        res = (cnt >= res_min).all(0) & (cdf > 0).all(0)
        # upper tail: at level 0 the CDF is a plain fraction of N draws; 1 - P is unresolved if N - cnt < res_min
        lev = d[key + "|lev"]
        res_hi = ~((lev == 0) & ((N - cnt) < res_min)).any(0)
        runs = meta["runs"][key]
        k_out = {"stop": [r["stop"] for r in runs], "levels": [r["levels"] for r in runs],
                 "P_end": [math.exp(r["logP_end"]) for r in runs if r["logP_end"] is not None],
                 "b_end": [r["b_next"][-1] for r in runs],
                 "acc_mean_by_level": acc_by_level(runs),
                 "ancestors_by_level": per_level(runs, "ancestors") if "ancestors" in runs[0] else None,
                 "jump_by_level": per_level(runs, "jump") if "jump" in runs[0] else None,
                 "moved_by_level": per_level(runs, "moved") if "moved" in runs[0] else None,
                 "ref_check_maxrel": max((r["ref_check"]["maxrel"] for r in runs if r["ref_check"]), default=None),
                 "ref_check_gmin": min((r["ref_check"]["g_min"] for r in runs if r["ref_check"]), default=None),
                 "ref_check_g_max_rel_gt_1e-6": max((r["ref_check"]["g_max_rel_gt_1e-6"] for r in runs
                                                     if r["ref_check"] and r["ref_check"].get("g_max_rel_gt_1e-6")),
                                                    default=None)}
        ok = np.where(res)[0]
        k_out["eps_resolved_min"] = float(eps[ok[0]]) if ok.size else None
        k_out["P_resolved_min"] = float(mean[ok[0]]) if ok.size else None
        slopes = {}
        for pt in targets:
            cand = np.where(res & (mean >= pt))[0]
            if not cand.size:
                continue
            i0 = int(cand[0])
            i1 = min(i0 + w_pts, eps.size - 1)
            if not res[i0:i1 + 1].all() or i1 - i0 < 2:
                continue
            sl = ols_slope(le[i0:i1 + 1], np.log10(cdf[:, i0:i1 + 1]))
            slopes[f"{pt:.0e}"] = {"eps": float(eps[i0]), "P": float(mean[i0]), "slope": float(sl.mean()),
                                   "se": float(sl.std(ddof=1) / math.sqrt(R)) if R > 1 else None,
                                   "reps": [float(x) for x in sl]}
        k_out["slopes"] = slopes
        k_out["slope_at_pmin"] = slopes.get(f"{targets[-1]:.0e}")
        if mc is not None and key in mc.files:
            c = mc[key].astype(float)
            p = c / n_mc
            se_mc = np.sqrt(p * (1 - p) / n_mc)
            use = (c >= min_mc) & (n_mc - c >= min_mc) & res[jm] & res_hi[jm]
            if use.any():
                i = jm[use]
                z = (mean[i] - p[use]) / np.sqrt(se[i] ** 2 + se_mc[use] ** 2)
                k_out["validation"] = {
                    "points": int(use.sum()), "eps_range": [float(eps[i].min()), float(eps[i].max())],
                    "P_range": [float(p[use].min()), float(p[use].max())],
                    "within_2se": int((np.abs(z) <= 2).sum()), "max_abs_z": float(np.abs(z).max()),
                    "ratio_sus_mc_range": [float((mean[i] / p[use]).min()), float((mean[i] / p[use]).max())],
                    "z": [float(x) for x in z], "eps": [float(x) for x in eps[i]]}
            # slope over the E1-9 window (1.5 decades above the smallest eps with >= 30 screens, an_e19.py), by
            # unweighted least squares for both estimators
            ok30 = np.where(c >= 30)[0]
            if ok30.size:
                lo = np.log10(emc[ok30[0]])
                wm = (np.log10(emc) >= lo - 1e-9) & (np.log10(emc) <= lo + 1.5 + 1e-9) & (c > 0)
                iw = jm[wm]
                if res[iw].all():
                    xs = np.log10(emc[wm])
                    sl = ols_slope(xs, np.log10(cdf[:, iw]))
                    # SE of the MC slope: the events are nested, Cov(log p_i, log p_j) = (1 - p_j) / (n p_j) for
                    # eps_i <= eps_j (multinomial counts), propagated through the OLS weights
                    pw = p[wm]
                    pm = np.maximum.outer(pw, pw)
                    xc = xs - xs.mean()
                    wv = xc / (xc @ xc)
                    mc_se = float(np.sqrt(wv @ ((1 - pm) / (n_mc * pm) / np.log(10) ** 2) @ wv))
                    mc_sl = float(ols_slope(xs, np.log10(pw)[None, :])[0])
                    sus_se = float(sl.std(ddof=1) / math.sqrt(R)) if R > 1 else None
                    k_out["slope_e19_window"] = {
                        "eps_lo": float(emc[ok30[0]]), "points": int(wm.sum()), "mc": mc_sl, "mc_se": mc_se,
                        "sus": float(sl.mean()), "sus_se": sus_se,
                        "z": (float(sl.mean()) - mc_sl) / math.sqrt(sus_se ** 2 + mc_se ** 2) if sus_se else None}
        k_out["cdf_mean"] = [float(x) for x in mean]
        k_out["cdf_reps"] = [[float(x) for x in row] for row in cdf]
        k_out["cdf_se"] = [float(x) for x in se]
        out["keys"][key] = k_out
    with open(prefix + "_summary.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{'key':28s} {'stop':8s} {'lev':>3s} {'P_end':>8s} {'eps*(P>=1e-12)':>14s} {'slope':>13s} "
          f"{'valid (pts, <=2SE, max|z|)':>26s} {'E1-9 window: MC / SuS':>26s}")
    for key, v in out["keys"].items():
        sp = v["slope_at_pmin"]
        if sp is None:            # P = 1e-12 not reached: slope at the smallest resolved eps
            sp = next(iter(sorted(v["slopes"].values(), key=lambda x: x["eps"])), None)
        sl = "-" if sp is None else (f"{sp['slope']:.3f}+-{sp['se']:.3f}" if sp["se"] is not None else f"{sp['slope']:.3f}")
        ep = "-" if sp is None else f"{sp['eps']:.2e}"
        va = v.get("validation")
        vt = "-" if va is None else f"{va['points']}, {va['within_2se']}, {va['max_abs_z']:.2f}"
        stop = ",".join(sorted(set(v["stop"])))
        P_end = np.mean(v["P_end"]) if v["P_end"] else float("nan")
        sw = v.get("slope_e19_window")
        wt = "-" if sw is None else (f"{sw['mc']:.2f}+-{sw['mc_se']:.2f} / {sw['sus']:.2f}"
                                     + (f"+-{sw['sus_se']:.2f}" if sw["sus_se"] is not None else ""))
        print(f"{key:28s} {stop:8s} {max(v['levels']):3d} {P_end:8.1e} {ep:>14s} {sl:>13s} {vt:>26s} {wt:>26s}")
    return out


def bench(a):
    """Time one full-size pCN step (all runs of one configuration) to plan the full run."""
    F = gc.Field(a.s2)
    AZ = F.A @ F.Z
    gen = torch.Generator(device=gc.DEV).manual_seed(1)
    cfg = a.cfgs[0]
    geo = Geometry(F, AZ, cfg)
    tx = gc.rm.CFG[cfg][0]
    sets = [fs for fs in a.sets if all(m in tx for m in FSETS[fs])]
    runs = [(fs, tag, rep) for fs in sets for tag in a.tags for rep in range(a.R)]
    Ns = int(round(a.p0 * a.N))
    nA = len(runs)
    blocks = type_blocks(runs)
    torch.cuda.reset_peak_memory_stats()
    Zc = torch.empty((nA, Ns, F.J), dtype=DT, device=gc.DEV)
    Gc = torch.empty((nA, Ns), dtype=DT, device=gc.DEV)
    t0 = time.time()
    draw_step(geo, blocks, Zc, Gc, a.chunk, gen)
    torch.cuda.synchronize()
    t_draw = time.time() - t0
    Zb, Gb = Zc.clone(), Gc.clone()
    Ab = torch.arange(Ns, device=gc.DEV).expand(nA, -1).contiguous()
    thr = torch.quantile(Gc, 0.5, dim=1)
    s = torch.full((nA,), 0.3, dtype=DT, device=gc.DEV)
    t0 = time.time()
    acc, _ = pcn_step(geo, blocks, Zc, Gc, thr, s, a.chunk, gen)
    merge(Zb, Gb, Ab, Zc, Gc, Ab.clone())
    torch.cuda.synchronize()
    t_step = time.time() - t0
    rows = nA * Ns
    L = math.ceil(math.log(a.p_min) / math.log(a.p0) - 1e-9) - 1     # last level index when P reaches p_min
    Lc = int(round(1 / a.p0))
    steps = Lc + L * (Lc - 1)                                      # level 0: Lc draw steps; levels 1..L: Lc-1 moves
    print(json.dumps({"cfg": cfg, "runs": nA, "rows_per_step": rows, "draw_step_s": t_draw, "pcn_step_s": t_step,
                      "evals_per_s": rows / t_step, "acc": float(acc.float().mean()),
                      "levels_to_p_min": L + 1, "steps_per_group": steps,
                      "est_group_s": steps * t_step, "est_full_run_s_6_cfgs": 6 * steps * t_step,
                      "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--cfgs", nargs="+", default=list(CFGS))
    ap.add_argument("--sets", nargs="+", default=list(FSETS))
    ap.add_argument("--tags", nargs="+", default=list(TAGS))
    ap.add_argument("--N", type=int, default=20000, help="samples per level")
    ap.add_argument("--R", type=int, default=10, help="independent repetitions")
    ap.add_argument("--p0", type=float, default=0.1)
    ap.add_argument("--eps_min", type=float, default=1e-10)
    ap.add_argument("--p_min", type=float, default=1e-12)
    ap.add_argument("--p_slack", type=float, default=2.0,
                    help="stop when P(g <= b_next) <= p_slack * p_min (ties from rejected moves make the conditional "
                         "fractions slightly larger than p0; the last level resolves P down to ~p0 * P(g <= b_next))")
    ap.add_argument("--max_levels", type=int, default=30)
    ap.add_argument("--s0", type=float, default=0.5, help="initial pCN step size")
    ap.add_argument("--s_min", type=float, default=1e-14, help="lower clamp of the pCN step size")
    ap.add_argument("--s_gamma", type=float, default=1.0,
                    help="at a new level, s is multiplied by (b_next / b)^s_gamma before the adaptation")
    ap.add_argument("--chunk", type=int, default=8192, help="evaluation batch (GPU memory ~ 0.15 MB per row)")
    ap.add_argument("--check_n", type=int, default=512, help="final-level samples re-evaluated by the reference formulas")
    ap.add_argument("--seed", type=int, default=12201)
    ap.add_argument("--out", default=os.path.expanduser("~/jsac_paper1/results/e2/e2_subset_s2.5"))
    ap.add_argument("--e19", default=E19)
    ap.add_argument("--win", type=float, default=0.5, help="slope window above eps* (decades)")
    ap.add_argument("--analyze", action="store_true", help="only analyze an existing output")
    ap.add_argument("--bench", action="store_true", help="time one full-size step of the first configuration")
    a = ap.parse_args()
    for fs in a.sets:
        if fs not in FSETS:
            ap.error(f"unknown set {fs}; known: {list(FSETS)}")
    if a.bench:
        bench(a)
        return
    if not a.analyze:
        run(a)
    analyze(a.out, a.e19, a.win)


if __name__ == "__main__":
    main()
