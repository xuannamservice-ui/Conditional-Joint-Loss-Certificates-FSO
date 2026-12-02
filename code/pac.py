"""PAC geometry term of the delayed certificate (fix spec D3, Theorem pac).

For a configuration u (active mode set ms, protected set R, code k):
  statistic       f   = min_{n in R} delta_n^2(C_hat^{ms}_{t-tau})       (C_hat = C entrywise (1 + sigma_e E))
  bin             S   = b(f), edges 0 = e_0 < e_1 < ... < e_B = inf fixed from an independent pilot sample
  lower edge      ell = e_S
  thresholds      t_n(c) = sqrt(gth / (snr_u * c * ell)) for every n in R (functions of S only)
  ratio           r   = min_{n in R} delta_n^2(C^{ms}_t) / ell            (r >= c  =>  chi_n(C_t) <= t_n(c))
  table           Ghat(c_k, b) = one-sided Clopper-Pearson upper limit of P(r < c_k | S = b) at level
                  1 - zeta / N_cells, N_cells = (#protected sets) x (#bins) x (#levels) of the deployment,
                  made non-increasing in k (levels sorted decreasing) by a running maximum.
  certificate     Btil(c_1) + sum_k Ghat(c_k) [Btil(c_{k+1}) - Btil(c_k)],  Btil(c_{K+1}) = 1, Btil <= 1.
Bin 0 has lower edge 0: its thresholds are infinite and its certificate is 1.

Geometry statistic (--stat; default 'abs', the statistic above, bitwise unchanged):
  scalefree       f~  = min_{n in R} delta_n^2(C_hat^{ms}) / ||c_hat_n||^2 (E2-11c, preregistration_E2.md deviation 7):
                  sin^2 of the angle between column n and the span of the other active columns. It is invariant to
                  positive column scalings, so f~(G_hat) = f~(C_hat diag(I)) = f~(C_hat) and a receiver computes it from
                  G_hat without any power measurement. Bins (pilot of f~), lower edge ell of the f~-bin, ratio
                  r = min_{n in R} delta_n^2(C_t) / ell, levels, Clopper-Pearson level and envelope are as above; only
                  the statistic changes. Tables record it in the key 'stat' (absent = 'abs'); edges files likewise.
  robust          E2-11d (preregistration_E2.md deviation 9; noisytap_v2_prereg_source.md Section 7; Theorem S4 /
                  noisytap_v2 Theorem R): tables for the MEASURED statistic f^m = min_{n in R} delta_n^2(G_hat diag(I^-)^-1)
                  = min_n a_n^2 d_n, a_n = I_n / I^-_n in the box union_j [s_j, s_{j+1} Ups]^R, s_j = Ups_c^((j-1)/J).
                  Computed in the SAME pass and from the SAME chains as the 'abs' table (written to --repro_out, bitwise
                  equal to the 'abs' table of the same seed/B/edges): exact f = min_n d_n and m = min_n delta_n^2(C_t).
                  Coarse edges e = every --edge_step-th edge of the 46-bin edges (plus inf), ell_b = e_b / (Ups_c Ups)^2.
                  For bin b >= 1, box j, level c_k: nu+ = #{e_b/al'_j^2 <= f < e_{b+1}/al_j^2, m < c_k ell_b},
                  nT = nu+ + #{e_b/al_j^2 <= f < e_{b+1}/al'_j^2, m >= c_k ell_b} (al_j = s_j, al'_j = s_{j+1} Ups);
                  entry = running max over levels of max_j CP upper(nu+, nT; 1 - zeta / (19 x bins x 17 x J)); bin 0 = 1.
                  One output per box (lists --ups --ups_c --J --edge_step --out of equal length).
  --sig_e s ...   (edges, calib) E2-14: estimation-error levels of the edges / table (default SIG_E, unchanged); e.g.
                  0.005 for the table whose sigma_e is half the true sigma_e = 0.01. N_cells does not depend on it.
  --edge_step k   (calib, abs/scalefree) every k-th edge of the edges file (plus inf), qb likewise: the exact-power
                  reference tables of E2-11d with 12 (k = 4) and 7 (k = 7) bins. Default 1: unchanged.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from scipy import stats

import gpu_channel as gc
import rtcert as rt
from e1_delay import MODESETS, SIG_E, TAUS, noisy, rho_z, sub

LEVELS = (2.0, 1.5, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01)
QB = tuple([0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.03, 0.05] + [round(0.075 + 0.025 * i, 3) for i in range(37)] + [1.0])
ZETA = 0.05
STATS = ("abs", "scalefree", "robust")


def coarse_index(step, n=len(QB)):
    """Indices of every step-th edge of an (n)-edge array, the last edge (inf) always included."""
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def robust_spec(edges46, ups, ups_c, J, step, out):
    """E2-11d table spec: coarse edges per (ms, modes, se), ell_b, window divisors (python floats, as nt2.table_robust)."""
    idx = coarse_index(step)
    s = ups_c ** (np.arange(J + 1) / J)
    lam1 = ups_c * ups
    return {"ups": ups, "ups_c": ups_c, "J": J, "step": step, "out": out, "qb": np.array(QB)[idx],
            "edges": {k: np.asarray(v)[idx] for k, v in edges46.items()},
            "al2": [float(s[j]) ** 2 for j in range(J)], "ar2": [float(s[j + 1] * ups) ** 2 for j in range(J)],
            "lam1sq": lam1 ** 2}


def geom_stat(Ch, d2h, idx, stat="abs"):
    """Geometry statistic of the protected columns idx (B,): 'abs' min_{n in idx} delta_n^2(Ch) (d2h = gc.delta2(Ch));
    'scalefree' min_{n in idx} delta_n^2(Ch) / ||Ch[:, :, n]||^2 (invariant to positive column scalings of Ch)."""
    if stat == "abs":
        return d2h[:, idx].min(1).values
    if stat != "scalefree":
        raise ValueError(f"unknown statistic {stat}")
    return (d2h[:, idx] / (Ch[:, :, idx] ** 2).sum(1)).min(1).values


def all_sets():
    import alloc_common as ac
    out = {}
    for ms in ac.MS_ORDER:
        tx = MODESETS[ms]
        seen = []
        for modes, r in ac.SETS_BY_MS[ms]:
            if tuple(modes) not in seen:
                seen.append(tuple(modes))
        out[ms] = [(m, [tx.index(x) for x in m]) for m in seen]
    return out


def pilot_edges(s2, n, B, seed, ses=SIG_E, stat="abs"):
    """Bin edges from an independent stationary sample of C_hat (edges depend only on the stationary law)."""
    dev = gc.DEV
    F = gc.Field(s2)
    gen = torch.Generator(device=dev)
    sets = all_sets()
    vals = {}
    for b in range(max(1, n // B)):
        gen.manual_seed(seed * 7907 + b)
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=dev)
        C = F.coupling(z)
        for ms, tx in MODESETS.items():
            for se in ses:
                Ch = noisy(sub(C, tx), se, gen)
                d2h = gc.delta2(Ch)
                for modes, idx in sets[ms]:
                    vals.setdefault((ms, modes, se), []).append(geom_stat(Ch, d2h, idx, stat).cpu().numpy())
    edges = {}
    for key, v in vals.items():
        v = np.concatenate(v)
        e = np.quantile(v, QB)
        e[0], e[-1] = 0.0, np.inf
        e = np.maximum.accumulate(e)
        edges[key] = e
    return edges


def calibrate(s2, tau_c, n_chains, B, seed, edges, out, ses=SIG_E, taus=TAUS, stat="abs", qb=None, robust=None,
              dump_key=None):
    t0 = time.time()
    dev = gc.DEV
    F = gc.Field(s2)
    rz = rho_z(F, tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
    gen = torch.Generator(device=dev)
    sets = all_sets()
    nb = len(QB) - 1
    cs = torch.tensor(LEVELS, dtype=torch.float64, device=dev)
    cnt, below = {}, {}
    # counts are accumulated on the device (integer index_add_, exact) and copied once at the end: no host-device
    # synchronisation per protected set (the per-batch time is dominated by them on a shared GPU); edges moved once
    eg = {key: torch.tensor(v, dtype=torch.float64, device=dev) for key, v in edges.items()}
    one = torch.ones(B, dtype=torch.int64, device=dev)
    robust = robust or []                  # E2-11d specs (accumulated from the same f and m; no extra random numbers)
    rob = []
    for sp in robust:
        R_ = {"nb": len(sp["qb"]) - 1, "acc": {}, "geo": {}}
        span = 0                                           # static bound on bhi - blo (edges in (f al^2, f al'^2])
        for k_, e_ in sp["edges"].items():
            et = torch.tensor(e_, dtype=torch.float64, device=dev)
            R_["geo"][k_] = {"ell": et[:-1] / sp["lam1sq"],
                             "P": torch.stack([et / a for a in sp["ar2"]]),     # (J, nb+1): e / al'_j^2
                             "Q": torch.stack([et / a for a in sp["al2"]])}     # (J, nb+1): e / al_j^2
            fin = np.asarray(e_)[np.isfinite(e_) & (np.asarray(e_) > 0)]
            for r_ in (np.array(sp["ar2"]) / np.array(sp["al2"])):
                span = max(span, max(int(np.sum((fin >= x) & (fin <= x * r_ * (1 + 1e-9)))) for x in fin))
        R_["span"] = span
        R_["off"] = torch.arange(span + 1, device=dev)
        R_["jrow"] = (torch.arange(sp["J"], device=dev) * R_["nb"])[None, :, None]
        R_["overflow"] = torch.zeros((), dtype=torch.int64, device=dev)
        rob.append(R_)
    dump_key = [dump_key] if isinstance(dump_key, tuple) else (dump_key or [])
    dump = {k_: {"f": [], "m": []} for k_ in dump_key}
    for b in range(n_chains // B):
        gen.manual_seed(seed * 7919 + b)
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=dev)
        Cs = {0: F.coupling(z)}
        for step in range(1, max(taus) + 1):
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=torch.float64, device=dev)
            if step in taus:
                Cs[step] = F.coupling(z)
        for ms, tx in MODESETS.items():
            d2t = {tau: gc.delta2(sub(Cs[tau], tx)) for tau in taus}
            for se in ses:
                Ch = noisy(sub(Cs[0], tx), se, gen)
                d2h = gc.delta2(Ch)
                for modes, idx in sets[ms]:
                    e = eg[(ms, modes, se)]
                    f = geom_stat(Ch, d2h, idx, stat)
                    bi = torch.clamp(torch.searchsorted(e, f, right=True) - 1, 0, nb - 1)
                    ell = e[bi]
                    for tau in taus:
                        key = (ms, modes, se, tau)
                        if key not in cnt:
                            cnt[key] = torch.zeros(nb, dtype=torch.int64, device=dev)
                            below[key] = torch.zeros((nb, len(LEVELS)), dtype=torch.int64, device=dev)
                        num = d2t[tau][:, idx].min(1).values
                        r = torch.where(ell > 0, num / torch.clamp(ell, min=1e-300), torch.full_like(num, float("inf")))
                        lt = r[:, None] < cs[None, :]
                        cnt[key].index_add_(0, bi, one[:bi.numel()])
                        below[key].index_add_(0, bi, lt.to(torch.int64))
                        if key in dump:
                            dump[key]["f"].append(f.cpu().numpy())
                            dump[key]["m"].append(num.cpu().numpy())
                        for sp, R_ in zip(robust, rob):
                            g = R_["geo"][(ms, modes, se)]
                            nbr = R_["nb"]
                            if key not in R_["acc"]:
                                R_["acc"][key] = {q: torch.zeros((sp["J"], nbr, len(LEVELS)), dtype=torch.int64,
                                                                 device=dev) for q in ("nuplus", "nminus")}
                                R_["acc"][key].update({q: torch.zeros((sp["J"], nbr), dtype=torch.int64, device=dev)
                                                       for q in ("wplus", "wminus")})
                            A_ = R_["acc"][key]
                            Jn = sp["J"]
                            # W+_bj contains b iff P_j[b] <= f < Q_j[b+1]  <=>  blo_j <= b <= bhi_j;
                            # W-_bj contains b iff Q_j[b] <= f < P_j[b+1]  <=>  b == blo_j == bhi_j (P_j <= Q_j)
                            fj = f[None, :].expand(Jn, -1).contiguous()
                            bhi = torch.clamp(torch.searchsorted(g["P"], fj, right=True) - 1, 0, nbr - 1)   # (J, B)
                            blo = torch.clamp(torch.searchsorted(g["Q"], fj, right=True) - 1, 0, nbr - 1)
                            R_["overflow"] += ((bhi - blo) > R_["span"]).sum()
                            bb = blo[None] + R_["off"][:, None, None]                                       # (O, J, B)
                            ok = (bb <= bhi[None]) & (bb >= 1)
                            bc = torch.clamp(bb, max=nbr - 1)
                            lt_ = num[None, None, :, None] < cs * g["ell"][bc][..., None]                 # (O, J, B, K)
                            ix = (bc + R_["jrow"]).reshape(-1)
                            A_["nuplus"].view(Jn * nbr, -1).index_add_(0, ix, (lt_ & ok[..., None]).reshape(-1, len(LEVELS))
                                                                       .to(torch.int64))
                            A_["wplus"].view(-1).index_add_(0, ix, ok.reshape(-1).to(torch.int64))
                            okm = (blo == bhi) & (blo >= 1)                                                 # (J, B)
                            ge_ = ~(num[None, :, None] < cs * g["ell"][blo][..., None])                    # (J, B, K)
                            ixm = (blo + R_["jrow"][0]).reshape(-1)
                            A_["nminus"].view(Jn * nbr, -1).index_add_(0, ixm, (ge_ & okm[..., None])
                                                                       .reshape(-1, len(LEVELS)).to(torch.int64))
                            A_["wminus"].view(-1).index_add_(0, ixm, okm.reshape(-1).to(torch.int64))
        if b % 10 == 0:
            print(f"pac calib tau_c={tau_c} batch {b + 1}/{n_chains // B} {time.time() - t0:.0f}s", flush=True)
    cnt = {key: v.cpu().numpy() for key, v in cnt.items()}
    below = {key: v.cpu().numpy() for key, v in below.items()}
    n_sets = sum(len(v) for v in sets.values())
    n_cells = n_sets * nb * len(LEVELS)                    # cells of one deployment (one tau, one sigma_e)
    lev = 1.0 - ZETA / n_cells
    flat = {"levels": np.array(LEVELS), "qb": np.array(QB if qb is None else qb)}
    for key in cnt:
        ms, modes, se, tau = key
        k, n = below[key], cnt[key][:, None]
        up = np.where(k >= n, 1.0, stats.beta.ppf(lev, k + 1, np.maximum(n - k, 1)))
        up = np.where(n == 0, 1.0, up)
        up[0, :] = 1.0                                     # bin 0: lower edge 0, never certified
        up = np.maximum.accumulate(up[:, ::-1], axis=1)[:, ::-1]
        tag = f"{ms}|{','.join(map(str, modes))}|{se}|{tau}"
        flat[tag + "|G"] = up
        flat[tag + "|count"] = cnt[key]
        flat[tag + "|below"] = below[key]
    for (ms, modes, se), e in edges.items():
        flat[f"{ms}|{','.join(map(str, modes))}|{se}|edges"] = e
    if stat != "abs":
        flat["stat"] = np.array(stat)
    np.savez_compressed(out + ".npz", **flat)
    json.dump({"s2": s2, "law": gc.Field(s2).law, "tau_c": tau_c, "chains": n_chains, "seed": seed, "levels": LEVELS,
               "qb": QB if qb is None else [float(x) for x in qb], "zeta": ZETA, "n_cells": n_cells, "cp_level": lev, "runtime_s": time.time() - t0,
               **({"stat": stat} if stat != "abs" else {}),
               **({"sig_e": list(ses)} if tuple(ses) != tuple(SIG_E) else {})}, open(out + ".json", "w"), indent=1)
    if dump:
        dd = {}
        for k_, v_ in dump.items():
            tag = f"{k_[0]}|{','.join(map(str, k_[1]))}|{k_[2]}|{k_[3]}"
            dd[tag + "|f"], dd[tag + "|m"] = np.concatenate(v_["f"]), np.concatenate(v_["m"])
        np.savez(out + "_dump.npz", **dd)
    for sp, R_ in zip(robust, rob):
        if int(R_["overflow"]) != 0:
            raise RuntimeError(f"robust table {sp['out']}: {int(R_['overflow'])} chains exceed the static span bound")
        write_robust(sp, R_, n_sets, s2, tau_c, n_chains, B, seed, out, time.time() - t0)
    print("done", flush=True)


def write_robust(sp, R_, n_sets, s2, tau_c, n_chains, B, seed, repro, runtime):
    """E2-11d table of one error box: CP limits of the window proportions, max over boxes j, envelope over levels."""
    nbr, J = R_["nb"], sp["J"]
    n_cells = n_sets * nbr * len(LEVELS) * J
    lev = 1.0 - ZETA / n_cells
    flat = {"levels": np.array(LEVELS), "qb": sp["qb"], "stat": np.array("robust"), "ups": np.array(sp["ups"]),
            "ups_c": np.array(sp["ups_c"]), "J": np.array(J), "edge_step": np.array(sp["step"])}
    varpi = []
    nT_min = []
    for key, A_ in R_["acc"].items():
        ms, modes, se, tau = key
        A_ = {q: v.cpu().numpy() for q, v in A_.items()}
        best = np.zeros((nbr, len(LEVELS)))
        nT = A_["nuplus"] + A_["nminus"]
        for j in range(J):
            k, n = A_["nuplus"][j], nT[j]
            up = np.where(k >= n, 1.0, stats.beta.ppf(lev, k + 1, np.maximum(n - k, 1)))
            up = np.where(n == 0, 1.0, up)
            best = np.maximum(best, up)
        best[0, :] = 1.0                                   # bin 0: lower edge 0, never certified
        G = np.maximum.accumulate(best[:, ::-1], axis=1)[:, ::-1]
        tag = f"{ms}|{','.join(map(str, modes))}|{se}|{tau}"
        flat[tag + "|G"] = G
        for q in ("nuplus", "wplus", "wminus"):
            flat[tag + "|" + q] = A_[q]
        flat[tag + "|nT"] = nT
        wp, wm = A_["wplus"][:, 1:].astype(float), A_["wminus"][:, 1:].astype(float)
        varpi.append(np.where(wm > 0, wp / np.maximum(wm, 1), np.inf))
        nT_min.append(int(nT[:, 1:, :].min()))
    for (ms, modes, se), e in sp["edges"].items():
        tag = f"{ms}|{','.join(map(str, modes))}|{se}"
        flat[tag + "|edges"] = e
        flat[tag + "|ell"] = e[:-1] / sp["lam1sq"]
    np.savez_compressed(sp["out"] + ".npz", **flat)
    vp = np.concatenate([v.ravel() for v in varpi])
    json.dump({"stat": "robust", "s2": s2, "law": gc.Field(s2).law, "tau_c": tau_c, "chains": n_chains, "B": B,
               "seed": seed, "levels": LEVELS, "qb": [float(x) for x in sp["qb"]], "zeta": ZETA, "n_cells": n_cells,
               "cp_level": lev, "ups": sp["ups"], "ups_c": sp["ups_c"], "J": J, "edge_step": sp["step"],
               "ell": "e_b / (ups_c ups)^2", "repro_abs_table": repro, "varpi_median": float(np.median(vp)),
               "varpi_max": float(vp.max()), "nT_min": int(min(nT_min)), "runtime_s": runtime},
              open(sp["out"] + ".json", "w"), indent=1)


class PacTable:
    def __init__(self, path):
        self.d = np.load(path)
        self.levels = tuple(float(x) for x in self.d["levels"])
        self.stat = str(self.d["stat"]) if "stat" in self.d.files else "abs"      # geometry statistic of the table

    def lookup(self, ms, modes, se, tau, f):
        """f: (B,) observed statistic -> Ghat rows (B, K) and lower edges ell (B,)."""
        tag = f"{ms}|{','.join(map(str, modes))}|{se}"
        e = torch.tensor(self.d[tag + "|edges"], dtype=torch.float64, device=f.device)
        G = torch.tensor(self.d[f"{tag}|{tau}|G"], dtype=torch.float64, device=f.device)
        bi = torch.clamp(torch.searchsorted(e, f, right=True) - 1, 0, G.shape[0] - 1)
        if tag + "|ell" in (self.d.files if hasattr(self.d, "files") else self.d):   # E2-11d robust: e_b/(Uc U)^2
            return G[bi], torch.tensor(self.d[tag + "|ell"], dtype=torch.float64, device=f.device)[bi], bi
        return G[bi], e[bi], bi


def combine(Bc, G):
    """Bc: (B, K) scintillation bounds at the levels (clipped to 1, non-decreasing in k); G: (B, K) -> (B,)."""
    Bc = torch.clamp(Bc, max=1.0)
    Bn = torch.cat((Bc[:, 1:], torch.ones_like(Bc[:, :1])), 1)
    return torch.clamp(Bc[:, 0] + (G * torch.clamp(Bn - Bc, min=0.0)).sum(1), max=1.0)


def single_level(Bc, G):
    """Ablation K = 1: min over levels c of Btil(c) + Ghat(c) (1 - Btil(c))."""
    Bc = torch.clamp(Bc, max=1.0)
    return torch.clamp(Bc + G * (1 - Bc), max=1.0).min(1).values


def certificate(tab, otab, grids, prep, IR, snr, k, f, pac, ms, modes, se, tau, rho_tau, thresholds=None, ablation=False):
    """PAC certificate of one configuration for a batch of states.
    prep: rt.obs_prepare of ALL observed carriers; IR: (B, |R|) observed powers of the protected modes.
    grids: list of node sets (coarse to fine); with thresholds (tuple of eps) the nested evaluation of Lemma 2 is used,
    otherwise only the finest set. Returns certificate (B,) [and the single-level ablation if requested]."""
    import alloc_common as ac
    G, ell, bi = pac.lookup(ms, modes, se, tau, f)
    n = IR.shape[1]
    t0 = torch.where(ell > 0, torch.sqrt(gc.GTH / (snr * torch.clamp(ell, min=1e-300))), torch.full_like(ell, 1e150))
    t0 = t0[:, None].expand(-1, n).contiguous()
    if thresholds is None:
        Bc = ac.strat_levels(tab, otab, grids[-1], t0, k, IR, prep, rho_tau, pac.levels)
        cert = combine(Bc, G)
        return (cert, single_level(Bc, G)) if ablation else cert
    Bn = t0.shape[0]
    out = torch.empty(Bn, dtype=torch.float64, device=t0.device)
    act = torch.arange(Bn, device=t0.device)
    for gi, grid in enumerate(grids):
        Bu, Bl = ac.strat_levels(tab, otab, grid, t0[act], k, IR[act], ac.prep_sub(prep, act), rho_tau, pac.levels, both=True)
        U, L = combine(Bu, G[act]), combine(Bl, G[act])
        out[act] = U
        if gi == len(grids) - 1:
            break
        dec = torch.ones_like(U, dtype=torch.bool)
        for e in thresholds:
            dec &= (U <= e) | (L > e)
        act = act[~dec]
        if act.numel() == 0:
            break
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("edges", "calib"))
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, default=10.0)
    ap.add_argument("--chains", type=int, default=4000000)
    ap.add_argument("--pilot", type=int, default=200000)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=12011)
    ap.add_argument("--edges", default=None)
    ap.add_argument("--out", required=True, nargs="+", help="output stem; with --stat robust one per error box")
    ap.add_argument("--edge_step", type=int, nargs="+", default=[1],
                    help="calib: every k-th edge of the edges file (E2-11d: 4 -> 12 bins, 7 -> 7 bins); default 1")
    ap.add_argument("--ups", type=float, nargs="+", default=None, help="robust: per-carrier factor Ups, per box")
    ap.add_argument("--ups_c", type=float, nargs="+", default=None, help="robust: common factor Ups_c, per box")
    ap.add_argument("--J", type=int, nargs="+", default=None, help="robust: boxes along the common gain, per box")
    ap.add_argument("--repro_out", default=None, help="robust: stem of the by-product 'abs' table (46 bins)")
    ap.add_argument("--dump_key", default=None, help="calib: dump f and m of keys 'ms|modes|se|tau;...' (unit check)")
    ap.add_argument("--stat", choices=STATS, default="abs",
                    help="geometry statistic: abs = min delta_n^2(C_hat) (default); scalefree = min delta_n^2 / ||c_hat_n||^2")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing output file")
    ap.add_argument("--sig_e", type=float, nargs="+", default=None,
                    help="E2-14: sigma_e levels of the edges / table (default SIG_E of e1_delay, unchanged)")
    a = ap.parse_args()
    ses = tuple(a.sig_e) if a.sig_e else SIG_E
    if a.sig_e and a.stat == "robust":
        raise SystemExit("--sig_e is not supported with --stat robust")
    robust = a.stat == "robust"
    if not robust and len(a.out) != 1:
        raise SystemExit("one --out expected")
    outs = list(a.out) + ([a.repro_out] if robust and a.repro_out else [])
    if robust:
        if a.mode != "calib" or not a.repro_out:
            raise SystemExit("--stat robust needs mode calib and --repro_out")
        nbox = len(a.out)
        if not (len(a.ups or []) == len(a.ups_c or []) == len(a.J or []) == len(a.edge_step) == nbox):
            raise SystemExit("--ups, --ups_c, --J, --edge_step and --out need one value per box")
    elif len(a.edge_step) != 1:
        raise SystemExit("one --edge_step expected")
    if not a.overwrite:
        for o in outs:
            for x in (o + ".npz", o + ".json"):
                if os.path.exists(x):
                    raise SystemExit(f"{x} exists; refusing to overwrite (use --overwrite)")
    if a.mode == "edges":
        if robust:
            raise SystemExit("edges: robust tables use the 'abs' edges")
        e = pilot_edges(a.s2, a.pilot, a.B, a.seed, ses=ses, stat=a.stat)
        np.savez_compressed(a.out[0] + ".npz", **{f"{ms}|{','.join(map(str, m))}|{se}": v for (ms, m, se), v in e.items()},
                            **({"stat": np.array(a.stat)} if a.stat != "abs" else {}))
        print("edges written", len(e))
    else:
        d = np.load(a.edges)
        est = str(d["stat"]) if "stat" in d.files else "abs"
        if est != ("abs" if robust else a.stat):
            raise SystemExit(f"edges {a.edges} are for statistic {est}, calibration asked for {a.stat}")
        edges = {}
        for key in d.files:
            if key in ("stat", "qb"):
                continue
            ms, m, se = key.split("|")
            if float(se) not in ses:
                continue
            edges[(ms, tuple(int(x) for x in m.split(",")), float(se))] = d[key]
        dk = []
        for kk in (a.dump_key or "").split(";"):
            if kk:
                ms_, m_, se_, tau_ = kk.split("|")
                dk.append((ms_, tuple(int(x) for x in m_.split(",")), float(se_), int(tau_)))
        if robust:
            specs = [robust_spec(edges, u, uc, j, st, o)
                     for u, uc, j, st, o in zip(a.ups, a.ups_c, a.J, a.edge_step, a.out)]
            calibrate(a.s2, a.tau_c, a.chains, a.B, a.seed, edges, a.repro_out, stat="abs", robust=specs, dump_key=dk)
        elif a.edge_step[0] != 1:
            idx = coarse_index(a.edge_step[0])
            edges = {k: np.asarray(v)[idx] for k, v in edges.items()}
            calibrate(a.s2, a.tau_c, a.chains, a.B, a.seed, edges, a.out[0], ses=ses, stat=a.stat,
                      qb=np.array(QB)[idx], dump_key=dk)
        else:
            calibrate(a.s2, a.tau_c, a.chains, a.B, a.seed, edges, a.out[0], ses=ses, stat=a.stat, dump_key=dk)
