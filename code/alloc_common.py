"""Candidate set of the allocator (preregistration E1-6) and the Python reference of the slot decision.

The decision of a slot: candidates in increasing order of Q P(u) - V R(u) (ties by index); the first one whose
certificate min_eta [U_400(eta) + pi_hat(eta)] is <= eps is chosen; if none, the fixed fallback. The C engine
(cert_core.c) reaches the same decision with nested node sets (Lemma 2) and early exits.
"""
from __future__ import annotations

import math

import numpy as np
import torch

import gpu_channel as gc
import rtcert as rt
from e1_delay import ETAS, MODESETS

POWER_LEVELS = (0.5, 0.71, 1.0)
SETS_BY_MS = {
    "M8": [((-1, 1), 1), ((-2, 2), 1), ((-2, 1), 1), ((-1, 2), 1), ((-3, 3), 1), ((-2, -1, 1, 2), 1),
           ((-2, -1, 1, 2), 2), ((-3, -2, -1, 1, 2, 3), 3)],
    "M6": [((-1, 1), 1), ((-2, 2), 1), ((-2, 1), 1), ((-1, 2), 1), ((-3, 3), 1), ((-2, -1, 1, 2), 1),
           ((-2, -1, 1, 2), 2), ((-3, -2, -1, 1, 2, 3), 3)],
    "M4": [((-1, 1), 1), ((-2, 2), 1), ((-2, 1), 1), ((-1, 2), 1), ((-2, -1, 1, 2), 1), ((-2, -1, 1, 2), 2)],
}
MS_ORDER = ("M8", "M6", "M4")


def candidates(snr_offset_db=0.0):
    out = []
    for si, ms in enumerate(MS_ORDER):
        tx = MODESETS[ms]
        M = len(tx)
        for modes, r in SETS_BY_MS[ms]:
            ridx = [tx.index(m) for m in modes]
            k = len(modes) - r + 1
            for pw in POWER_LEVELS:
                out.append({"ms": ms, "msi": si, "tx": tx, "M": M, "ridx": ridx, "modes": modes, "r": r, "k": k,
                            "pw": pw, "snr": gc.snr0(M) * pw * pw * 10 ** (snr_offset_db / 10),
                            "rate": M - len(modes) + r})
    fb = next(i for i, c in enumerate(out) if c["ms"] == "M4" and c["modes"] == (-2, -1, 1, 2) and c["r"] == 1
              and c["pw"] == 1.0)
    return out, fb


def prep_sub(prep, idx):
    return {"uj": prep["uj"][idx], "mass": prep["mass"][idx], "tail": prep["tail"][idx], "ux": prep["ux"][idx],
            "J": prep["J"]}


def strat_levels(tab, otab, grid, t0, k, IR, prep, rho_tau, cs, max_elems=6e7, both=False):
    """Upper observable bounds at thresholds t0 / sqrt(c) for every level c: (B, len(cs)). Levels are stacked into
    the batch dimension (same arithmetic as one call per level, fewer kernel launches)."""
    B, n = t0.shape
    J = prep["J"]
    per = max(1, int(max_elems // (B * J * grid[0].numel() * n)))
    cols = []
    for i0 in range(0, len(cs), per):
        cc = torch.tensor(cs[i0:i0 + per], dtype=t0.dtype, device=t0.device)
        L = cc.numel()
        tt = (t0[None, :, :] / torch.sqrt(cc)[:, None, None]).reshape(L * B, n)
        pr = {"uj": prep["uj"].repeat(L, 1), "mass": prep["mass"].repeat(L, 1), "tail": prep["tail"].repeat(L),
              "ux": prep["ux"].repeat(L, 1), "J": J}
        U, Lo = rt.obs_bound_prepared(tab, otab, grid, tt, k, IR.repeat(L, 1), pr, rho_tau)
        cols.append((U.reshape(L, B).T, Lo.reshape(L, B).T))
    U = torch.cat([c[0] for c in cols], 1)
    return (U, torch.cat([c[1] for c in cols], 1)) if both else U


def strat_nested(tab, otab, grids, t0, k, IR, prep, rho_tau, cs, Gw, thresholds):
    """Stratified certificate with nested node sets (Lemma 2): an entry is final once, for every threshold e,
    U <= e or L > e; undecided entries go to the next node set. Returns the upper value of the finest node set
    that was evaluated for each entry (>= the finest-grid value; the comparisons with every threshold are those of
    the finest grid)."""
    import strat as stm
    n = t0.shape[0]
    out = torch.empty(n, dtype=t0.dtype, device=t0.device)
    act = torch.arange(n, device=t0.device)
    for gi, grid in enumerate(grids):
        Bu, Bl = strat_levels(tab, otab, grid, t0[act], k, IR[act], prep_sub(prep, act), rho_tau, cs, both=True)
        Gs = Gw[act]
        U = stm.strat_combine(Bu, Gs)
        L = stm.strat_combine(Bl, Gs)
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


def all_certificates(cands, d2_by_ms, ux, vy8, geo, se, tau, rho, tab, grid, eps, obs=None, strat=None, nested=None):
    """Exact (finest-grid) certificates: returns (n_slots, n_cand) tensor of min_eta [U + pi_hat], with the
    entries for eta whose pi_hat >= eps set to +inf (as in the C engine)."""
    """obs: None for the genie observation model (A5); else dict(otab=..., I8=(n, 8) measured powers, alpha, beta, J)
    for the observable model (A5'), in which the past copulas are replaced by the GIG posterior bracket."""
    dev = ux.device
    n = ux.shape[0]
    preps = {}
    if obs is not None:
        for ms, tx in MODESETS.items():
            cols = [gc.TX8.index(m) for m in tx]
            preps[ms] = rt.obs_prepare(obs["otab"], obs["I8"][:, cols], obs["alpha"], obs["beta"], obs.get("J", 16))
    out = torch.full((n, len(cands)), float("inf"), dtype=torch.float64, device=dev)
    rt_ = rho ** tau
    for ci, c in enumerate(cands):
        d2 = d2_by_ms[c["ms"]][:, c["ridx"]]
        t0 = torch.sqrt(gc.GTH / (c["snr"] * d2))
        if strat is not None:
            import strat as stm
            IR = obs["I8"][:, [gc.TX8.index(m) for m in c["modes"]]]
            Gw = strat.G(c["ms"], tuple(c["modes"]), se, tau, d2.min(1).values)
            if nested is not None:      # nested = (list of grids, coarse to fine, thresholds)
                out[:, ci] = strat_nested(tab, obs["otab"], nested[0], t0, c["k"], IR, preps[c["ms"]], rt_, stm.CS,
                                          Gw, nested[1])
            else:
                Bc = strat_levels(tab, obs["otab"], grid, t0, c["k"], IR, preps[c["ms"]], rt_, stm.CS)
                out[:, ci] = stm.strat_combine(Bc, Gw)
            continue
        pis = geo.pi_hat(c["ms"], c["ridx"], se, tau, d2)
        vy = vy8[:, [gc.TX8.index(m) for m in c["modes"]]]
        for j, eta in enumerate(ETAS):
            ok = pis[:, j] < eps
            if not bool(ok.any()):
                continue
            if obs is None:
                U, _ = rt.cond_bound(tab, grid, t0 / math.sqrt(1 - eta), c["k"], ux, vy, rt_)
            else:
                IR = obs["I8"][:, [gc.TX8.index(m) for m in c["modes"]]]
                U, _ = rt.obs_bound_prepared(tab, obs["otab"], grid, t0 / math.sqrt(1 - eta), c["k"], IR, preps[c["ms"]], rt_)
            val = torch.where(ok, U + pis[:, j], torch.full_like(U, float("inf")))
            out[:, ci] = torch.minimum(out[:, ci], val)
    return out


def decide(cert, cands, Q, V, eps, fb):
    """cert: (n, n_cand) tensor; Q: (n,) tensor; returns chosen index (n,) and rejected flag (n,)."""
    pw = torch.tensor([c["pw"] for c in cands], dtype=torch.float64, device=cert.device)
    rate = torch.tensor([float(c["rate"]) for c in cands], dtype=torch.float64, device=cert.device)
    obj = Q[:, None] * pw[None, :] - V * rate[None, :]
    obj = torch.where(cert <= eps, obj, torch.full_like(obj, float("inf")))
    best = torch.argmin(obj, dim=1)            # argmin returns the first index among ties
    rej = ~(cert <= eps).any(1)
    return torch.where(rej, torch.full_like(best, fb), best), rej
