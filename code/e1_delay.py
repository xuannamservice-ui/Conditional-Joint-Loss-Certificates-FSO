"""E1-4 (preregistration_E1.md): delayed observations under Model B.

calib: geometry-margin tables. Independent Model-B chains from the stationary law: z_0, then z_1, z_2, z_5 by the
       AR(1) update; for every active mode set on the 11-port sorter and every mode n, the ratio
       r = delta_n^2(C_tau) / delta_n^2(C_hat_0), C_hat_0 = max(C_0 (1 + sigma_e W), 0). Per bin of
       delta_n^2(C_hat_0) (edges at fixed quantiles of a first batch) and margin eta, the violation count
       #{r < 1 - eta}; the table value is the one-sided Clopper-Pearson upper limit at level
       1 - zeta / (n_bins n_eta), zeta = 0.05.
eval:  Model-B traces (z, copulas of X and Y_n); in every slot t, certificate of fixed configurations from the
       observations of slot t - tau (Theorem 2 with the union of the per-mode tables), against the true MMSE loss
       of slot t. Also the plug-in baseline: Theorem 1 with marginal laws at the delayed geometry, no margin.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from scipy import special, stats

import gpu_channel as gc
import rtcert as rt

RX11 = tuple(range(-5, 6))
MODESETS = {"M8": gc.TX8, "M6": (-3, -2, -1, 1, 2, 3), "M4": (-2, -1, 1, 2)}
ETAS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SIG_E = (0.0, 0.01, 0.05)
TAUS = (1, 2, 5)
QEDGES = (0.0, 1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
ZETA = 0.05


def rho_of(tau_c_ms, tf_ms=1.0):
    return math.exp(-(tf_ms / tau_c_ms) ** (5 / 3))


STRAT_ONLY = bool(os.environ.get("STRAT_ONLY"))   # re-evaluation (deviation 12): only the stratified and plug-in methods
ZMODEL = os.environ.get("ZMODEL", "single")     # "single": Model B; "taylor": order-dependent correlation (E1-12)


def rho_z(F, tau_c_ms, tf_ms=1.0, model=None):
    """Per-component AR(1) coefficient of the Zernike vector z: Model B (one rho) or order-dependent
    rho_j = exp(-(c (n_j + 1) T_f / tau_c)^{5/3}) with c set so that the variance-weighted mean equals Model B's rho."""
    model = model or ZMODEL
    rho = rho_of(tau_c_ms, tf_ms)
    if model == "single":
        return rho
    import oamfso as of
    n = np.array([of.noll_nm(j)[0] for j in F_j_list(F)], float)
    var = np.array([of.noll_cn(int(k)) for k in n])
    f = lambda c: (var * np.exp(-(c * (n + 1) * tf_ms / tau_c_ms) ** (5 / 3))).sum() / var.sum() - rho
    lo, hi = 1e-6, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    c = 0.5 * (lo + hi)
    r = np.exp(-(c * (n + 1) * tf_ms / tau_c_ms) ** (5 / 3))
    return torch.tensor(r, dtype=torch.float64, device=gc.DEV)


def F_j_list(F):
    return np.arange(4, 4 + F.J)


def sub(Call, tx):
    rows = [gc.RX_ALL.index(m) for m in RX11]
    cols = [gc.TX8.index(m) for m in tx]
    return Call[:, rows][:, :, cols]


def noisy(C, sig, gen):
    if sig == 0:
        return C
    W = torch.randn(C.shape, generator=gen, dtype=C.dtype, device=C.device)
    return torch.clamp(C * (1 + sig * W), min=0.0)


def calib(s2, tau_c, n_chains, B, seed, out):
    t0 = time.time()
    dev = gc.DEV
    F = gc.Field(s2)
    rho = rho_of(tau_c)
    rz = rho_z(F, tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
    gen = torch.Generator(device=dev)
    edges, cnt, viol = {}, {}, {}
    nb = len(QEDGES) - 1
    for b in range(n_chains // B):
        gen.manual_seed(seed * 7919 + b)
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=dev)
        Cs = {0: F.coupling(z)}
        for step in range(1, 6):
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=torch.float64, device=dev)
            if step in TAUS:
                Cs[step] = F.coupling(z)
        for ms, tx in MODESETS.items():
            d2t = {tau: gc.delta2(sub(Cs[tau], tx)) for tau in TAUS}
            for se in SIG_E:
                d2h = gc.delta2(noisy(sub(Cs[0], tx), se, gen))              # (B, M)
                for n in range(len(tx)):
                    key = (ms, n, se)
                    if key not in edges:
                        e = np.quantile(d2h[:, n].cpu().numpy(), QEDGES)
                        e[0], e[-1] = 0.0, np.inf
                        edges[key] = e
                        for tau in TAUS:
                            cnt[key + (tau,)] = np.zeros(nb, np.int64)
                            viol[key + (tau,)] = np.zeros((nb, len(ETAS)), np.int64)
                    bi = np.clip(np.searchsorted(edges[key], d2h[:, n].cpu().numpy(), side="right") - 1, 0, nb - 1)
                    for tau in TAUS:
                        r = (d2t[tau][:, n] / d2h[:, n]).cpu().numpy()
                        cnt[key + (tau,)] += np.bincount(bi, minlength=nb)
                        for j, eta in enumerate(ETAS):
                            viol[key + (tau,)][:, j] += np.bincount(bi, weights=(r < 1 - eta), minlength=nb).astype(np.int64)
        if b % 10 == 0:
            print(f"calib tau_c={tau_c} batch {b + 1}/{n_chains // B} {time.time() - t0:.0f}s", flush=True)
    lev = 1.0 - ZETA / (nb * len(ETAS))
    flat = {}
    for key in cnt:
        ms, n, se, tau = key
        k, nn = viol[key], cnt[key][:, None]
        up = np.where(k >= nn, 1.0, stats.beta.ppf(lev, k + 1, np.maximum(nn - k, 1)))
        up = np.where(nn == 0, 1.0, up)
        flat[f"{ms}|{n}|{se}|{tau}|table"] = up
        flat[f"{ms}|{n}|{se}|{tau}|count"] = cnt[key]
        flat[f"{ms}|{n}|{se}|{tau}|viol"] = viol[key]
        flat[f"{ms}|{n}|{se}|edges"] = edges[(ms, n, se)]
    np.savez_compressed(out + ".npz", **flat)
    with open(out + ".json", "w") as fh:
        json.dump({"s2": s2, "tau_c_ms": tau_c, "rho": rho, "chains": n_chains, "seed": seed, "etas": ETAS,
                   "sig_e": SIG_E, "taus": TAUS, "quantile_edges": QEDGES, "zeta": ZETA, "cp_level": lev,
                   "runtime_s": time.time() - t0, "zmodel": ZMODEL}, fh, indent=1)
    print("done", time.time() - t0, flush=True)


class GeoTable:
    def __init__(self, path):
        self.d = np.load(path)

    def pi_hat(self, ms, n_idx, se, tau, d2h):
        """d2h: (B, n) tensor of delta_hat^2 for modes n_idx -> (B, n_eta) union-bound sums of the tables."""
        out = 0.0
        for c, n in enumerate(n_idx):
            e = self.d[f"{ms}|{n}|{se}|edges"]
            tab = torch.tensor(self.d[f"{ms}|{n}|{se}|{tau}|table"], dtype=torch.float64, device=d2h.device)
            bi = np.clip(np.searchsorted(e, d2h[:, c].cpu().numpy(), side="right") - 1, 0, tab.shape[0] - 1)
            out = out + tab[torch.as_tensor(bi, device=d2h.device)]
        return torch.clamp(out, max=1.0)


EVAL_CFGS = {  # name: (modeset, SNR offset dB from snr0(M))
    "T8R11": ("M8", -5.0), "T6R11": ("M6", -10.0)}
EVAL_SETS = {"(-1,+1)": ((-1, 1), 2), "Q rep": ((-2, -1, 1, 2), 4)}
EPS = (1e-2, 1e-3)
RBINS = np.concatenate(([0.0], np.logspace(-7, 0, 15)))


def evaluate(s2, tau_c, n_chains, n_slots, seed, table, out, K=100):
    t0 = time.time()
    dev = gc.DEV
    F = gc.Field(s2)
    al, be = F.alpha, F.beta
    rho = rho_of(tau_c)
    sq = math.sqrt(1 - rho * rho)
    rz = rho_z(F, tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
    tab = rt.Tables(al, be, dev)
    grid = rt.Levels(dev).grids[K]
    geo = GeoTable(table)
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn((n_chains, F.J), generator=gen, dtype=torch.float64, device=dev)
    ux = torch.randn(n_chains, generator=gen, dtype=torch.float64, device=dev)
    uy = torch.randn((n_chains, 8), generator=gen, dtype=torch.float64, device=dev)
    hist = []                                    # last 5 slots: (C11 all 8 modes, noisy versions, ux, uy)
    keys = [(c, s, tau, se, meth) for c in EVAL_CFGS for s in EVAL_SETS for tau in TAUS for se in SIG_E
            for meth in ("cert", "genie", "plugin", "strat")]
    import strat as stm
    stab = stm.StratTable(os.environ["STRAT"]) if os.environ.get("STRAT") else None
    if stab is None:
        keys = [k for k in keys if k[4] != "strat"]
    if STRAT_ONLY:
        keys = [k for k in keys if k[4] in ("strat", "plugin")]
    otab = rt.ObsTables(al, be, dev)
    per_chain = {k: {f"{q}{e}": np.zeros(n_chains) for e in EPS for q in ("n", "loss", "sumB")} for k in keys}
    diag = {k: {"n": np.zeros(RBINS.size - 1), "loss": np.zeros(RBINS.size - 1), "sumB": np.zeros(RBINS.size - 1)}
            for k in keys}
    totals = {k: {"slots": 0, "loss": 0} for k in keys}
    for t in range(n_slots):
        if t:
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=torch.float64, device=dev)
            ux = rho * ux + sq * torch.randn(ux.shape, generator=gen, dtype=torch.float64, device=dev)
            uy = rho * uy + sq * torch.randn(uy.shape, generator=gen, dtype=torch.float64, device=dev)
        Call = F.coupling(z)
        C11 = sub(Call, gc.TX8)                                                 # (n, 11, 8)
        X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=dev)
        Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), be, scale=1 / be), device=dev)
        hist.append({"C": {se: noisy(C11, se, gen) for se in SIG_E}, "ux": ux.clone(), "uy": uy.clone(),
                     "I8": X[:, None] * Y})
        if len(hist) > 6:
            hist.pop(0)
        if t < 5:
            continue
        for cname, (ms, off) in EVAL_CFGS.items():
            tx = MODESETS[ms]
            cols = [gc.TX8.index(m) for m in tx]
            M = len(tx)
            snr = gc.snr0(M) * 10 ** (off / 10)
            C = C11[:, :, cols]
            G = C * (X[:, None] * Y[:, cols])[:, None, :]
            fm = gc.sinr_mmse(G, snr) < gc.GTH                                     # true failures in slot t
            for sname, (modes, k) in EVAL_SETS.items():
                if not all(m in tx for m in modes):
                    continue
                idx = [tx.index(m) for m in modes]
                lost = (fm[:, idx].sum(1) >= k).cpu().numpy()
                for tau in TAUS:
                    h = hist[-1 - tau]
                    for se in SIG_E:
                        d2h = gc.delta2(h["C"][se][:, :, cols])[:, idx]
                        t_base = torch.sqrt(gc.GTH / (snr * d2h))
                        pis = geo.pi_hat(ms, idx, se, tau, d2h)                        # (n, n_eta)
                        best = torch.full((n_chains,), float("inf"), dtype=torch.float64, device=dev)
                        bestg = torch.full((n_chains,), float("inf"), dtype=torch.float64, device=dev)
                        prep = rt.obs_prepare(otab, h["I8"][:, cols], al, be, 16)
                        IR = h["I8"][:, [gc.TX8.index(m) for m in modes]]
                        for j, eta in enumerate(ETAS if not STRAT_ONLY else ()):
                            Ug, _ = rt.cond_bound(tab, grid, t_base / math.sqrt(1 - eta), k, h["ux"],
                                                  h["uy"][:, [gc.TX8.index(m) for m in modes]], rho ** tau)
                            bestg = torch.minimum(bestg, Ug + pis[:, j])
                            Uo, _ = rt.obs_bound_prepared(tab, otab, grid, t_base / math.sqrt(1 - eta), k, IR, prep, rho ** tau)
                            best = torch.minimum(best, Uo + pis[:, j])
                        Up, _ = rt.cond_bound(tab, grid, t_base, k, torch.zeros_like(h["ux"]),
                                              torch.zeros((n_chains, len(idx)), dtype=torch.float64, device=dev), 0.0)
                        meths = [("plugin", Up)] if STRAT_ONLY else [("cert", best), ("genie", bestg), ("plugin", Up)]
                        if stab is not None:
                            import alloc_common as ac
                            Bc = ac.strat_levels(tab, otab, grid, t_base, k, IR, prep, rho ** tau, stm.CS)
                            meths.append(("strat", stm.strat_combine(Bc, stab.G(ms, tuple(modes), se, tau, d2h.min(1).values))))
                        for meth, Bv in meths:
                            key = (cname, sname, tau, se, meth)
                            b = torch.clamp(Bv, max=1.0).cpu().numpy()
                            for e in EPS:
                                c = b <= e
                                pc = per_chain[key]
                                pc[f"n{e}"] += c
                                pc[f"loss{e}"] += c & lost
                                pc[f"sumB{e}"] += np.where(c, b, 0.0)
                            bi = np.clip(np.searchsorted(RBINS, b, side="right") - 1, 0, RBINS.size - 2)
                            dg = diag[key]
                            dg["n"] += np.bincount(bi, minlength=RBINS.size - 1)
                            dg["loss"] += np.bincount(bi, weights=lost, minlength=RBINS.size - 1)
                            dg["sumB"] += np.bincount(bi, weights=b, minlength=RBINS.size - 1)
                            totals[key]["slots"] += n_chains
                            totals[key]["loss"] += int(lost.sum())
        if t % 25 == 0 or t == n_slots - 1:
            print(f"eval tau_c={tau_c} slot {t + 1}/{n_slots} {time.time() - t0:.0f}s", flush=True)
    flat = {}
    for key in keys:
        p = "|".join(map(str, key))
        for f, v in per_chain[key].items():
            flat[f"{p}|chain|{f}"] = v
        for f, v in diag[key].items():
            flat[f"{p}|diag|{f}"] = v
    np.savez_compressed(out + ".npz", **flat, rbins=RBINS)
    with open(out + ".json", "w") as fh:
        json.dump({"s2": s2, "tau_c_ms": tau_c, "rho": rho, "chains": n_chains, "slots": n_slots, "seed": seed,
                   "K": K, "eps": EPS, "cfgs": EVAL_CFGS, "sets": {k: [list(v[0]), v[1]] for k, v in EVAL_SETS.items()},
                   "totals": {"|".join(map(str, k)): v for k, v in totals.items()}, "runtime_s": time.time() - t0},
                  fh, indent=1)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("calib", "eval"))
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--chains", type=int, default=1000000)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--slots", type=int, default=250)
    ap.add_argument("--seed", type=int, default=9301)
    ap.add_argument("--table")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "calib":
        calib(a.s2, a.tau_c, a.chains, a.B, a.seed, a.out)
    else:
        evaluate(a.s2, a.tau_c, a.chains, a.slots, a.seed, a.table, a.out, a.K)
