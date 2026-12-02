"""Stratified geometry term (deviation 12). For a protected set R and lag tau, the ratio
r = min_{n in R} delta_n^2(C_t) / delta_hat_n^2 is calibrated per set: in bins of f = min_{n in R} delta_hat_n^2, one-sided
Clopper-Pearson upper limits G_hat(c_k) of P(r < c_k), k = 1..K. The certificate
    cert = B(c_1) + sum_k G_hat(c_k) [B(c_{k+1}) - B(c_k)],   B(c_{K+1}) = 1,
is an upper bound on P(loss | I) because B(c) (the scintillation bound at thresholds chi_hat_n / sqrt(c)) is
non-decreasing as c decreases and, given I, geometry and scintillation are independent (A4, A5').
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from scipy import stats

import gpu_channel as gc
from e1_delay import MODESETS, QEDGES, SIG_E, TAUS, noisy, rho_of, rho_z, sub

CS = (1.5, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01)
ZETA = 0.05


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


def calib2(s2, tau_c, n_chains, B, seed, out):
    t0 = time.time(); dev = gc.DEV
    F = gc.Field(s2)
    rz = rho_z(F, tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
    gen = torch.Generator(device=dev)
    sets = all_sets()
    nb = len(QEDGES) - 1
    cs = torch.tensor(CS, dtype=torch.float64, device=dev)
    edges, cnt, below = {}, {}, {}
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
                d2h = gc.delta2(noisy(sub(Cs[0], tx), se, gen))
                for modes, idx in sets[ms]:
                    key = (ms, modes, se)
                    f = d2h[:, idx].min(1).values
                    if key not in edges:
                        e = np.quantile(f.cpu().numpy(), QEDGES); e[0], e[-1] = 0.0, np.inf
                        edges[key] = e
                        for tau in TAUS:
                            cnt[key + (tau,)] = np.zeros(nb, np.int64)
                            below[key + (tau,)] = np.zeros((nb, len(CS)), np.int64)
                    bi = np.clip(np.searchsorted(edges[key], f.cpu().numpy(), side="right") - 1, 0, nb - 1)
                    for tau in TAUS:
                        r = (d2t[tau][:, idx] / d2h[:, idx]).min(1).values
                        cnt[key + (tau,)] += np.bincount(bi, minlength=nb)
                        lt = (r[:, None] < cs[None, :]).cpu().numpy()
                        for k in range(len(CS)):
                            below[key + (tau,)][:, k] += np.bincount(bi, weights=lt[:, k], minlength=nb).astype(np.int64)
        if b % 10 == 0:
            print(f"calib2 tau_c={tau_c} batch {b + 1}/{n_chains // B} {time.time() - t0:.0f}s", flush=True)
    lev = 1.0 - ZETA / (nb * len(CS))
    flat = {}
    for key in cnt:
        ms, modes, se, tau = key
        k, n = below[key], cnt[key][:, None]
        up = np.where(k >= n, 1.0, stats.beta.ppf(lev, k + 1, np.maximum(n - k, 1)))
        up = np.where(n == 0, 1.0, up)
        up = np.maximum.accumulate(up[:, ::-1], axis=1)[:, ::-1]      # G_hat non-increasing in c index order (c decreasing)
        tag = f"{ms}|{','.join(map(str, modes))}|{se}|{tau}"
        flat[tag + "|G"] = up; flat[tag + "|count"] = cnt[key]; flat[tag + "|below"] = below[key]
        flat[f"{ms}|{','.join(map(str, modes))}|{se}|edges"] = edges[(ms, modes, se)]
    np.savez_compressed(out + ".npz", cs=np.array(CS), **flat)
    json.dump({"s2": s2, "tau_c": tau_c, "chains": n_chains, "seed": seed, "cs": CS, "zeta": ZETA, "cp_level": lev,
               "runtime_s": time.time() - t0}, open(out + ".json", "w"), indent=1)
    print("done", flush=True)


class StratTable:
    def __init__(self, path):
        self.d = np.load(path)
        self.cs = self.d["cs"]

    def G(self, ms, modes, se, tau, f):
        """f: (B,) min delta_hat^2 over R -> (B, K) upper limits of P(r < c_k)."""
        tag = f"{ms}|{','.join(map(str, modes))}|{se}"
        e = self.d[tag + "|edges"]
        G = torch.tensor(self.d[f"{tag}|{tau}|G"], dtype=torch.float64, device=f.device)
        bi = np.clip(np.searchsorted(e, f.cpu().numpy(), side="right") - 1, 0, G.shape[0] - 1)
        return G[torch.as_tensor(bi, device=f.device)]


def strat_combine(Bc, G):
    """Bc: (B, K) scintillation bounds at c_1..c_K (non-decreasing in k); G: (B, K) -> certificate (B,)."""
    Bn = torch.cat((Bc[:, 1:], torch.ones_like(Bc[:, :1])), 1)
    return torch.clamp(Bc[:, 0] + (G * torch.clamp(Bn - Bc, min=0.0)).sum(1), max=1.0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--chains", type=int, default=1000000)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=9311)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calib2(a.s2, a.tau_c, a.chains, a.B, a.seed, a.out)
