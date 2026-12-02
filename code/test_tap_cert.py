"""Unit check of the E2-11b certificate (e2_delay.py --tap_noise --tap_noise_cert) against thm:noisytap (F_theory.tex, F4).

Noise model of E2-11: I_meas_n = I_n (1 + nu_n), nu_n ~ U[-eta, eta] i.i.d. per carrier. Error box of the theorem:
I^-_n = I_meas_n / (1 + eta) (what e2_delay feeds to rt.obs_prepare), Upsilon_c = 1, Upsilon = (1 + eta) / (1 - eta),
protected corners y^(j) = I^-_n / (Upsilon x_j) (what e2_delay passes as IR). Gamma laws (GG, sigma_R^2 = 2.5), all 8
carriers in the posterior, protected set R = (-1, +1).

A  Quantile coupling (Lemma coupling), exact GIG posterior of ln X on a fine grid: for every U,
   A1  x(U) >= x^-(U)                                          (lower x corner from the noisy posterior is safe)
   A2  I_n / x(U) >= I^-_n / (Upsilon x^-(U)), n in R          (protected y corners of the theorem are safe)
   A2o the same without Upsilon (the E2-11 corners): violations counted, expected > 0 for i.i.d. noise
   A1c, A2oc  with a common error nu_n = nu: the E2-11 corners are safe (the theorem's case Upsilon = 1)
B  Cells of rt.obs_prepare (the code's posterior edges uj computed from I^-): for U with x^-(U) in [x_(j-1), x_j),
   ln x_(j-1) <= ln x(U) and ln(I^-_n / Upsilon) - ln x_j <= ln I_n - ln x(U).
C  Certificate level: Btil^eta = rt.obs_bound_prepared(.., I^-_R / Upsilon, obs_prepare(I^-), rho) (the e2_delay
   value at one level) >= Phi_hat(I) = mean over U midpoints of rt.cond_bound at the copulas of the TRUE posterior
   coupling (x(U), I_R / x(U)), rounded down as the code rounds them (conservative for Phi_hat).
   Also reported: how often the E2-11 value (corners I^-_R / x_j) falls below Phi_hat.
Exit status 1 if any of A1, A2, A1c, A2oc, B, C fails.
"""
import argparse
import json
import math
import sys

import numpy as np
import torch
from scipy import stats

import rtcert as rt

ALPHA, BETA = None, None
TX8 = (-4, -3, -2, -1, 1, 2, 3, 4)
R = [TX8.index(-1), TX8.index(1)]


def post_quantiles(I, alpha, beta, U, n=40001, width=16.0):
    """Quantiles w(U) of the GIG posterior of ln X given powers I (B, M): density exp(a w - alpha e^w - beta Q e^-w)."""
    B, M = I.shape
    a = alpha - M * beta
    Q = I.sum(1)
    us = torch.log((a + torch.sqrt(a * a + 4 * alpha * beta * Q)) / (2 * alpha))
    sd = 1.0 / torch.sqrt(alpha * torch.exp(us) + beta * Q * torch.exp(-us))
    g = torch.linspace(-width, width, n, dtype=torch.float64, device=I.device)
    w = us[:, None] + sd[:, None] * g[None, :]
    l = a * w - alpha * torch.exp(w) - beta * Q[:, None] * torch.exp(-w)
    e = torch.exp(l - l.max(1, keepdim=True).values)
    F = torch.cat([torch.zeros(B, 1, dtype=e.dtype, device=e.device),
                   torch.cumsum(0.5 * (e[:, 1:] + e[:, :-1]) * (w[:, 1:] - w[:, :-1]), 1)], 1)
    F = F / F[:, -1:]
    Uq = U[None, :].expand(B, -1).contiguous()
    i = torch.clamp(torch.searchsorted(F, Uq, right=True), 1, n - 1)
    F0, F1 = torch.gather(F, 1, i - 1), torch.gather(F, 1, i)
    w0, w1 = torch.gather(w, 1, i - 1), torch.gather(w, 1, i)
    return w0 + (w1 - w0) * (Uq - F0) / torch.clamp(F1 - F0, min=1e-300)


def draws(N, alpha, beta, eta, common, gen, dev):
    X = torch.tensor(stats.gamma.rvs(alpha, scale=1 / alpha, size=N, random_state=gen), device=dev)
    Y = torch.tensor(stats.gamma.rvs(beta, scale=1 / beta, size=(N, 8), random_state=gen), device=dev)
    I = X[:, None] * Y
    if common:
        nu = eta * (2 * gen.random((N, 1)) - 1) * np.ones((1, 8))
    else:
        nu = eta * (2 * gen.random((N, 8)) - 1)
    I_obs = I * (1 + torch.tensor(nu, device=dev)) / (1 + eta)          # = I^- (e2_delay: I_obs)
    return I, I_obs


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    import gpu_channel as gc
    from e1_delay import rho_of
    F = gc.Field(2.5)
    al, be = F.alpha, F.beta
    otab, tab = rt.ObsTables(al, be, dev), rt.Tables(al, be, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]                     # finest node set, as e2_delay
    rho = rho_of(a.tau_c)
    gen = np.random.default_rng(a.seed)
    U = torch.cat([torch.logspace(-9, -3, 25, dtype=torch.float64), torch.linspace(1e-3, 1 - 1e-3, 999,
                   dtype=torch.float64), 1 - torch.logspace(-9, -3, 25, dtype=torch.float64)]).to(dev)
    out, ok = {"device": str(dev), "alpha": al, "beta": be, "tau_c": a.tau_c, "rho_tau": rho, "N": a.N,
               "seed": a.seed}, True
    tol = a.tol
    for eta in a.etas:
        ups = (1 + eta) / (1 - eta)
        lam = math.log(ups)
        res = {"Upsilon": ups}
        for common in (False, True):
            m = {"A1_min_margin": math.inf, "A2_min_margin": math.inf, "A2o_violations": 0, "A2o_min_margin": math.inf,
                 "B_violations": 0, "B_checked": 0, "pairs": 0}
            for i0 in range(0, a.N, a.batch):
                I, Im = draws(min(a.batch, a.N - i0), al, be, eta, common, gen, dev)
                w = post_quantiles(I, al, be, U)              # true posterior quantiles
                wm = post_quantiles(Im, al, be, U)            # posterior from I^-
                m["pairs"] += w.numel()
                m["A1_min_margin"] = min(m["A1_min_margin"], float((w - wm).min()))
                lI, lIm = torch.log(I[:, R]), torch.log(Im[:, R])
                yt = lI[:, None, :] - w[:, :, None]           # ln of true y = I_n / x(U)
                yn = lIm[:, None, :] - lam - wm[:, :, None]   # theorem corner, at x^-(U)
                yo = lIm[:, None, :] - wm[:, :, None]         # E2-11 corner
                m["A2_min_margin"] = min(m["A2_min_margin"], float((yt - yn).min()))
                m["A2o_min_margin"] = min(m["A2o_min_margin"], float((yt - yo).min()))
                m["A2o_violations"] += int(((yt - yo) < -tol).any(2).sum())
                # B: the code's cells (uj from rt.obs_prepare on I^-)
                prep = rt.obs_prepare(otab, Im, al, be, 16)
                uj = prep["uj"]                                # (B, J+1)
                j = torch.searchsorted(uj, wm.contiguous(), right=True)      # wm in [uj[j-1], uj[j])
                inside = (j >= 1) & (j <= uj.shape[1] - 1)
                jj = torch.clamp(j, 1, uj.shape[1] - 1)
                lo, hi = torch.gather(uj, 1, jj - 1), torch.gather(uj, 1, jj)
                yc = (lIm - lam)[:, None, :] - hi[:, :, None]
                bad = ((lo - w) > tol) | ((yc - yt) > tol).any(2)
                m["B_violations"] += int((bad & inside).sum())
                m["B_checked"] += int(inside.sum())
            m["A_pass"] = (m["A1_min_margin"] >= -tol and m["A2_min_margin"] >= -tol
                           and (not common or m["A2o_min_margin"] >= -tol))
            m["B_pass"] = m["B_violations"] == 0
            ok &= m["A_pass"] and m["B_pass"]
            res["common" if common else "iid"] = m
        # C: certificate level (i.i.d. noise only, the E2-11 model)
        c = {"draws": 0, "violations_theorem": 0, "violations_e2_11": 0, "min_ratio_theorem": math.inf,
             "min_ratio_e2_11": math.inf, "Phi_range": [math.inf, 0.0]}
        Um = ((torch.arange(a.nU, dtype=torch.float64) + 0.5) / a.nU).to(dev)
        for i0 in range(0, a.Nc, a.cbatch):
            I, Im = draws(min(a.cbatch, a.Nc - i0), al, be, eta, False, gen, dev)
            B = I.shape[0]
            q = torch.tensor(gen.choice(a.qs, size=B), device=dev)
            t = (q * I[:, R].min(1).values)[:, None].expand(-1, 2).contiguous()
            prep = rt.obs_prepare(otab, Im, al, be, 16)
            Bn, _ = rt.obs_bound_prepared(tab, otab, grid, t, 2, Im[:, R] / ups, prep, rho)
            Bo, _ = rt.obs_bound_prepared(tab, otab, grid, t, 2, Im[:, R], prep, rho)
            w = post_quantiles(I, al, be, Um)                # (B, nU)
            ux = torch.clamp(otab.down(otab.px, w), min=-40.0).reshape(-1)
            vy = torch.clamp(otab.down(otab.py, torch.log(I[:, R])[:, None, :] - w[:, :, None]), min=-40.0)
            Ub, _ = rt.cond_bound(tab, grid, t.repeat_interleave(a.nU, 0), 2, ux, vy.reshape(-1, 2), rho)
            Phi = torch.clamp(Ub.reshape(B, a.nU).mean(1), max=1.0)
            c["draws"] += B
            c["violations_theorem"] += int((Bn < Phi * (1 - a.ctol)).sum())
            c["violations_e2_11"] += int((Bo < Phi * (1 - a.ctol)).sum())
            pos = Phi > 1e-12
            if pos.any():
                c["min_ratio_theorem"] = min(c["min_ratio_theorem"], float((Bn[pos] / Phi[pos]).min()))
                c["min_ratio_e2_11"] = min(c["min_ratio_e2_11"], float((Bo[pos] / Phi[pos]).min()))
                c["Phi_range"] = [min(c["Phi_range"][0], float(Phi[pos].min())), max(c["Phi_range"][1],
                                                                                    float(Phi[pos].max()))]
        c["pass"] = c["violations_theorem"] == 0
        ok &= c["pass"]
        res["C_certificate"] = c
        out[str(eta)] = res
        print(f"eta={eta} Upsilon={ups:.6f}", json.dumps(res, indent=1), flush=True)
    out["pass"] = bool(ok)
    print("ALL PASS" if ok else "FAIL", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etas", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.1])
    ap.add_argument("--N", type=int, default=4000, help="draws per eta and noise type (parts A, B)")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--Nc", type=int, default=400, help="draws per eta (part C)")
    ap.add_argument("--cbatch", type=int, default=10)
    ap.add_argument("--nU", type=int, default=2000, help="U midpoints for Phi_hat (part C)")
    ap.add_argument("--qs", type=float, nargs="+", default=[0.3, 0.5, 0.7], help="t = q min_R I_n (part C)")
    ap.add_argument("--tau_c", type=float, default=10.0)
    ap.add_argument("--tol", type=float, default=1e-7, help="tolerance in ln units (numerical quantiles)")
    ap.add_argument("--ctol", type=float, default=1e-3, help="relative tolerance of part C (midpoint rule)")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
