"""Unit checks of E2-11c (preregistration_E2.md deviations 7 and 8; F_theory.tex F4, thm:noisytap).

S  Scale-free geometry statistic (pac.geom_stat, stat='scalefree'):
   S1  f~(C_hat D) = f~(C_hat) for random positive diagonal D (log-uniform over 1e-3..1e3), every mode set and protected
       set of pac.all_sets(), sigma_e in SIG_E: max relative difference <= 1e-12 (control: 'abs' f changes by D^2)
   S2  f~ = sin^2 of the angle between c_hat_n and the span of the other active columns (least-squares projection), and
       0 < f~ <= 1
   S3  the e2_delay path (delta2 of the mode-set columns of the 11 x 8 C_hat, divided by their squared norms) equals
       pac.geom_stat on the mode-set sub-matrix bitwise
G  Common-gain variant (e2_delay --tap_noise eta --tap_noise_cert --tap_common kc): I_meas = g I (1 + nu),
   g ~ U[1 - kc, 1 + kc] common to the 8 carriers, nu_n ~ U[-eta, eta] i.i.d.; half of the draws are put on the vertices of
   the error box (g and nu at their endpoints). Rule derived from thm:noisytap: I^-_n = I_meas_n / ((1 + kc)(1 + eta)),
   Upsilon_c = (1 + kc) / (1 - kc), Upsilon = (1 + eta) / (1 - eta), protected corners I^-_n / (Upsilon x_j).
   A1  x(U) >= x^-(U)                                    (posterior from I^- is a safe lower x corner)
   A2  I_n / x(U) >= I^-_n / (Upsilon x^-(U)), n in R    (Upsilon only; Upsilon_c not needed in the corners)
   A1x control: I^- without the common bound (I_meas / (1 + eta), the E2-11b rule): violations of A1 expected (g > 1)
   B   cells of rt.obs_prepare(I^-) as in test_tap_cert part B
   C   certificate level: Btil^eta(I^-, corners I^-_R / Upsilon) >= Phi_hat(true I) (as test_tap_cert part C)
Exit status 1 if S1, S2, S3, A1, A2, B or C fails.
"""
import argparse
import json
import math
import sys

import numpy as np
import torch
from scipy import stats

import rtcert as rt
from test_tap_cert import R, post_quantiles


def part_s(dev, n, seed):
    import gpu_channel as gc
    import pac as pm
    from e1_delay import MODESETS, SIG_E, noisy, sub
    F = gc.Field(2.5, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn((n, F.J), generator=gen, dtype=torch.float64, device=dev)
    Call = F.coupling(z)
    sets = pm.all_sets()
    res = {"S1_max_rel": 0.0, "S1_abs_control_max_rel": 0.0, "S2_max_abs": 0.0, "S2_range": [math.inf, -math.inf],
           "S3_max_abs": 0.0, "sets": 0}
    C11 = sub(Call, gc.TX8)
    for se in SIG_E:
        Chat11 = noisy(C11, se, gen)
        for ms, tx in MODESETS.items():
            cols = [gc.TX8.index(m) for m in tx]
            Ch = Chat11[:, :, cols]
            d2h = gc.delta2(Ch)
            cn2 = (Ch ** 2).sum(1)                                           # as e2_delay hist["cn2"]
            for rep in range(3):
                D = torch.exp((2 * torch.rand((n, 1, len(tx)), generator=gen, dtype=torch.float64, device=dev) - 1)
                              * math.log(1e3))
                ChD = Ch * D
                d2D = gc.delta2(ChD)
                for modes, idx in sets[ms]:
                    f0 = pm.geom_stat(Ch, d2h, idx, "scalefree")
                    f1 = pm.geom_stat(ChD, d2D, idx, "scalefree")
                    res["S1_max_rel"] = max(res["S1_max_rel"], float(((f1 - f0).abs() / f0).max()))
                    a0 = pm.geom_stat(Ch, d2h, idx, "abs")
                    a1 = pm.geom_stat(ChD, d2D, idx, "abs")
                    res["S1_abs_control_max_rel"] = max(res["S1_abs_control_max_rel"],
                                                        float(((a1 - a0).abs() / a0).max()))
                    if rep == 0:
                        res["sets"] += 1
                        # S3: e2_delay path
                        fe = (d2h[:, idx] / cn2[:, idx]).min(1).values
                        res["S3_max_abs"] = max(res["S3_max_abs"], float((fe - f0).abs().max()))
                        # S2: sin^2 by least squares, per protected column
                        s2 = []
                        for j in idx:
                            oth = [c for c in range(len(tx)) if c != j]
                            A = Ch[:, :, oth]
                            b = Ch[:, :, j:j + 1]
                            coef = torch.linalg.lstsq(A, b).solution
                            resid = ((b - A @ coef) ** 2).sum((1, 2))
                            s2.append(resid / (b ** 2).sum((1, 2)))
                        fs = torch.stack(s2, 1).min(1).values
                        res["S2_max_abs"] = max(res["S2_max_abs"], float((fs - f0).abs().max()))
                        res["S2_range"] = [min(res["S2_range"][0], float(f0.min())),
                                           max(res["S2_range"][1], float(f0.max()))]
    res["S1_pass"] = res["S1_max_rel"] <= 1e-12
    res["S2_pass"] = res["S2_max_abs"] <= 1e-9 and res["S2_range"][0] > 0 and res["S2_range"][1] <= 1 + 1e-12
    res["S3_pass"] = res["S3_max_abs"] == 0.0
    return res


def draws(N, alpha, beta, eta, kc, gen, dev):
    """True powers I and lower powers I^- of the common-gain rule; half of the draws on the vertices of the box."""
    X = stats.gamma.rvs(alpha, scale=1 / alpha, size=N, random_state=gen)
    Y = stats.gamma.rvs(beta, scale=1 / beta, size=(N, 8), random_state=gen)
    I = torch.tensor(X[:, None] * Y, device=dev)
    g = 1 + kc * (2 * gen.random((N, 1)) - 1)
    nu = eta * (2 * gen.random((N, 8)) - 1)
    v = gen.random(N) < 0.5
    g[v] = 1 + kc * gen.choice([-1.0, 1.0], size=(int(v.sum()), 1))
    nu[v] = eta * gen.choice([-1.0, 1.0], size=(int(v.sum()), 8))
    g, nu = torch.tensor(g, device=dev), torch.tensor(nu, device=dev)
    I_meas = I * g * (1.0 + nu)
    I_minus = I_meas / ((1.0 + kc) * (1.0 + eta))          # = e2_delay I_obs with --tap_common
    I_e211b = I_meas / (1.0 + eta)                          # E2-11b rule, ignores the common gain (control)
    return I, I_minus, I_e211b


def part_g(a, dev):
    import gpu_channel as gc
    from e1_delay import rho_of
    F = gc.Field(2.5, device=dev)
    al, be = F.alpha, F.beta
    otab, tab = rt.ObsTables(al, be, dev), rt.Tables(al, be, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]
    rho = rho_of(a.tau_c)
    gen = np.random.default_rng(a.seed)
    U = torch.cat([torch.logspace(-9, -3, 25, dtype=torch.float64), torch.linspace(1e-3, 1 - 1e-3, 999,
                   dtype=torch.float64), 1 - torch.logspace(-9, -3, 25, dtype=torch.float64)]).to(dev)
    tol, out, ok = a.tol, {}, True
    for eta in a.etas:
        ups = (1 + eta) / (1 - eta)
        ups_c = (1 + a.kc) / (1 - a.kc)
        lam = math.log(ups)
        m = {"Upsilon": ups, "Upsilon_c": ups_c, "A1_min_margin": math.inf, "A2_min_margin": math.inf,
             "A1x_violations": 0, "A1x_min_margin": math.inf, "B_violations": 0, "B_checked": 0, "pairs": 0}
        for i0 in range(0, a.N, a.batch):
            I, Im, Ix = draws(min(a.batch, a.N - i0), al, be, eta, a.kc, gen, dev)
            w = post_quantiles(I, al, be, U)
            wm = post_quantiles(Im, al, be, U)
            wx = post_quantiles(Ix, al, be, U)
            m["pairs"] += w.numel()
            m["A1_min_margin"] = min(m["A1_min_margin"], float((w - wm).min()))
            m["A1x_min_margin"] = min(m["A1x_min_margin"], float((w - wx).min()))
            m["A1x_violations"] += int(((w - wx) < -tol).any(1).sum())
            lI, lIm = torch.log(I[:, R]), torch.log(Im[:, R])
            yt = lI[:, None, :] - w[:, :, None]
            yn = lIm[:, None, :] - lam - wm[:, :, None]
            m["A2_min_margin"] = min(m["A2_min_margin"], float((yt - yn).min()))
            prep = rt.obs_prepare(otab, Im, al, be, 16)
            uj = prep["uj"]
            j = torch.searchsorted(uj, wm.contiguous(), right=True)
            inside = (j >= 1) & (j <= uj.shape[1] - 1)
            jj = torch.clamp(j, 1, uj.shape[1] - 1)
            lo, hi = torch.gather(uj, 1, jj - 1), torch.gather(uj, 1, jj)
            yc = (lIm - lam)[:, None, :] - hi[:, :, None]
            bad = ((lo - w) > tol) | ((yc - yt) > tol).any(2)
            m["B_violations"] += int((bad & inside).sum())
            m["B_checked"] += int(inside.sum())
        m["A_pass"] = m["A1_min_margin"] >= -tol and m["A2_min_margin"] >= -tol
        m["B_pass"] = m["B_violations"] == 0
        c = {"draws": 0, "violations": 0, "min_ratio": math.inf, "Phi_range": [math.inf, 0.0]}
        Um = ((torch.arange(a.nU, dtype=torch.float64) + 0.5) / a.nU).to(dev)
        for i0 in range(0, a.Nc, a.cbatch):
            I, Im, _ = draws(min(a.cbatch, a.Nc - i0), al, be, eta, a.kc, gen, dev)
            B = I.shape[0]
            q = torch.tensor(gen.choice(a.qs, size=B), device=dev)
            t = (q * I[:, R].min(1).values)[:, None].expand(-1, 2).contiguous()
            prep = rt.obs_prepare(otab, Im, al, be, 16)
            Bn, _ = rt.obs_bound_prepared(tab, otab, grid, t, 2, Im[:, R] / ups, prep, rho)
            w = post_quantiles(I, al, be, Um)
            ux = torch.clamp(otab.down(otab.px, w), min=-40.0).reshape(-1)
            vy = torch.clamp(otab.down(otab.py, torch.log(I[:, R])[:, None, :] - w[:, :, None]), min=-40.0)
            Ub, _ = rt.cond_bound(tab, grid, t.repeat_interleave(a.nU, 0), 2, ux, vy.reshape(-1, 2), rho)
            Phi = torch.clamp(Ub.reshape(B, a.nU).mean(1), max=1.0)
            c["draws"] += B
            c["violations"] += int((Bn < Phi * (1 - a.ctol)).sum())
            pos = Phi > 1e-12
            if pos.any():
                c["min_ratio"] = min(c["min_ratio"], float((Bn[pos] / Phi[pos]).min()))
                c["Phi_range"] = [min(c["Phi_range"][0], float(Phi[pos].min())),
                                  max(c["Phi_range"][1], float(Phi[pos].max()))]
        c["pass"] = c["violations"] == 0
        m["C_certificate"] = c
        ok &= m["A_pass"] and m["B_pass"] and c["pass"]
        out[str(eta)] = m
        print(f"eta={eta} kc={a.kc}", json.dumps(m, indent=1), flush=True)
    return out, ok


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    res = {"device": str(dev), "kc": a.kc, "seed": a.seed, "tau_c": a.tau_c}
    s = part_s(dev, a.nS, a.seed)
    print("S", json.dumps(s, indent=1), flush=True)
    res["S"] = s
    ok = s["S1_pass"] and s["S2_pass"] and s["S3_pass"]
    g, okg = part_g(a, dev)
    res["G"] = g
    ok = bool(ok and okg)
    res["pass"] = ok
    print("ALL PASS" if ok else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kc", type=float, default=0.02)
    ap.add_argument("--etas", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02])
    ap.add_argument("--nS", type=int, default=512, help="channel draws of part S")
    ap.add_argument("--N", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--Nc", type=int, default=400)
    ap.add_argument("--cbatch", type=int, default=10)
    ap.add_argument("--nU", type=int, default=2000)
    ap.add_argument("--qs", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--tau_c", type=float, default=10.0)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--ctol", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
