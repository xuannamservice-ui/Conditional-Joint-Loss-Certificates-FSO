"""Decisive experiment for topic 2: a model-based, provably valid upper bound on joint mode failure
(base-layer loss) for the OAM-FSO link of the 3DGS paper.

Channel (3DGS paper, oamfso.py): G = Pc diag(I), I_n = X Y_n, X ~ Gamma(a, 1/a) common to all modes,
Y_n ~ Gamma(b, 1/b) i.i.d. per mode, Pc = |h|^2 the (N_r x M) power-coupling matrix of the phase
screen (and of the residual displacement, if any).  Receiver: linear MMSE; mode n fails when its
SINR < gamma_th (7% HD-FEC).

Facts used:
  (F1) For the same G and noise, SINR_MMSE >= SINR_ZF for every stream, so
       {MMSE stream n fails} is contained in {ZF stream n fails}.
  (F2) SINR_ZF,n = snr * I_n^2 / [(G^T G)^-1 diag-scaled] = snr * X^2 * Y_n^2 * kappa_n(Pc),
       kappa_n = 1 / [(Pc^T Pc)^{-1}]_nn, because G^T G = D Pc^T Pc D with D = diag(I).
  (F3) Given (Pc, X), the Y_n are independent, so the ZF failures are independent.

Hence, for any replication set R (base layer lost iff every mode of R fails),
    P_MMSE(loss) <= E_Pc[ B_R(Pc) ],   B_R(Pc) = E_X[ prod_{n in R} F_Y( t_n(Pc) / X ) ],
    t_n = sqrt(gamma_th / (snr kappa_n)),  F_Y(y) = P(Gamma(b, 1/b) <= y) = gammainc(b, b y),
and B_R(Pc) is a one-dimensional integral: the per-slot certificate when Pc is known.
The same construction bounds the system outage: 1 - E_X[prod_n (1 - F_Y(t_n/X))].

The script estimates the bound by averaging B_R over phase-screen draws (no sampling of X, Y:
Rao-Blackwellised, so very small probabilities are resolved) and compares it with direct MMSE and
ZF Monte Carlo on the SAME phase screens.  It also times the per-slot certificate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import gammainc, roots_genlaguerre

REPO = os.path.join(os.path.dirname(__file__), "..", "..",
                    "Semantic_Aware_Generative_Error_Concealment_for_Resilient_Real_Time_3D_Gaussian_Splatting_Streaming_over_Turbulent_FSO_Backhaul-2",
                    "repo_github", "phy_sim")
sys.path.insert(0, os.path.abspath(REPO))
import oamfso as of          # noqa: E402
import run_modeset as rm     # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
REP_SETS = {"(-1,+1)": (-1, 1), "(-2,+2)": (-2, 2), "(-2,+1)": (-2, 1), "(+-1,+-2)": (-2, -1, 1, 2)}


class Certificate:
    """E_X[prod_n F_Y(t_n / X)] with X ~ Gamma(a, 1/a), by generalised Gauss-Laguerre quadrature:
    X = u / a with u ~ Gamma(a, 1), density u^{a-1} e^{-u} / Gamma(a)."""

    def __init__(self, a, b, nq=64):
        x, w = roots_genlaguerre(nq, a - 1.0)
        self.X = x / a
        self.w = w / math.gamma(a) if a < 170 else w / np.exp(math.lgamma(a))
        self.b = b

    def joint(self, t):
        """t: (..., |R|) thresholds; returns P(all fail) shape (...)."""
        F = gammainc(self.b, self.b * t[..., None, :] / self.X[:, None])     # (..., nq, |R|)
        return (F.prod(-1) * self.w).sum(-1)

    def any_fail(self, t):
        F = gammainc(self.b, self.b * t[..., None, :] / self.X[:, None])
        return 1.0 - ((1.0 - F).prod(-1) * self.w).sum(-1)


def capped_thresholds(Pc, Xn, snr, gth, c, cols):
    """Lower bound on the MMSE SINR of mode m when every interferer has Y_n <= c:
    SINR_m >= snr X^2 Y_m^2 q_m,  q_m = g_m^T (I + a sum_{n != m} g_n g_n^T)^{-1} g_m,  a = snr X^2 c^2,
    computed by Sherman-Morrison from S = I + a sum_n g_n g_n^T:  q_m = r/(1 - a r), r = g_m^T S^-1 g_m.
    Returns thresholds on Y_m, shape (batch, nq, |cols|): mode m fails only if Y_m < t."""
    Nr = Pc.shape[1]
    out = np.empty((Pc.shape[0], Xn.size, len(cols)))
    GG = np.einsum("bin,bjn->bij", Pc, Pc)                               # sum_n g_n g_n^T
    for j, x in enumerate(Xn):
        a = snr * x * x * c * c
        S = np.eye(Nr)[None] + a * GG
        Si = np.linalg.inv(S)
        g = Pc[:, :, cols]                                                 # (b, Nr, |R|)
        r = np.einsum("bik,bij,bjk->bk", g, Si, g)
        q = r / np.maximum(1.0 - a * r, 1e-300)
        # q_m >= kappa_m always (capped-interferer MMSE is never worse than ZF); on round-off fall back
        # to the ZF value, which is the SAFE direction (q = inf would certify "no failure").
        kz = 1.0 / np.diagonal(np.linalg.inv(np.swapaxes(Pc, 1, 2) @ Pc), axis1=1, axis2=2)[:, cols]
        q = np.where(np.isfinite(q) & (q >= kz), q, kz)
        out[:, j, :] = np.sqrt(gth / (snr * x * x * q))
    return out


class RigorousCertificate:
    """Two-sided bound on E_X[h(X)] for any h that is non-increasing in X (true for the joint-failure,
    MDS and capped integrands, since every per-mode failure probability F_Y(t/X) decreases in X).
    X ~ Gamma(a, 1/a) is split at quantile levels p_1 < ... < p_K (dense, log-spaced in the lower
    tail where h is largest); with edges x_i = F_X^{-1}(p_i) and bin masses m_i:
        upper = p_1 * 1 + sum_i m_i * h(x_i)      (h <= 1 on [0, x_1]; h(left edge) on each bin)
        lower = sum_i m_i * h(x_{i+1})            (h(right edge); h >= 0 on the last bin)
    The gap is computable, so `upper` is a certified bound (up to float round-off)."""

    def __init__(self, a, b, n_tail=200, n_body=200, p_min=1e-14):
        from scipy.stats import gamma as gdist
        p = np.unique(np.concatenate((np.logspace(np.log10(p_min), -1, n_tail),
                                      np.linspace(0.1, 1 - 1e-9, n_body))))
        self.p = p
        self.x = gdist.ppf(p, a, scale=1.0 / a)                 # K edges
        self.m = np.diff(np.concatenate((p, [1.0])))            # mass of [x_i, x_{i+1}) and last bin
        self.b = b

    def _h(self, t, x):
        return gammainc(self.b, self.b * t[..., None, :] / x[:, None]).prod(-1)   # (..., K)

    def joint(self, t):
        h = self._h(t, self.x)
        upper = self.p[0] + (self.m * h).sum(-1)
        lower = (self.m[:-1] * h[..., 1:]).sum(-1)
        return upper, lower


def kappa(Pc):
    A = np.swapaxes(Pc, -1, -2) @ Pc
    return 1.0 / np.diagonal(np.linalg.inv(A), axis1=-2, axis2=-1)


def run(cfg, s2, n_geo, n_mc_per_geo, seed, disp_f=0.0, snr_off=0.0):
    tx, rx = rm.CFG[cfg]
    ch = of.OAMChannel(modes=tx, rx_modes=rx)
    M = len(tx)
    snr = rm.snr0(M) * 10 ** (snr_off / 10)
    gth = of.gamma_th_from_ber()
    a, b = ch.gg_params(s2)
    cert = Certificate(a, b)
    idx = {int(m): i for i, m in enumerate(tx)}
    sets = {k: [idx[m] for m in v] for k, v in REP_SETS.items() if all(m in idx for m in v)}
    rz, rs = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    bound = {k: 0.0 for k in sets}
    bound_any = 0.0
    from scipy.stats import gamma as gdist
    caps = (1.5, 2.0, 2.5, 3.0)
    bound_cap = {(k, c): 0.0 for k in sets for c in caps}
    tail_cap = {c: 1.0 - gdist.cdf(c, b, scale=1 / b) ** M for c in caps}
    mc_mmse = {k: 0 for k in sets}
    mc_zf = {k: 0 for k in sets}
    any_mmse = any_zf = 0
    per_geo_B = {k: [] for k in sets}
    t_cert = []
    batch = 200
    t0 = time.time()
    for i in range(0, n_geo, batch):
        bsz = min(batch, n_geo - i)
        z = rz.standard_normal((bsz, ch.j_list.size))
        Pc = ch.power_coupling(ch.coeffs(z, s2))                       # (bsz, Nr, M)
        kap = kappa(Pc)                                                # (bsz, M)
        t = np.sqrt(gth / (snr * kap))
        for k, cols in sets.items():
            B = cert.joint(t[:, cols])
            bound[k] += B.sum()
            per_geo_B[k].append(B)
        bound_any += cert.any_fail(t).sum()
        for c in caps:
            for k, cols in sets.items():
                T = capped_thresholds(Pc, cert.X, snr, gth, c, cols)          # (b, nq, |R|)
                F = gammainc(b, b * T).prod(-1)                               # (b, nq)
                bound_cap[(k, c)] += (F * cert.w).sum()
        # direct MC on the same screens: n_mc_per_geo scintillation draws per screen
        for _ in range(n_mc_per_geo):
            I = ch.scint(rs, bsz, s2)
            G = Pc * I[:, None, :]
            fm = of.sinr_mmse(G, snr) < gth
            fz = snr * (I ** 2) * kap < gth
            any_mmse += int(fm.any(1).sum())
            any_zf += int(fz.any(1).sum())
            for k, cols in sets.items():
                mc_mmse[k] += int(fm[:, cols].all(1).sum())
                mc_zf[k] += int(fz[:, cols].all(1).sum())
    # timing of one per-slot certificate (kappa + one set), median of 2000 calls
    Pc1 = Pc[0]
    cols = sets[next(iter(sets))]
    for _ in range(2000):
        s = time.perf_counter_ns()
        k1 = 1.0 / np.diag(np.linalg.inv(Pc1.T @ Pc1))
        cert.joint(np.sqrt(gth / (snr * k1[cols])))
        t_cert.append(time.perf_counter_ns() - s)
    Nmc = n_geo * n_mc_per_geo
    res = {"cfg": cfg, "s2": s2, "alpha": a, "beta": b, "snr0_dB": 10 * math.log10(snr), "n_geometry": n_geo,
           "n_mc": Nmc, "runtime_s": time.time() - t0,
           "cert_time_us_python_median": float(np.median(t_cert) / 1e3),
           "system_outage": {"bound_zf_exact": bound_any / n_geo, "mc_mmse": any_mmse / Nmc, "mc_zf": any_zf / Nmc,
                             "mc_mmse_count": any_mmse},
           "capped_bound": {k: {str(c): bound_cap[(k, c)] / n_geo + tail_cap[c] for c in caps} for k in sets},
           "cap_tail": {str(c): tail_cap[c] for c in caps},
           "base_layer": {k: {"bound": bound[k] / n_geo, "mc_mmse": mc_mmse[k] / Nmc, "mc_mmse_count": mc_mmse[k],
                              "mc_zf": mc_zf[k] / Nmc, "mc_zf_count": mc_zf[k],
                              "per_slot_B_quantiles": np.quantile(np.concatenate(per_geo_B[k]),
                                                                  [0.5, 0.9, 0.99, 0.999]).tolist()}
                          for k in sets}}
    with open(os.path.join(OUT, f"cert_{cfg}_{s2}_off{snr_off:+.0f}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    so = res["system_outage"]
    print(f"\n{cfg} s2={s2}  alpha,beta=({a:.2f},{b:.2f})  geo={n_geo} mc={Nmc}  "
          f"cert {res['cert_time_us_python_median']:.0f} us (python)")
    print(f"  system outage: bound {so['bound_zf_exact']:.3e} | MMSE MC {so['mc_mmse']:.3e} ({any_mmse}) | ZF MC {so['mc_zf']:.3e}")
    for k, v in res["base_layer"].items():
        ratio = v["bound"] / v["mc_mmse"] if v["mc_mmse"] > 0 else float("nan")
        print(f"  {k:10s} bound {v['bound']:.3e} | MMSE MC {v['mc_mmse']:.3e} ({v['mc_mmse_count']}) | "
              f"ZF MC {v['mc_zf']:.3e} ({v['mc_zf_count']}) | bound/MMSE {ratio:.2f}")
        cb = res["capped_bound"][k]
        print("             capped: " + "  ".join(f"c={c}: {cb[c]:.3e} (x{cb[c]/v['mc_mmse'] if v['mc_mmse']>0 else float('nan'):.2f})" for c in cb))
    print("  cap tails: " + "  ".join(f"c={c}: {t:.1e}" for c, t in res["cap_tail"].items()))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="T8R8")
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--geo", type=int, default=20000)
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--seed", type=int, default=8101)
    ap.add_argument("--snr_off", type=float, default=0.0)
    a = ap.parse_args()
    run(a.cfg, a.s2, a.geo, a.mc, a.seed, snr_off=a.snr_off)
