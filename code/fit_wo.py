"""E2-1 (fit part): wave-optics-calibrated scintillation law (spec D2b) from the GPU split-step realizations.

I_n = P_n / P_n^vac (aperture power of carrier n relative to vacuum). The deterministic mean eta_n is absorbed into
the coupling as a column scaling; the normalized fluctuation J_n = I_n / eta_n is modeled as X * Y_n with
X ~ Gamma(alpha, 1/alpha) common and Y_n ~ Gamma(beta, 1/beta) per mode. Moments: Cov(J_n, J_m) = 1/alpha (n != m),
Var(J_n) = 1/alpha + 1/beta + 1/(alpha beta). Conservative choices: 1/alpha = largest off-diagonal covariance,
1/beta from the largest variance; then all variances are scaled up by a factor s >= 1 until the model CDF of J_n
dominates the empirical CDF (more lower-tail mass) at the levels 1e-1 ... 1e-5 for every mode. Fit on shards
0..24, held-out shards 25..49 are used only for validation.
"""
import glob, json, sys
import numpy as np
from scipy import stats

import an_e18b


def load(files):
    P = np.concatenate([np.load(f)["Pap"] for f in files])[:, :8].astype(np.float64)
    return P


def model_cdf(q, alpha, beta, n=4_000_000, seed=1):
    rng = np.random.default_rng(seed)
    J = rng.gamma(alpha, 1 / alpha, n) * rng.gamma(beta, 1 / beta, n)
    return np.array([np.mean(J <= x) for x in q])


def main(pattern, s2, out):
    files = sorted(glob.glob(pattern))
    fit_f, val_f = files[:len(files) // 2], files[len(files) // 2:]
    pv = an_e18b.vacuum_pap(s2)
    Pf, Pv = load(fit_f), load(val_f)
    If, Iv = Pf / pv, Pv / pv
    eta = If.mean(0)
    Jf = If / eta
    cov = np.cov(Jf.T)
    off = cov[~np.eye(8, dtype=bool)]
    inv_a0 = max(off.max(), 1e-8)
    v_max = np.diag(cov).max()
    inv_b0 = max((v_max - inv_a0) / (1 + inv_a0), 1e-8)
    levels = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
    emp_q = np.quantile(Jf, levels, axis=0)                  # (5, 8)
    qmin = emp_q.min(1)                                     # worst mode per level
    s, hist = 1.0, []
    while True:
        a, b = 1 / (s * inv_a0), 1 / (s * inv_b0)
        F = model_cdf(qmin, a, b)
        hist.append({"s": s, "alpha": a, "beta": b, "model_cdf_at_emp_q": F.tolist()})
        if np.all(F >= levels) or s > 1e4:
            break
        s *= 1.25
    a, b = 1 / (s * inv_a0), 1 / (s * inv_b0)
    # held-out check of the dominance
    Jv = Iv / eta
    emp_v = np.quantile(Jv, levels, axis=0).min(1)
    Fv = model_cdf(emp_v, a, b, seed=2)
    res = {"s2": s2, "n_fit": int(Jf.shape[0]), "n_val": int(Jv.shape[0]), "eta": eta.tolist(),
           "cov_fit": cov.tolist(), "inv_alpha_moment": float(inv_a0), "inv_beta_moment": float(inv_b0),
           "scale_s": s, "alpha": a, "beta": b, "SI_model": 1 / a + 1 / b + 1 / (a * b),
           "SI_emp": np.diag(cov).tolist(), "levels": levels.tolist(), "emp_quantiles_fit_worst": qmin.tolist(),
           "dominance_fit": hist[-1]["model_cdf_at_emp_q"], "emp_quantiles_val_worst": emp_v.tolist(),
           "dominance_val": Fv.tolist(), "dominance_val_ok": bool(np.all(Fv >= levels)), "search": hist}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("eta", "inv_alpha_moment", "inv_beta_moment", "scale_s", "alpha", "beta",
                                          "SI_model", "dominance_fit", "dominance_val", "dominance_val_ok")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
