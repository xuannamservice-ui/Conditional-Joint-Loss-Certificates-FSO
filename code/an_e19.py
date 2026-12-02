"""E1-9 analysis (preregistration_E1.md): small-ball exponents kappa (delta) and kappa' (delta') per configuration and
set, from the counts of e1_smallball.py. Exponent: local slope of log P(max <= eps) against log eps over the lowest
1.5 decades of eps with at least 30 events; standard error by the delta method on a weighted least-squares fit
(binomial variances of the log frequencies; neighbouring grid points share events, so the SE is a lower bound and we
also report the two-point slope across the window).
"""
import json, sys
import numpy as np

path = sys.argv[1]
d = np.load(path)
eps = d["eps"]; n = float(d["n"])
le = np.log10(eps)
out = {"screens": n}
for k in sorted(x for x in d.files if "|" in x):
    c = d[k].astype(float)
    ok = np.where(c >= 30)[0]
    if ok.size == 0:
        out[k] = {"events_max": int(c.max())}; continue
    i0 = ok[0]                                         # smallest eps with >= 30 events
    w = (le >= le[i0]) & (le <= le[i0] + 1.5) & (c > 0)
    x, p = le[w], c[w] / n
    y = np.log10(p)
    var = (1 - p) / (c[w] * np.log(10) ** 2)           # var of log10 of a binomial frequency
    W = 1 / var
    X = np.vstack((np.ones_like(x), x)).T
    A = X.T @ (W[:, None] * X)
    beta = np.linalg.solve(A, X.T @ (W * y))
    se = float(np.sqrt(np.linalg.inv(A)[1, 1]))
    two = (y[-1] - y[0]) / (x[-1] - x[0])
    out[k] = {"eps_lo": float(eps[i0]), "events_lo": int(c[i0]), "slope": float(beta[1]), "se": se,
              "two_point": float(two), "points": int(w.sum())}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in out.items():
    if isinstance(v, dict) and "slope" in v:
        print(f"{k:28s} slope {v['slope']:.3f} +- {v['se']:.3f} (2pt {v['two_point']:.3f}) eps_lo {v['eps_lo']:.2e} ev {v['events_lo']}")
