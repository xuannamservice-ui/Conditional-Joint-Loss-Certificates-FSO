"""Local slopes of the E2-12 MMSE joint-loss curves (subset simulation), estimator of the mean curve.

slope(P*) = -d log10 P / d log10 snr by OLS of log10 Pbar over the 5-dB window [x_i - 5 dB, x_i], where Pbar is the mean
over the R repetitions and x_i the largest grid SNR with resolved Pbar >= P* (same window and target rule as the
E2-12 summary). Standard error: delete-one jackknife over repetitions (the curve is recomputed without repetition j).
This replaces the mean of per-repetition slopes (biased upward when repetitions disagree; see T_proof_blocks.md).
Reads results/e2/e2_12_{law}.npz and e2_12_{law}_summary.json; no result number is hard-coded.
"""
import json
import math
import os

import numpy as np

WIN = 5.0


def load(e2dir, law, stem=None):
    stem = stem or f"e2_12_{law}"
    s = json.load(open(os.path.join(e2dir, f"{stem}_summary.json")))
    z = np.load(os.path.join(e2dir, f"{stem}.npz"))
    x = z["snr_dB"]; o = np.argsort(x); x = x[o]
    out = {}
    for key, v in s["keys"].items():
        xs = np.array(v["snr_dB"]); i = np.argsort(xs)
        res = np.array(v["resolved"])[i]
        cdf = z[key + "|cdf"][:, o]
        assert np.allclose(xs[i], x)
        res = res & (cdf > 0).all(0)
        out[key] = dict(x=x, cdf=cdf, res=res, P=cdf.mean(0), se=np.array(v["P_se"])[i],
                        offset=float(np.array(v["offset_dB"])[i][0] - x[0]))
    return out, s


def load_with_deep(e2dir, law):
    """E2-12 keys, with the keys of the deep T8R11 run (E2-12d, e2_12_deep_{law}_T8R11) substituted when that run's
    summary/npz exist in the data folder (refresh hook; until then the E2-12 keys are used)."""
    out, s = load(e2dir, law)
    stem = f"e2_12_deep_{law}_T8R11"
    if os.path.exists(os.path.join(e2dir, stem + "_summary.json")) and os.path.exists(os.path.join(e2dir, stem + ".npz")):
        deep, _ = load(e2dir, law, stem)
        for k, v in deep.items():
            out[k] = v
            print(f"[E2-12d] using deep run for {law} {k}")
    return out, s


def _slope(x, y, i1):
    i0 = int(np.searchsorted(x, x[i1] - WIN - 1e-9))
    return -np.polyfit(x[i0:i1 + 1] / 10.0, np.log10(y[..., i0:i1 + 1]).T, 1)[0], i0


def slope_at_index(k, i1):
    x, cdf, res = k["x"], k["cdf"], k["res"]
    i0 = int(np.searchsorted(x, x[i1] - WIN - 1e-9))
    if i1 - i0 < 2 or not res[i0:i1 + 1].all():
        return None
    s, _ = _slope(x, cdf.mean(0), i1)
    R = cdf.shape[0]
    jk = np.array([_slope(x, np.delete(cdf, j, 0).mean(0), i1)[0] for j in range(R)])
    se = math.sqrt((R - 1) / R * ((jk - jk.mean()) ** 2).sum())
    return float(s), float(se)


def slope_curve(k, decades_step=0.25, pmax=1e-3):
    """Slope of the mean curve vs target probability, from pmax down to the smallest resolved P."""
    x, P, res = k["x"], k["P"], k["res"]
    rows = []
    pmin = P[res].min()
    for e in np.arange(-math.log10(pmax), -math.log10(pmin) + 1e-9, decades_step):
        pt = 10.0 ** (-e)
        c = np.where(res & (P >= pt))[0]
        if not c.size:
            continue
        r = slope_at_index(k, int(c[-1]))
        if r:
            rows.append((pt, x[c[-1]], P[c[-1]], r[0], r[1]))
    return np.array(rows)


def slope_at_P(k, pt):
    """Slope of the mean curve at target probability pt (window ending at the largest resolved SNR with Pbar >= pt);
    None when pt is below the smallest resolved P or the window is not fully resolved."""
    x, P, res = k["x"], k["P"], k["res"]
    if pt < P[res].min():
        return None
    c = np.where(res & (P >= pt))[0]
    r = slope_at_index(k, int(c[-1])) if c.size else None
    return None if r is None else dict(snr_dB=float(x[c[-1]]), P=float(P[c[-1]]), slope=r[0], se=r[1])


def slope_deepest(k):
    """Slope at the largest resolved SNR (smallest resolved P)."""
    i1 = int(np.where(k["res"])[0].max())
    r = slope_at_index(k, i1)
    return dict(snr_dB=float(k["x"][i1]), P=float(k["P"][i1]), slope=r[0], se=r[1])


if __name__ == "__main__":
    import sys
    e2 = sys.argv[1]
    for law in ("gg", "wo"):
        d, _ = load_with_deep(e2, law)
        for key, k in d.items():
            r = slope_deepest(k)
            print(law, f"{key:16s} R={k['cdf'].shape[0]:2d} deepest P {r['P']:.2e} at {r['snr_dB']:.2f} dB: "
                  f"slope {r['slope']:.3f} +- {r['se']:.3f}")
    # local slope of the deep-run keys at fixed levels, next to the original E2-12 keys
    for law in ("gg", "wo"):
        stem = f"e2_12_deep_{law}_T8R11"
        if not os.path.exists(os.path.join(e2, stem + "_summary.json")):
            continue
        deep, _ = load(e2, law, stem)
        orig, _ = load(e2, law)
        for key in deep:
            for tag, k in (("deep", deep[key]), ("orig", orig[key])):
                pmin = float(k["P"][k["res"]].min())
                cells = []
                for pt in (1e-12, 1e-14, 1e-16, pmin):
                    r = slope_at_P(k, pt)
                    lab = "deepest" if pt == pmin else f"{pt:.0e}"
                    cells.append(f"{lab}: n/a" if r is None else
                                 f"{lab}: {r['slope']:.3f} +- {r['se']:.3f} (P {r['P']:.2e}, {r['snr_dB']:.2f} dB)")
                print(law, f"{key:16s} {tag} R={k['cdf'].shape[0]:2d} | " + " | ".join(cells))
