"""Deviation log item 16 (d) of preregistration_E2.md: E2-12 MMSE joint-loss curves at the finite operating SNR.
For T8R8, T8R9, T8R10, T8R11, both protected sets of E2-12 and both laws: P(loss) at gamma_0 = 60 dB and at the
operating point snr0(8) (60.06 dB; Table I), mean over repetitions with SE; local slope -d log10 P / d log10 gamma_0 of
the mean curve on the 5-dB window ending at 60 dB (estimator of e212_slopes.py, jackknife SE over repetitions) and,
as a supplement, on the window [57.5, 62.5] dB. For T8R11 (GG) the deep run E2-12d is reported next to E2-12.
Descriptive; reads results/e2/e2_12_{gg,wo}* and e2_12_deep_gg_T8R11*; writes <out> (never overwritten).
Usage: python3 e2_16d.py <results/e2 dir> <out json>
"""
import json
import math
import os
import sys

import numpy as np

import e212_slopes as es
import gpu_channel as gc

CFGS = ("T8R8", "T8R9", "T8R10", "T8R11")
SETS = ("(-1,+1)", "Q rep")


def at(k, x0):
    x = k["x"]
    i = int(np.argmin(np.abs(x - x0)))
    if abs(x[i] - x0) > 1e-6:
        raise SystemExit(f"{x0} dB not on the grid")
    R = k["cdf"].shape[0]
    P = k["cdf"][:, i]
    return i, {"snr_dB": float(x[i]), "P": float(P.mean()), "se": float(P.std(ddof=1) / math.sqrt(R)),
               "resolved": bool(k["res"][i]), "R": int(R)}


def centred(k, i_lo, i_hi):
    x, cdf = k["x"], k["cdf"]
    if not k["res"][i_lo:i_hi + 1].all():
        return None
    f = lambda c: -np.polyfit(x[i_lo:i_hi + 1] / 10.0, np.log10(c[i_lo:i_hi + 1]), 1)[0]
    s = f(cdf.mean(0))
    R = cdf.shape[0]
    jk = np.array([f(np.delete(cdf, j, 0).mean(0)) for j in range(R)])
    return {"slope": float(s), "se": float(math.sqrt((R - 1) / R * ((jk - jk.mean()) ** 2).sum()))}


def main(e2, out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    x_op = 10 * math.log10(gc.snr0(8))
    res = {"x_op_dB": x_op, "window_dB": es.WIN, "rows": []}
    srcs = []
    for law in ("gg", "wo"):
        d, s = es.load(e2, law)
        srcs.append((law, "E2-12", d))
    stem = "e2_12_deep_gg_T8R11"
    if os.path.exists(os.path.join(e2, stem + "_summary.json")):
        d, _ = es.load(e2, "gg", stem)
        srcs.append(("gg", "E2-12d", d))
    for law, run, d in srcs:
        for cfg in CFGS:
            for st in SETS:
                key = f"{cfg}|{st}"
                if key not in d:
                    continue
                k = d[key]
                i60, p60 = at(k, 60.0)
                iop = int(np.argmin(np.abs(k["x"] - x_op)))
                pop = {"snr_dB": float(k["x"][iop]), "P": float(k["cdf"][:, iop].mean()),
                       "se": float(k["cdf"][:, iop].std(ddof=1) / math.sqrt(k["cdf"].shape[0])),
                       "resolved": bool(k["res"][iop])}
                sl = es.slope_at_index(k, i60)
                ilo = int(np.argmin(np.abs(k["x"] - 57.5)))
                ihi = int(np.argmin(np.abs(k["x"] - 62.5)))
                row = {"law": law, "run": run, "key": key, "P_60dB": p60, "P_op": pop,
                       "slope_55_60": None if sl is None else {"slope": sl[0], "se": sl[1]},
                       "slope_57.5_62.5": centred(k, ilo, ihi),
                       "deepest": es.slope_deepest(k)}
                for pt in (1e-12,):
                    row["slope_at_1e-12"] = es.slope_at_P(k, pt)
                res["rows"].append(row)
                s1 = row["slope_55_60"]
                s2 = row["slope_57.5_62.5"]
                print(f"{law} {run:6s} {key:16s} P(60) {p60['P']:.3e} +- {p60['se']:.1e} P(op {pop['snr_dB']:.2f}) "
                      f"{pop['P']:.3e} | slope[55,60] {s1['slope']:.3f} +- {s1['se']:.3f} | slope[57.5,62.5] "
                      f"{s2['slope']:.3f} +- {s2['se']:.3f} | 1e-12: "
                      + ("n/a" if row["slope_at_1e-12"] is None else f"{row['slope_at_1e-12']['slope']:.3f}")
                      + f" | deepest {row['deepest']['slope']:.3f} at P {row['deepest']['P']:.1e}")
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
