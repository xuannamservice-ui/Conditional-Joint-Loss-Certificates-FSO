"""Analysis of E1-1/E1-3 (direct MC) and E1-2/E1-3 (importance sampling) with the preregistered criteria.

E1-1 validity: per chunk d_c = MMSE_rate_c - bound_c; one-sided 95% lower limit of mean(d) must be <= 0 at every point
with >= 30 MMSE events; inclusion violations must be 0. Same test for the certified lower bound (bound_low - MMSE).
E1-2: IS estimates per replicate group; CV = SE/mean <= 0.2; ratio bound/MMSE interpolated at equal MMSE loss
probability 1e-4, 1e-5, 1e-6 (log-linear in SNR); local slopes d = -dlog10 P / dlog10 snr against alpha/2.
IS unbiasedness: at E1-1 points with >= 300 MMSE events, |IS - MC| within the combined 95% interval.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

R = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/jsac_paper1/results")
rng = np.random.default_rng(0)
ALPHA = {0.5: None, 1.0: 11.9517, 2.5: 7.3260}


def boot_ratio(num, den, n=2000):
    k = num.size
    idx = rng.integers(0, k, (n, k))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-300)
    return np.percentile(r, [2.5, 97.5]).tolist()


def e1_mc():
    out = {}
    for f in sorted(glob.glob(f"{R}/e1_mc_s*.npz")):
        meta = json.load(open(f[:-4] + ".json"))
        d = np.load(f)
        s2, B, D = meta["s2"], meta["screens_per_chunk"], meta["draws_per_screen"]
        keys = sorted({tuple(k.split("|")[:3]) for k in d.files if not k.endswith("incl_violations")})
        res = {}
        for cfg, off, s in keys:
            g = lambda fld: d[f"{cfg}|{off}|{s}|{fld}"]
            U, L, mm, zf, scr = g("U") / B, g("L") / B, g("mmse") / (B * D), g("zf") / (B * D), g("scr_mmse")
            n_ev = int(g("mmse").sum())
            dc = mm - U
            se = dc.std(ddof=1) / math.sqrt(dc.size)
            lo_lim = dc.mean() - 1.645 * se
            row = {"bound": U.mean(), "bound_lower_quad": L.mean(), "mmse": mm.mean(), "zf_mc": zf.mean(),
                   "mmse_events": n_ev, "screens_with_events": int(scr.sum()),
                   "ratio": U.mean() / mm.mean() if mm.mean() > 0 else None,
                   "ratio_ci95": boot_ratio(U, mm) if n_ev >= 30 else None,
                   "zf_vs_bound": zf.mean() / U.mean() if U.mean() > 0 else None,
                   "valid_test": {"mean_diff": dc.mean(), "lower95": lo_lim, "pass": bool(lo_lim <= 0),
                                  "testable": n_ev >= 30}}
            sub = ~np.isnan(g(f"Ucap{meta['caps'][0]}"))
            if sub.any():
                mm_s = mm[sub]
                row["caps"] = {str(c): float(np.mean(g(f"Ucap{c}")[sub] / B)) for c in meta["caps"]}
                row["cap_ratio"] = {c: v / mm_s.mean() if mm_s.mean() > 0 else None for c, v in row["caps"].items()}
                if s != "system":
                    lows = {str(y): float(np.mean(g(f"Lmmse{y}")[sub] / B)) for y in meta["ylow"]}
                    row["lower_mmse"] = lows
                    best = max(lows.values())
                    row["lower_best"] = best
                    row["bracket_ratio"] = U[sub].mean() / best if best > 0 else None
                    dl = np.array([g(f"Lmmse{y}")[sub] / B for y in meta["ylow"]]).max(0) - mm_s
                    sel = dl.std(ddof=1) / math.sqrt(dl.size)
                    row["lower_valid_test"] = {"mean_diff": dl.mean(), "lower95": dl.mean() - 1.645 * sel,
                                               "pass": bool(dl.mean() - 1.645 * sel <= 0)}
                    row["mmse_sub"] = mm_s.mean()
                row["n_sub_chunks"] = int(sub.sum())
            res[f"{cfg}|{off}|{s}"] = row
        incl = {k.rsplit("|", 1)[0]: int(d[k].sum()) for k in d.files if k.endswith("incl_violations")}
        out[str(s2)] = {"meta": meta, "points": res, "inclusion_violations": incl}
    return out


def e1_is():
    out = {}
    for f in sorted(glob.glob(f"{R}/e1_is_s*.npz")):
        meta = json.load(open(f[:-4] + ".json"))
        d = np.load(f)
        s2, cpr = meta["s2"], meta["chunks_per_rep"]
        keys = sorted({tuple(k.split("|")[:3]) for k in d.files})
        res = {}
        for cfg, snr, s in keys:
            g = lambda fld: d[f"{cfg}|{snr}|{s}|{fld}"]
            b, m, z, lo = g("bound"), g("mmse"), g("zf"), g("lower")
            n = b.size
            nr = n // cpr
            reps = lambda x: x[: nr * cpr].reshape(nr, cpr).mean(1) if nr >= 2 else x
            mr, br = reps(m), reps(b)
            se_m = mr.std(ddof=1) / math.sqrt(mr.size) if mr.size > 1 else float("nan")
            res[f"{cfg}|{snr}|{s}"] = {
                "snr_dB": float(snr), "bound": b.mean(), "mmse": m.mean(), "zf": z.mean(), "lower_quad": lo.mean(),
                "cv_mmse": se_m / m.mean() if m.mean() > 0 else None, "replicates": int(mr.size),
                "ratio": b.mean() / m.mean() if m.mean() > 0 else None,
                "ratio_rep_range": [float((br / np.maximum(mr, 1e-300)).min()), float((br / np.maximum(mr, 1e-300)).max())],
                "zf_check_fail": int(g("zf_check_fail").sum()), "chunks": int(n)}
        out[str(s2)] = {"meta": meta, "points": res}
    return out


def equal_prob(is_out, targets=(1e-4, 1e-5, 1e-6)):
    out = {}
    for s2, blk in is_out.items():
        curves = {}
        for k, v in blk["points"].items():
            cfg, snr, s = k.split("|")
            curves.setdefault((cfg, s), []).append((v["snr_dB"], v["mmse"], v["bound"], v["cv_mmse"]))
        for (cfg, s), pts in curves.items():
            pts = sorted(pts)
            x = np.array([p[0] for p in pts]); pm = np.array([p[1] for p in pts]); pb = np.array([p[2] for p in pts])
            cv = np.array([p[3] if p[3] is not None else np.inf for p in pts])
            ok = (pm > 0) & (cv <= 0.2)
            row = {"snr": x.tolist(), "mmse": pm.tolist(), "bound": pb.tolist(), "cv": cv.tolist()}
            lp, lb = np.log10(np.where(pm > 0, pm, np.nan)), np.log10(pb)
            for tgt in targets:
                lt = math.log10(tgt)
                val = None
                for i in range(len(x) - 1):
                    if ok[i] and ok[i + 1] and (lp[i] - lt) * (lp[i + 1] - lt) <= 0 and lp[i] != lp[i + 1]:
                        w = (lt - lp[i]) / (lp[i + 1] - lp[i])
                        snr_t = x[i] + w * (x[i + 1] - x[i])
                        lb_t = lb[i] + w * (lb[i + 1] - lb[i])
                        val = {"snr_dB": snr_t, "ratio": 10 ** (lb_t - lt)}
                        break
                row[f"at_{tgt:g}"] = val
            sl = []
            for i in range(len(x) - 1):
                if ok[i] and ok[i + 1]:
                    sl.append({"snr_mid": (x[i] + x[i + 1]) / 2, "slope_mmse": -(lp[i + 1] - lp[i]) / ((x[i + 1] - x[i]) / 10),
                               "slope_bound": -(lb[i + 1] - lb[i]) / ((x[i + 1] - x[i]) / 10)})
            row["slopes"] = sl
            a = ALPHA.get(float(s2))
            row["alpha_half"] = a / 2 if a else None
            out[f"{s2}|{cfg}|{s}"] = row
    return out


def is_vs_mc(mc, isr):
    out = []
    for s2 in isr:
        if s2 not in mc:
            continue
        for k, v in mc[s2]["points"].items():
            cfg, off, s = k.split("|")
            if v["mmse_events"] < 300:
                continue
            import gpu_channel as gc  # noqa
            M = len(gc.rm.CFG[cfg][0])
            snr = round(10 * math.log10(gc.snr0(M)) + float(off), 4)
            key = f"{cfg}|{snr}|{s}"
            if key not in isr[s2]["points"]:
                continue
            w = isr[s2]["points"][key]
            se_mc = math.sqrt(v["mmse"] / (mc[s2]["meta"]["n_chunks"] * mc[s2]["meta"]["screens_per_chunk"] * mc[s2]["meta"]["draws_per_screen"]))
            se_is = (w["cv_mmse"] or 0) * w["mmse"]
            z = (w["mmse"] - v["mmse"]) / math.sqrt(se_mc ** 2 + se_is ** 2)
            out.append({"s2": s2, "point": key, "mc": v["mmse"], "is": w["mmse"], "z": z, "agree95": abs(z) <= 1.96})
    return out


if __name__ == "__main__":
    mc = e1_mc()
    isr = e1_is()
    res = {"e1_mc": mc, "e1_is": isr, "equal_prob": equal_prob(isr) if isr else {}, "is_vs_mc": is_vs_mc(mc, isr) if isr else []}
    json.dump(res, open(f"{R}/analysis_e1.json", "w"), indent=1, default=float)
    print("written", f"{R}/analysis_e1.json")
