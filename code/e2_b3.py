"""Baseline B3 of preregistration_E2.md, deviation log item 16 (a): plug-in with a fixed calibrated margin, evaluated
offline on the E2-5 oracle files (read-only; no channel draws, no regeneration).

Policy. Configuration u is admissible in state s iff m * plug(s, u) <= eps; selection as every other policy of E2-5:
allocator order Q P(u) - V R(u) (V = 10), first admissible candidate, fixed fallback if none (e2_oracle.select with
score m * plug and threshold eps).
Margin. m = smallest value of the grid M_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) such that NO calibration
state of the file violates: the rule above, applied to the stored calibration states (cal_plug, cal_losses,
n_f_calib draws each), selects u_sel(s'), and s' violates iff it is accepted and the one-sided exact binomial p-value
of H0: p(u_sel) <= eps, computed from cal_losses[s', u_sel] out of n_f_calib, is below 0.01 (the E2-5 test,
e2_oracle.ALPHA_TEST). m is calibrated separately for every (eps, Q), as the conformal baseline's lambda. If no grid
value gives zero calibration violations, B3 admits nothing (m = inf, every state falls back).
Main states: e2_oracle.policy_stats (violations by the E2-5 test with n_f draws, CP95, rate, goodput) and the E2-15
strata (e2_baselines.strata_block: all, sumI_q10, sumI_q01, mind2_q10). The stored policy 'ours' is re-scored with the
same code from its stored (sel, acc), which must reproduce the stored 'viol' array (otherwise the script stops).
Diagnostics (not policies; they use the oracle of the main states):
  sweep : for every m of the grid, calibration violations / accepted and main-state violations, rate, goodput;
  B3_pair: the margin chosen by the stricter rule 'no calibration (state, candidate) pair with m * plug <= eps violates'
           (pair-level version of the calibration), applied to the main states as B3.
Output: <prefix>_b3.json next to the npz (never overwritten) and a table on stdout. With --pool OUT P1 P2 ... the
listed prefixes (same settings and calibration states, e.g. the E2-5d set) are also pooled into OUT.
Usage: python3 e2_b3.py <prefix> ... [--pool out.json] [--dry]
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""           # CPU only

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

M_GRID = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
OURS = "ours"


def load(path):
    p = path[:-4] if path.endswith(".npz") else path
    return p, np.load(p + ".npz"), json.load(open(p + ".json"))


def margin(cal_plug, cal_L, nfc, eps, Q, cands, fb, eo):
    """Calibration curve over M_GRID and the smallest m with zero calibration violations (inf if none)."""
    ar = np.arange(cal_plug.shape[0])
    curve, m_sel, m_pair = [], np.inf, np.inf
    pv_pair = eo.binom_pv(cal_L, nfc, eps) < eo.ALPHA_TEST                       # (n_c, n_cand)
    for m in M_GRID:
        sel, acc = eo.select(m * cal_plug, eps, Q, cands, fb)
        v = int((acc & (eo.binom_pv(cal_L[ar, sel], nfc, eps) < eo.ALPHA_TEST)).sum())
        vp = int(((m * cal_plug <= eps) & pv_pair).sum())
        curve.append({"m": m, "cal_accepted": int(acc.sum()), "cal_violations": v, "cal_pair_violations": vp})
        if v == 0 and not np.isfinite(m_sel):
            m_sel = m
        if vp == 0 and not np.isfinite(m_pair):
            m_pair = m
    return m_sel, m_pair, curve


def strata_of(d, cr):
    n = d["I8"].shape[0]
    S, mind2 = d["I8"].sum(1), d["d2_M8"].min(1)
    st = {}
    for name, var, q in cr.STRATA:
        if var is None:
            st[name] = {"idx": np.arange(n), "threshold": None}
        else:
            idx, thr = cr.lowest(S if var == "sumI" else mind2, q)
            st[name] = {"idx": idx, "threshold": thr}
    return st


def score(sel, acc, d, nf, e, rate, pw, eo, eb, cr, strata):
    L, D = d["losses"], d["deliv"]
    s, arr = eo.policy_stats(sel, acc, None, L, D, nf, e, rate, pw, d["cert"], d["plug"])
    s.pop("selected_counts", None)
    s["strata"], _ = eb.strata_block(cr, strata, acc, L[np.arange(L.shape[0]), sel], nf, e)
    return s, arr


def analyse(prefix, d, j, mods):
    ac, eo, eb, cr = mods
    st = j["settings"]
    cands, fb = ac.candidates(st["snr_offset"])
    if fb != j["fallback"] or len(cands) != d["plug"].shape[1]:
        raise SystemExit(f"{prefix}: candidate set differs from the run")
    rate, pw = np.array([c["rate"] for c in cands], float), np.array([c["pw"] for c in cands], float)
    if not (np.array_equal(rate, d["rate"]) and np.array_equal(pw, d["pw"])):
        raise SystemExit(f"{prefix}: candidate rates/powers differ from the run")
    nf, nfc = int(d["nf"]), int(d["nf_calib"])
    plug, cal_plug, cal_L = d["plug"], d["cal_plug"], d["cal_losses"]
    strata = strata_of(d, cr)
    out = {"experiment": "E2-5 baseline B3 (preregistration_E2.md, deviation log item 16 (a)), e2_b3.py",
           "label": "exploratory", "file": prefix + ".npz", "run_settings": st, "n_states": int(plug.shape[0]),
           "n_f": nf, "calib_states": int(cal_plug.shape[0]), "n_f_calib": nfc, "alpha_test": eo.ALPHA_TEST,
           "V": eo.V, "fallback": fb, "m_grid": list(M_GRID),
           "strata": {k: {"n": int(v["idx"].size), "threshold_max_in_stratum": v["threshold"]} for k, v in strata.items()},
           "results": {}}
    arrays = {}
    for e in j["eps"]:
        es = str(float(e))
        if f"{es}|{OURS}|Q={j['Q'][0]:g}|sel" not in d.files:
            es = str(e)
        for Q in j["Q"]:
            key = f"{es}|Q={Q:g}"
            m_sel, m_pair, curve = margin(cal_plug, cal_L, nfc, e, Q, cands, fb, eo)
            res = {"m": m_sel if np.isfinite(m_sel) else None, "m_pair": m_pair if np.isfinite(m_pair) else None,
                   "calibration_curve": curve}
            pre = f"{es}|{OURS}|Q={Q:g}|"
            sel, acc = d[pre + "sel"].astype(np.int64), d[pre + "acc"].astype(bool)
            s, arr = score(sel, acc, d, nf, e, rate, pw, eo, eb, cr, strata)
            if not (np.array_equal(arr["viol"], d[pre + "viol"]) and np.array_equal(arr["L"], d[pre + "L"])):
                raise SystemExit(f"re-scoring 'ours' does not reproduce the stored violations: {prefix} {pre}")
            res["ours"] = s
            arrays[(key, "ours")] = (sel, acc)
            for tag, m in (("B3", m_sel), ("B3_pair", m_pair)):
                if np.isfinite(m):
                    sel, acc = eo.select(m * plug, e, Q, cands, fb)
                else:
                    sel, acc = eo.select(np.ones_like(plug), 0.5, Q, cands, fb)        # admits nothing
                    assert not acc.any()
                s, _ = score(sel, acc, d, nf, e, rate, pw, eo, eb, cr, strata)
                s["margin"] = m if np.isfinite(m) else None
                res[tag] = s
                arrays[(key, tag)] = (sel, acc)
            sweep = []
            for m in M_GRID:
                sel, acc = eo.select(m * plug, e, Q, cands, fb)
                s, _ = score(sel, acc, d, nf, e, rate, pw, eo, eb, cr, strata)
                sweep.append({"m": m, "accepted": s["accepted"], "violations": s["violations"],
                              "rate_mean": s["rate_mean"], "goodput_mean": s["goodput_mean"],
                              "viol_sumI_q10": s["strata"]["sumI_q10"]["violations"],
                              "viol_mind2_q10": s["strata"]["mind2_q10"]["violations"]})
            res["sweep_main_oracle_diagnostic"] = sweep
            out["results"][key] = res
    return eo.clean(out), arrays


def pooled(items, mods, outp):
    """Pool the per-state violation indicators and rates of B3 / ours over files with identical calibration."""
    ac, eo, eb, cr = mods
    ref = items[0][2]["settings"]
    for p, d, j, o, _ in items[1:]:
        st = j["settings"]
        diff = [k for k in ref if k not in ("seed", "states") and st.get(k) != ref.get(k)]
        if diff:
            raise SystemExit(f"pool: settings differ in {diff} ({p})")
    res = {}
    for key in items[0][3]["results"]:
        e = float(key.split("|")[0])
        r = {}
        ms = {it[3]["results"][key]["m"] for it in items}
        if len(ms) != 1:
            raise SystemExit(f"pool: calibrated m differs across files at {key}: {ms}")
        r["m"] = ms.pop()
        for tag in ("ours", "B3", "B3_pair"):
            nv = na = n = 0
            rs, gs = [], []
            for p, d, j, o, arrs in items:
                sel, acc = arrs[(key, tag)]
                cands, fb = ac.candidates(j["settings"]["snr_offset"])
                rate = np.array([c["rate"] for c in cands], float)
                L = d["losses"][np.arange(sel.size), sel]
                v = acc & (eo.binom_pv(L, int(d["nf"]), e) < eo.ALPHA_TEST)
                nv += int(v.sum()); na += int(acc.sum()); n += sel.size
                rs.append(rate[sel]); gs.append(d["deliv"][np.arange(sel.size), sel] / int(d["nf"]))
            r[tag] = {"states": n, "accepted": na, "violations": nv, "violation_prob_cp95": eo.cp_upper(nv, n),
                      "rate_mean": float(np.concatenate(rs).mean()), "goodput_mean": float(np.concatenate(gs).mean())}
        res[key] = r
    out = {"experiment": "E2-5d pool of B3 (deviation log item 16 (a))", "files": [it[0] for it in items],
           "results": res}
    return eo.clean(out)


def table(o):
    print(f"\n{os.path.basename(o['file'])}  n={o['n_states']} n_f={o['n_f']} cal={o['calib_states']}x{o['n_f_calib']}")
    print(f"  {'eps|Q':12s} {'m':>5s} {'mpair':>5s} | {'policy':8s} {'acc':>5s} {'viol':>4s} {'cp95':>7s} {'rate':>6s} "
          f"{'gdput':>6s}  sI10 sI01 md10")
    for key, r in o["results"].items():
        for tag in ("ours", "B3", "B3_pair"):
            s = r[tag]
            st = s["strata"]
            print(f"  {key:12s} {str(r['m']):>5s} {str(r['m_pair']):>5s} | {tag:8s} {s['accepted']:5d} "
                  f"{s['violations']:4d} {s['violation_prob_cp95']:7.4f} {s['rate_mean']:6.3f} {s['goodput_mean']:6.3f}"
                  f"  {st['sumI_q10']['violations']:4d} {st['sumI_q01']['violations']:4d} {st['mind2_q10']['violations']:4d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pool", default=None, help="also pool all listed files into this json")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--pool_only", action="store_true",
                    help="per-file jsons exist: recompute, require equality with them, write only the pool")
    a = ap.parse_args()
    import alloc_common as ac
    import e2_baselines as eb
    import e2_condrel as cr
    import e2_oracle as eo
    mods = (ac, eo, eb, cr)
    items = []
    for f in a.files:
        p, d, j = load(f)
        outp = p + "_b3.json"
        if os.path.exists(outp) and not a.dry and not a.pool_only:
            raise SystemExit(f"{outp} exists; not overwritten")
        o, arrs = analyse(p, d, j, mods)
        table(o)
        if a.pool_only:
            if not os.path.exists(outp) or json.load(open(outp)) != json.loads(json.dumps(o)):
                raise SystemExit(f"--pool_only: {outp} missing or different from the recomputation")
        elif not a.dry:
            with open(outp, "x") as fh:
                json.dump(o, fh, indent=1)
        items.append((p, d, j, o, arrs))
    if a.pool:
        if os.path.exists(a.pool) and not a.dry:
            raise SystemExit(f"{a.pool} exists; not overwritten")
        po = pooled(items, mods, a.pool)
        for key, r in po["results"].items():
            print("POOL", key, "m", r["m"], {t: (r[t]["violations"], r[t]["states"], round(r[t]["rate_mean"], 3))
                                             for t in ("ours", "B3", "B3_pair")})
        if not a.dry:
            with open(a.pool, "x") as fh:
                json.dump(po, fh, indent=1)
