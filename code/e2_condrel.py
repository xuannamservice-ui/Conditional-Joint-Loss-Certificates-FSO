"""E2-15 (preregistration_E2.md, section 4b): conditional reliability of the allocator's selection in bad-channel strata.

Input: one E2-5 oracle file <prefix>.npz written by e2_oracle.py (no new simulation). Per state s the file holds the
observations of slot t - tau (I8 = measured powers of the 8 carriers, d2_M8 = delta_hat^2 of the 8 modes computed from
C_hat, i.e. 1 / [(C_hat^T C_hat)^-1]_nn on the 11 x 8 matrix) and, per (eps, policy, Q), the arrays written by
e2_oracle.policy_stats: sel (selected candidate, the fallback when nothing is accepted), acc (accepted), L (oracle loss
count of the selected candidate in n_f draws), p_oracle = L / n_f, pv_eps (exact one-sided binomial p-value of
H0: p(u_sel) <= eps) and viol = acc & (pv_eps < ALPHA_TEST). The violation test is therefore exactly that of E2-5; this
script recomputes it from L and n_f and stops if the result differs from the stored 'viol'.

Strata (observations available to the allocator; thresholds are quantiles within the file):
  all          every state
  sumI_q10     the ceil(0.10 n) states with the lowest sum_n I_n (8 carriers)
  sumI_q01     the ceil(0.01 n) states with the lowest sum_n I_n
  mind2_q10    the ceil(0.10 n) states with the lowest min_n delta_hat_n^2 over the 8 modes
Per (policy, eps, Q, stratum):
  n, accepted, violating states (accepted and pv_eps < ALPHA_TEST), their fraction with the two-sided 95% Clopper-Pearson
  interval and the one-sided 95% Clopper-Pearson upper limit (the E2-5 convention),
  median and maximum of p_oracle / eps over the violating states,
  pooled loss frequency = sum of L / (n n_f) over the states of the stratum (every slot of the selected configuration
  counts as one transmission, fallback slots included), and the same over the accepted states only.
  (The 'deliv' array of e2_oracle is the number of delivered STREAMS, not of transmissions, so it is not the denominator.)

Output: <prefix>_condrel.json next to the npz, and a compact table on stdout.
Usage: python3 e2_condrel.py <prefix or .npz> --label exploratory|confirmatory
numpy/scipy only (no torch, no GPU).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import numpy as np
from scipy import stats

ALPHA_TEST = 0.01            # per-state test level of E2-5 (e2_oracle.ALPHA_TEST)
CONF = 0.95
POLICIES = ("ours", "ours_k1", "plugin", "conformal", "maxrate", "oracle_cp")
STRATA = (("all", None, None), ("sumI_q10", "sumI", 0.10), ("sumI_q01", "sumI", 0.01), ("mind2_q10", "mind2", 0.10))


def binom_pv(L, n, p0):
    """Exact one-sided p-value of H0: p <= p0 (identical to e2_oracle.binom_pv)."""
    return stats.binom.sf(np.asarray(L) - 1, n, np.clip(p0, 0.0, 1.0))


def cp_upper(k, n, conf=CONF):
    """One-sided Clopper-Pearson upper limit (identical to e2_oracle.cp_upper)."""
    k, n = int(k), int(n)
    if n == 0:
        return 1.0
    return 1.0 if k >= n else float(stats.beta.ppf(conf, k + 1, n - k))


def cp_two_sided(k, n, conf=CONF):
    k, n = int(k), int(n)
    if n == 0:
        return [0.0, 1.0]
    a = 1.0 - conf
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def lowest(x, q):
    """Indices of the ceil(q n) smallest entries (stable order); the quantile threshold of the stratum."""
    k = int(math.ceil(q * x.size - 1e-9))
    idx = np.argsort(x, kind="stable")[:k]
    return idx, float(x[idx].max())


def keys_of(files):
    """(eps string, Q string) pairs present in the file, from the '<eps>|ours|Q=<q>|viol' keys."""
    out = set()
    for k in files:
        m = re.fullmatch(r"([^|]+)\|ours\|Q=([^|]+)\|viol", k)
        if m:
            out.add((m.group(1), m.group(2)))
    return sorted(out, key=lambda t: (-float(t[0]), float(t[1])))


def analyse(path, label):
    prefix = path[:-4] if path.endswith(".npz") else path
    d = np.load(prefix + ".npz")
    meta = {}
    if os.path.exists(prefix + ".json"):
        with open(prefix + ".json") as fh:
            j = json.load(fh)
        meta = {"settings": j.get("settings"), "alpha_test": j.get("alpha_test"), "pac_table": j.get("pac_table")}
        if j.get("alpha_test") is not None and abs(float(j["alpha_test"]) - ALPHA_TEST) > 0:
            raise SystemExit(f"alpha_test of the run is {j['alpha_test']}, this script uses {ALPHA_TEST}")
    nf = int(d["nf"])
    I8, d2 = d["I8"], d["d2_M8"]
    n = I8.shape[0]
    sumI = I8.sum(1)
    mind2 = d2.min(1)
    stat = {"sumI": sumI, "mind2": mind2}
    strata = {}
    for name, var, q in STRATA:
        if var is None:
            strata[name] = {"idx": np.arange(n), "threshold": None}
        else:
            idx, thr = lowest(stat[var], q)
            strata[name] = {"idx": idx, "threshold": thr}
    out = {"experiment": "E2-15 conditional reliability (e2_condrel.py)", "label": label, "file": prefix + ".npz",
           "n_states": n, "n_f": nf, "alpha_test": ALPHA_TEST, "cp_confidence": CONF, "run_meta": meta,
           "strata": {k: {"n": int(v["idx"].size), "threshold_max_in_stratum": v["threshold"],
                          "definition": dict(all="every state", sumI_q10="lowest 10% of sum_n I_n (8 carriers)",
                                             sumI_q01="lowest 1% of sum_n I_n (8 carriers)",
                                             mind2_q10="lowest 10% of min_n delta_hat_n^2 (8 modes, from C_hat)")[k]}
                      for k, v in strata.items()},
           "overlap_sumI_q10_mind2_q10": int(np.intersect1d(strata["sumI_q10"]["idx"], strata["mind2_q10"]["idx"]).size),
           "results": {}}
    pairs = keys_of(d.files)
    for es, qs in pairs:
        eps = float(es)
        for pol in POLICIES:
            base = f"{es}|{pol}|Q={qs}|"
            if base + "viol" not in d.files:
                continue
            acc, L, viol, ph = d[base + "acc"].astype(bool), d[base + "L"], d[base + "viol"].astype(bool), d[base + "p_oracle"]
            mine = acc & (binom_pv(L, nf, eps) < ALPHA_TEST)
            if not np.array_equal(mine, viol):
                raise SystemExit(f"recomputed violations differ from the stored ones: {base}")
            if not np.array_equal(ph, L / nf):
                raise SystemExit(f"p_oracle != L / n_f: {base}")
            res = {}
            for sname, s in strata.items():
                ix = s["idx"]
                k, m, a_ = int(viol[ix].sum()), int(ix.size), int(acc[ix].sum())
                r = ph[ix][viol[ix]] / eps
                res[sname] = {
                    "n": m, "accepted": a_, "violations": k, "violation_frac": k / m if m else None,
                    "violation_cp95_two_sided": cp_two_sided(k, m), "violation_cp95_upper": cp_upper(k, m),
                    "violation_cp95_upper_given_accepted": cp_upper(k, a_),
                    "ratio_p_over_eps_violators_median": float(np.median(r)) if k else None,
                    "ratio_p_over_eps_violators_max": float(r.max()) if k else None,
                    "losses": int(L[ix].sum()), "pooled_loss_freq": float(L[ix].sum() / (m * nf)) if m else None,
                    "pooled_loss_freq_accepted": float(L[ix][acc[ix]].sum() / (a_ * nf)) if a_ else None,
                    "pooled_loss_freq_over_eps": float(L[ix].sum() / (m * nf) / eps) if m else None}
            out["results"][f"{es}|{pol}|Q={qs}"] = res
    with open(prefix + "_condrel.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def table(out):
    print(f"\n{os.path.basename(out['file'])}  [{out['label']}]  n={out['n_states']} n_f={out['n_f']}  strata: "
          + ", ".join(f"{k} n={v['n']}" for k, v in out["strata"].items())
          + f"; overlap(sumI_q10, mind2_q10)={out['overlap_sumI_q10_mind2_q10']}")
    print(f"{'eps|policy|Q':26s} " + " ".join(f"{s:>30s}" for s, _, _ in STRATA))
    print(f"{'':26s} " + " ".join(f"{'viol/n(acc) cp95u medR maxR pool/eps':>30s}" for _ in STRATA))
    for key, res in out["results"].items():
        cells = []
        for s, _, _ in STRATA:
            r = res[s]
            med = f"{r['ratio_p_over_eps_violators_median']:.2g}" if r["violations"] else "-"
            mx = f"{r['ratio_p_over_eps_violators_max']:.2g}" if r["violations"] else "-"
            cells.append(f"{r['violations']:3d}/{r['n']:<4d}({r['accepted']:4d}) {r['violation_cp95_upper']:.3f} "
                         f"{med:>4s} {mx:>4s} {r['pooled_loss_freq_over_eps']:.2g}")
        print(f"{key:26s} " + " ".join(f"{c:>30s}" for c in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help="oracle prefixes or .npz files of e2_oracle.py")
    ap.add_argument("--label", required=True, choices=("exploratory", "confirmatory"),
                    help="exploratory: data seen before E2-15 was written (preregistration section 4b)")
    a = ap.parse_args()
    for f in a.files:
        table(analyse(f, a.label))
