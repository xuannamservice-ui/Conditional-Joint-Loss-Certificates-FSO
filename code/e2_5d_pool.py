"""E2-5d (preregistration_E2.md, deviation log item 13): pool the 2000 E2-5 states with the 3000 extra states of the
same (tau_c = 10 ms, 0 dB, law) and recompute the state-level violation test and its Clopper-Pearson bound.

Inputs: one law at a time, the E2-5 file and the four new files (seeds 12541-12544 GG / 12545-12548 WO, 750 states
each), all written by e2_oracle.py with identical settings except --seed/--states/--out. Read-only.
Per file, eps, Q and stored policy (ours, ours_k1, plugin, conformal, maxrate, oracle_cp): the violation of a state
is recomputed exactly as e2_oracle.policy_stats does it, from the stored selection (sel, acc) and the stored oracle
loss counts: accepted and P(Bin(n_f, eps) >= L(u_sel)) < 0.01 (e2_oracle.ALPHA_TEST); it must equal the stored
'viol' array. Pooled: violations / states and the one-sided 95% Clopper-Pearson upper limit (e2_oracle.cp_upper).
Checks: settings identical apart from seed/states; conformal lambda of every (eps, Q) identical across files (same
calibration states, seed 12502); main states of different files distinct; the selection of 'ours' re-derived from the
stored certificates (e2_oracle.select) equals the stored one.
Criterion (item 13): 'ours', Q = 1, eps = 1e-3: pooled CP95 upper limit <= 1e-3.
Usage: python3 e2_5d_pool.py --law gg --out <json> <E2-5 prefix> <new prefix> ...
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import alloc_common as ac
import e2_oracle as eo

POL = eo.POLICIES


def load(prefix):
    p = prefix[:-4] if prefix.endswith(".npz") else prefix
    return p, np.load(p + ".npz"), json.load(open(p + ".json"))


def main(a):
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists (never overwritten)")
    files = [load(p) for p in a.prefixes]
    cands, fb = ac.candidates(0.0)
    ref = dict(files[0][2]["settings"])
    checks = {"settings_equal_except_seed_states": True, "lambda_equal": True, "viol_recomputed_equal": True,
              "ours_selection_rederived_equal": True, "states_distinct": True, "messages": []}
    for p, d, j in files[1:]:
        s = dict(j["settings"])
        for k in set(ref) | set(s):
            if k in ("seed", "states"):
                continue
            if ref.get(k) != s.get(k):
                checks["settings_equal_except_seed_states"] = False
                checks["messages"].append(f"{os.path.basename(p)}: setting {k} {s.get(k)} != {ref.get(k)}")
        if j["conformal_lambda"] != files[0][2]["conformal_lambda"]:
            checks["lambda_equal"] = False
            checks["messages"].append(f"{os.path.basename(p)}: conformal lambda differs")
        if j["pac_table"] != files[0][2]["pac_table"]:
            checks["messages"].append(f"{os.path.basename(p)}: table {j['pac_table']} != {files[0][2]['pac_table']}")
    seeds = [j["settings"]["seed"] for _, _, j in files]
    if len(set(seeds)) != len(seeds):
        checks["states_distinct"] = False
    zs = np.concatenate([d["z"] for _, d, _ in files])
    if np.unique(np.round(zs, 12), axis=0).shape[0] != zs.shape[0]:
        checks["states_distinct"] = False
    eps_list = [float(e) for e in files[0][2]["eps"]]
    Qs = [float(q) for q in files[0][2]["Q"]]
    per_file, pooled = {}, {}
    for p, d, j in files:
        nf = int(d["nf"])
        L = d["losses"]
        n = L.shape[0]
        ar = np.arange(n)
        pf = {"states": n, "seed": j["settings"]["seed"]}
        for e in eps_list:
            for Q in Qs:
                for name in POL:
                    key = f"{e}|{name}|Q={Q:g}"
                    sel, acc, viol = d[key + "|sel"].astype(int), d[key + "|acc"], d[key + "|viol"]
                    pv = eo.binom_pv(L[ar, sel], nf, e)
                    vre = acc & (pv < eo.ALPHA_TEST)
                    if not np.array_equal(vre, viol):
                        checks["viol_recomputed_equal"] = False
                        checks["messages"].append(f"{os.path.basename(p)} {key}: recomputed viol differs")
                    if name == "ours":
                        s2, a2 = eo.select(d["cert"], e, Q, cands, fb)
                        if not (np.array_equal(s2, sel) and np.array_equal(a2, acc)):
                            checks["ours_selection_rederived_equal"] = False
                            checks["messages"].append(f"{os.path.basename(p)} {key}: ours selection differs")
                    k2 = f"eps={e:g}|Q={Q:g}|{name}"
                    pf[k2] = {"violations": int(vre.sum()), "accepted": int(acc.sum()),
                              "rate_sum": float(np.array([c["rate"] for c in cands])[sel].sum()),
                              "p_oracle_max_accepted": float((L[ar, sel] / nf)[acc].max()) if acc.any() else None}
                    P = pooled.setdefault(k2, {"violations": 0, "states": 0, "accepted": 0, "rate_sum": 0.0,
                                               "p_oracle_max_accepted": 0.0})
                    P["violations"] += pf[k2]["violations"]
                    P["states"] += n
                    P["accepted"] += pf[k2]["accepted"]
                    P["rate_sum"] += pf[k2]["rate_sum"]
                    if pf[k2]["p_oracle_max_accepted"] is not None:
                        P["p_oracle_max_accepted"] = max(P["p_oracle_max_accepted"], pf[k2]["p_oracle_max_accepted"])
                    pf[k2]["violation_prob_cp95"] = eo.cp_upper(pf[k2]["violations"], n)
        per_file[os.path.basename(p)] = pf
    for k2, P in pooled.items():
        P["violation_prob_cp95"] = eo.cp_upper(P["violations"], P["states"])
        P["rate_mean"] = P.pop("rate_sum") / P["states"]
    # the new states only (all files but the first)
    new = {}
    for k2 in pooled:
        v = sum(per_file[os.path.basename(p)][k2]["violations"] for p, _, _ in files[1:])
        ns = sum(d_["losses"].shape[0] for _, d_, _ in files[1:])
        new[k2] = {"violations": v, "states": ns, "violation_prob_cp95": eo.cp_upper(v, ns)}
    crit_key = "eps=0.001|Q=1|ours"
    crit = {"key": crit_key, "violations": pooled[crit_key]["violations"], "states": pooled[crit_key]["states"],
            "cp95": pooled[crit_key]["violation_prob_cp95"], "limit": 1e-3,
            "pass": bool(pooled[crit_key]["violation_prob_cp95"] <= 1e-3)}
    out = {"experiment": "E2-5d pooled state-level check (preregistration_E2.md item 13)", "law": a.law,
           "files": [p for p, _, _ in files], "settings_reference": ref, "checks": checks, "criterion": crit,
           "pooled": pooled, "new_states_only": new, "per_file": per_file}
    with open(a.out, "w") as fh:
        json.dump(eo.clean(out), fh, indent=1)
    print("checks:", json.dumps(checks), flush=True)
    print("criterion:", json.dumps(crit), flush=True)
    for e in eps_list:
        for name in POL:
            P = pooled[f"eps={e:g}|Q=1|{name}"]
            N_ = new[f"eps={e:g}|Q=1|{name}"]
            print(f"eps={e:g} Q=1 {name:10s} pooled {P['violations']:4d}/{P['states']} cp95 {P['violation_prob_cp95']:.5f} "
                  f"rate {P['rate_mean']:.4f} | new states {N_['violations']}/{N_['states']}", flush=True)
    for fname, pf in per_file.items():
        print(fname, " ".join(f"{e:g}:{pf[f'eps={e:g}|Q=1|ours']['violations']}" for e in eps_list),
              "plugin", " ".join(str(pf[f'eps={e:g}|Q=1|plugin']['violations']) for e in eps_list), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--law", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("prefixes", nargs="+", help="E2-5 prefix first, then the new prefixes")
    main(ap.parse_args())
