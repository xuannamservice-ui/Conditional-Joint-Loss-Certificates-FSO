"""E2-4n (preregistration_E2.md, deviation log item 12): tests of the NACK fallback rule on e2_delay.py --nack_fallback
outputs (read-only).

Per run file and setting (cfg|set|tau|sigma_e), eps:
  (a) all certified slots of pac_nack: the E2-4 validity test, per chain D_c = losses - sum of certificates on the
      certified slots, z = mean(D) / (sd(D) / sqrt(chains)), one-sided p = 1 - Phi(z), reject at 5%
      (same code as the E2-4 analysis, scratch_digest/an_delay.py);
  (b) certified slots of pac_nack in the first tau slots after the end of a fallback period (subgroup 'post'): the
      same per-chain test on the subgroup arrays; secondary (as the E2-4 conditional checks): exact binomial
      P(Bin(N, mean certificate) >= losses), reported, not the preregistered test.
  price: fraction of slots in fallback; certified fraction of pac_nack vs pac (same run, same slots) and the change.
  also: the old afterloss subgroup of pac (the failing E2-4 test) and pac_nack's afterloss subgroup (d = 1, empty for
  tau >= 2); the pac arrays compared with a reference E2-4 file (--ref, same seed): bitwise equality expected.
Criterion (item 12): (a) and (b) not rejected at 5% (eps = 1e-2 is the failing cell; eps = 1e-3 also reported).
Usage: python3 e2_4n_analyse.py --out <json> [--ref <E2-4 stem>] <run stem> ...
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy import stats


def chain_test(n, L, B):
    N = float(n.sum())
    row = {"certified": N, "losses": float(L.sum()), "sum_cert": float(B.sum()),
           "mean_cert": float(B.sum() / N) if N else None, "realized": float(L.sum() / N) if N else None}
    if N > 0:
        D = L - B
        sd = D.std(ddof=1)
        z = float(D.mean() / (sd / math.sqrt(D.size))) if sd > 0 else None
        p = float(stats.norm.sf(z)) if z is not None else (0.0 if D.mean() > 0 else 1.0)
        row.update({"z": z, "p_one_sided": p, "reject_5pct": bool(p < 0.05)})
    else:
        row.update({"z": None, "p_one_sided": None, "reject_5pct": None})
    return row


def binom(row):
    N, L, B = row["certified"], row["losses"], row["sum_cert"]
    if N < 1:
        return None
    return float(stats.binom.sf(L - 1, int(round(N)), B / N)) if L > 0 else 1.0


def main(a):
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists (never overwritten)")
    res = {"files": {}, "criterion": {"all_pass": True, "rows": []}}
    ref = np.load(a.ref + ".npz") if a.ref else None
    for st in a.stems:
        d = np.load(st + ".npz")
        meta = json.load(open(st + ".json"))
        eps = [str(e) for e in meta["eps"]]
        slots = meta["chains"] * meta["eval_slots_per_chain"]
        bases = sorted({"|".join(k.split("|")[:4]) for k in d.files if "|pac_nack|chain|" in k})
        fr = {"seed": meta["seed"], "chains": meta["chains"], "slots_per_setting": slots,
              "check_max_abs_diff": meta["check_vs_pac_certificate"]["max_abs_diff"],
              "afterloss_mask_mismatch": meta["e2_4n_nack"]["afterloss_mask_mismatch"], "settings": {}}
        if ref is not None:
            keys = [k for k in d.files if k.split("|")[4:5] == ["pac"] or "|pac|sub_" in k]
            eq = [k for k in keys if k in ref.files and np.array_equal(d[k], ref[k])]
            fr["pac_arrays_vs_ref"] = {"ref": a.ref, "compared": len(keys), "bitwise_equal": len(eq),
                                       "missing_in_ref": [k for k in keys if k not in ref.files][:5]}
        for b in bases:
            nb = meta["e2_4n_nack"]["subgroups"]
            fbs = nb[f"{b}|fallback_pac"]["slots"]
            for e in eps:
                g = lambda meth, q: d[f"{b}|{meth}|chain|{q}{e}"].astype(float)
                s = lambda meth, sub, q: d[f"{b}|{meth}|sub_{sub}|{q}{e}"].astype(float)
                ra = chain_test(g("pac_nack", "n"), g("pac_nack", "loss"), g("pac_nack", "sumB"))
                rp = chain_test(g("pac", "n"), g("pac", "loss"), g("pac", "sumB"))
                rb = chain_test(s("pac_nack", "post", "n"), s("pac_nack", "post", "loss"), s("pac_nack", "post", "sumB"))
                rb["p_binom_secondary"] = binom(rb)
                rb["slots_in_group"] = nb[f"{b}|post"]["slots"]
                rb["losses_in_group_all_slots"] = nb[f"{b}|post"]["losses"]
                rold = chain_test(s("pac", "afterloss", "n"), s("pac", "afterloss", "loss"), s("pac", "afterloss", "sumB"))
                rold["p_binom"] = binom(rold)
                rna = chain_test(s("pac_nack", "afterloss", "n"), s("pac_nack", "afterloss", "loss"),
                                 s("pac_nack", "afterloss", "sumB"))
                # stored under pac_nack|sub_fallback_pac, values of pac (no rule) on the fallback slots
                rfb = chain_test(s("pac_nack", "fallback_pac", "n"), s("pac_nack", "fallback_pac", "loss"),
                                 s("pac_nack", "fallback_pac", "sumB"))
                row = {"a_all_certified_pac_nack": ra, "b_post_fallback_pac_nack": rb,
                       "pac_without_rule": rp, "pac_afterloss_old_test": rold, "pac_nack_afterloss": rna,
                       "pac_on_fallback_slots": rfb,
                       "fallback_slot_fraction": fbs / slots, "fallback_slots": fbs,
                       "cert_frac_pac": rp["certified"] / slots, "cert_frac_pac_nack": ra["certified"] / slots,
                       "cert_frac_change": (ra["certified"] - rp["certified"]) / slots,
                       "cert_frac_relative_change": (ra["certified"] - rp["certified"]) / max(rp["certified"], 1.0)}
                fr["settings"][f"{b}|{e}"] = row
                ok = not ra["reject_5pct"] and not rb["reject_5pct"]
                res["criterion"]["rows"].append({"file": os.path.basename(st), "setting": f"{b}|{e}",
                                                 "a_reject": ra["reject_5pct"], "b_reject": rb["reject_5pct"],
                                                 "b_certified": rb["certified"], "pass": ok})
                if e == "0.01" and not ok:
                    res["criterion"]["all_pass"] = False
        res["files"][st] = fr
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for st, fr in res["files"].items():
        print("==", os.path.basename(st), "seed", fr["seed"], "mask mismatch", fr["afterloss_mask_mismatch"],
              "ref", fr.get("pac_arrays_vs_ref", {}).get("bitwise_equal"), "/",
              fr.get("pac_arrays_vs_ref", {}).get("compared"))
        for k, r in fr["settings"].items():
            A, Bp, O = r["a_all_certified_pac_nack"], r["b_post_fallback_pac_nack"], r["pac_afterloss_old_test"]
            fz = lambda x: float("nan") if x is None else x
            print(f"  {k:32s} (a) {A['certified']:.0f} cert {A['losses']:.0f} loss sumB {A['sum_cert']:.3g} "
                  f"z {fz(A['z']):.2f} {'REJ' if A['reject_5pct'] else 'ok'} | (b) {Bp['certified']:.0f} cert "
                  f"{Bp['losses']:.0f} loss meanB {fz(Bp['mean_cert']):.2e} z {fz(Bp['z']):.2f} "
                  f"{'REJ' if Bp['reject_5pct'] else 'ok'} pbin {fz(Bp['p_binom_secondary']):.3g} | old afterloss "
                  f"{O['certified']:.0f}/{O['losses']:.0f} pbin {fz(O['p_binom']):.2g} | fallback "
                  f"{r['fallback_slot_fraction']:.2e} cert {r['cert_frac_pac']:.5f}->{r['cert_frac_pac_nack']:.5f}")
    print("criterion all pass (eps 1e-2):", res["criterion"]["all_pass"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="E2-4 stem of the same seed (pac arrays compared bitwise)")
    ap.add_argument("stems", nargs="+")
    main(ap.parse_args())
