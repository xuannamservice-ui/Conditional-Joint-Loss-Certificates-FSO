"""E3-2: joint operating point. The C engine (cert_core) decides, with its anytime deadline rule, on the states of an
E2-5 oracle file (export_rt.py export --from_oracle, Q = 0); every decision is scored with the stored oracle loss
counts of that state (n_f continuations), so rate, fallback, decision time and losses come from the same run.

Per run file: streams of the used configuration (fallback included, rate of the fallback candidate), delivered
streams (goodput, stored oracle), fraction of rejected slots (fallback), of slots stopped by the deadline, of decisions
whose wall time exceeds 1 ms; loss probability of the used configuration averaged over ALL slots (fallback included)
and over the certified slots; state-level violations (certified and one-sided exact binomial p < 0.01 against eps,
e2_oracle.policy_stats); agreement of the decisions with the Python reference (no deadline).
Usage: python3 e3_oppoint.py --dirs <export dir> ... --runs run_s_dl180.txt run_s_nodl.txt --out <json>
"""
import argparse
import json
import os

import numpy as np

import export_rt as ex


def main(a):
    import alloc_common as ac
    import e2_oracle as eo
    out = {"experiment": "E3-2 joint operating point", "results": {}}
    for d in a.dirs:
        meta = json.load(open(os.path.join(d, "meta.json")))
        orc = meta["from_oracle"]
        st = json.load(open(orc + ".json"))["settings"]
        od = np.load(orc + ".npz")
        L, D, nf = od["losses"], od["deliv"], int(od["nf"])
        cands, fb = ac.candidates(st["snr_offset"])
        rate = np.array([c["rate"] for c in cands], float)
        pw = np.array([c["pw"] for c in cands], float)
        ref = np.load(os.path.join(d, "ref.npz"))
        eps = float(meta["eps"])
        res = {"oracle": orc, "eps": eps, "settings": st}
        for rn in a.runs:
            p = os.path.join(d, rn)
            if not os.path.exists(p):
                continue
            r = ex._read_run(p)
            dec = [ex._decode(int(c), fb) for c in r["code"]]
            sel = np.array([x[0] for x in dec])
            acc = np.array([x[1] for x in dec])
            dl = np.array([x[2] for x in dec])
            s, _ = eo.policy_stats(sel, acc, None, L, D, nf, eps, rate, pw, od["cert"], od["plug"])
            s.pop("selected_counts", None)
            ar = np.arange(sel.size)
            ph = L[ar, sel] / nf
            s.update({"slots": int(sel.size), "fallback_fraction": float(1 - acc.mean()),
                      "deadline_stopped_fraction": float(dl.mean()), "affected_fraction": float(r["affected"].mean()),
                      "wall_us": ex._stats(r["wall"]), "wall_gt_1ms_fraction": float((r["wall"] > 1000).mean()),
                      "loss_prob_all_slots_mean": float(ph.mean()),
                      "loss_prob_certified_mean": float(ph[acc].mean()) if acc.any() else None,
                      "losses_all_slots": int(L[ar, sel].sum()), "draws_all_slots": int(sel.size * nf),
                      "agree_with_reference": float((sel == ref["decision"]).mean())})
            res[rn] = s
            print(f"{os.path.basename(os.path.normpath(d))} {rn}: streams {s['rate_mean']:.3f} goodput {s['goodput_mean']:.3f} "
                  f"fallback {s['fallback_fraction']:.4f} >1ms {s['wall_gt_1ms_fraction']:.4f} p99 {s['wall_us']['p99']:.0f}us "
                  f"viol {s['violations']} loss_all {s['loss_prob_all_slots_mean']:.2e} agree {s['agree_with_reference']:.4f}",
                  flush=True)
        out["results"][os.path.basename(os.path.normpath(d))] = res
    json.dump(eo.clean(out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", default=["run_s_dl180.txt", "run_s_nodl.txt"])
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
