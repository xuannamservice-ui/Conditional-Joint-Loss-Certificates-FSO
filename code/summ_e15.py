"""Summary of E1-5: decision agreement with the reference; wall-clock and thread-CPU time per slot on one core."""
import glob, json, os
import numpy as np
R = os.path.expanduser("~/jsac_paper1/results")
out = {}
for d in sorted(glob.glob(f"{R}/e15*_tc*_eps*")):
    if not os.path.isdir(d):
        continue
    ref = np.load(f"{d}/ref.npz"); meta = json.load(open(f"{d}/meta.json"))
    for tag, fn in (("full", "rt_decisions.txt"), ("deadline180", "rt_decisions_deadline.txt")):
        if not os.path.exists(f"{d}/{fn}"):
            continue
        x = np.loadtxt(f"{d}/{fn}")
        dec = x[:, 0].astype(int); to = dec <= -100000; rej = dec < 0
        idx = np.where(to, -1 - (dec + 100000), np.where(rej, -1 - dec, dec))
        row = {"slots": int(len(x)), "agree": float((idx == ref["decision"]).mean()), "deadline_stops": int(to.sum()),
               "rejection": float(rej.mean()), "rejection_ref": float(ref["rejected"].mean()),
               "calls_median": float(np.median(x[:, 1])), "calls_max": int(x[:, 1].max()),
               "nodes_mean": float(x[:, 2].mean()), "n_cand": meta["n_cand"]}
        for j, nm in ((3, "wall"), (4, "cpu")):
            if x.shape[1] > j:
                t = x[:, j]
                row[nm] = {"median": float(np.median(t)), "p99": float(np.percentile(t, 99)),
                           "p999": float(np.percentile(t, 99.9)), "max": float(t.max()), "mean": float(t.mean()),
                           "frac_over_200": float((t > 200).mean())}
        out[f"{os.path.basename(d)}|{tag}"] = row
json.dump(out, open(f"{R}/e15_summary.json", "w"), indent=1)
for k, v in out.items():
    print(k, "agree", v["agree"], "rej", round(v["rejection"], 5), "stops", v["deadline_stops"],
          "wall med/p999/max", [round(v["wall"][q], 1) for q in ("median", "p999", "max")],
          "cpu med/p999/max", [round(v["cpu"][q], 1) for q in ("median", "p999", "max")] if "cpu" in v else None)
