"""E4-1 summary (preregistration_E4.md): per evaluation file and target, accepted/violating states, streams and
rejected fraction of the two-dimensional allocator (joint), the same 3 candidates on their own statistic
(own_restricted) and the 66-candidate allocator (ours); criterion C6 on the fresh files (one-sided 95% CP limit of the
violating fraction of joint at eps = 1e-3 <= 0.5%)."""
import glob
import json
import os

from scipy import stats

E = os.path.expanduser("~/jsac_paper1/results/e4")
out, lines = {}, []
for f in sorted(glob.glob(E + "/e4_1_*.json")):
    if f.endswith("summary.json"):
        continue
    tag = os.path.basename(f)[5:-5]
    d = json.load(open(f))
    out[tag] = {}
    for e, r in d["results"].items():
        row = {}
        for pol in ("joint", "own_restricted", "ours"):
            s = r["policies"][f"{pol}|Q=0"]
            row[pol] = {k: s[k] for k in ("accepted", "violations", "rate_mean", "rejection_rate")}
        n = d["n_states"]
        v = row["joint"]["violations"]
        row["joint_cp95"] = float(stats.beta.ppf(0.95, v + 1, n - v)) if v < n else 1.0
        row["joint_significant_pairs"] = r["pairs_joint"].get("H0_p_le_value", {}).get("significant_pairs")
        out[tag][e] = row
        j, o, u = row["joint"], row["own_restricted"], row["ours"]
        lines.append(f"{tag:16s} eps={e:6s} joint {j['rate_mean']:.3f} (rej {j['rejection_rate']:.3f}, viol {v}) "
                     f"own {o['rate_mean']:.3f} (rej {o['rejection_rate']:.3f}, viol {o['violations']}) "
                     f"ours66 {u['rate_mean']:.3f} sig_pairs {row['joint_significant_pairs']}")
c6 = {t: out[t]["0.001"]["joint_cp95"] <= 0.005 for t in out if t.startswith("fresh")}
out["C6"] = c6
json.dump(out, open(E + "/e4_1_summary.json", "w"), indent=1)
open(E + "/e4_1_summary.txt", "w").write("\n".join(lines) + f"\nC6 (fresh, CP95 <= 0.5%): {c6}\n")
print("\n".join(lines))
print("C6", c6)
