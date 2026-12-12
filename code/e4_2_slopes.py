"""E4-2 analysis (preregistration_E4.md, criterion C7): mean-curve slope at the smallest resolved probability with
jackknife SE (e212_slopes, as E2-12 after deviation 11) against 1/2 min{xi2, N_r - M + 1}; slopes at the last three
resolved levels for the monotonicity clause."""
import json
import numpy as np
import e212_slopes as es

E = "~/jsac_paper1/results/e4"
rows = []
for xi in (1, 2, 3, 8):
    out, s = es.load(E, "x", stem=f"e4_2_xi{xi}")
    for key, k in out.items():
        nr, m = (11, 8) if key.startswith("T8R11") else (11, 6)
        law = 0.5 * min(xi, nr - m + 1)
        r = es.slope_deepest(k)
        idx = np.where(k["res"])[0]
        last = [es.slope_at_index(k, i) for i in idx[-3:]]
        last = [None if x is None else float(x[0]) for x in last]
        z = (r["slope"] - law) / r["se"]
        mono = all(v is not None for v in last) and all(abs(last[i + 1] - law) < abs(last[i] - law) for i in range(2))
        rows.append(dict(xi2=xi, key=key, law=law, P=r["P"], snr_dB=r["snr_dB"], slope=r["slope"], se=r["se"], z=z,
                         last3=last, within_2se=abs(z) <= 2, monotone_toward=mono, pass_C7=abs(z) <= 2 or mono))
        print(f"xi2={xi} {key:14s} law {law:.2f} P {r['P']:.1e} slope {r['slope']:.3f}+-{r['se']:.3f} z={z:+.2f} "
              f"last3 {[round(v, 3) if v is not None else None for v in last]} pass {abs(z) <= 2 or mono}")
json.dump(rows, open(E + "/e4_2_analysis.json", "w"), indent=1)
