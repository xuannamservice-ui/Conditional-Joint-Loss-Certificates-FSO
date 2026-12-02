"""Fig. 4 (single column): state-level validity in deep fades and the rate each policy pays for it (E2-5c, E2-15, B1/B2).

(a) Fraction of states whose selected configuration violates the target (oracle loss probability significantly above
    eps), per fade stratum, at the confirmatory cell of E2-5c/E2-15 (law given by argv, default GG-port; -5 dB, tau_c =
    2.5 ms, eps = 1e-3, Q = 10): all states, lowest 10% and 1% of the summed pilot power, lowest 10% of min_n delta-hat^2.
    Bars: two-sided 95% Clopper-Pearson; zero counts drawn at the one-sided 95% upper limit (caret).
(b) Same cell, both laws: violating-state fraction over all states against the mean number of streams carried.
Data: results/e2/e2_oracle_m5_{gg,wo}_tc2.5_baselines.json (all policies incl. B1/B2, per-stratum counts and rates).
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
EPS, Q = sys.argv[1] if len(sys.argv) > 1 else "0.001", "10"
LAW_A = sys.argv[2] if len(sys.argv) > 2 else "gg"
STEM = sys.argv[3] if len(sys.argv) > 3 else "e2_oracle_m5_{law}_tc2.5"
OUTNAME = sys.argv[4] if len(sys.argv) > 4 else "fig_strata.png"
POLS = ["ours", "plugin", "conformal", "B1", "B2", "oracle_cp"]
STRATA = [("all", "all"), ("sumI_q10", "$\\Sigma I$ 10%"), ("sumI_q01", "$\\Sigma I$ 1%"),
          ("mind2_q10", "$\\hat\\delta^2$ 10%")]


def load(law):
    return json.load(open(os.path.join(fs.E2, STEM.format(law=law) + "_baselines.json")))


B = {law: load(law) for law in ("gg", "wo")}
fig, (axa, axb) = plt.subplots(1, 2, figsize=(fs.COL1, 2.4), gridspec_kw=dict(width_ratios=[1.35, 1.0]))
fig.subplots_adjust(left=0.115, right=0.985, bottom=0.17, top=0.835, wspace=0.36)

# (a) violations by stratum
res = B[LAW_A]["results"][f"{EPS}|Q={Q}"]
W = 0.78; off = np.linspace(-W / 2, W / 2, len(POLS))
for j, p in enumerate(POLS):
    for i, (sk, _) in enumerate(STRATA):
        st = res[p]["strata"][sk]
        n, v = st["n"], st["violations"]
        sty = fs.mstyle(p, LAW_A, ms=3.4 if p != "oracle_cp" else 4.6)
        x = i + off[j]
        if v > 0:
            lo, hi = st["violation_cp95_two_sided"]
            f = v / n
            axa.errorbar(x, f, yerr=[[f - lo], [hi - f]], fmt=sty.pop("marker"), elinewidth=0.7, **sty, zorder=3)
        else:
            axa.plot(x, st["violation_cp95_upper"], ls="", marker=7, ms=3.6, color=sty["color"], mfc=sty["mfc"],
                     mec=sty["color"], mew=0.8, zorder=3)
        print(f"{LAW_A} {p:9s} {sk:9s} {v}/{n}")
for i in range(1, len(STRATA)):
    axa.axvline(i - 0.5, color=fs.GRID, lw=0.6, zorder=0)
axa.set_xticks(range(len(STRATA)))
ns = [res["ours"]["strata"][sk]["n"] for sk, _ in STRATA]
axa.set_xticklabels([f"{lab}\n({n})" for (_, lab), n in zip(STRATA, ns)], fontsize=7, linespacing=1.0)
axa.tick_params(axis="x", length=0, pad=2)
axa.grid(axis="x", visible=False)
axa.set_xlim(-0.55, len(STRATA) - 0.45)
axa.set_ylim(0, 1.02)
axa.set_ylabel("Fraction of violating states")
axa.text(0.02, 0.86, fs.LAW_NAME[LAW_A], transform=axa.transAxes, fontsize=7, color=fs.MUTED, ha="left", va="top")
fs.panel(axa, "a", x=0.0, y=1.01, ha="left")

# (b) rate vs violation, both laws
for law in ("gg", "wo"):
    r = B[law]["results"][f"{EPS}|Q={Q}"]
    for p in POLS:
        st = r[p]["strata"]["all"]
        n, v = st["n"], st["violations"]
        sty = fs.mstyle(p, law, ms=(3.6 if p != "oracle_cp" else 5.0) + (1.8 if law == "wo" else 0))
        mk = sty.pop("marker")
        zo = 4 if law == "gg" else 3
        if v > 0:
            lo, hi = st["violation_cp95_two_sided"]; f = v / n
            axb.errorbar(r[p]["rate_mean"], f, yerr=[[f - lo], [hi - f]], fmt=mk, elinewidth=0.7, **sty, zorder=zo)
        else:
            axb.plot(r[p]["rate_mean"], 0.0, ls="", marker=mk, **sty, zorder=zo, clip_on=False)
        print(f"{law} {p:9s} rate {r[p]['rate_mean']:.3f} viol {v}/{n}")
axb.set_xlim(0.6, 7.4); axb.set_xticks([1, 3, 5, 7])
ymax = max(B[l]["results"][f"{EPS}|Q={Q}"][p]["strata"]["all"]["violation_cp95_two_sided"][1] for l in B for p in POLS)
axb.set_ylim(-0.004, max(0.05, 1.1 * ymax))
axb.set_xlabel("Mean streams carried")
axb.set_ylabel("Fraction of violating states (all)")
axb.text(0.03, 0.97, "filled: GG-port\nopen: WO", transform=axb.transAxes, fontsize=7, color=fs.MUTED, ha="left", va="top")
fs.panel(axb, "b", x=0.0, y=1.01, ha="left")

h = [Line2D([], [], ls="", **fs.mstyle(p, "gg", ms=3.6 if p != "oracle_cp" else 5.0), label=fs.SHORT[p]) for p in POLS]
h.append(Line2D([], [], ls="", marker=7, ms=3.6, color=fs.MUTED, label="0 violations: 95% UL"))
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=0.5, handletextpad=0.15,
           labelspacing=0.25)
fs.save(fig, OUTNAME)
