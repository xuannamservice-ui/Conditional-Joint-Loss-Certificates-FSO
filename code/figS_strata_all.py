"""Fig. S (double column): violating-state fraction per fade stratum for every E2-5 state file (E2-15 + B1/B2).

One panel per file (law, tau_c, SNR offset, eps; Q = 10, sigma_R^2 = 2.5 unless noted), x = stratum (all states;
lowest 10% / 1% of the summed pilot power; lowest 10% of min_n delta-hat^2), one marker per policy; bars two-sided 95%
Clopper-Pearson; zero counts drawn at the one-sided 95% upper limit (caret). C = confirmatory file, X = exploratory.
Data: results/e2/e2_oracle_*_baselines.json.
"""
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
Q = "10"
POLS = ["ours", "plugin", "conformal", "B1", "B2", "maxrate", "oracle_cp"]
STRATA = ["all", "sumI_q10", "sumI_q01", "mind2_q10"]
SLAB = ["all", "$\\Sigma I$ 10%", "$\\Sigma I$ 1%", "$\\hat\\delta^2$ 10%"]
FILES = ["gg_tc10", "wo_tc10", "gg_tc2.5", "wo_tc2.5", "m5_gg_tc10", "m5_wo_tc10", "m5_gg_tc2.5", "m5_wo_tc2.5",
         "eps4_gg_tc10", "eps4_wo_tc10", "s1_gg_tc10", "s1_gg_tc2.5"]
panels = []
for f in FILES:
    p = os.path.join(fs.E2, f"e2_oracle_{f}_baselines.json")
    if not os.path.exists(p):
        continue
    b = json.load(open(p))
    eps = "0.0001" if f.startswith("eps4") else "0.001"
    panels.append((f, b, eps))
nc = 4
nr = int(np.ceil(len(panels) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(fs.COL2, 1.6 * nr + 0.35), sharey=True)
fig.subplots_adjust(left=0.065, right=0.995, bottom=0.07, top=0.915, wspace=0.08, hspace=0.75)
axs = np.atleast_2d(axs)
off = np.linspace(-0.36, 0.36, len(POLS))
for ax, (f, b, eps) in zip(axs.flat, panels):
    st = b["run_settings"]
    res = b["results"][f"{eps}|Q={Q}"]
    for j, p in enumerate(POLS):
        for i, sk in enumerate(STRATA):
            s = res[p]["strata"][sk]
            sty = fs.mstyle(p, "gg", ms=2.6 if p != "oracle_cp" else 3.4)
            mk = sty.pop("marker")
            if s["violations"] > 0:
                lo, hi = s["violation_cp95_two_sided"]; v = s["violations"] / s["n"]
                ax.errorbar(i + off[j], v, yerr=[[v - lo], [hi - v]], fmt=mk, elinewidth=0.6, **sty)
            else:
                ax.plot(i + off[j], s["violation_cp95_upper"], ls="", marker=7, ms=2.8, color=sty["color"], mew=0.6)
    for i in range(1, 4):
        ax.axvline(i - 0.5, color=fs.GRID, lw=0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(SLAB, fontsize=7, linespacing=0.9)
    ax.tick_params(axis="x", length=0, pad=1); ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, 1.02)
    lab = "C" if b["label"].startswith("confirm") else "X"
    law = "GG" if st["law"] == "gg" else "WO"
    e = {"0.001": "10^{-3}", "0.0001": "10^{-4}"}[eps]
    s2 = "" if st["s2"] == 2.5 else f", $\\sigma_R^2{{=}}{st['s2']:g}$"
    ax.set_title(f"{law}, {st['tau_c']:g} ms, ${st['snr_offset']:g}$ dB, $\\varepsilon{{=}}{e}${s2}\n({lab}, {st['states']} states)",
                 fontsize=7, pad=2, linespacing=1.0)
for ax in axs.flat[len(panels):]:
    ax.axis("off")
for r in range(nr):
    axs[r, 0].set_ylabel("violating fraction", fontsize=7)
h = [Line2D([], [], ls="", **fs.mstyle(p, "gg", ms=3.4), label=fs.SHORT[p]) for p in POLS]
h.append(Line2D([], [], ls="", marker=7, ms=3.4, color=fs.MUTED, label="0 violations: 95% UL"))
fig.legend(handles=h, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.005), columnspacing=0.8, handletextpad=0.2)
fs.save(fig, "figS_strata_all.png")
