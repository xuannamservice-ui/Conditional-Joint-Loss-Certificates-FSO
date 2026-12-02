"""Fig. S (single column): reliability-guaranteed allocation over time (E2-6), eps = 1e-3, V = 10, Pbar = 0.75.

(a) Mean streams carried per slot at each run point (500 chains x 1000 slots; law, tau_c, SNR offset), per policy.
(b) Loss frequency on certified slots against the mean claim on those slots, every run point; zero-loss points at the
    one-sided 95% upper limit (caret). Above the diagonal = the policy's claims are too small.
Data: results/e2/digest/sum_e2_6.json (from results/e2/e2_6_*_run.json).
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
S = json.load(open(os.path.join(fs.E2, "digest", "sum_e2_6.json")))
RUNS = [("e2_6_gg_tc10_o0_run.json", "10\n0"), ("e2_6_gg_tc2.5_o0_run.json", "2.5\n0"),
        ("e2_6_wo_tc10_o0_run.json", "10\n0"), ("e2_6_wo_tc2.5_o0_run.json", "2.5\n0"),
        ("e2_6_wo_tc10_m5_run.json", "10\n$-5$"), ("e2_6_wo_tc2.5_m5_run.json", "2.5\n$-5$")]
POLS = [("ours", "ours"), ("plugin", "plugin"), ("longterm", "longterm"), ("conformal_selected", "conformal")]
EPS, V, PB = "0.001", "10.0", "0.75"

fig, (axa, axb) = plt.subplots(1, 2, figsize=(fs.COL1, 2.35), gridspec_kw=dict(width_ratios=[1.2, 1.0]))
fig.subplots_adjust(left=0.11, right=0.98, bottom=0.2, top=0.82, wspace=0.42)
off = np.linspace(-0.27, 0.27, len(POLS))
for i, (f, lab) in enumerate(RUNS):
    law = "gg" if "_gg_" in f else "wo"
    for j, (key, pol) in enumerate(POLS):
        r = S[f][f"{key}|{EPS}|{V}|{PB}"]
        st = fs.mstyle(pol, law, ms=3.4)
        axa.plot(i + off[j], r["goodput_streams"], ls="", **st)
        n, L, c = r["certified_slots"], r["losses_certified"], r["mean_claim_on_certified"]
        if L > 0:
            y = L / n; lo, hi = fs.cp(L, n)
            st2 = dict(st); mk = st2.pop("marker")
            axb.errorbar(c, y, yerr=[[y - lo], [hi - y]], fmt=mk, elinewidth=0.6, **st2)
        else:
            axb.plot(c, fs.cp_upper(0, n), ls="", marker=7, ms=3.4, color=st["color"], mfc=st["mfc"], mec=st["color"],
                     mew=0.8)
        print(f"{f[5:-9]:14s} {pol:9s} streams {r['goodput_streams']:.3f} loss {L}/{n} claim {c:.2e} "
              f"p_one_sided {r['D_p_one_sided']:.3f}")
axa.set_xticks(range(len(RUNS))); axa.set_xticklabels([l for _, l in RUNS], fontsize=7, linespacing=0.95)
axa.tick_params(axis="x", length=0); axa.grid(axis="x", visible=False)
for i in range(1, len(RUNS)):
    axa.axvline(i - 0.5, color=fs.GRID, lw=0.5)
axa.set_ylabel("Mean streams carried")
axa.set_ylim(4.5, 7.15)
axa.set_xlabel("$\\tau_c$ (ms) / SNR offset (dB)", fontsize=7, labelpad=1)
axa.text(0.5, 6.4, "GG", fontsize=7, color=fs.MUTED, ha="center")
axa.text(3.5, 6.4, "WO", fontsize=7, color=fs.MUTED, ha="center")
fs.panel(axa, "a", x=0.0, y=1.01, ha="left")
axb.plot([1e-8, 1e-2], [1e-8, 1e-2], color=fs.MUTED, lw=0.7, zorder=0)
axb.set_xscale("log"); axb.set_yscale("log")
axb.set_xlim(1e-7, 3e-3); axb.set_ylim(1e-7, 3e-3)
axb.set_xticks([1e-7, 1e-5, 1e-3]); axb.set_yticks([1e-7, 1e-5, 1e-3])
axb.set_xlabel("Mean claim")
axb.set_ylabel("Loss frequency (certified)")
fs.panel(axb, "b", x=0.0, y=1.01, ha="left")
h = [Line2D([], [], ls="", **fs.mstyle(p, "gg", ms=3.4), label=fs.SHORT[p]) for _, p in POLS]
h += [Line2D([], [], ls="", marker="o", ms=3.4, color=fs.MUTED, mfc="white", label="open: WO"),
      Line2D([], [], ls="", marker=7, ms=3.4, color=fs.MUTED, label="0 losses: 95% UL")]
fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=0.7, handletextpad=0.2,
           labelspacing=0.2)
fs.save(fig, "figS_alloc.png")
