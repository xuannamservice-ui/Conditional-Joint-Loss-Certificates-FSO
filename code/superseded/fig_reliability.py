"""Fig. 3 (single column): reliability of the per-slot claim under delayed observation (E2-4).

Realized loss frequency against the mean claimed value per half-decade bin of the claim, all slots of the E2-4 runs with
lag tau = 1 and sigma_e = 0.01, pooled over T8R11/T6R11 and pair/Q rep. (a) tau_c = 10 ms, (b) tau_c = 2.5 ms.
Ours = stratified PAC certificate (pac); plug-in = Theorem 1 at the delayed geometry with the marginal laws.
Filled = GG-port, open = WO. Bars: 95% Clopper-Pearson; zero-loss bins drawn at their one-sided 95% upper limit (caret).
Data: results/e2/digest/reliab_E2-4.json (rows: file, key cfg|set|tau|sigma_e|method, bin, slots, losses, sum_cert).
Optional argv[1] = method list (default "pac,plugin"); argv[2] = output name.
(The E1 version of this script is kept in old_e1_figs/.)
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
METH = (sys.argv[1] if len(sys.argv) > 1 else "pac,plugin").split(",")
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "fig_reliability.png"
POLKEY = {"pac": "ours", "pac_k1": "ours_k1", "plugin": "plugin"}
TAU, SIGE = "1", "0.01"

rel = json.load(open(os.path.join(fs.E2, "digest", "reliab_E2-4.json")))
pool = defaultdict(lambda: np.zeros(3))
rej = defaultdict(lambda: [0, 0])
for r in rel["rows"]:
    cfg, s, tau, se, m = r["key"].split("|")
    law = "gg" if "_gg_" in r["file"] else "wo"; tc = r["file"].split("tc")[1]
    rej[m][0] += 1; rej[m][1] += int(r["holm_reject"])
    if tau == TAU and se == SIGE and m in METH:
        pool[(m, law, tc, r["bin"][0])] += (r["slots"], r["losses"], r["sum_cert"])
print("bins tested / Holm rejections over all E2-4 bins, by method:", dict(rej))

fig, axs = plt.subplots(1, 2, figsize=(fs.COL1, 2.25), sharey=True)
fig.subplots_adjust(left=0.165, right=0.975, bottom=0.175, top=0.83, wspace=0.08)
LO = 1e-8          # y-axis floor
XLO = 1e-11        # x-axis floor: the lowest WO plug-in bin has a mean claim near 4e-11
for ax, tc, let in zip(axs, ("10", "2.5"), "ab"):
    ax.plot([LO, 1], [LO, 1], color=fs.MUTED, lw=0.7, zorder=0)
    for m in METH:
        for law in ("gg", "wo"):
            ks = sorted(k for k in pool if k[0] == m and k[1] == law and k[2] == tc)
            n, L, B = np.array([pool[k] for k in ks]).T
            x, y = B / n, L / n
            lo, hi = fs.cp(L, n)
            st = fs.mstyle(POLKEY[m], law, ms=3.6)
            mk = st.pop("marker")
            edge = x < XLO                    # claims below the axis: drawn at the left edge with a left caret
            x = np.where(edge, XLO * 1.35, x)
            nz = (L > 0) & ~edge
            ax.errorbar(x[nz], y[nz], yerr=[y[nz] - lo[nz], hi[nz] - y[nz]], fmt=mk, elinewidth=0.7, zorder=3, **st)
            z0 = (L == 0) & ~edge
            ax.plot(x[z0], fs.cp_upper(L[z0], n[z0]), ls="", marker=7, ms=3.6, color=st["color"], mfc=st["mfc"],
                    mec=st["color"], mew=0.8, zorder=3)
            for xe, ye, le, ne in zip(x[edge], y[edge], L[edge], n[edge]):
                yv = ye if le > 0 else float(fs.cp_upper(0, ne))
                ax.plot(xe, yv, ls="", marker=8, ms=4.0, color=st["color"], mfc=st["mfc"], mec=st["color"], mew=0.8,
                        zorder=4, clip_on=False)
            for xi, yi, ni, Li in zip(x, y, n, L):
                print(f"  {m:7s} {law} tc={tc:3s} claim {xi:.2e} slots {int(ni):8d} losses {int(Li):4d} realized {yi:.2e}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(XLO, 1.5); ax.set_ylim(LO, 1)
    ax.set_xticks(10.0 ** np.arange(-10, 1 if let == "b" else -1, 3) if let == "b" else 10.0 ** np.array([-10, -7, -4]))
    ax.set_yticks(10.0 ** np.arange(-8, 1, 2))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.text(0.05, 0.95, f"$\\tau_c = {tc}$ ms", transform=ax.transAxes, ha="left", va="top", fontsize=7)
    fs.panel(ax, let, x=0.0, y=1.01, ha="left")
axs[0].set_ylabel("Realized loss frequency")
fig.text(0.57, 0.03, "Mean claimed loss probability in the bin", ha="center", va="bottom", fontsize=8)
h = [Line2D([], [], ls="", **fs.mstyle(POLKEY[m], "gg", ms=3.6), label=fs.POL[POLKEY[m]][0]) for m in METH]
h += [Line2D([], [], ls="", marker="o", ms=3.6, color=fs.MUTED, label="filled: GG-port"),
      Line2D([], [], ls="", marker="o", ms=3.6, color=fs.MUTED, mfc="white", label="open: WO"),
      Line2D([], [], ls="", marker=7, ms=3.6, color=fs.MUTED, label="0 losses: 95% UL")]
fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), columnspacing=0.6, handletextpad=0.15,
           labelspacing=0.25)
fs.save(fig, OUTNAME)
