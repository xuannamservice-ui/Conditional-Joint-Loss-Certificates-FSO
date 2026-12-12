"""Fig. (Section VII-A): certified streams against optical span for the WDM designs and the MDM link.

Numbers from Table S15 of the Supplementary Material (design comparison, exploratory) and Table II of the paper
(MDM, WO law, certified allocation at eps = 1e-3, tau_c = 10 and 2.5 ms, 2,000 states each). Fill: filled marker =
no temperature control, open marker = cooled lasers (TEC). Writes fig_pareto.png to $FIGOUT.
"""
import os

import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()

# (label, span nm, certified streams, photodiodes, cooled, colour, marker)
WDM1 = "#D55E00"
WDM2 = "#E69F00"
MDM = "#0072B2"
designs = [
    ("(i) cooled DWDM", 5.6, 8.0, 8, True, WDM1, "s"),
    ("(i$'$) 8 CWDM bands", 140.0, 8.0, 8, False, WDM1, "s"),
]
mdm = {"10 ms": 6.950, "2.5 ms": 5.614}

fig, ax = plt.subplots(figsize=(fs.COL1, 1.95))
ax.axvspan(2.0, 20.0, color=fs.GRID, zorder=0, lw=0)
ax.text(2.3, 5.12, "one 20-nm CWDM band", color=fs.MUTED, fontsize=7, va="bottom")

for lab, x, y, pd, cooled, c, m in designs:
    ax.plot(x, y, m, ms=6, mec=c, mfc="white" if cooled else c, mew=1.2, zorder=3)
# per-port WDM (ii) sits on the same two points, with 88 photodiodes
ax.annotate("(i) cooled DWDM, 8 PDs, TEC\n(ii) + sorter: 88 PDs", (5.6, 8.0), xytext=(2.3, 7.45),
            fontsize=7, color=fs.INK, arrowprops=dict(arrowstyle="-", color=fs.MUTED, lw=0.6))
ax.annotate("(i$'$) 8 CWDM bands,\n8 PDs, no TEC\n(ii) + sorter: 88 PDs", (140.0, 8.0), xytext=(38, 6.55),
            fontsize=7, color=fs.INK, arrowprops=dict(arrowstyle="-", color=fs.MUTED, lw=0.6))

ax.plot([7.0, 7.0], [mdm["2.5 ms"], mdm["10 ms"]], "-", color=MDM, lw=1.0, zorder=2)
for k, v in mdm.items():
    ax.plot(7.0, v, "o", ms=6, mec=MDM, mfc=MDM, zorder=3)
    ax.text(8.3, v, f"{k}: {v:.2f}", fontsize=7, color=fs.INK, va="center")
ax.text(8.3, (mdm["10 ms"] + mdm["2.5 ms"]) / 2, "(iii) MDM, uncooled,\n11 PDs", fontsize=7, color=MDM,
        va="center")

ax.set_xscale("log")
ax.set_xlim(2.0, 300)
ax.set_ylim(5.0, 8.4)
ax.set_xlabel("Optical span (nm)")
ax.set_ylabel(r"Certified streams, $\varepsilon = 10^{-3}$")
ax.grid(True, which="major", color=fs.GRID, lw=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(fs.OUT, "fig_pareto.png"))
print("wrote", os.path.join(fs.OUT, "fig_pareto.png"))
