"""Fig. S (single column): joint-loss bounds against the Monte Carlo MMSE loss (E2-13, GG-port, sigma_R^2 = 2.5).

Ratio bound / MMSE loss for (i) our certificate, (ii) the union bound for MDS sets, (iii) min_n P_n (a bound only for
repetition), (iv) the independence product (an approximation, not a bound), at the 78 points (3 configurations x 9
protected sets x SNR offsets 0, -5, -10 dB) whose MMSE reference has >= 31 events (10^8 draws, E1-1); 2x10^5 new screens.
Colour = configuration (as in Fig. 2), marker = protection type. Below 1 = the quantity underestimates the true loss.
Data: results/e2/e2_13_bounds.json.
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
B = json.load(open(os.path.join(fs.E2, "e2_13_bounds.json")))
CFG = ["T8R8", "T8R11", "T6R11"]
NRM1 = {"T8R8": 1, "T8R9": 2, "T8R10": 3, "T6R8": 3, "T8R11": 4, "T6R11": 6}
LEV = [1, 2, 3, 4, 6]
COLOR = {c: plt.get_cmap("viridis")(0.05 + 0.80 * LEV.index(NRM1[c]) / (len(LEV) - 1)) for c in CFG}
BOUNDS = [("ours", "ours\n(certificate)"), ("union_bound", "union\n(MDS)"), ("min_bound", "$\\min_n P_n$\n(rep. only)"),
          ("indep_approx", "independence\n(approx.)")]


def kind(s):
    return "pair" if s.startswith("(") else ("rep" if "rep" in s else "mds")


KM = {"pair": "o", "rep": "s", "mds": "^"}
fig, ax = plt.subplots(figsize=(fs.COL1, 2.4))
fig.subplots_adjust(left=0.15, right=0.98, bottom=0.17, top=0.86)
rng = np.random.default_rng(0)       # jitter only (visual), fixed for reproducible layout
for i, (b, lab) in enumerate(BOUNDS):
    vals = []
    for k, v in B.items():
        if not v.get("mmse_mc"):
            continue
        cfg, off, s = k.split("|")
        r = v[b] / v["mmse_mc"]
        vals.append(r)
        x = i + (CFG.index(cfg) - 1) * 0.22 + rng.uniform(-0.06, 0.06)
        ax.plot(x, r, ls="", marker=KM[kind(s)], ms=3.0, color=COLOR[cfg], mec=COLOR[cfg],
                mfc=COLOR[cfg] if kind(s) != "mds" else "white", mew=0.7, alpha=0.9)
    vals = np.array(vals)
    print(f"{b}: n {len(vals)} min {vals.min():.3g} median {np.median(vals):.3g} max {vals.max():.3g} below1 {(vals < 1).sum()}")
    ax.plot([i - 0.36, i + 0.36], [np.median(vals)] * 2, color=fs.INK, lw=1.2, zorder=4)
ax.axhline(1, color=fs.MUTED, lw=0.8, zorder=0)
ax.set_yscale("log")
ax.set_ylim(3e-18, 1e5)
ax.set_yticks(10.0 ** np.arange(-15, 5, 5))
ax.set_xticks(range(len(BOUNDS))); ax.set_xticklabels([l for _, l in BOUNDS], fontsize=7, linespacing=0.95)
ax.tick_params(axis="x", length=0)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Bound / MMSE loss probability")
ax.text(3.45, 1.6, "true loss", fontsize=7, color=fs.MUTED, ha="right", va="bottom")
h = [Line2D([], [], ls="", marker="o", ms=3.4, color=COLOR[c], label=c) for c in CFG]
h += [Line2D([], [], ls="", marker=KM[k], ms=3.4, color=fs.MUTED, mfc=fs.MUTED if k != "mds" else "white", label=l)
      for k, l in (("pair", "pair"), ("rep", "repetition"), ("mds", "MDS"))]
h.append(Line2D([], [], color=fs.INK, lw=1.2, label="median"))
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0), columnspacing=0.7, handletextpad=0.2,
           labelspacing=0.2)
fs.save(fig, "figS_bounds.png")
