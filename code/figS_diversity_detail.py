"""Fig. S (double column): E2-12 in full, every configuration, both laws, both protected sets.

Top row: MMSE joint-loss probability vs effective SNR (mean over 10 subset-simulation repetitions, +-1.96 SE band;
thin grey lines: the individual repetitions of the GG-port curves). Bottom row: local slope of the mean curve (5-dB
window, jackknife +-1 SE) vs loss probability; dotted line = (1/2) min{alpha, N_r - M + 1}.
Pair (-1,+1) solid, repetition on (+-1,+-2) dashed; GG-port dark, WO light.
Data: results/e2/e2_12_{gg,wo}.npz and _summary.json (module e212_slopes); the deep run E2-12d
(e2_12_deep_gg_T8R11) replaces the GG T8R11 keys when present, and the probability axes then extend to the smallest
resolved P (common to all columns).
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs
import e212_slopes as es

fs.setup()
CFG = ["T8R8", "T8R9", "T8R10", "T6R8", "T8R11", "T6R11"]
NRM1 = {c: int(c.split("R")[1]) - int(c[1:].split("R")[0]) + 1 for c in CFG}
ALPHA = {law: json.load(open(os.path.join(fs.E2, f"e2_1_{law}.json")))["alpha"] for law in ("gg", "wo")}
LEV = sorted(set(NRM1.values()))
CMAP = plt.get_cmap("viridis")
COLOR = {c: CMAP(0.05 + 0.80 * LEV.index(NRM1[c]) / (len(LEV) - 1)) for c in CFG}
D = {law: es.load_with_deep(fs.E2, law)[0] for law in ("gg", "wo")}
SETS = {"(-1,+1)": "-", "Q rep": "--"}
PMIN = min(float(k["P"][k["res"]].min()) for law in D for k in D[law].values())
DEC = int(np.floor(np.log10(PMIN)))         # common probability floor (decade below the smallest resolved P)
LAWA = {"gg": 1.0, "wo": 0.45}

fig, axs = plt.subplots(2, 6, figsize=(fs.COL2, 3.6))
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.115, top=0.90, wspace=0.32, hspace=0.42)
for j, c in enumerate(CFG):
    a1, a2 = axs[0, j], axs[1, j]
    xmax = 0
    for law in ("gg", "wo"):
        for s, ls in SETS.items():
            k = D[law][f"{c}|{s}"]
            r = k["res"]; x, P, se = k["x"][r], k["P"][r], k["se"][r]
            xmax = max(xmax, x[-1])
            if law == "gg":
                for rep in k["cdf"][:, r]:
                    a1.plot(x, rep, color="#c8c8c8", lw=0.3, zorder=1)
            a1.fill_between(x, np.clip(P - 1.96 * se, P * 0.05, None), P + 1.96 * se, color=COLOR[c],
                            alpha=0.15 * LAWA[law], lw=0)
            a1.plot(x, P, color=COLOR[c], alpha=LAWA[law], ls=ls, lw=1.0, zorder=3)
            sc = es.slope_curve(k)
            a2.fill_between(sc[:, 0], sc[:, 3] - sc[:, 4], sc[:, 3] + sc[:, 4], color=COLOR[c], alpha=0.2 * LAWA[law],
                            lw=0)
            a2.plot(sc[:, 0], sc[:, 3], color=COLOR[c], alpha=LAWA[law], ls=ls, lw=1.0)
    a2.axhline(0.5 * min(ALPHA["gg"], NRM1[c]), color=fs.INK, lw=0.7, ls=":")
    a1.set_yscale("log"); a1.set_ylim(10.0 ** DEC, 1); a1.set_yticks(10.0 ** np.arange(0, DEC - 1, -5)[::-1])
    a1.set_xlim(10, xmax + 5)
    a2.set_xscale("log"); a2.set_xlim(2e-3, 10.0 ** DEC / 2); a2.set_xticks(10.0 ** np.arange(-4, DEC - 1, -6))
    a2.xaxis.set_minor_formatter(plt.NullFormatter())
    a2.set_ylim(0, 4.6)
    a1.set_title(f"{c} ({NRM1[c]})", fontsize=7, pad=3)
    if j:
        a1.tick_params(labelleft=False); a2.tick_params(labelleft=False)
    a1.set_xlabel("$\\gamma_0$ (dB)", fontsize=7, labelpad=1)
    a2.set_xlabel("loss probability", fontsize=7, labelpad=1)
axs[0, 0].set_ylabel("MMSE joint loss")
axs[1, 0].set_ylabel("local slope")
fs.panel(axs[0, 0], "a", x=-0.30)
fs.panel(axs[1, 0], "b", x=-0.30)
h = [Line2D([], [], color=fs.INK, ls="-", lw=1.0, label="pair $(-1,+1)$"),
     Line2D([], [], color=fs.INK, ls="--", lw=1.0, label="rep. $(\\pm1,\\pm2)$"),
     Line2D([], [], color=fs.INK, lw=1.0, label="GG-port (dark)"),
     Line2D([], [], color=fs.INK, alpha=0.45, lw=1.0, label="WO (light)"),
     Line2D([], [], color="#c8c8c8", lw=0.6, label="GG repetitions"),
     Line2D([], [], color=fs.INK, ls=":", lw=0.7, label="$\\frac{1}{2}\\min\\{\\alpha, N_r{-}M{+}1\\}$")]
fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
fs.save(fig, "figS_diversity_detail.png")
