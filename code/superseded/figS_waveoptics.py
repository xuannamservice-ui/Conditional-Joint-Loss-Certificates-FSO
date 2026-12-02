"""Fig. S (single column): the split-step wave-optics channel behind E2-1 and E2-9 (sigma_R^2 = 2.5).

(a) Mean power coupling E[G] (dB, tip/tilt corrected, scintillation included) from the 8 transmitted LG modes
    (l = -4..-1, 1..4) to the 13 sorter ports (l = -6..6), one shard of the E1-8 split-step run (2x10^4 realizations).
(b) Frozen-flow slot-to-slot change of the self-coupling of l = +1, ln(G_t / G_{t-1}), from one shard (2x10^4 pairs)
    of the E2-9 frozen-flow data at tau_c = 10 and 2.5 ms (Taylor shift d = v T_f).
Data: results/ss/ss_s2.5_000.npz (G_tt); results/e2/ff/ff_tc{10,2.5}_000.npz (G_tt0, G_tt1), ff_tc*.json.
No result number is hard-coded; port/mode order: ports l = -6..6, modes TX8 (run_modeset.CFG), checked below by the
argmax of each column.
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.setup()
PORTS = list(range(-6, 7))
MODES = [-4, -3, -2, -1, 1, 2, 3, 4]
G = np.load(os.path.join(fs.DATA, "ss", "ss_s2.5_000.npz"))["G_tt"].astype(float)
m = G.mean(0)
assert [PORTS[i] for i in m.argmax(0)] == MODES, "port/mode order check failed"
fig, (axa, axb) = plt.subplots(1, 2, figsize=(fs.COL1, 2.3), gridspec_kw=dict(width_ratios=[0.9, 1.1]))
fig.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.84, wspace=0.5)
im = axa.imshow(10 * np.log10(m), cmap="Blues", aspect="auto", origin="lower", vmin=-26, vmax=-8)
axa.set_xticks(range(8)); axa.set_xticklabels([f"${l:+d}$" for l in MODES], fontsize=7)
axa.set_yticks(range(0, 13, 2)); axa.set_yticklabels([f"${PORTS[i]:+d}$" if PORTS[i] else "$0$" for i in range(0, 13, 2)],
                                                     fontsize=7)
axa.grid(False)
axa.set_xlabel("transmitted mode $\\ell$")
axa.set_ylabel("sorter port $\\ell$")
cb = fig.colorbar(im, ax=axa, orientation="horizontal", location="top", fraction=0.07, pad=0.03, aspect=18)
cb.ax.tick_params(labelsize=7, length=2); cb.set_label("$\\mathrm{E}[G]$ (dB)", fontsize=7, labelpad=1)
cb.ax.xaxis.set_label_position("top")
print(f"split-step shard: {G.shape[0]} realizations; self-coupling (dB):",
      np.round([10 * np.log10(m[PORTS.index(l), j]) for j, l in enumerate(MODES)], 2))
fs.panel(axa, "a", x=-0.3, y=1.22, ha="left")

bins = np.linspace(-1.5, 1.5, 121)
for tc, col, ls in (("10", "#08306b", "-"), ("2.5", "#6baed6", "--")):
    z = np.load(os.path.join(fs.E2, "ff", f"ff_tc{tc}_000.npz"))
    meta = json.load(open(os.path.join(fs.E2, "ff", f"ff_tc{tc}.json")))
    i, j = PORTS.index(1), MODES.index(1)
    r = np.log(z["G_tt1"][:, i, j].astype(float) / z["G_tt0"][:, i, j].astype(float))
    h, e = np.histogram(r, bins=bins, density=True)
    c = 0.5 * (e[1:] + e[:-1])
    axb.plot(c, np.where(h > 0, h, np.nan), color=col, ls=ls, lw=1.0,
             label=f"{tc} ms")
    print(f"tau_c {tc}: pairs {len(r)}, sd of ln ratio {r.std():.3f}, 1%/99% {np.percentile(r, 1):.3f}/{np.percentile(r, 99):.3f}")
axb.set_yscale("log")
axb.set_xlim(-1.5, 1.5); axb.set_ylim(1e-3, 50)
axb.set_xlabel("$\\ln(G_t/G_{t-1})$, $\\ell = +1$ self")
axb.set_ylabel("density")
axb.legend(loc="upper left", fontsize=7, handlelength=1.8, title="$\\tau_c$", title_fontsize=7)
fs.panel(axb, "b", x=-0.3, y=1.02, ha="left")
fs.save(fig, "figS_waveoptics.png")
