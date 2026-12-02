"""Ratio of the certificate to the MMSE loss at equal loss probability (IS, E1-2), sigma_R^2 = 2.5, against N_r - M."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = json.load(open(sys.argv[1]))["equal_prob"]; out = sys.argv[2]
NRM = {"T8R8": 0, "T6R6": 0, "T8R9": 1, "T8R10": 2, "T6R8": 2, "T8R11": 3, "T8R13": 5, "T6R11": 5}
JIT = {"T8R8": -0.12, "T6R6": 0.12, "T8R10": -0.12, "T6R8": 0.12, "T8R13": -0.12, "T6R11": 0.12, "T8R9": 0, "T8R11": 0}
LEV = [("0.0001", r"$10^{-4}$", "#0072B2", "o"), ("1e-05", r"$10^{-5}$", "#E69F00", "s"), ("1e-06", r"$10^{-6}$", "#CC79A7", "D")]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, (s, title) in zip(axs, (("(-1,+1)", r"Pair $(-1,+1)$"), ("Q rep", r"Repetition on $(\pm1,\pm2)$"))):
    for lev, lab, col, mk in LEV:
        xs, ys = [], []
        for cfg, n in NRM.items():
            v = a.get(f"2.5|{cfg}|{s}", {}).get(f"at_{lev}")
            if v:
                xs.append(n + JIT[cfg]); ys.append(v["ratio"])
        ax.plot(xs, ys, ls="none", marker=mk, ms=4.5, color=col, mec="white", mew=0.5, label=f"loss {lab}")
    for cfg, n in NRM.items():
        v = a.get(f"2.5|{cfg}|{s}", {}).get("at_0.0001")
        if v:
            left = JIT[cfg] < 0
            ax.annotate(cfg, (n + JIT[cfg], v["ratio"]), textcoords="offset points", xytext=(-4 if left else 4, -9 if left else 3),
                        ha="right" if left else "left", fontsize=6, color="#444444")
    ax.set_yscale("log"); ax.set_xlabel(r"$N_r - M$"); ax.set_title(title, fontsize=8)
    ax.axhline(1, color="#888888", lw=0.6, ls="--")
    ax.set_xticks(range(6)); ax.set_xlim(-0.5, 5.8)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.5)
axs[0].set_ylabel("Certificate / MMSE loss")
axs[0].legend(loc="upper right", frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(out + ".png", dpi=300)
