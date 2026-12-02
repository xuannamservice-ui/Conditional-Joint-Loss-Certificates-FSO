"""Reliability diagram of the delayed certificates (E1-4): realized loss frequency against the claimed value, per
logarithmic bin of the claim, pair (-1,+1), tau = 1, sigma_e = 0.01, T6R11 and T8R11 pooled."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

d = json.load(open(sys.argv[1])); out = sys.argv[2]
METH = [("strat", "Stratified certificate", "#0072B2", "o"), ("cert", "Single-margin certificate", "#009E73", "s"),
        ("plugin", "Plug-in value", "#D55E00", "^")]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, tc in zip(axs, ("10", "2.5")):
    ax.plot([1e-7, 1], [1e-7, 1], color="#888888", lw=0.8, ls="--", zorder=0)
    for m, lab, col, mk in METH:
        n = sum(np.array(d[f"{tc}|{c}|{m}"]["n"]) for c in ("T6R11", "T8R11"))
        L = sum(np.array(d[f"{tc}|{c}|{m}"]["loss"]) for c in ("T6R11", "T8R11"))
        B = sum(np.array(d[f"{tc}|{c}|{m}"]["sumB"]) for c in ("T6R11", "T8R11"))
        ok = n >= 2000
        x = B[ok] / n[ok]; k = L[ok]; nn = n[ok]
        y = k / nn
        lo = np.where(k > 0, stats.beta.ppf(0.025, np.maximum(k, 1), nn - k + 1), 0)
        hi = stats.beta.ppf(0.975, k + 1, np.maximum(nn - k, 1))
        pos = k > 0
        ax.errorbar(x[pos], y[pos], yerr=[y[pos] - lo[pos], hi[pos] - y[pos]], fmt=mk, ms=4, color=col, mfc=col,
                    mec="white", mew=0.5, elinewidth=0.8, capsize=0, label=lab)
        ax.plot(x[~pos], hi[~pos], marker="v", ls="none", ms=4, color=col, mfc="none", mew=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-7, 1); ax.set_ylim(1e-7, 1)
    ax.set_xlabel("Claimed loss probability (bin mean)")
    ax.set_title(rf"$\tau_c = {tc}$ ms", fontsize=8)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.5)
axs[0].set_ylabel("Realized loss frequency")
axs[0].legend(loc="upper left", frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(out + ".png", dpi=300)
print("saved", out)
