"""Fig. 2 (double column): the cross-mode diversity law, order (1/2) min{alpha, N_r - M + 1}.

(a) MMSE joint-loss probability vs effective SNR (E2-12 subset simulation, WO = primary law, 10 repetitions; pairs solid,
    repetition on (+-1,+-2) dashed; band = +-1.96 SE of the mean over repetitions);
(b) local slope of the mean curve vs loss probability (jackknife +-1 SE band), with the law's values dotted; GG-port
    (stress law), whose T8R11 deep run reaches 1e-18 (WO slopes: supplement figure);
(c) measured exponent vs the law: MMSE slope at the smallest resolved probability (both laws, both sets) and half the
    small-ball exponent kappa-hat of the coupling (E2-2, to P ~ 1e-12).
Data: results/e2/e2_12_{gg,wo}.npz, e2_12_{gg,wo}_summary.json, e2_subset_s2.5.log, e2_1_gg.json / e2_1_wo.json (alpha).
When the deep run E2-12d (e2_12_deep_gg_T8R11{.npz,_summary.json}) is in the data folder, its GG T8R11 keys replace the
E2-12 ones (e212_slopes.load_with_deep), and the probability axes of (a) and (b) extend to the smallest resolved P.
Panel (b): a dagger marks the deepest point of the GG T8R10 pair slope dip (located from the data), for the caption.
"""
import json
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs
import e212_slopes as es

fs.setup()
CFG = ["T8R8", "T8R9", "T8R10", "T6R8", "T8R11", "T6R11"]
NRM1 = {c: int(c.split("R")[1]) - int(c[1:].split("R")[0]) + 1 for c in CFG}       # N_r - M + 1
ALPHA = {law: json.load(open(os.path.join(fs.E2, f"e2_1_{law}.json")))["alpha"] for law in ("gg", "wo")}
# colour by N_r - M + 1 (sequential, viridis without the light end); T8R10 / T6R8 share 3 and differ by marker
LEV = sorted(set(NRM1.values()))
CMAP = plt.get_cmap("viridis")
COLOR = {c: CMAP(0.05 + 0.80 * LEV.index(NRM1[c]) / (len(LEV) - 1)) for c in CFG}
CMARK = {"T8R8": "o", "T8R9": "s", "T8R10": "^", "T6R8": "v", "T8R11": "D", "T6R11": "p"}
SETS = {"(-1,+1)": ("pair $(-1,+1)$", "-"), "Q rep": ("rep. $(\\pm1,\\pm2)$", "--")}


def law_value(c, law):
    return 0.5 * min(ALPHA[law], NRM1[c])


def kappa_hat():
    """kappa-hat (delta) from the E2-2 exponents table in e2_subset_s2.5.log (last table in the file)."""
    txt = open(os.path.join(fs.E2, "e2_subset_s2.5.log")).read().splitlines()
    pat = re.compile(r"^(T\dR\d+)\|(\(-1,\+1\)|Q)\|(delta|deltap)\s+\S+\s+\d+\s+\S+\s+\S+\s+([\d.]+)\+-([\d.]+)")
    out = {}
    for ln in txt:
        m = pat.match(ln)
        if m:
            out[(m.group(1), "Q rep" if m.group(2) == "Q" else "(-1,+1)", m.group(3))] = (float(m.group(4)), float(m.group(5)))
    return out


gg, _ = es.load_with_deep(fs.E2, "gg")
wo, _ = es.load_with_deep(fs.E2, "wo")
kap = kappa_hat()
# probability floor of (a) [WO] and (b) [GG-port]: the decade below the smallest resolved mean P (deep run included)
DECA = int(np.floor(np.log10(min(float(k["P"][k["res"]].min()) for k in wo.values()))))
DEC = int(np.floor(np.log10(min(float(k["P"][k["res"]].min()) for k in gg.values()))))

fig = plt.figure(figsize=(fs.COL2, 2.55))
gs = fig.add_gridspec(1, 3, left=0.068, right=0.985, bottom=0.165, top=0.865, wspace=0.34, width_ratios=[1.12, 1.0, 0.92])
axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))

# ---------------- (a) loss vs SNR ----------------
XMAX = 165.0
for c in CFG:
    for s, (slab, ls) in SETS.items():
        k = wo[f"{c}|{s}"]
        r = k["res"]; x, P, se = k["x"][r], k["P"][r], k["se"][r]
        axa.fill_between(x, np.clip(P - 1.96 * se, P * 0.05, None), P + 1.96 * se, color=COLOR[c], alpha=0.18, lw=0)
        axa.plot(x, P, color=COLOR[c], ls=ls, lw=1.0, marker=CMARK[c], ms=2.8, markevery=(10, 40),
                 mfc=COLOR[c] if s == "(-1,+1)" else "white", mew=0.7)
    # operating point gamma_0 of the configuration (snr where offset = 0)
    k = wo[f"{c}|(-1,+1)"]
    gop = k["x"][0] - k["offset"]
    j = int(np.argmin(np.abs(k["x"] - gop)))
    axa.plot(gop, k["P"][j], marker="|", ms=7, mew=1.0, color=fs.INK, zorder=5)
axa.set_yscale("log")
axa.set_xlim(40, XMAX)
axa.set_ylim(10.0 ** DECA, 1)
axa.set_xlabel("Effective SNR $\\gamma_0$ (dB)")
axa.set_ylabel("MMSE joint-loss probability")
axa.set_yticks(10.0 ** np.arange(0, DECA - 1, -3)[::-1])
axa.yaxis.set_minor_locator(plt.matplotlib.ticker.LogLocator(base=10, subs="all", numticks=30))
axa.yaxis.set_minor_formatter(plt.NullFormatter())
axa.text(0.97, 0.97, "WO", transform=axa.transAxes, ha="right", va="top", fontsize=7, color=fs.MUTED)
fs.panel(axa, "a")

# ---------------- (b) local slope vs P ----------------
for c in CFG:
    for s, (slab, ls) in SETS.items():
        sc = es.slope_curve(gg[f"{c}|{s}"])
        p, sl, se = sc[:, 0], sc[:, 3], sc[:, 4]
        axb.fill_between(p, sl - se, sl + se, color=COLOR[c], alpha=0.20, lw=0)
        axb.plot(p, sl, color=COLOR[c], ls=ls, lw=1.0, marker=CMARK[c], ms=2.8, markevery=8,
                 mfc=COLOR[c] if s == "(-1,+1)" else "white", mew=0.7)
for v in sorted({law_value(c, "gg") for c in CFG}):
    axb.axhline(v, color=fs.MUTED, lw=0.6, ls=":", zorder=0)
axb.axhline(ALPHA["gg"] / 2, color=fs.INK, lw=0.7, ls=(0, (4, 2)), zorder=0)
axb.text(1.2e-3, ALPHA["gg"] / 2 + 0.06, "$\\alpha/2$ (GG-port)", fontsize=7, color=fs.INK, ha="left", va="bottom")
axb.set_xscale("log")
axb.set_xlim(2e-3, 10.0 ** DEC / 2)
axb.set_ylim(0, 4.6)
axb.set_xticks(10.0 ** np.arange(-3, DEC - 1, -3))
axb.xaxis.set_minor_locator(plt.matplotlib.ticker.LogLocator(base=10, subs=(1.0,), numticks=40))
axb.xaxis.set_minor_formatter(plt.NullFormatter())
# dagger at the deepest point of the T8R10 pair dip (one repetition's plateau dominates the mean there; see caption)
scd = es.slope_curve(gg["T8R10|(-1,+1)"])
jd = int(np.argmin(scd[:, 3]))
axb.annotate("$\\dagger$", (scd[jd, 0], scd[jd, 3]), xytext=(-3, 0), textcoords="offset points", ha="right",
             va="bottom", fontsize=8, color=fs.INK)
print(f"dagger at P {scd[jd, 0]:.2e}, slope {scd[jd, 3]:.3f} +- {scd[jd, 4]:.3f} (GG T8R10 pair)")
axb.set_xlabel("Loss probability at the window end")
axb.set_ylabel("Local slope $-\\mathrm{d}\\log P/\\mathrm{d}\\log\\gamma_0$")
axb.text(0.97, 0.97, "GG-port", transform=axb.transAxes, ha="right", va="top", fontsize=7, color=fs.MUTED)
fs.panel(axb, "b")

# ---------------- (c) identity: measured vs law ----------------
lim = (0, 4.6)
axc.plot(lim, lim, color=fs.MUTED, lw=0.7, zorder=0)
axc.axhline(ALPHA["gg"] / 2, color=fs.INK, lw=0.7, ls=(0, (4, 2)), zorder=0)
DX = {("(-1,+1)", "gg"): -0.10, ("(-1,+1)", "wo"): -0.04, ("Q rep", "gg"): 0.04, ("Q rep", "wo"): 0.10}
for c in CFG:
    for s in SETS:
        for law, dd in (("gg", gg), ("wo", wo)):
            r = es.slope_deepest(dd[f"{c}|{s}"])
            xv = law_value(c, law) + DX[(s, law)] + (0.03 if c == "T6R8" else 0)
            mk = "o" if s == "(-1,+1)" else "s"
            axc.errorbar(xv, r["slope"], yerr=r["se"], fmt=mk, ms=3.6, color=COLOR[c], mec=COLOR[c],
                         mfc=COLOR[c] if law == "gg" else "white", mew=0.8, elinewidth=0.8, zorder=3)
        kv = kap.get((c, s, "delta"))
        if kv:
            axc.errorbar(law_value(c, "gg") + (-0.16 if s == "(-1,+1)" else 0.16), kv[0] / 2, yerr=kv[1] / 2, fmt="_",
                         ms=6, color=fs.MUTED, mew=1.0, elinewidth=0.8, zorder=2)
axc.set_xlim(*lim); axc.set_ylim(*lim)
axc.set_xticks([0.5, 1, 1.5, 2, 3]); axc.set_yticks([0, 1, 2, 3, 4])
axc.set_xlabel("Law $\\frac{1}{2}\\min\\{\\alpha, N_r{-}M{+}1\\}$")
axc.set_ylabel("Measured exponent")
hl = [Line2D([], [], color=fs.MUTED, marker="o", ls="", ms=3.6, label="MMSE, pair"),
      Line2D([], [], color=fs.MUTED, marker="s", ls="", ms=3.6, label="MMSE, rep."),
      Line2D([], [], color=fs.MUTED, marker="o", ls="", ms=3.6, mfc="white", label="open: WO"),
      Line2D([], [], color=fs.MUTED, marker="_", ls="", ms=6, mew=1.0, label="$\\hat\\kappa/2$ (small ball)")]
axc.legend(handles=hl, loc="lower right", handletextpad=0.3, borderaxespad=0.2)
axc.text(0.15, ALPHA["gg"] / 2 + 0.06, "$\\alpha/2$ (GG-port)", fontsize=7, color=fs.INK, ha="left", va="bottom")
fs.panel(axc, "c")

hc = [Line2D([], [], color=COLOR[c], marker=CMARK[c], ms=3.2, lw=1.0, label=f"{c} ({NRM1[c]})") for c in CFG]
hs = [Line2D([], [], color=fs.MUTED, ls=ls, lw=1.0, marker="o", ms=3.0, mfc=fs.MUTED if ls == "-" else "white", label=lab)
      for lab, ls in SETS.values()]
fig.legend(handles=hc + hs, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=2.0,
           handletextpad=0.4, title=None)
fs.save(fig, "fig_diversity.png")
