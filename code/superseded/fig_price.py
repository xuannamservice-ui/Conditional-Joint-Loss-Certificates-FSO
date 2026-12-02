"""Fig. 5 (single column): price of certification and where it comes from.

(a) Mean number of streams of the configuration chosen by ours (allocator, Q = 0, fallback counted as 1 stream) against
    the target eps, per (tau_c, SNR offset), GG-port filled / WO open; the oracle (exact state, CP) is the grey band of
    its rates over the same files. Data: results/e2/digest/sum_e2_5.json (E2-5, E2-5b, E2-5c files, sigma_R^2 = 2.5).
(b) E2-17 decomposition at tau_c = 2.5 ms, 0 dB: ratio of the certificate to the oracle loss probability over
    (state, candidate) pairs with >= 10 oracle losses (median, 10-90% range), for the deployed PAC certificate and
    five table-side relaxations and the exact conditional geometry law; text = mean streams at eps = 1e-3.
    Data: results/e2/e2_17_decomp_{gg,wo}.json.
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
S5 = json.load(open(os.path.join(fs.E2, "digest", "sum_e2_5.json")))
SERIES = [(10.0, 0.0), (10.0, -5.0), (2.5, 0.0), (2.5, -5.0)]
BLUES = {s: c for s, c in zip(SERIES, ["#9ecae1", "#4a98c9", "#1764ab", "#08306b"])}
SMARK = {(10.0, 0.0): "o", (10.0, -5.0): "s", (2.5, 0.0): "^", (2.5, -5.0): "D"}

fig, (axa, axb) = plt.subplots(1, 2, figsize=(fs.COL1, 2.4), sharey=True, gridspec_kw=dict(width_ratios=[1.0, 1.25]))
fig.subplots_adjust(left=0.12, right=0.975, bottom=0.17, top=0.785, wspace=0.07)

# ---------- (a) ----------
pts = {}
orc = []
for f, v in S5.items():
    st = v["settings"]
    if st["s2"] != 2.5:
        continue
    law = "gg" if st["law"] == "gg" else "wo"
    for k, r in v["rows"].items():
        p = k.split("|")
        if len(p) == 3 and p[2] == "0":
            eps = float(p[1])
            if p[0] == "ours":
                pts.setdefault((st["tau_c"], st["snr_offset"], law), []).append((eps, r["rate_mean"], st["states"]))
            if p[0] == "oracle_cp":
                orc.append(r["rate_mean"])
axa.axhspan(min(orc), max(orc), color="#bdbdbd", lw=0, zorder=0)
axa.text(1.15e-4, max(orc) + 0.04, "oracle", fontsize=7, color=fs.MUTED, ha="right", va="bottom")
for (tc, off, law), L in sorted(pts.items()):
    L = sorted(L, reverse=True)
    e, rt, n = np.array(L).T
    c = BLUES[(tc, off)]
    axa.plot(e, rt, color=c, lw=1.0, ls="-" if law == "gg" else "--", marker=SMARK[(tc, off)], ms=3.6, mec=c,
             mfc=c if law == "gg" else "white", mew=0.8, zorder=3)
    print(f"ours tc={tc} off={off} {law}: " + ", ".join(f"eps {a:g}: {b:.3f} (n={int(m)})" for a, b, m in L))
print("oracle rate range", min(orc), max(orc))
axa.set_xscale("log")
axa.set_xlim(1.6e-2, 6e-5)
axa.set_xticks([1e-2, 1e-3, 1e-4])
axa.set_ylim(4.2, 7.3)
axa.set_xlabel("Target $\\varepsilon$")
axa.set_ylabel("Mean streams carried")
fs.panel(axa, "a", x=0.0, y=1.01, ha="left")

# ---------- (b) ----------
# one point per variant and law: x = median certificate/oracle ratio (10-90% bar), y = mean streams at eps = 1e-3
VAR = [("a", "PAC (deployed)"), ("b", "$k/n$"), ("c", "CP, no Bonf."), ("d", "midpoint"),
       ("e", "finer levels"), ("g", "midpt.+finer"), ("f", "exact geometry law")]
RELAX = {"b", "c", "d", "e", "g"}
D = {law: json.load(open(os.path.join(fs.E2, f"e2_17_decomp_{law}.json"))) for law in ("gg", "wo")}
C_RELAX = "#8cb8d8"
for k, lab in VAR:
    for law in ("gg", "wo"):
        v = D[law]["variants"][k]
        r = v["pairs_L_ge_10_value_over_p"]
        rate = v["eps=0.001"]["rate_mean_incl_fallback"]
        st = fs.mstyle("ours", law, ms=3.6 if k not in RELAX else 3.0)
        if k in RELAX:
            st.update(color=C_RELAX, mec=C_RELAX, mfc=C_RELAX if law == "gg" else "white")
        if k not in RELAX:
            axb.plot([r["p10"], r["p90"]], [rate, rate], color=st["color"], lw=0.7, zorder=2)
        axb.plot(r["median"], rate, ls="", zorder=3, **st)
        print(f"E2-17 {law} {k}: median {r['median']:.2f} p10 {r['p10']:.2f} p90 {r['p90']:.2f} n {r['n']} rate1e-3 {rate}")
ra = D["gg"]["variants"]["a"]; rf = D["gg"]["variants"]["f"]
axb.text(ra["pairs_L_ge_10_value_over_p"]["median"], min(D[l]["variants"]["a"]["eps=0.001"]["rate_mean_incl_fallback"]
         for l in D) - 0.12, "PAC (deployed)", fontsize=7, ha="center", va="top", color=fs.INK)
axb.text(rf["pairs_L_ge_10_value_over_p"]["median"], 6.82, "exact geometry law", fontsize=7, ha="left", va="top",
         color=fs.INK)
ry = [D[l]["variants"][k]["eps=0.001"]["rate_mean_incl_fallback"] for l in D for k in RELAX]
rx = [D[l]["variants"][k]["pairs_L_ge_10_value_over_p"]["median"] for l in D for k in RELAX]
axb.text(min(rx) * 0.85, (min(ry) + max(ry)) / 2 + 0.05, "5 table-side\nrelaxations", fontsize=7,
         ha="right", va="center", color=fs.MUTED, linespacing=0.95)
orate = [D[law]["reference_rates"]["oracle_cp_rate_eps=0.001"] for law in ("gg", "wo")]
for law, o in zip(("gg", "wo"), orate):
    axb.plot(1.0, o, ls="", **fs.mstyle("oracle_cp", law, ms=5.0), zorder=4)
axb.text(1.12, max(orate) + 0.06, "oracle", fontsize=7, ha="left", va="bottom", color=fs.INK)
axb.set_xscale("log")
axb.set_xlim(0.7, 250)
axb.set_xlabel("Certificate / oracle probability")
axb.tick_params(labelleft=False)
axb.text(0.97, 0.04, "$\\tau_c = 2.5$ ms, 0 dB,\n$\\varepsilon = 10^{-3}$", transform=axb.transAxes, fontsize=7,
         ha="right", va="bottom", color=fs.MUTED, linespacing=1.0)
fs.panel(axb, "b", x=0.0, y=1.01, ha="left")

h = [Line2D([], [], color=BLUES[s], marker=SMARK[s], ms=3.6, lw=1.0,
            label=f"{s[0]:g} ms, ${s[1]:g}$ dB") for s in SERIES]
h += [Line2D([], [], color=fs.MUTED, marker="o", ms=3.6, lw=1.0, label="GG-port"),
      Line2D([], [], color=fs.MUTED, marker="o", ms=3.6, mfc="white", lw=1.0, ls="--", label="WO")]
fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, handletextpad=0.3,
           labelspacing=0.25, title="$\\tau_c$, SNR offset", title_fontsize=7)
fs.save(fig, "fig_price.png")
