"""Main-text headline figure (single column, 2 x 2): state-level validity in deep fades, and the price of certification.

(a) Violating-state fraction per fade stratum, confirmatory cell (GG-port, -5 dB, tau_c = 2.5 ms, eps = 1e-3, Q = 10):
    all states; lowest 10% / 1% of the summed pilot power; lowest 10% of min_n delta-hat^2. Shown law: WO (the
    primary law; GG-port in panel (b) and in the supplement figure). Policies left to right: ours, plug-in,
    conformal, nearest neighbor (B2), cell-wise conformal (B1), plug-in with a calibrated fixed margin (B3), oracle.
    Two-sided 95% CP; zero counts at the one-sided 95% upper limit (caret).
(b) Same cell, both laws: mean streams carried against the violating fraction over all states (price-validity plane).
(c) Ours: mean streams against eps per (tau_c, SNR offset), both laws; grey band = oracle rates over the same files.
(d) E2-17 decomposition (tau_c = 2.5 ms, 0 dB, eps = 1e-3): mean streams against the median ratio certificate /
    oracle probability (10-90% bar) for the deployed PAC certificate, five table-side relaxations, the exact
    conditional geometry law, and the oracle (ratio 1).
Data: results/e2/e2_oracle_m5_{gg,wo}_tc2.5_baselines.json; results/e2/e2_oracle_m5_{gg,wo}_tc2.5_b3.json (B3,
      deviation-log item 16 (a), exploratory); results/e2/digest/sum_e2_5.json;
      results/e2/e2_17_decomp_{gg,wo}.json. No result number is hard-coded.
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
EPS, Q, LAW_A = "0.001", "10", "wo"
STEM = "e2_oracle_m5_{law}_tc2.5"
POLS = ["ours", "plugin", "conformal", "B2", "B1", "B3", "oracle_cp"]
STRATA = [("all", "all"), ("sumI_q10", "$\\Sigma I$ 10%"), ("sumI_q01", "$\\Sigma I$ 1%"),
          ("mind2_q10", "$\\hat\\delta^2$ 10%")]
B = {law: json.load(open(os.path.join(fs.E2, STEM.format(law=law) + "_baselines.json"))) for law in ("gg", "wo")}
for law in ("gg", "wo"):   # B3 (plug-in with a calibrated fixed margin) from its own file, same states and strata
    b3 = json.load(open(os.path.join(fs.E2, STEM.format(law=law) + "_b3.json")))
    assert b3["run_settings"]["seed"] == B[law].get("run_settings", b3["run_settings"])["seed"]
    for key, r in b3["results"].items():
        if key in B[law]["results"]:
            B[law]["results"][key]["B3"] = r["B3"]
            assert r["ours"]["violations"] == B[law]["results"][key]["ours"]["violations"]
S5 = json.load(open(os.path.join(fs.E2, "digest", "sum_e2_5.json")))
D17 = {law: json.load(open(os.path.join(fs.E2, f"e2_17_decomp_{law}.json"))) for law in ("gg", "wo")}

fig, axs = plt.subplots(2, 2, figsize=(fs.COL1, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1.0]))
fig.subplots_adjust(left=0.12, right=0.98, bottom=0.08, top=0.90, wspace=0.40, hspace=0.55)
(axa, axb), (axc, axd) = axs

# ---------------- (a) violations by stratum ----------------
res = B[LAW_A]["results"][f"{EPS}|Q={Q}"]
off = np.linspace(-0.40, 0.40, len(POLS))
ytop = 0.0
for j, p in enumerate(POLS):
    for i, (sk, _) in enumerate(STRATA):
        st = res[p]["strata"][sk]; n, v = st["n"], st["violations"]
        sty = fs.mstyle(p, LAW_A, ms=3.4 if p != "oracle_cp" else 4.6); mk = sty.pop("marker")
        if v > 0:
            lo, hi = st["violation_cp95_two_sided"]; f = v / n; ytop = max(ytop, hi)
            axa.errorbar(i + off[j], f, yerr=[[f - lo], [hi - f]], fmt=mk, elinewidth=0.7, **sty, zorder=3)
        else:
            axa.plot(i + off[j], st["violation_cp95_upper"], ls="", marker=7, ms=3.6, color=sty["color"],
                     mfc=sty["mfc"], mec=sty["color"], mew=0.8, zorder=3)
        print(f"(a) {LAW_A} {p:9s} {sk:9s} {v}/{n}")
for i in range(1, len(STRATA)):
    axa.axvline(i - 0.5, color=fs.GRID, lw=0.6, zorder=0)
ns = [res["ours"]["strata"][sk]["n"] for sk, _ in STRATA]
axa.set_xticks(range(len(STRATA)))
axa.set_xticklabels([f"{lab}\n({n})" for (_, lab), n in zip(STRATA, ns)], fontsize=7, linespacing=1.0)
axa.tick_params(axis="x", length=0, pad=2); axa.grid(axis="x", visible=False)
axa.set_xlim(-0.55, len(STRATA) - 0.45); axa.set_ylim(0, min(1.02, 0.1 * np.ceil(11 * ytop)))
axa.set_ylabel("Fraction of violating states")
axa.text(0.03, 0.75, f"{fs.LAW_NAME[LAW_A]}, $-5$ dB,\n2.5 ms, $\\varepsilon = 10^{{-3}}$", transform=axa.transAxes,
         fontsize=7, color=fs.MUTED, ha="left", va="top", linespacing=1.0)
fs.panel(axa, "a", x=0.0, y=1.01, ha="left")

# ---------------- (b) price-validity plane ----------------
for law in ("gg", "wo"):
    r = B[law]["results"][f"{EPS}|Q={Q}"]
    for p in POLS:
        st = r[p]["strata"]["all"]; n, v = st["n"], st["violations"]
        sty = fs.mstyle(p, law, ms=(3.6 if p != "oracle_cp" else 5.0) + (1.8 if law == "wo" else 0)); mk = sty.pop("marker")
        zo = 4 if law == "gg" else 3
        x = v / n
        if v > 0:
            lo, hi = st["violation_cp95_two_sided"]
            axb.errorbar(x, r[p]["rate_mean"], xerr=[[x - lo], [hi - x]], fmt=mk, elinewidth=0.7, **sty, zorder=zo)
        else:
            axb.plot(0.0, r[p]["rate_mean"], ls="", marker=mk, **sty, zorder=zo, clip_on=False)
        print(f"(b) {law} {p:9s} rate {r[p]['rate_mean']:.3f} viol {v}/{n}")
xmax = max(B[l]["results"][f"{EPS}|Q={Q}"][p]["strata"]["all"]["violation_cp95_two_sided"][1] for l in B for p in POLS)
axb.set_xlim(-0.006, max(0.05, 1.08 * xmax)); axb.set_ylim(0.6, 7.45); axb.set_yticks([1, 3, 5, 7])
r0 = B["wo"]["results"][f"{EPS}|Q={Q}"]
if all(B[l]["results"][f"{EPS}|Q={Q}"][p]["strata"]["all"]["violations"] == 0 and
       abs(B[l]["results"][f"{EPS}|Q={Q}"][p]["rate_mean"] - 1.0) < 1e-9 for l in B for p in ("B1", "B3")):
    axb.text(0.008, 1.25, "cell-wise conformal,\nplug-in + margin", fontsize=7, color=fs.MUTED, ha="left",
             va="bottom", linespacing=1.0)
axb.set_xlabel("Violating fraction")
axb.set_ylabel("Mean streams carried")
axb.text(0.97, 0.40, "filled: GG-port\nopen: WO", transform=axb.transAxes, fontsize=7, color=fs.MUTED, ha="right",
         va="center", linespacing=1.0)
fs.panel(axb, "b", x=0.0, y=1.01, ha="left")

# ---------------- (c) price vs eps ----------------
SERIES = [(10.0, 0.0), (10.0, -5.0), (2.5, 0.0), (2.5, -5.0)]
BLUES = {s: c for s, c in zip(SERIES, ["#9ecae1", "#4a98c9", "#1764ab", "#08306b"])}
SMARK = {(10.0, 0.0): "o", (10.0, -5.0): "s", (2.5, 0.0): "^", (2.5, -5.0): "D"}
pts, orc = {}, []
for f, v in S5.items():
    st = v["settings"]
    if st["s2"] != 2.5:
        continue
    law = "gg" if st["law"] == "gg" else "wo"
    for k, r in v["rows"].items():
        p = k.split("|")
        if len(p) == 3 and p[2] == "0":
            if p[0] == "ours":
                pts.setdefault((st["tau_c"], st["snr_offset"], law), []).append((float(p[1]), r["rate_mean"], st["states"]))
            if p[0] == "oracle_cp":
                orc.append(r["rate_mean"])
axc.axhspan(min(orc), max(orc), color="#bdbdbd", lw=0, zorder=0)
axc.text(1.2e-4, max(orc) + 0.04, "oracle", fontsize=7, color=fs.MUTED, ha="right", va="bottom")
for (tc, o, law), L in sorted(pts.items()):
    e, rt, n = np.array(sorted(L, reverse=True)).T
    c = BLUES[(tc, o)]
    axc.plot(e, rt, color=c, lw=1.0, ls="-" if law == "gg" else "--", marker=SMARK[(tc, o)], ms=3.6, mec=c,
             mfc=c if law == "gg" else "white", mew=0.8, zorder=3)
    print(f"(c) ours tc={tc} off={o} {law}: " + ", ".join(f"eps {a:g}: {b:.3f} (n={int(m)})" for a, b, m in sorted(L, reverse=True)))
print("(c) oracle rate range", min(orc), max(orc))
axc.set_xscale("log"); axc.set_xlim(1.6e-2, 6e-5); axc.set_xticks([1e-2, 1e-3, 1e-4])
axc.set_ylim(4.2, 7.3)
axc.set_xlabel("Target $\\varepsilon$")
axc.set_ylabel("Mean streams (ours)")
axc.text(0.03, 0.04, "solid: GG-port\ndashed: WO", transform=axc.transAxes, fontsize=7, color=fs.MUTED, ha="left",
         va="bottom", linespacing=1.0)
fs.panel(axc, "c", x=0.0, y=1.01, ha="left")

# ---------------- (d) decomposition ----------------
VAR = ["a", "b", "c", "d", "e", "g", "f"]
RELAX = {"b", "c", "d", "e", "g"}
C_RELAX = "#8cb8d8"
for k in VAR:
    for law in ("gg", "wo"):
        v = D17[law]["variants"][k]
        r = v["pairs_L_ge_10_value_over_p"]; rate = v["eps=0.001"]["rate_mean_incl_fallback"]
        st = fs.mstyle("ours", law, ms=3.6 if k not in RELAX else 3.0)
        if k in RELAX:
            st.update(color=C_RELAX, mec=C_RELAX, mfc=C_RELAX if law == "gg" else "white")
        else:
            axd.plot([r["p10"], r["p90"]], [rate, rate], color=st["color"], lw=0.7, zorder=2)
        axd.plot(r["median"], rate, ls="", zorder=3, **st)
        print(f"(d) {law} {k}: median {r['median']:.2f} p10 {r['p10']:.2f} p90 {r['p90']:.2f} n {r['n']} rate1e-3 {rate}")
orate = [D17[l]["reference_rates"]["oracle_cp_rate_eps=0.001"] for l in ("gg", "wo")]
for law, o in zip(("gg", "wo"), orate):
    axd.plot(1.0, o, ls="", **fs.mstyle("oracle_cp", law, ms=5.0), zorder=4)
ra, rf = D17["gg"]["variants"]["a"], D17["gg"]["variants"]["f"]
axd.text(ra["pairs_L_ge_10_value_over_p"]["median"],
         min(D17[l]["variants"]["a"]["eps=0.001"]["rate_mean_incl_fallback"] for l in D17) - 0.3,
         "PAC (deployed)", fontsize=7, ha="center", va="top")
axd.text(8.0, 7.0, "exact\ngeometry law", fontsize=7, ha="left", va="center", linespacing=1.0)
ry = [D17[l]["variants"][k]["eps=0.001"]["rate_mean_incl_fallback"] for l in D17 for k in RELAX]
rx = [D17[l]["variants"][k]["pairs_L_ge_10_value_over_p"]["median"] for l in D17 for k in RELAX]
axd.text(min(rx) * 0.8, float(np.mean(ry)) + 0.1, "5 table\nrelaxations", fontsize=7, ha="right", va="center",
         color=fs.MUTED, linespacing=1.0)
axd.text(1.12, max(orate) + 0.05, "oracle", fontsize=7, ha="left", va="bottom")
axd.set_xscale("log"); axd.set_xlim(0.7, 250); axd.set_ylim(4.2, 7.3)
axd.set_xlabel("Certificate / oracle prob.")
axd.set_ylabel("Mean streams")
axd.text(0.97, 0.04, "2.5 ms, 0 dB,\n$\\varepsilon = 10^{-3}$", transform=axd.transAxes, fontsize=7, ha="right",
         va="bottom", color=fs.MUTED, linespacing=1.0)
fs.panel(axd, "d", x=0.0, y=1.01, ha="left")

h = [Line2D([], [], ls="", **fs.mstyle(p, "gg", ms=3.6 if p != "oracle_cp" else 5.0), label=fs.SHORT[p]) for p in POLS]
h.append(Line2D([], [], ls="", marker=7, ms=3.6, color=fs.MUTED, label="0 viol.: 95% UL"))
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=0.6, handletextpad=0.15,
           labelspacing=0.25)
hc = [Line2D([], [], color=BLUES[s], marker=SMARK[s], ms=3.4, lw=1.0, label=f"{s[0]:g} ms, ${s[1]:g}$ dB") for s in SERIES]
fig.legend(handles=hc, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.468), columnspacing=0.5, handletextpad=0.2,
           handlelength=1.5, fontsize=7)
fs.save(fig, sys.argv[1] if len(sys.argv) > 1 else "fig_headline.png")
