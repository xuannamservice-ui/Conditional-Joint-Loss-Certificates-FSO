"""Main-text validity figure (single column, 2 x 2): the certificate holds where the theorems' model is relaxed.

(a, b) Reliability of the per-slot claim under delayed observation (E2-4): realized loss frequency against the mean claim
       per half-decade bin, all slots, lag tau = 1, sigma_e = 0.01, T8R11/T6R11 x pair/Q rep pooled; (a) tau_c = 10 ms,
       (b) 2.5 ms; ours (stratified PAC) and plug-in, GG-port filled / WO open; 95% CP bars, carets = one-sided 95%
       upper limits of zero-loss bins. Data: results/e2/digest/reliab_E2-4.json.
(c)    Wave optics (E2-1): split-step loss frequency against the Zernike-model certificate, both laws, points with >= 1
       loss (>= 30 = tested, full colour). Data: results/e2/e2_1_{gg,wo}.json.
(d)    Noisy power taps (E2-11, 11b, 11c, 11d): certified fraction, T8R11 pair, GG-port, tau_c = 10 ms, vs tap error
       eta, eps = 1e-2 and 1e-3. Data: results/e2/digest/an_E2-11{,b,c,d}.json.
Optional argv[1] = reliability methods (default "pac,plugin"; "pac,pac_k1,plugin" adds the single-margin certificate).
No result number is hard-coded.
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
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "fig_validity.png"
POLKEY = {"pac": "ours", "pac_k1": "ours_k1", "plugin": "plugin"}
TAU, SIGE = "1", "0.01"
fig = plt.figure(figsize=(fs.COL1, 4.35))
gs = fig.add_gridspec(2, 2, left=0.135, right=0.975, bottom=0.075, top=0.885, wspace=0.09, hspace=0.50)
axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1], sharey=axa)
gs2 = fig.add_gridspec(2, 2, left=0.135, right=0.975, bottom=0.075, top=0.885, wspace=0.38, hspace=0.50,
                       width_ratios=[0.92, 1.08])          # (d) wider so its legend fits inside the axes
axc = fig.add_subplot(gs2[1, 0]); axd = fig.add_subplot(gs2[1, 1])
plt.setp(axb.get_yticklabels(), visible=False)

# ---------- (a, b) reliability ----------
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

LO = 1e-8          # y-axis floor
XLO = 1e-11        # x-axis floor: the lowest WO plug-in bin has a mean claim near 4e-11
for ax, tc, let in zip((axa, axb), ("10", "2.5"), "ab"):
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
axa.set_ylabel("Realized loss frequency")
fig.text(0.555, 0.505, "Mean claimed loss probability in the bin", ha="center", va="center", fontsize=8)
h = [Line2D([], [], ls="", **fs.mstyle(POLKEY[m], "gg", ms=3.6), label=fs.SHORT[POLKEY[m]] if m != "pac" else "Ours (stratified PAC)") for m in METH]
h += [Line2D([], [], ls="", marker="o", ms=3.6, color=fs.MUTED, label="filled: GG-port"),
      Line2D([], [], ls="", marker="o", ms=3.6, color=fs.MUTED, mfc="white", label="open: WO"),
      Line2D([], [], ls="", marker=7, ms=3.6, color=fs.MUTED, label="0 losses: 95% UL")]
fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), columnspacing=0.6, handletextpad=0.15,
           labelspacing=0.25)

# ---------- (c) split-step ----------
LO = 1e-6
for law in ("gg", "wo"):
    d = json.load(open(os.path.join(fs.E2, f"e2_1_{law}.json")))
    n = d["n_split_step"]
    P = d["points"]
    L = np.array([v["losses"] for v in P.values()], float)
    c = np.array([v["cert_zernike"] for v in P.values()], float)
    keep = L > 0
    lo, hi = fs.cp(L, n)
    f = L / n
    for tested in (False, True):
        sel = keep & ((L >= 30) == tested)
        st = fs.mstyle("ours", law, ms=3.2 if tested else 2.4)
        if not tested:
            st.update(color="#9cc3e0", mec="#9cc3e0", mfc="#9cc3e0" if law == "gg" else "white")
        mk = st.pop("marker")
        axc.errorbar(c[sel], f[sel], yerr=[f[sel] - lo[sel], hi[sel] - f[sel]], fmt=mk, elinewidth=0.6,
                     zorder=3 if tested else 2, **st)
    r = c[L >= 30] / f[L >= 30]
    print(f"E2-1 {law}: points {len(P)}, with losses {keep.sum()}, tested (>=30) {int((L >= 30).sum())} "
          f"(file: {d['tested_A']}), fails A {len(d['fails_A'])}, C {len(d['fails_C'])}; "
          f"cert/freq min {r.min():.2f} median {np.median(r):.2f} max {r.max():.1f}")
axc.plot([LO, 1], [LO, 1], color=fs.MUTED, lw=0.7, zorder=0)
axc.set_xscale("log"); axc.set_yscale("log")
axc.set_xlim(LO, 0.3); axc.set_ylim(LO, 0.3)
axc.set_xticks([1e-6, 1e-4, 1e-2]); axc.set_yticks([1e-6, 1e-4, 1e-2])
axc.set_xlabel("Certificate (Zernike model)")
axc.set_ylabel("Split-step loss frequency")
axc.text(0.04, 0.96, "split-step,\nout of sample", transform=axc.transAxes, fontsize=7, color=fs.MUTED, ha="left",
         va="top", linespacing=0.95)
fs.panel(axc, "c", x=0.0, y=1.01, ha="left")

# ---------- (d) noisy taps ----------
A = {e: json.load(open(os.path.join(fs.E2, "digest", f"an_E2-{e}.json"))) for e in ("11", "11b", "11c", "11d")}
KEY = "T8R11|(-1,+1)|1|0.01|pac|{eps}"


def arm(e, stem):
    for f, v in A[e]["files"].items():
        if f.endswith("/" + stem):
            return v["settings"]
    raise KeyError(stem)


FAM = [  # (label, experiment, [(eta %, stem)], colour, marker, ls)
    ("measured, robust tables", "11d", [(0, "e2_11d_ref12"), (0.5, "e2_11d_r1_tap005"),
                                                    (1, "e2_11d_r2_tap01"), (2, "e2_11d_r3_tap02")], "#08306b", "o", "-"),
    ("ideal, noisy-tap theorem", "11b", [(0.5, "e2_11b_tap005"), (1, "e2_11b_tap01"), (2, "e2_11b_tap02")],
     "#2b7bba", "s", "--"),
    ("noise ignored", "11", [(0.5, "e2_11_tap005"), (1, "e2_11_tap01"), (2, "e2_11_tap02")], "#8cb8d8", "^", ":"),
]
rej = 0; tests = 0
for e in A:
    for f, v in A[e]["files"].items():
        for k, s in v["settings"].items():
            if "|pac|" in k and "|sub_" not in k and s.get("reject_5pct") is not None:
                tests += 1; rej += int(bool(s["reject_5pct"]))
print(f"E2-11 family: per-chain tests of pac {tests}, rejections {rej}; Holm subgroups:",
      {e: A[e]["holm"] for e in A})
ylow = {}
for eps, yo in (("0.01", 0), ("0.001", 0)):
    for lab, e, pts, col, mk, ls in FAM:
        x = [p[0] for p in pts]
        y = [arm(e, s)[KEY.format(eps=eps)]["cert_frac"] for _, s in pts]
        axd.plot(x, y, color=col, ls=ls, marker=mk, ms=3.4, mfc=col, mec=col, lw=1.0, zorder=3)
        ylow[eps] = min(ylow.get(eps, 1.0), y[-1])
        print(f"  eps {eps} {e}: " + ", ".join(f"eta {a}%: {b:.4f}" for a, b in zip(x, y)))
    s4 = arm("11d", "e2_11d_r4_tap01_com02")[KEY.format(eps=eps)]["cert_frac"]
    axd.plot(1, s4, ls="", marker="D", ms=3.6, mfc="white", mec="#08306b", mew=0.8, zorder=4)
    print(f"  eps {eps} 11d r4 (1% + common 2%): {s4:.4f}")
    c0 = arm("11c", "e2_11c_tap01")[KEY.format(eps=eps)]["cert_frac"]
    print(f"  eps {eps} 11c scale-free (eta 1%): {c0:.4f}")
axd.set_xlim(-0.2, 2.2); axd.set_xticks([0, 0.5, 1, 2])
axd.set_ylim(0.68, 1.0); axd.set_yticks(np.arange(0.70, 1.001, 0.05))
axd.set_xlabel("Tap error $\\eta$ (%)")
axd.set_ylabel("Certified fraction of slots")
ytop = arm("11d", "e2_11d_ref12")[KEY.format(eps="0.01")]["cert_frac"]
axd.text(2.15, ytop + 0.006, "$\\varepsilon = 10^{-2}$", fontsize=7, ha="right", va="bottom")
axd.text(2.15, ylow["0.001"] - 0.012, "$\\varepsilon = 10^{-3}$", fontsize=7, ha="right", va="top")   # below its group
c2 = arm("11c", "e2_11c_tap01")[KEY.format(eps="0.01")]["cert_frac"]
c3 = arm("11c", "e2_11c_tap01")[KEY.format(eps="0.001")]["cert_frac"]
axd.text(-0.12, 0.704, f"scale-free:\n{c2:.3f} / {c3:.3f}", fontsize=7, ha="left", va="bottom",
         color=fs.MUTED)
fs.panel(axd, "d", x=0.0, y=1.01, ha="left")

ha_ = [Line2D([], [], **fs.mstyle("ours", "gg", ms=3.2), ls="", label="$\\geq 30$ losses"),
       Line2D([], [], color="#9cc3e0", marker="o", ms=2.4, ls="", label="$<30$ losses")]
axc.legend(handles=ha_, loc="upper left", bbox_to_anchor=(0.0, 0.84), handletextpad=0.1, borderaxespad=0.15,
           labelspacing=0.2, fontsize=7)
hb = [Line2D([], [], color=col, ls=ls, marker=mk, ms=3.4, lw=1.0, label=lab) for lab, e, pts, col, mk, ls in FAM]
hb.append(Line2D([], [], ls="", marker="D", ms=3.6, mfc="white", mec="#08306b", mew=0.8, label="+ common gain 2%"))
axd.legend(handles=hb, loc="center left", bbox_to_anchor=(0.0, 0.62), handletextpad=0.25, labelspacing=0.2, fontsize=7,
           handlelength=1.3, borderaxespad=0.3)
fs.save(fig, OUTNAME)
