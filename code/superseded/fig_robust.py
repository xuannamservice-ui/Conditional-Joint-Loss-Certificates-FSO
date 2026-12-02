"""Fig. 6 (single column): validity outside the model of the theorems.

(a) Wave optics (E2-1): split-step loss frequency (5x10^5 transmissions per point, shards 25-49) against the certificate
    computed from the Zernike model (10^6 screens), every point with >= 1 loss, both laws (GG-port filled, WO open),
    T6R11/T8R11/T8R8/... x protected sets x 4 SNR offsets. Points with >= 30 losses (the tested ones) in full colour.
    Bars: 95% Clopper-Pearson.
(b) Noisy power taps (E2-11, -11b, -11d, -11c): certified fraction of slots, T8R11 pair (-1,+1), tau = 1,
    sigma_e = 0.01, GG-port, tau_c = 10 ms, against the relative tap error eta, at eps = 1e-2 and 1e-3.
Data: results/e2/e2_1_{gg,wo}.json; results/e2/digest/an_E2-11{,b,c,d}.json.
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
fig, (axa, axb) = plt.subplots(1, 2, figsize=(fs.COL1, 2.2), gridspec_kw=dict(width_ratios=[1.0, 1.0]))
fig.subplots_adjust(left=0.13, right=0.975, bottom=0.175, top=0.94, wspace=0.42)

# ---------- (a) split-step ----------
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
        axa.errorbar(c[sel], f[sel], yerr=[f[sel] - lo[sel], hi[sel] - f[sel]], fmt=mk, elinewidth=0.6,
                     zorder=3 if tested else 2, **st)
    r = c[L >= 30] / f[L >= 30]
    print(f"E2-1 {law}: points {len(P)}, with losses {keep.sum()}, tested (>=30) {int((L >= 30).sum())} "
          f"(file: {d['tested_A']}), fails A {len(d['fails_A'])}, C {len(d['fails_C'])}; "
          f"cert/freq min {r.min():.2f} median {np.median(r):.2f} max {r.max():.1f}")
axa.plot([LO, 1], [LO, 1], color=fs.MUTED, lw=0.7, zorder=0)
axa.set_xscale("log"); axa.set_yscale("log")
axa.set_xlim(LO, 0.3); axa.set_ylim(LO, 0.3)
axa.set_xticks([1e-6, 1e-4, 1e-2]); axa.set_yticks([1e-6, 1e-4, 1e-2])
axa.set_xlabel("Certificate (Zernike model)")
axa.set_ylabel("Split-step loss frequency")
axa.text(0.04, 0.96, "split-step,\nout of sample", transform=axa.transAxes, fontsize=7, color=fs.MUTED, ha="left",
         va="top", linespacing=0.95)
fs.panel(axa, "a", x=0.0, y=1.01, ha="left")

# ---------- (b) noisy taps ----------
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
for eps, yo in (("0.01", 0), ("0.001", 0)):
    for lab, e, pts, col, mk, ls in FAM:
        x = [p[0] for p in pts]
        y = [arm(e, s)[KEY.format(eps=eps)]["cert_frac"] for _, s in pts]
        axb.plot(x, y, color=col, ls=ls, marker=mk, ms=3.4, mfc=col, mec=col, lw=1.0, zorder=3)
        print(f"  eps {eps} {e}: " + ", ".join(f"eta {a}%: {b:.4f}" for a, b in zip(x, y)))
    s4 = arm("11d", "e2_11d_r4_tap01_com02")[KEY.format(eps=eps)]["cert_frac"]
    axb.plot(1, s4, ls="", marker="D", ms=3.6, mfc="white", mec="#08306b", mew=0.8, zorder=4)
    print(f"  eps {eps} 11d r4 (1% + common 2%): {s4:.4f}")
    c0 = arm("11c", "e2_11c_tap01")[KEY.format(eps=eps)]["cert_frac"]
    print(f"  eps {eps} 11c scale-free (eta 1%): {c0:.4f}")
axb.set_xlim(-0.2, 2.2); axb.set_xticks([0, 0.5, 1, 2])
axb.set_ylim(0.70, 1.0)
axb.set_xlabel("Tap error $\\eta$ (%)")
axb.set_ylabel("Certified fraction of slots")
ytop = arm("11d", "e2_11d_ref12")[KEY.format(eps="0.01")]["cert_frac"]
ybot = arm("11d", "e2_11d_ref12")[KEY.format(eps="0.001")]["cert_frac"]
axb.text(2.15, ytop + 0.012, "$\\varepsilon = 10^{-2}$", fontsize=7, ha="right", va="bottom")
axb.text(2.15, ybot + 0.012, "$\\varepsilon = 10^{-3}$", fontsize=7, ha="right", va="bottom")
c2 = arm("11c", "e2_11c_tap01")[KEY.format(eps="0.01")]["cert_frac"]
c3 = arm("11c", "e2_11c_tap01")[KEY.format(eps="0.001")]["cert_frac"]
axb.text(-0.12, 0.702, f"scale-free stat., off scale:\n{c2:.3f} / {c3:.3f}", fontsize=7, ha="left", va="bottom",
         color=fs.MUTED)
fs.panel(axb, "b", x=0.0, y=1.01, ha="left")

ha_ = [Line2D([], [], **fs.mstyle("ours", "gg", ms=3.2), ls="", label="$\\geq 30$ losses"),
       Line2D([], [], color="#9cc3e0", marker="o", ms=2.4, ls="", label="$<30$ losses"),
       Line2D([], [], color=fs.MUTED, marker="o", ms=3.2, ls="", label="filled: GG-port"),
       Line2D([], [], color=fs.MUTED, marker="o", ms=3.2, mfc="white", ls="", label="open: WO")]
axa.legend(handles=ha_, loc="upper left", bbox_to_anchor=(0.0, 0.84), handletextpad=0.1, borderaxespad=0.15, labelspacing=0.2, fontsize=7,
           frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.15)
hb = [Line2D([], [], color=col, ls=ls, marker=mk, ms=3.4, lw=1.0, label=lab) for lab, e, pts, col, mk, ls in FAM]
hb.append(Line2D([], [], ls="", marker="D", ms=3.6, mfc="white", mec="#08306b", mew=0.8, label="+ common gain 2%"))
axb.legend(handles=hb, loc="center left", bbox_to_anchor=(-0.02, 0.585), handletextpad=0.3, labelspacing=0.2, fontsize=7,
           handlelength=1.7)
fs.save(fig, "fig_robust.png")
