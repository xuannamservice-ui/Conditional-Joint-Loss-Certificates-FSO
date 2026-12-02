"""Fig. 1 (double column): mode-multiplexed IM/DD FSO link (a) and the certificate-based allocation loop (b). PNG 300 dpi.

Transmitter as in Section II: one uncooled monolithic laser array, M carriers 125 GHz apart inside one CWDM band, no
wavelength control and no tracking filter (the sorter, not a filter, separates the streams), OOK per laser plus a pilot
tone f_n on every laser in every slot. Diagram only: no result numbers. (Previous version: old_e1_figs/fig_system_prev.py.)
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle, FancyArrowPatch  # noqa: E402

import figstyle as fs  # noqa: E402

fs.setup()
plt.rcParams.update({"axes.grid": False})
out = sys.argv[1] if len(sys.argv) > 1 else None
INK, MUTED = "#1f2933", "#4b5563"
PHY, PHYF = "#1f5f99", "#eaf2fa"        # physical link
CTL, CTLF = "#a8491a", "#fcf0e7"        # certificate and allocation
MON, MONF = "#6d3a8e", "#f3ecf8"        # monitor
fig = plt.figure(figsize=(fs.COL2, 2.95))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 41.2); ax.axis("off")
T, S, SS = 7.6, 7.0, 7.0     # title / sub / small font sizes (pt at print size)


def box(x, y, w, h, title=None, sub=None, ec=PHY, fc=PHYF, lw=0.9, ty=None, sy=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", ec=ec, fc=fc, lw=lw))
    if title:
        ax.text(x + w / 2, ty if ty else y + h - 1.6, title, ha="center", va="center", fontsize=T, color=INK,
                weight="bold")
    if sub:
        ax.text(x + w / 2, sy if sy else y + h * 0.40, sub, ha="center", va="center", fontsize=S, color=MUTED,
                linespacing=1.15)


def arrow(p, q, color=INK, lw=0.9, ls="-", ms=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


# ======================= (a) physical link =======================
YB, H = 21.6, 16.4                       # bottom and height of the link row
ax.text(0.6, 40.2, "(a)", fontsize=8, weight="bold", color=INK, va="center")
ax.text(3.6, 40.2, "link, slot $t$", fontsize=S, color=PHY, va="center")

# --- transmitter: uncooled monolithic array + OOK + pilot tones, spectrum inset, LG mux
TX1 = 26.8
box(0.8, YB, TX1 - 0.8, H, "Transmitter", ec=PHY, fc=PHYF, ty=36.5)
chip_x, chip_y, chip_w, chip_h = 3.4, 29.5, 4.6, 5.7
ax.add_patch(Rectangle((chip_x, chip_y), chip_w, chip_h, fc="white", ec=PHY, lw=0.8))
for i, lab in enumerate(["$\\nu_1$", "$\\nu_2$", "$\\vdots$", "$\\nu_M$"]):
    yy = chip_y + chip_h - 0.8 - i * 1.37
    if lab != "$\\vdots$":
        ax.add_patch(Rectangle((chip_x + 0.45, yy - 0.28), chip_w - 0.9, 0.56, fc=PHY, ec="none", alpha=0.85))
        ax.plot([chip_x + chip_w, chip_x + chip_w + 0.8], [yy, yy], color=PHY, lw=0.7)
        xs = np.linspace(chip_x + chip_w + 0.8, chip_x + chip_w + 3.0, 60)
        ax.plot(xs, yy + 0.3 * np.sign(np.sin((xs - xs[0]) * 7.0 + 0.3)), color=PHY, lw=0.6)     # OOK
    ax.text(chip_x - 0.3, yy, lab, ha="right", va="center", fontsize=SS, color=INK)
for r in (0.65, 1.1, 1.55):
    ax.add_patch(Circle((15.2, 32.35), r, fill=False, ec=PHY, lw=0.8))
arrow((chip_x + chip_w + 3.2, 32.35), (13.5, 32.35), color=PHY, ms=5)
ax.text(17.2, 32.35, "LG mode\nmux, $\\ell_1..\\ell_M$", ha="left", va="center", fontsize=SS, color=MUTED, linespacing=1.0)
# spectrum inset: one CWDM band, M lines 125 GHz apart
sx0, sx1, sy0, sy1 = 2.0, 9.6, 22.3, 28.6
ax.add_patch(Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, fc="white", ec="#9aa5b1", lw=0.5))
ax.plot([sx0 + 0.4, sx1 - 0.4], [sy0 + 0.9, sy0 + 0.9], color=INK, lw=0.5)
ax.text(sx1 - 0.5, sy0 + 0.45, "$\\lambda$", ha="right", va="center", fontsize=SS, color=INK)
ax.add_patch(Rectangle((sx0 + 0.8, sy0 + 0.9), sx1 - sx0 - 1.6, 4.4, fc=PHY, ec="none", alpha=0.10))
xl = np.linspace(sx0 + 2.0, sx0 + 5.6, 6)
for xv in xl:
    ax.plot([xv, xv], [sy0 + 0.9, sy0 + 3.9], color=PHY, lw=0.9)
ax.text((sx0 + sx1) / 2, sy1 - 0.65, "CWDM", ha="center", va="center", fontsize=SS, color=MUTED)
ax.text(10.6, (sy0 + sy1) / 2 + 0.1,
        "uncooled monolithic array,\nOOK + pilot tone $f_n$;\n$M$ carriers 125 GHz apart\nin one CWDM band; no $\\lambda$\ncontrol, no tracking filter",
        ha="left", va="center", fontsize=SS, color=MUTED, linespacing=1.05)

# --- turbulent channel
cx0, cx1 = 28.4, 41.4
box(cx0, YB, cx1 - cx0, H, "Turbulent channel", ec="#7a8794", fc="#f3f5f7", ty=36.5)
yy = np.linspace(28.6, 34.4, 80)
for xc in (31.4, 34.9, 38.4):
    ax.plot(xc + 0.7 * np.sin(yy * 1.7 + xc), yy, color="#7a8794", lw=0.8)
ax.add_patch(Polygon([[28.9, 30.9], [40.9, 29.3], [40.9, 34.0], [28.9, 32.5]], closed=True, fc=PHY, alpha=0.10, ec="none"))
ax.text((cx0 + cx1) / 2, 24.9, "phase $\\Psi_t\\rightarrow$ coupling\n$\\mathbf{C}_t$; scintillation\n$X_t,\\,Y_{n,t}$",
        ha="center", va="center", fontsize=S, color=MUTED, linespacing=1.1)
arrow((TX1 + 0.2, 32.35), (cx0, 32.35), color=PHY)

# --- receiver: tap before sorter, sorter + PDs, equalizer, decoder
box(43.0, 31.2, 13.2, 6.8, "Power tap", "lock-in at $f_n\\rightarrow I_{n,t}$", sy=33.2)
box(43.0, YB, 13.2, 8.4, "Mode sorter", "$N_r$ ports + PDs", ty=27.6, sy=24.4)
for j in range(5):
    ax.plot([56.4, 58.0], [22.8 + 1.4 * j, 22.8 + 1.4 * j], color=PHY, lw=0.6)
box(58.2, YB, 14.0, H, "MMSE equalizer")
ax.text(65.2, 33.4, "pilots $\\rightarrow\\hat{\\mathbf{G}}_t$", ha="center", fontsize=S, color=MUTED)
ax.text(65.2, 29.6, "stream $n$ fails if", ha="center", fontsize=S, color=MUTED)
ax.text(65.2, 26.9, "$\\gamma_n<\\gamma_{\\mathrm{th}}$", ha="center", fontsize=S, color=MUTED)
box(74.2, YB, 25.0, H, "Cross-mode protection")
for j, (lab, fail) in enumerate([("$\\ell_{-2}$", True), ("$\\ell_{-1}$", True), ("$\\ell_{+1}$", False), ("$\\ell_{+2}$", True)]):
    x = 77.4 + 4.8 * j
    ax.add_patch(Rectangle((x, 30.2), 3.8, 2.6, fc="#fbe3e1" if fail else "#e2f3e5", ec="#9aa5b1", lw=0.6))
    ax.text(x + 1.9, 31.5, lab, ha="center", va="center", fontsize=SS)
ax.text(86.7, 27.4, "repetition / MDS on $\\mathcal{R}$", ha="center", fontsize=S, color=MUTED)
ax.text(86.7, 24.6, "loss $\\mathcal{L}_t(\\mathcal{R},r)$", ha="center", fontsize=S, color=MUTED)
arrow((41.4, 33.4), (43.0, 34.6), color=PHY)
arrow((41.4, 29.6), (43.0, 26.0), color=PHY)
arrow((72.4, 31.6), (74.2, 31.6), color=PHY)

# ======================= (b) allocation loop =======================
ax.add_patch(FancyBboxPatch((0.8, 0.5), 98.4, 15.8, boxstyle="round,pad=0.2,rounding_size=1.2", ec="none", fc="#fbf7f3"))
ax.text(13.4, 15.6, "(b)", fontsize=8, weight="bold", color=INK, va="center")
ax.text(16.4, 15.6, "allocation, decided at the end of slot $t-\\tau$", fontsize=S, color=CTL, va="center")
YB2, H2 = 3.4, 10.0
box(3.0, YB2, 17.4, H2, "Observations", "pilot estimate $\\hat{\\mathbf{G}}_{t-\\tau}$\npowers $I_{n,t-\\tau}$, all $M$\ncarriers, every slot",
    ec=CTL, fc=CTLF, sy=YB2 + 4.0)
box(23.4, YB2, 24.6, H2, "PAC certificate $\\bar{B}_t(u)$",
    "scintillation: exact, GIG posterior\nof the common factor\ngeometry: statistic $S^u$, table $\\hat{G}^u$",
    ec=CTL, fc=CTLF, sy=YB2 + 4.0)
box(51.0, YB2, 21.0, H2, "Allocation", "certified set $\\bar{B}_t(u)\\leq\\varepsilon$\nmin $Q_tP(u)-VR(u)$\nmodes, power, code",
    ec=CTL, fc=CTLF, sy=YB2 + 4.0)
box(75.4, YB2, 21.8, H2, "Runtime monitor", "betting martingale on\nlosses vs claims;\nalarm $\\rightarrow$ fallback",
    ec=MON, fc=MONF, sy=YB2 + 4.0)
arrow((20.6, 8.6), (23.4, 8.6), color=CTL)
arrow((48.2, 8.6), (51.0, 8.6), color=CTL)
arrow((72.2, 8.6), (75.4, 8.6), color=MON, ls="--")
# observation bus (dashed): tap + equalizer -> observations
ax.plot([49.6, 49.6, 11.7], [21.2, 19.6, 19.6], color=CTL, lw=0.9, ls="--")
ax.plot([65.2, 65.2, 49.6], [21.2, 19.6, 19.6], color=CTL, lw=0.9, ls="--")
arrow((11.7, 19.6), (11.7, 14.0), color=CTL, ls="--")
# label below the bus (clear of the transmitter / channel box borders above it)
ax.text(30.5, 19.0, "observations $\\hat{\\mathbf{G}}_{t-\\tau},\\ I_{n,t-\\tau}$ (delay $\\tau\\geq1$)", fontsize=S,
        color=CTL, ha="center", va="top")
# decision back to the transmitter (solid)
ax.plot([61.5, 61.5, 1.6, 1.6], [3.2, 1.3, 1.3, 19.0], color=CTL, lw=1.1)
arrow((1.6, 19.0), (1.6, 21.4), color=CTL, lw=1.1)
ax.text(31.5, 2.2, "configuration $u_t$ (modes, power, code) applied in slot $t$", fontsize=S, color=CTL,
        ha="center", va="center")
arrow((86.7, 21.4), (86.7, 14.0), color=MON, ls="--")
ax.text(87.6, 17.6, "observed losses", fontsize=S, color=MON, va="center")
path = out or fs.os.path.join(fs.OUT, "fig_system.png")
fig.savefig(path, dpi=300)
print("saved", path)
