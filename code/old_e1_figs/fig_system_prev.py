"""Fig. 1: mode-multiplexed IM/DD FSO link (top) and the certificate-based allocation loop (bottom). PNG, 300 dpi."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle, FancyArrowPatch

out = sys.argv[1] if len(sys.argv) > 1 else "fig_system.png"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "mathtext.fontset": "cm"})
INK, MUTED = "#1f2933", "#52606d"
PHY, PHYF = "#1f5f99", "#e8f1fa"        # physical link
CTL, CTLF = "#b4541a", "#fdf0e6"        # certificate and allocation
MON, MONF = "#7b3fa0", "#f4ecf8"        # monitor
fig = plt.figure(figsize=(7.16, 3.05))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 42.6); ax.axis("off")


def box(x, y, w, h, title, sub=None, ec=PHY, fc=PHYF, tsize=7.6, ssize=6.6, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", ec=ec, fc=fc, lw=lw))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=tsize, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=ssize, color=MUTED, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, color=INK, weight="bold")


def arrow(p, q, color=INK, lw=0.9, style="-|>", ls="-", rad=0.0, ms=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------- top: physical link ----------------
ax.text(1.0, 41.2, "(a) Mode-multiplexed IM/DD link, slot $t$", fontsize=7.8, color=PHY, weight="bold", va="center")
# transmitter: lasers with pilot tones
box(1.0, 24.0, 15.5, 15.0, "", ec=PHY, fc=PHYF)
ax.text(8.75, 37.0, "Transmitter", ha="center", fontsize=7.6, weight="bold", color=INK)
for i, y in enumerate([33.6, 30.9, 28.2]):
    ax.add_patch(Rectangle((2.6, y - 0.9), 3.6, 1.8, fc="white", ec=PHY, lw=0.7))
    ax.text(4.4, y, ["$\\nu_1$", "$\\nu_2$", "$\\nu_M$"][i], ha="center", va="center", fontsize=6.2)
    ax.plot([6.2, 7.6], [y, y], color=PHY, lw=0.7)
    xs = np.linspace(7.6, 9.6, 30); ax.plot(xs, y + 0.45 * np.sin((xs - 7.6) * 9), color=PHY, lw=0.6)
ax.text(6.6, 25.9, "free-running lasers,\npilot tones $f_n$", ha="center", va="center", fontsize=5.4, color=MUTED, linespacing=1.05)
# mode multiplexer: rings
for k, r in enumerate([0.8, 1.35, 1.9]):
    ax.add_patch(Circle((13.9, 31.0), r, fill=False, ec=PHY, lw=0.8))
ax.text(13.9, 27.9, "LG mux", ha="center", va="center", fontsize=5.6, color=MUTED)
# turbulent channel
ch_x0, ch_x1 = 19.0, 41.5
ax.add_patch(FancyBboxPatch((ch_x0, 24.0), ch_x1 - ch_x0, 15.0, boxstyle="round,pad=0.25,rounding_size=1.2", ec="#7a8794", fc="#f3f5f7", lw=0.8))
ax.text((ch_x0 + ch_x1) / 2, 37.0, "Turbulent channel", ha="center", fontsize=7.6, weight="bold", color=INK)
yy = np.linspace(28.6, 35.2, 80)
for xc in (23.5, 28.5, 33.5):
    ax.plot(xc + 0.9 * np.sin(yy * 1.7 + xc), yy, color="#7a8794", lw=0.8)
beam = Polygon([[19.6, 30.6], [38.2, 28.8], [38.2, 34.4], [19.6, 32.2]], closed=True, fc=PHY, alpha=0.10, ec="none")
ax.add_patch(beam)
ax.text((ch_x0 + ch_x1) / 2, 26.2, "phase $\\Psi_t\\rightarrow$ coupling $\\mathbf{C}_t$\nscintillation $X_t,\\,Y_{n,t}$", ha="center", va="center", fontsize=6.0, color=MUTED, linespacing=1.1)
arrow((16.7, 31.0), (19.0, 31.0), color=PHY)
# receiver: tap, sorter, PDs, equalizer, decoder
box(44.0, 33.0, 13.5, 6.0, "Power tap", "lock-in at $f_n$ $\\rightarrow I_{n,t}$")
box(44.0, 24.0, 13.5, 7.6, "Mode sorter", "$N_r$ ports + PDs")
for j in range(5):
    ax.plot([57.6, 59.2], [25.0 + 1.4 * j, 25.0 + 1.4 * j], color=PHY, lw=0.6)
box(59.6, 24.0, 15.0, 15.0, "", ec=PHY, fc=PHYF)
ax.text(67.1, 36.6, "MMSE equalizer", ha="center", fontsize=7.6, weight="bold", color=INK)
ax.text(67.1, 33.6, "pilots $\\rightarrow\\hat{\\mathbf{G}}_t$", ha="center", fontsize=6.6, color=MUTED)
ax.text(67.1, 30.6, "$\\gamma_n<\\gamma_{\\mathrm{th}}$", ha="center", fontsize=6.6, color=MUTED)
ax.text(67.1, 28.2, "fails stream $n$", ha="center", fontsize=6.2, color=MUTED)
box(77.0, 24.0, 22.0, 15.0, "", ec=PHY, fc=PHYF)
ax.text(88.0, 36.6, "Cross-mode decoder", ha="center", fontsize=7.6, weight="bold", color=INK)
# protected set illustration
for j, (lab, fail) in enumerate([("$\\ell_{-2}$", True), ("$\\ell_{-1}$", True), ("$\\ell_{+1}$", False), ("$\\ell_{+2}$", True)]):
    x = 80.0 + 4.4 * j
    ax.add_patch(Rectangle((x, 30.6), 3.4, 2.6, fc="#fde2e1" if fail else "#e3f4e6", ec="#9aa5b1", lw=0.6))
    ax.text(x + 1.7, 31.9, lab, ha="center", va="center", fontsize=6.0)
ax.text(88.0, 28.3, "repetition / MDS on $\\mathcal{R}$", ha="center", fontsize=6.2, color=MUTED)
ax.text(88.0, 26.0, "loss $\\mathcal{L}_t(\\mathcal{R},r)$", ha="center", fontsize=6.6, color=MUTED)
arrow((41.7, 33.0), (44.0, 35.0), color=PHY)
arrow((41.7, 29.0), (44.0, 27.8), color=PHY)
arrow((74.8, 31.5), (77.0, 31.5), color=PHY)

# ---------------- bottom: allocation loop ----------------
ax.add_patch(FancyBboxPatch((1.0, 0.6), 98.0, 19.4, boxstyle="round,pad=0.3,rounding_size=1.5", ec="none", fc="#fbf7f3"))
ax.text(23.0, 18.2, "(b) Certificate-based allocation, decided at the end of slot $t-\\tau$", fontsize=7.8, color=CTL, weight="bold", va="center")
box(3.5, 4.4, 17.0, 11.0, "Observations", "pilot estimate $\\hat{\\mathbf{G}}_{t-\\tau}$\npowers $I_{n,t-\\tau}$, all $M$\ncarriers, every slot", ec=CTL, fc=CTLF)
box(24.0, 4.4, 23.5, 11.0, "PAC certificate $\\bar{B}_t(u)$", "scintillation: exact, GIG posterior\nof the common factor\ngeometry: statistic $S^u$, table $\\hat{G}^u$", ec=CTL, fc=CTLF)
box(51.0, 4.4, 21.0, 11.0, "Allocation", "certified set $\\bar{B}_t(u)\\leq\\varepsilon$\nmin $Q_tP(u)-VR(u)$\nmodes, power, code", ec=CTL, fc=CTLF)
box(75.5, 4.4, 22.0, 11.0, "Runtime monitor", "betting martingale on\nlosses vs claims;\nalarm $\\rightarrow$ fallback", ec=MON, fc=MONF)
arrow((20.7, 9.9), (24.0, 9.9), color=CTL)
arrow((47.7, 9.9), (51.0, 9.9), color=CTL)
arrow((72.2, 9.9), (75.5, 9.9), color=MON, ls="--")
# observation taps from the link, decision back to the transmitter, losses to the monitor
# observation bus: receiver -> observations (dashed, orthogonal routing)
ax.plot([50.75, 50.75, 12.0], [23.6, 21.6, 21.6], color=CTL, lw=0.9, ls="--")
ax.plot([67.1, 67.1, 50.75], [23.6, 21.6, 21.6], color=CTL, lw=0.9, ls="--")
arrow((12.0, 21.6), (12.0, 15.6), color=CTL, ls="--")
ax.text(31.5, 22.0, "observations $\\hat{\\mathbf{G}}_{t-\\tau},\\ I_{n,t-\\tau}$", fontsize=6.4, color=CTL, ha="center", va="bottom")
# decision back to the transmitter (solid, orthogonal routing)
ax.plot([61.5, 61.5, 2.2, 2.2], [4.2, 1.6, 1.6, 20.0], color=CTL, lw=1.1)
arrow((2.2, 20.0), (2.2, 23.8), color=CTL, lw=1.1)
ax.text(32.0, 2.6, "configuration $u_t$ (modes, power, code) applied in slot $t$", fontsize=6.4, color=CTL, ha="center", va="center")
arrow((88.0, 23.8), (88.0, 15.6), color=MON, ls="--")
ax.text(89.0, 21.0, "observed\nlosses", fontsize=6.0, color=MON, va="center", linespacing=1.0)
fig.savefig(out, dpi=300)
print("saved", out)
