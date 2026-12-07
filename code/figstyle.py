"""Shared style for the figures of paper 1 (IEEE TWC, two-column).

Every fig_*.py / figS_*.py imports this module. It fixes
  * the print sizes (single column 3.5 in, double column 7.16 in), fonts >= 7 pt at print size, lines ~1 pt;
  * one colour + marker + line style per policy, the same in every figure (Okabe-Ito hues, validated with the
    dataviz palette checker: lightness/chroma PASS, worst all-pairs CVD dE 7.6 -> always paired with distinct
    markers/line styles, which also carry the identity in grayscale);
  * one fill convention per scintillation law: GG-port = filled marker, WO = open marker;
  * the data and output folders.

Data folder: $FIGDATA (default: the local cache filled by fig_fetch_data.sh). Output folder: $FIGOUT (default: the
paper root, next to main.tex). Nothing here contains a result number.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

DATA = os.environ.get(
    "FIGDATA",
    "/private/tmp/claude-501/-Users-illusorius-Documents-IEEE-Transactions-LaTeX2e-templates-and-instructions/"
    "6bbe9671-4dd6-478a-96ba-d26e1dd3cb87/scratchpad/figdata")
OUT = os.environ.get("FIGOUT", "<local>")
E2 = os.path.join(DATA, "e2")

COL1, COL2 = 3.5, 7.16          # IEEE column / text width (in)

INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"

# policy -> (label, colour, marker, line style). Same everywhere.
POL = {
    "ours":      ("Ours (stratified PAC)", "#0072B2", "o", "-"),
    "ours_k1":   ("Ours, single margin",    "#0072B2", "s", ":"),
    "plugin":    ("Plug-in",                "#D55E00", "^", "--"),
    "conformal": ("Conformal",              "#009E73", "D", "-."),
    "B1":        ("Cell-wise conformal",    "#CC79A7", "P", (0, (5, 1.5))),
    "B2":        ("Nearest neighbor",       "#E69F00", "v", (0, (1, 1.2))),
    "B3":        ("Plug-in + calibrated margin", "#8C564B", "<", (0, (6, 2, 1, 2))),
    "maxrate":   ("Max-rate (no check)",    "#56B4E9", "X", (0, (3, 1, 1, 1, 1, 1))),
    "longterm":  ("Long-term (claim = $\\varepsilon$)", "#7f7f7f", "h", (0, (4, 2))),
    "oracle_cp": ("Oracle (exact state, CP)", "#000000", "*", "-"),
}
SHORT = {"ours": "Ours", "ours_k1": "Ours, single margin", "plugin": "Plug-in", "conformal": "Conformal",
         "B1": "Cell-wise conformal", "B2": "Nearest neighbor", "B3": "Plug-in + margin", "maxrate": "Max-rate", "longterm": "Long-term", "oracle_cp": "Oracle"}
LAW_FILL = {"gg": True, "wo": False}
LAW_NAME = {"gg": "GG-port", "wo": "WO"}


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.0,
        "lines.markersize": 4.0,
        "errorbar.capsize": 0,
        "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "savefig.dpi": 300,
        "figure.dpi": 100,
        "axes.spines.top": True, "axes.spines.right": True,
    })


def mstyle(policy, law="gg", ms=4.0, **kw):
    """Marker kwargs for a policy under a law (filled for GG-port, open for WO)."""
    lab, c, m, ls = POL[policy]
    d = dict(color=c, marker=m, ms=ms, mec=c, mfc=c if LAW_FILL[law] else "white", mew=0.8)
    d.update(kw)
    return d


def panel(ax, letter, x=-0.02, y=1.02, ha="right", va="bottom", **kw):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha=ha, va=va, fontsize=8, fontweight="bold", color=INK, **kw)


def cp(k, n, conf=0.95):
    """Two-sided Clopper-Pearson interval of k/n."""
    k = np.asarray(k, float); n = np.asarray(n, float); a = 1 - conf
    lo = np.where(k > 0, stats.beta.ppf(a / 2, k, n - k + 1), 0.0)
    hi = np.where(k < n, stats.beta.ppf(1 - a / 2, k + 1, n - k), 1.0)
    return lo, hi


def cp_upper(k, n, conf=0.95):
    """One-sided upper Clopper-Pearson limit."""
    k = np.asarray(k, float); n = np.asarray(n, float)
    return np.where(k < n, stats.beta.ppf(conf, k + 1, n - k), 1.0)


def poisson_ci(k, conf=0.95):
    """Exact (Garwood) two-sided interval of a Poisson mean."""
    k = np.asarray(k, float); a = 1 - conf
    lo = np.where(k > 0, stats.chi2.ppf(a / 2, 2 * k) / 2, 0.0)
    hi = stats.chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return lo, hi


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f"saved {path}  ({w:.2f} x {h:.2f} in)")
    return path
