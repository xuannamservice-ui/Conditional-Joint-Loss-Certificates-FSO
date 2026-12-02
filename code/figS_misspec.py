"""Fig. S (single column), HOOK for E2-14 (parameter misspecification; GG-port, tau_c = 10 ms, reduced E2-4 runs).

Produced only when the E2-14 analysis exists: $FIGDATA/e2/digest/an_E2-14.json, written by
    python3 ~/jsac_paper1/scratch_digest/an_delay.py E2-14 ~/jsac_paper1/results/e2/digest/an_E2-14.json \
        ~/jsac_paper1/results/e2/e2_14_*        (stems without extension)
and copied by fig_fetch_data.sh. Until then the script prints "pending" and writes nothing.

(a) Certified fraction of slots and (b) realized loss / sum of certificates on certified slots (log; > 1 = the
certificate under-covers, the margin needed is that ratio), against the factor applied to the certificate's (alpha, beta)
(both scaled: solid; alpha only: dashed; beta only: dotted); the correctly specified run (factor 1) is the base run.
Filled = per-chain test not rejected, open = rejected at 5%. Extra points: half-sigma_e table (x = 'se/2') and the
2.5-ms table on the 10-ms data ('swap'), drawn at the right edge. Key: T8R11 pair, tau = 1, sigma_e = 0.01, eps given.
"""
import json
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.setup()
SRC = os.environ.get("E214", os.path.join(fs.E2, "digest", "an_E2-14.json"))
if not os.path.exists(SRC):
    print(f"E2-14 pending: {SRC} not found; nothing written")
    sys.exit(0)
A = json.load(open(SRC))
CFG = sys.argv[1] if len(sys.argv) > 1 else "T8R11|(-1,+1)"
EPS = ["0.01", "0.001"]
pat = re.compile(r"e2_14_(ab|a|b)([0-9.]+)$")
rows = {}         # (family, factor) -> settings dict
extra = {}
for f, v in A["files"].items():
    stem = f.rstrip("/").split("/")[-1]
    m = pat.search(stem)
    if m:
        rows[(m.group(1), float(m.group(2)))] = v["settings"]
    elif stem.endswith("base_swap"):
        rows[("base", 1.0)] = v["settings"]
        extra["swap"] = (v["settings"], "pac_mismatch")
    elif stem.endswith("se_half"):
        extra["se/2"] = (v["settings"], "pac")
fig, (axa, axb) = plt.subplots(1, 2, figsize=(fs.COL1, 2.3))
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.19, top=0.80, wspace=0.45)
FAM = {"ab": ("$\\alpha,\\beta$ scaled", "-", "o"), "a": ("$\\alpha$ only", "--", "s"), "b": ("$\\beta$ only", ":", "^")}
EC = {"0.01": "#4a98c9", "0.001": "#08306b"}
for eps in EPS:
    for fam, (lab, ls, mk) in FAM.items():
        pts = sorted([(k[1], s) for k, s in rows.items() if k[0] == fam] + ([(1.0, rows[("base", 1.0)])] if ("base", 1.0) in rows else []))
        xs, cf, rt, rej = [], [], [], []
        for x, s in pts:
            r = s.get(f"{CFG}|1|0.01|pac|{eps}")
            if r is None:
                continue
            xs.append(x); cf.append(r["cert_frac"]); rt.append(max(r.get("loss_over_cert", np.nan), 1e-4)); rej.append(bool(r["reject_5pct"]))
            print(f"E2-14 {fam} x{x:g} eps {eps}: cert_frac {r['cert_frac']:.4f} loss/cert {r.get('loss_over_cert')} reject {r['reject_5pct']}")
        if not xs:
            continue
        axa.plot(xs, cf, color=EC[eps], ls=ls, lw=1.0)
        axb.plot(xs, rt, color=EC[eps], ls=ls, lw=1.0)
        for x, c, q, j in zip(xs, cf, rt, rej):
            for ax, y in ((axa, c), (axb, q)):
                ax.plot(x, y, ls="", marker=mk, ms=3.4, color=EC[eps], mec=EC[eps], mfc="white" if j else EC[eps])
    for i, (name, (s, meth)) in enumerate(extra.items()):
        r = s.get(f"{CFG}|1|0.01|{meth}|{eps}")
        if r is None:
            continue
        x = 2.6 + 0.35 * i
        axa.plot(x, r["cert_frac"], ls="", marker="D", ms=3.4, color=EC[eps], mfc="white" if r["reject_5pct"] else EC[eps])
        axb.plot(x, max(r.get("loss_over_cert", np.nan), 1e-4), ls="", marker="D", ms=3.4, color=EC[eps],
                 mfc="white" if r["reject_5pct"] else EC[eps])
        print(f"E2-14 {name} eps {eps}: cert_frac {r['cert_frac']:.4f} loss/cert {r.get('loss_over_cert')} reject {r['reject_5pct']}")
for ax in (axa, axb):
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.8, 1, 1.25, 2] + [2.6 + 0.35 * i for i in range(len(extra))])
    ax.set_xticklabels(["0.5", "0.8", "1", "1.25", "2"] + list(extra.keys()), fontsize=7, rotation=0)
    ax.minorticks_off()
    ax.set_xlabel("factor on $(\\alpha,\\beta)$")
axa.set_ylabel("Certified fraction"); axa.set_ylim(0, 1)
axb.set_yscale("log"); axb.axhline(1, color=fs.MUTED, lw=0.7); axb.set_ylabel("Loss / sum of certificates")
fs.panel(axa, "a", x=0.0, y=1.01, ha="left"); fs.panel(axb, "b", x=0.0, y=1.01, ha="left")
h = [Line2D([], [], color=fs.MUTED, ls=ls, marker=mk, ms=3.4, label=lab) for lab, ls, mk in FAM.values()]
h += [Line2D([], [], color=EC[e], lw=1.0, label=f"$\\varepsilon = {e}$") for e in EPS]
h.append(Line2D([], [], ls="", marker="o", ms=3.4, color=fs.MUTED, mfc="white", label="open: rejected"))
fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=0.6, handletextpad=0.3,
           labelspacing=0.2)
fs.save(fig, "figS_misspec.png")
