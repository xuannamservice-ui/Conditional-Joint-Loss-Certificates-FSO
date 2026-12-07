"""E3-4: the certificate near the decision boundary on wave-optics frozen-flow pairs (E2-9 outputs, no new draws).

Frozen flow translates the screens, so slot t is close to a deterministic function of the full state of slot t-1 and
continuations from one state do not exist in this model; the test is therefore bin-averaged over independent pairs
(each pair from fresh screens): for each file (law, tau_c), configuration, protected set and eps, the pairs with a
certificate in the bins [eps/10, eps/3), [eps/3, eps] and (eps, 3 eps] (the last one is not certified and is shown for
calibration only), overall and in two subgroups fixed before the analysis: the lowest decile of the summed pilot power
at t-1 (sum_n Pap0_n over the pairs of the file) and the lowest decile of the geometry statistic f of the configuration.
Per cell: pairs, losses, mean certificate, loss frequency with its one-sided 95% Clopper-Pearson upper limit, and the
exact one-sided p-value of the losses under independent Bernoulli(certificate) losses (Poisson-binomial tail,
dynamic programming). The quantity held fixed is the bin of the
certificate (and the subgroup); conclusions are about the average loss probability within the bin.
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats


def pb_sf_abs(k, p):
    if k <= 0:
        return 1.0
    f = np.zeros(k + 1)
    f[0] = 1.0
    for q in p:
        top = f[k] + f[k - 1] * q
        f[1:k] = f[1:k] * (1 - q) + f[:k - 1] * q
        f[0] *= 1 - q
        f[k] = top
    return float(f[k])


def cp_up(k, n, conf=0.95):
    return 1.0 if n == 0 or k >= n else float(stats.beta.ppf(conf, k + 1, n - k))


def main(a):
    out = {"experiment": "E3-4 decision-boundary bins on frozen-flow wave-optics pairs", "results": {}}
    for law in ("wo", "gg"):
        for tc in ("10", "2.5"):
            fn = os.path.join(a.dir, f"e2_ff_{law}_tc{tc}.npz")
            if not os.path.exists(fn):
                continue
            d = np.load(fn)
            shards = sorted(glob.glob(os.path.join(a.dir, f"ff_tc{tc}_[0-9][0-9][0-9].npz")))
            pap = np.concatenate([np.load(s)["Pap0"] for s in shards])
            keys = sorted({k.rsplit("|", 1)[0] for k in d.files})
            n = d[keys[0] + "|pac"].shape[0]
            if pap.shape[0] < n:
                raise SystemExit(f"{fn}: {pap.shape[0]} pilot rows for {n} pairs")
            S = pap[:n].sum(1)
            lowS = S <= np.quantile(S, 0.1)
            for key in keys:
                cert, lost, f = d[key + "|pac"], d[key + "|lost"].astype(bool), d[key + "|f"]
                lowf = f <= np.quantile(f, 0.1)
                for e in a.eps:
                    for bname, lo, hi in (("[e/10,e/3)", e / 10, e / 3), ("[e/3,e]", e / 3, e * (1 + 1e-12)),
                                          ("(e,3e]", e * (1 + 1e-12), 3 * e)):
                        inb = (cert >= lo) & (cert < hi)
                        for gname, g in (("all", np.ones(n, bool)), ("low_pilot_10%", lowS), ("low_f_10%", lowf)):
                            m = inb & g
                            k_, nn = int(lost[m].sum()), int(m.sum())
                            r = {"pairs": nn, "losses": k_, "mean_cert": float(cert[m].mean()) if nn else None,
                                 "loss_freq": k_ / nn if nn else None, "loss_freq_cp95": cp_up(k_, nn),
                                 "expected_losses": float(cert[m].sum()),
                                 "p_value_losses_vs_cert": pb_sf_abs(k_, cert[m]) if nn else None}
                            out["results"][f"{law}|tc{tc}|{key}|{e:g}|{bname}|{gname}"] = r
    rows = out["results"]
    for k, r in rows.items():
        if r["pairs"]:
            print(f"{k:62s} n={r['pairs']:6d} L={r['losses']:4d} E={r['expected_losses']:8.2f} "
                  f"freq={r['loss_freq']:.2e} cp95={r['loss_freq_cp95']:.2e} p={r['p_value_losses_vs_cert']:.3g}")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/jsac_paper1/results/e2/ff"))
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-2, 1e-3])
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
