"""E2-16 (preregistration_E2.md, section 4b): loss right after a loss, from the after_loss_* fields of E2-6.

Input: <out>_run.npz of e2_alloc.py (no new simulation). Keys '<kind>|<eps>|<V>|<Pbar>|<field>' hold per-chain sums
(one entry per chain). The fields used, as e2_alloc.run accumulates them for every policy and slot t:
  slots, loss                     all slots / losses of the selected configuration (fallback slots included)
  cert_slots, cert_loss           accepted ('certified') slots / losses on them
  claim_sum                       sum over accepted slots of the policy's claim min(score(u_t), eps)
                                  (ours: the PAC certificate of u_t, <= eps on accepted slots)
  after_loss_slots                slots t whose slot t - 1 was lost by the SAME policy and chain (whatever the
                                  configuration of t - 1, fallback included; slot 0 never counts)
  after_loss_losses               losses among them
  after_loss_cert_slots/_losses   the same restricted to accepted slots t
Per policy key, pooled over chains:
  P(loss_t | loss_{t-1}) = sum after_loss_losses / sum after_loss_slots, two-sided 95% Clopper-Pearson interval;
  the same on accepted slots (after_loss_cert_*); ratios to the unconditional loss frequency (sum loss / sum slots) and
  to the unconditional frequency on accepted slots (sum cert_loss / sum cert_slots).
Preregistered test (as E2-4 / e2_alloc 'D_p_one_sided'): per chain D_c = losses - sum of certificates on the accepted
slots after a loss; z = mean(D) / (sd(D, ddof=1) / sqrt(n_chains)); one-sided p = 1 - Phi(z); reject at 5% (z > 1.645).
LIMITATION: e2_alloc does not accumulate the certificates on the after-loss accepted slots, so the exact sum is not in
the file. Two versions are reported:
  eps_bound    sum of certificates replaced by eps x after_loss_cert_slots. Every claim is <= eps on an accepted slot,
               so this is an upper bound of the sum per chain: D_c(eps_bound) <= D_c(exact). A rejection here is
               (up to the change of sd) a rejection of the exact test; a non-rejection does not imply one.
  chain_mean   sum of certificates replaced by after_loss_cert_slots x (claim_sum / cert_slots) of the chain, i.e. the
               chain's mean certificate on its accepted slots (a proxy: the certificates after a loss may differ).
For reference, test_all_cert_reference is the same test on all accepted slots with the recorded claims (identical to
e2_alloc's D_p_one_sided). The criterion applies to the 'ours' policies (and is reported for every policy, descriptively for the baselines).
Output: <out>_run_afterloss.json next to the npz and a compact table on stdout.
Usage: python3 e2_afterloss.py <run.npz> ... --label exploratory|confirmatory|smoke
numpy/scipy only.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy import stats

CONF = 0.95
ALPHA = 0.05
MIN_CERT = 30            # E2-4 conditional checks: groups with at least 30 certified slots
NEED = ("slots", "loss", "cert_slots", "cert_loss", "claim_sum", "after_loss_slots", "after_loss_losses",
        "after_loss_cert_slots", "after_loss_cert_losses")


def cp_two_sided(k, n, conf=CONF):
    k, n = int(round(k)), int(round(n))
    if n == 0:
        return [0.0, 1.0]
    a = 1.0 - conf
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def ztest(D):
    """One-sided test of E2-4 / e2_alloc: mean of per-chain D <= 0."""
    n = D.size
    Dm = float(D.mean())
    se = float(D.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    if se > 0:
        z = Dm / se
        p = float(stats.norm.sf(z))
    else:
        z = None
        p = 0.0 if Dm > 0 else 1.0
    return {"D_mean": Dm, "D_se": se, "z": z, "p_one_sided": p, "reject_5pct": bool(p < ALPHA)}


def ratio(a, b):
    return float(a / b) if b > 0 else None


def analyse(path, label):
    d = np.load(path)
    keys = sorted({"|".join(k.split("|")[:4]) for k in d.files})
    out = {"experiment": "E2-16 loss after a loss (e2_afterloss.py)", "label": label, "file": os.path.abspath(path),
           "alpha": ALPHA, "cp_confidence": CONF,
           "test": "per-chain D = after-loss certified losses - certificates; z = mean / (sd / sqrt(n)); one-sided",
           "certificate_sum_on_after_loss_slots": "not recorded by e2_alloc; eps_bound and chain_mean versions",
           "results": {}}
    for key in keys:
        if any(f"{key}|{f}" not in d.files for f in NEED):
            continue
        A = {f: d[f"{key}|{f}"].astype(np.float64) for f in NEED}
        kind, es = key.split("|")[:2]
        eps = float(es)
        n_ch = A["slots"].size
        S, L = A["slots"].sum(), A["loss"].sum()
        CS, CL = A["cert_slots"].sum(), A["cert_loss"].sum()
        AS, AL = A["after_loss_slots"].sum(), A["after_loss_losses"].sum()
        ACS, ACL = A["after_loss_cert_slots"].sum(), A["after_loss_cert_losses"].sum()
        p_all, p_cert = ratio(L, S), ratio(CL, CS)
        pa, pac = ratio(AL, AS), ratio(ACL, ACS)
        mean_claim = np.divide(A["claim_sum"], A["cert_slots"], out=np.zeros(n_ch), where=A["cert_slots"] > 0)
        r = {"chains": n_ch, "slots": S, "losses": L, "loss_freq": p_all,
             "cert_slots": CS, "cert_losses": CL, "loss_freq_cert": p_cert,
             "mean_claim_cert": ratio(A["claim_sum"].sum(), CS),
             "after_loss_slots": AS, "after_loss_losses": AL, "p_loss_after_loss": pa,
             "p_loss_after_loss_cp95": cp_two_sided(AL, AS),
             "ratio_after_loss_to_unconditional": ratio(pa, p_all) if pa is not None and p_all else None,
             "after_loss_cert_slots": ACS, "after_loss_cert_losses": ACL, "p_loss_after_loss_cert": pac,
             "p_loss_after_loss_cert_cp95": cp_two_sided(ACL, ACS),
             "ratio_after_loss_cert_to_unconditional_cert": ratio(pac, p_cert) if pac is not None and p_cert else None,
             "ratio_after_loss_cert_to_unconditional_all": ratio(pac, p_all) if pac is not None and p_all else None,
             "after_loss_cert_slots_ge_30": bool(ACS >= MIN_CERT),
             "chains_with_after_loss_cert_slots": int((A["after_loss_cert_slots"] > 0).sum())}
        if ACS > 0:
            r["test_eps_bound"] = ztest(A["after_loss_cert_losses"] - eps * A["after_loss_cert_slots"])
            r["test_chain_mean"] = ztest(A["after_loss_cert_losses"] - A["after_loss_cert_slots"] * mean_claim)
        else:
            r["test_eps_bound"] = r["test_chain_mean"] = None
        # reference: the unconditional E2-6 validity test on all accepted slots (= e2_alloc 'D_p_one_sided')
        r["test_all_cert_reference"] = ztest(A["cert_loss"] - A["claim_sum"]) if CS > 0 else None
        r["criterion_applies"] = kind == "ours"
        out["results"][key] = r
    stem = path[:-4] if path.endswith(".npz") else path
    with open(stem + "_afterloss.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def fmt(x, f=".2e"):
    return "-" if x is None else format(x, f)


def table(out):
    print(f"\n{out['file']}  [{out['label']}]")
    print(f"{'policy|eps|V|Pbar':34s} {'P(L)':>8s} {'P(L|L-1) [cp95]':>28s} {'ratio':>6s} | {'P(Lc)':>8s} "
          f"{'P(Lc|L-1) [cp95]':>28s} {'n_al_c':>6s} {'ratio':>6s} | {'z_eps':>6s} {'p_eps':>6s} {'z_cm':>6s} {'p_cm':>6s}")
    for key, r in out["results"].items():
        te, tc = r["test_eps_bound"], r["test_chain_mean"]
        ci, cc = r["p_loss_after_loss_cp95"], r["p_loss_after_loss_cert_cp95"]
        print(f"{key:34s} {fmt(r['loss_freq']):>8s} {fmt(r['p_loss_after_loss']):>8s} [{ci[0]:.2e},{ci[1]:.2e}] "
              f"{fmt(r['ratio_after_loss_to_unconditional'], '.3g'):>6s} | {fmt(r['loss_freq_cert']):>8s} "
              f"{fmt(r['p_loss_after_loss_cert']):>8s} [{cc[0]:.2e},{cc[1]:.2e}] {r['after_loss_cert_slots']:6.0f} "
              f"{fmt(r['ratio_after_loss_cert_to_unconditional_cert'], '.3g'):>6s} | "
              f"{fmt(te and te['z'], '.2f'):>6s} {fmt(te and te['p_one_sided'], '.3f'):>6s} "
              f"{fmt(tc and tc['z'], '.2f'):>6s} {fmt(tc and tc['p_one_sided'], '.3f'):>6s}"
              + ("  REJECT" if (te and te["reject_5pct"]) or (tc and tc["reject_5pct"]) else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help="<out>_run.npz files of e2_alloc.py")
    ap.add_argument("--label", required=True, choices=("exploratory", "confirmatory", "smoke"))
    a = ap.parse_args()
    for f in a.files:
        table(analyse(f, a.label))
