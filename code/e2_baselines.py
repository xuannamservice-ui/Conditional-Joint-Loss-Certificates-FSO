"""Baselines B1 and B2 of preregistration_E2.md, deviation log item 8, evaluated offline on E2-5 oracle files.

No new channel draws of the oracle: every policy is scored on the stored oracle continuations of the main states
(losses (n, 66), deliv (n, 66), n_f draws per state), exactly as the policies of e2_oracle.py. The calibration states
are the stored conformal calibration states of the same file (cal_plug, cal_losses, n_f_calib draws per state).

Observation features of the calibration states. The oracle file stores, for the calibration states, only cal_plug,
cal_losses and cal_deliv. Sum_n I_n and f(u) of these states are regenerated deterministically: e2_oracle.draw_states
(numpy generator keyed by (calib_seed, state)) and e2_oracle.observe (gpu_channel.Field.coupling, LAW of the run,
here on the CPU), then delta_hat^2 as in e2_oracle.values. The regeneration is verified before use:
  - main states: regenerated z, u_X, u_Y must equal the stored ones bit for bit; regenerated C_hat, I8 and d2_*
    must match the stored arrays to a relative 1e-9 (CPU vs GPU arithmetic);
  - calibration states: cal_plug recomputed from the regenerated C_hat with e2_oracle.values (need_cert=False), on
    every 4th calibration state (CPU time), must match the stored cal_plug to a relative 1e-6.
Any mismatch stops the script.

Definitions (n_c = number of calibration states, all quantile edges from the calibration states):
  f(s, u)    = min_{n in R_u} delta_hat^2_n(s) on the columns of the active mode set of u (preregistration section 1);
  plug(s, u) = plug-in value of e2_oracle.values; S(s) = sum of the 8 measured carrier powers I8.
  B1 Mondrian conformal. Taxonomy on (state, configuration) pairs: cell(s, u) = (decile d of plug(s, u) among
     cal_plug[:, u], quintile q of S(s) among the calibration S): 10 x 5 = 50 cells per configuration. In each cell the
     conformal threshold of the existing baseline is calibrated separately: lambda_{u,d,q} = largest value of the
     e2_oracle grid (LAM_GRID) such that, over the calibration states s' of the cell with plug(s', u) <= lambda,
     n > 0 and (n Lhat + 1) / (n + 1) <= eps, Lhat = mean of cal_losses[s', u] / n_f_calib; none qualifies -> the
     cell admits nothing. Pair (s, u) is admissible iff plug(s, u) <= lambda_{cell(s, u)}. Selection as every other
     policy: allocator order Q P(u) - V R(u) (V = 10), first admissible, fixed fallback if none (e2_oracle.select).
  B2 Monte Carlo predictive (nearest neighbours). For each configuration u, features
     x(s, u) = (ln S(s), ln f(s, u), ln plug(s, u)), standardised per configuration by the mean and standard deviation
     (ddof 0) over the calibration states; Euclidean distance; the 50 nearest calibration states (ties: lower state
     index first) give phat(s, u) = mean of cal_losses[s', u] / n_f_calib. Admissible iff phat(s, u) <= eps; selection
     as above.
  B1_diag (NOT preregistered, diagnostic only): B1 without the conformal +1, i.e. Lhat <= eps in each cell. Reported
     to show what the stratification itself does when the finite-sample term makes B1 accept nothing.
Metrics per (eps, Q, policy): e2_oracle.policy_stats (violations = accepted & one-sided exact binomial p-value of
H0: p(u_sel) <= eps below 0.01; one-sided 95% Clopper-Pearson bound over the states; rate; goodput = delivered
streams / n_f) and the E2-15 strata of e2_condrel.py (all, sumI_q10, sumI_q01, mind2_q10). The policies stored in the
file (ours, ours_k1, plugin, conformal, maxrate, oracle_cp) are re-scored from their stored sel/acc with the same
code; their stored viol, the conformal lambda of the run and the selections of ours/plugin are reproduced as checks.

Output: <prefix>_baselines.json next to the npz (never overwritten; the script stops if it exists) and a compact
table on stdout.
Usage: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 e2_baselines.py --label exploratory|confirmatory-descriptive
       <prefix or .npz> ...     [--dry: no file written]
CPU only (torch is used on the CPU for the regeneration of the calibration observations).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""           # CPU only, also when the caller forgot

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

LABEL_OF = {"e2_oracle_gg_tc10": "exploratory", "e2_oracle_gg_tc2.5": "exploratory",
            "e2_oracle_wo_tc10": "exploratory", "e2_oracle_wo_tc2.5": "exploratory",
            "e2_oracle_m5_gg_tc10": "exploratory", "e2_oracle_m5_wo_tc10": "exploratory",
            "e2_oracle_s1_gg_tc10": "exploratory", "e2_oracle_s1_gg_tc2.5": "exploratory",
            "e2_oracle_eps4_gg_tc10": "confirmatory-descriptive", "e2_oracle_eps4_wo_tc10": "confirmatory-descriptive",
            "e2_oracle_m5_gg_tc2.5": "confirmatory-descriptive", "e2_oracle_m5_wo_tc2.5": "confirmatory-descriptive"}
STORED = ("ours", "ours_k1", "plugin", "conformal", "maxrate", "oracle_cp")
NEW = ("B1", "B2", "B1_diag")
K_NN = 50
N_DEC, N_QUI = 10, 5
TOL_REGEN, TOL_PLUG = 1e-9, 1e-6
PLUG_CHECK_STEP = 4                # cal_plug recomputed on the calibration states 0, 4, 8, ... (CPU time)


def finished(prefix):
    """A run is finished when its log ends with the 'timing {...}' line and its json is not older than its npz."""
    log, js, npz = prefix + ".log", prefix + ".json", prefix + ".npz"
    if not (os.path.exists(log) and os.path.exists(js) and os.path.exists(npz)):
        return False
    with open(log, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 65536))
        lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.strip()]
    return bool(lines) and lines[-1].startswith("timing {") and os.path.getmtime(js) >= os.path.getmtime(npz)


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0


# --------------------------------------------------------------------------------------------- regeneration (CPU)
def regenerate(eo, gc, F, seed, n, chunk=100):
    """z, u_X, u_Y, C_hat (n, 11, 8), I8 (n, 8) and delta_hat^2 per mode set of the states 0..n-1 of seed."""
    zs, uxs, uys, Cs, Is = [], [], [], [], []
    for b0 in range(0, n, chunk):
        z, ux, uy, E = eo.draw_states(F.J, seed, range(b0, min(n, b0 + chunk)))
        C, I = eo.observe(F, z, ux, uy, E)
        zs.append(z), uxs.append(ux), uys.append(uy), Cs.append(C), Is.append(I)
    import torch
    C, I = torch.cat(Cs), torch.cat(Is)
    d2 = {ms: gc.delta2(C[:, :, [gc.TX8.index(m) for m in tx]]).numpy() for ms, tx in eo.MODESETS.items()}
    return np.concatenate(zs), np.concatenate(uxs), np.concatenate(uys), C, I, d2


def fstat(cands, d2):
    """f(s, u) = min over the protected modes of u of delta_hat^2 on the active mode set (n, n_cand)."""
    return np.stack([d2[c["ms"]][:, c["ridx"]].min(1) for c in cands], 1)


# ------------------------------------------------------------------------------------------------------------- B1
def b1_fit(cal_plug, cal_L, nfc, cal_S, eps, lam_grid, plus1=True):
    """Mondrian conformal thresholds lambda[u, d, q] (-inf: the cell admits nothing) and the cell edges."""
    nc = cal_plug.shape[1]
    qe = np.quantile(cal_S, np.arange(1, N_QUI) / N_QUI)
    qc = np.searchsorted(qe, cal_S, side="right")
    de = np.empty((nc, N_DEC - 1))
    lam = np.full((nc, N_DEC, N_QUI), -np.inf)
    ncell = np.zeros((nc, N_DEC, N_QUI), int)
    for u in range(nc):
        x = cal_plug[:, u]
        de[u] = np.quantile(x, np.arange(1, N_DEC) / N_DEC)
        dc = np.searchsorted(de[u], x, side="right")
        for d in range(N_DEC):
            for q in range(N_QUI):
                m = (dc == d) & (qc == q)
                ncell[u, d, q] = int(m.sum())
                if not m.any():
                    continue
                o = np.argsort(x[m], kind="stable")
                xs, cum = x[m][o], np.cumsum(cal_L[m, u][o] / nfc)
                k = np.searchsorted(xs, lam_grid, side="right")          # states with plug <= lambda
                ok = k > 0
                tot = np.where(ok, cum[np.maximum(k - 1, 0)], 0.0)
                risk = np.where(ok, (tot + 1.0) / (k + 1.0) if plus1 else tot / np.maximum(k, 1), np.inf)
                good = ok & (risk <= eps)
                if good.any():
                    lam[u, d, q] = lam_grid[np.nonzero(good)[0][-1]]
    return lam, de, qe, ncell


def b1_admissible(plug, S, lam, de, qe):
    q = np.searchsorted(qe, S, side="right")
    adm = np.empty(plug.shape, bool)
    for u in range(plug.shape[1]):
        d = np.searchsorted(de[u], plug[:, u], side="right")
        adm[:, u] = plug[:, u] <= lam[u, d, q]
    return adm


# ------------------------------------------------------------------------------------------------------------- B2
def b2_phat(feat, cal_feat, cal_L, nfc, k=K_NN, chunk=500):
    """phat(s, u): mean calibration loss frequency of u over the k nearest calibration states in standardised
    (ln S, ln f(u), ln plug(u)); feat (n, n_cand, 3), cal_feat (n_c, n_cand, 3). Exactly the k smallest squared
    Euclidean distances; ties at the k-th distance go to the lower calibration index (no sort needed)."""
    n, nc, nfeat = feat.shape
    ph = np.empty((n, nc))
    for u in range(nc):
        xc = cal_feat[:, u, :]
        mu, sd = xc.mean(0), xc.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        xc, xt = (xc - mu) / sd, (feat[:, u, :] - mu) / sd
        lf = cal_L[:, u] / nfc
        for r0 in range(0, n, chunk):
            r1 = min(n, r0 + chunk)
            D = np.zeros((r1 - r0, xc.shape[0]))
            for j in range(nfeat):
                D += (xt[r0:r1, j, None] - xc[None, :, j]) ** 2
            t = np.partition(D, k - 1, axis=1)[:, k - 1:k]                 # k-th smallest distance
            lt = D < t
            eq = D == t
            take = lt | (eq & (np.cumsum(eq, 1) <= (k - lt.sum(1))[:, None]))
            ph[r0:r1, u] = (take * lf[None, :]).sum(1) / k
    return ph


# ------------------------------------------------------------------------------------------------------- metrics
def strata_block(cr, strata, acc, L, nf, eps):
    """Per-stratum E2-15 metrics (same quantities as e2_condrel.analyse)."""
    pv = cr.binom_pv(L, nf, eps)
    viol = acc & (pv < cr.ALPHA_TEST)
    ph = L / nf
    res = {}
    for sname, s in strata.items():
        ix = s["idx"]
        k, m, a_ = int(viol[ix].sum()), int(ix.size), int(acc[ix].sum())
        r = ph[ix][viol[ix]] / eps
        res[sname] = {
            "n": m, "accepted": a_, "violations": k, "violation_frac": k / m if m else None,
            "violation_cp95_two_sided": cr.cp_two_sided(k, m), "violation_cp95_upper": cr.cp_upper(k, m),
            "violation_cp95_upper_given_accepted": cr.cp_upper(k, a_),
            "ratio_p_over_eps_violators_median": float(np.median(r)) if k else None,
            "ratio_p_over_eps_violators_max": float(r.max()) if k else None,
            "losses": int(L[ix].sum()), "pooled_loss_freq": float(L[ix].sum() / (m * nf)) if m else None,
            "pooled_loss_freq_accepted": float(L[ix][acc[ix]].sum() / (a_ * nf)) if a_ else None,
            "pooled_loss_freq_over_eps": float(L[ix].sum() / (m * nf) / eps) if m else None}
    return res, viol


def analyse(path, label, dry, check_plug=True):
    prefix = path[:-4] if path.endswith(".npz") else path
    base = os.path.basename(prefix)
    want = LABEL_OF.get(base)
    if want is not None and want != label:
        raise SystemExit(f"{base}: label must be '{want}' (preregistration item 8), got '{label}'")
    if label == "confirmatory-descriptive" and not finished(prefix):
        raise SystemExit(f"{base}: run not finished (log does not end with 'timing {{...}}' or json older than npz)")
    outp = prefix + "_baselines.json"
    if os.path.exists(outp) and not dry:
        raise SystemExit(f"{outp} exists; not overwritten")
    with open(prefix + ".json") as fh:
        j = json.load(fh)
    st = j["settings"]
    if st.get("zmodel", "single") != os.environ.get("ZMODEL", "single"):
        raise SystemExit(f"ZMODEL of the run is {st.get('zmodel')}; set ZMODEL accordingly")
    # scintillation law of the run, before gpu_channel.Field is built
    if st["law"] == "gg":
        os.environ.pop("LAW", None)
    else:
        os.environ["LAW"] = st["law"]
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    import alloc_common as ac
    import e2_condrel as cr
    import e2_oracle as eo
    import gpu_channel as gc
    import rtcert as rt
    assert gc.DEV.type == "cpu"
    t0 = time.time()
    d = np.load(prefix + ".npz")
    F = gc.Field(st["s2"])
    if abs(F.alpha - j["alpha"]) > 1e-12 * j["alpha"] or abs(F.beta - j["beta"]) > 1e-12 * j["beta"]:
        raise SystemExit(f"law parameters differ from the run: {F.alpha, F.beta} vs {j['alpha'], j['beta']}")
    cands, fb = ac.candidates(st["snr_offset"])
    nc = len(cands)
    if fb != j["fallback"] or nc != d["plug"].shape[1]:
        raise SystemExit("candidate set differs from the run")
    rate, pw = np.array([c["rate"] for c in cands], float), np.array([c["pw"] for c in cands], float)
    if not (np.array_equal(rate, d["rate"]) and np.array_equal(pw, d["pw"])):
        raise SystemExit("candidate rates/powers differ from the run")
    nf, nfc = int(d["nf"]), int(d["nf_calib"])
    n, ncal = d["plug"].shape[0], d["cal_plug"].shape[0]
    if n != st["states"] or ncal != st["calib_states"] or nfc != st["nf_calib"]:
        raise SystemExit("state counts differ from the settings")
    plug, cert, L, D, cal_plug, cal_L = d["plug"], d["cert"], d["losses"], d["deliv"], d["cal_plug"], d["cal_losses"]
    lam_grid = d["lam_grid"]
    if not np.allclose(lam_grid, eo.LAM_GRID, rtol=0, atol=0):
        raise SystemExit("lambda grid differs from e2_oracle.LAM_GRID")

    # ---- regeneration of the observations and checks
    chk = {}
    log(f"{base}: regenerating {n} main states")
    z, ux, uy, C, I8m, d2m = regenerate(eo, gc, F, st["seed"], n)
    chk["main_z_ux_uy_bitwise_equal"] = bool(np.array_equal(z, d["z"]) and np.array_equal(ux, d["ux"])
                                             and np.array_equal(uy, d["uy"]))
    chk["main_Chat_max_rel"] = rel(C.numpy(), d["Chat"])
    chk["main_I8_max_rel"] = rel(I8m.numpy(), d["I8"])
    chk["main_d2_max_rel"] = max(rel(d2m[ms], d["d2_" + ms]) for ms in d2m)
    if not chk["main_z_ux_uy_bitwise_equal"] or max(chk["main_Chat_max_rel"], chk["main_I8_max_rel"],
                                                     chk["main_d2_max_rel"]) > TOL_REGEN:
        raise SystemExit(f"regeneration of the main states does not reproduce the file: {chk}")
    log(f"main states reproduced {chk}; regenerating {ncal} calibration states")
    _, _, _, Cc, I8c, d2c = regenerate(eo, gc, F, st["calib_seed"], ncal)
    log("calibration observations regenerated")
    if check_plug:
        tab = rt.Tables(F.alpha, F.beta, gc.DEV)
        lev = rt.Levels(gc.DEV)
        sub = np.arange(0, ncal, PLUG_CHECK_STEP)
        _, _, pc, _ = eo.values(F, cands, None, (tab, None, lev.grids[lev.Ks[-1]]), Cc[sub], I8c[sub], st["tau"],
                                eo.rho_of(st["tau_c"]) ** st["tau"], 250, need_cert=False)
        chk["cal_plug_recomputed_states"] = int(sub.size)
        chk["cal_plug_recomputed_max_rel"] = rel(pc, cal_plug[sub])
        if chk["cal_plug_recomputed_max_rel"] > TOL_PLUG:
            raise SystemExit(f"regenerated calibration observations do not reproduce cal_plug: {chk}")
    chk["regeneration_s"] = time.time() - t0
    log(f"checks {chk}")

    # ---- features
    S, Sc = d["I8"].sum(1), I8c.numpy().sum(1)
    f_main = fstat(cands, {ms: d["d2_" + ms] for ms in d2m})
    f_cal = fstat(cands, d2c)
    feat = np.stack([np.broadcast_to(np.log(S)[:, None], plug.shape), np.log(f_main), np.log(plug)], -1)
    cal_feat = np.stack([np.broadcast_to(np.log(Sc)[:, None], cal_plug.shape), np.log(f_cal), np.log(cal_plug)], -1)
    if not (np.isfinite(feat).all() and np.isfinite(cal_feat).all()):
        raise SystemExit("non-finite log feature (S, f or plug <= 0)")
    t1 = time.time()
    phat = b2_phat(feat, cal_feat, cal_L, nfc)
    t_b2 = time.time() - t1
    log("B2 estimates done")

    # ---- strata of E2-15 (main states, observations of the file)
    mind2 = d["d2_M8"].min(1)
    strata = {}
    for name, var, q in cr.STRATA:
        if var is None:
            strata[name] = {"idx": np.arange(n), "threshold": None}
        else:
            idx, thr = cr.lowest(S if var == "sumI" else mind2, q)
            strata[name] = {"idx": idx, "threshold": thr}

    out = {"experiment": "E2-5 baselines B1/B2 (preregistration_E2.md, deviation log item 8), e2_baselines.py",
           "label": label, "file": prefix + ".npz", "run_settings": st, "n_states": n, "n_f": nf,
           "calib_states": ncal, "n_f_calib": nfc, "alpha_test": cr.ALPHA_TEST, "cp_confidence": cr.CONF, "V": eo.V,
           "fallback": fb, "checks": chk,
           "definitions": {
               "B1": f"Mondrian conformal: per configuration u, cells = {N_DEC} deciles of cal_plug[:,u] x {N_QUI} "
                     "quintiles of calibration sum_n I_n (edges = calibration quantiles, numpy linear interpolation, "
                     "right-closed bins via searchsorted side=right); per cell lambda = largest LAM_GRID value with "
                     "n>0 and (n Lhat+1)/(n+1) <= eps over calibration states of the cell with plug<=lambda; "
                     "admissible iff plug <= lambda_cell; allocator order, first admissible, fallback",
               "B1_diag": "B1 without the +1 (Lhat <= eps); NOT preregistered, diagnostic",
               "B2": f"{K_NN}-NN in (ln sum I, ln f(u), ln plug(u)) standardised per configuration (calibration mean, "
                     "std ddof 0), Euclidean, ties by lower calibration index; phat = mean cal_losses/n_f_calib; "
                     "admissible iff phat <= eps; allocator order, first admissible, fallback",
               "f": "min over protected modes of u of delta_hat^2 on the active mode set (C_hat, as e2_oracle.values)",
               "calibration_features": "regenerated: e2_oracle.draw_states(calib_seed) + observe on CPU; verified "
                                       "by reproducing the main states and the stored cal_plug"},
           "strata": {k: {"n": int(v["idx"].size), "threshold_max_in_stratum": v["threshold"]}
                      for k, v in strata.items()},
           "b2_phat_summary": {"quantiles_0_.5_.9_.99_1": np.quantile(phat, [0, .5, .9, .99, 1]).tolist(),
                               "zero_fraction": float((phat == 0).mean()), "seconds": t_b2},
           "results": {}, "b1_cells": {}}
    ar = np.arange(n)
    for e in j["eps"]:
        es = str(float(e))
        if f"{es}|ours|Q={j['Q'][0]:g}|sel" not in d.files:
            es = str(e)
        b1 = {}
        for tag, plus1 in (("B1", True), ("B1_diag", False)):
            lam, de, qe, ncell = b1_fit(cal_plug, cal_L, nfc, Sc, e, lam_grid, plus1)
            b1[tag] = b1_admissible(plug, S, lam, de, qe)
            fin = np.isfinite(lam)
            out["b1_cells"][f"{es}|{tag}"] = {
                "cells_per_configuration": N_DEC * N_QUI, "calib_states_per_cell_min_median_max":
                    [int(ncell.min()), float(np.median(ncell)), int(ncell.max())],
                "min_attainable_conformal_risk_largest_cell": 1.0 / (ncell.max() + 1),
                "cells_admitting_something": int(fin.sum()), "cells_total": int(fin.size),
                "pairs_admissible_main": int(b1[tag].sum()),
                "states_with_admissible_pair": int(b1[tag].any(1).sum())}
        b2_adm = phat <= e
        for Q in j["Q"]:
            qs = f"Q={Q:g}"
            key = f"{es}|{qs}"
            res = {}
            # stored policies: re-score from the stored selection; reproduce stored violations and selections
            for pol in STORED:
                pre = f"{es}|{pol}|{qs}|"
                if pre + "sel" not in d.files:
                    continue
                sel, acc = d[pre + "sel"].astype(np.int64), d[pre + "acc"].astype(bool)
                s, arr = eo.policy_stats(sel, acc, None, L, D, nf, e, rate, pw, cert, plug)
                if not (np.array_equal(arr["viol"], d[pre + "viol"]) and np.array_equal(arr["L"], d[pre + "L"])):
                    raise SystemExit(f"re-scoring does not reproduce the stored violations: {pre}")
                if pol in ("ours", "plugin"):
                    sc = cert if pol == "ours" else plug
                    s2_, a2_ = eo.select(sc, e, Q, cands, fb)
                    if not (np.array_equal(s2_, sel) and np.array_equal(a2_, acc)):
                        raise SystemExit(f"selection not reproduced: {pre}")
                if pol == "conformal":
                    lq, _ = eo.conformal_lambda(cal_plug, cal_L, nfc, e, Q, cands, fb)
                    lr = j["conformal_lambda"].get(f"{e}|{qs}")
                    if lr is None or abs(lq - lr) > 1e-12 * max(lr, 1e-300):
                        raise SystemExit(f"conformal lambda not reproduced: {pre} {lq} vs {lr}")
                    s2_, a2_ = eo.select(plug, lq, Q, cands, fb)
                    if not (np.array_equal(s2_, sel) and np.array_equal(a2_, acc)):
                        raise SystemExit(f"conformal selection not reproduced: {pre}")
                    s["lambda"] = lq
                s.pop("selected_counts", None)
                s["strata"], _ = strata_block(cr, strata, acc, L[ar, sel], nf, e)
                res[pol] = s
            for pol, adm in (("B1", b1["B1"]), ("B2", b2_adm), ("B1_diag", b1["B1_diag"])):
                sel, acc = eo.select(np.where(adm, 0.0, 1.0), 0.5, Q, cands, fb)
                if not np.array_equal(acc, adm.any(1)):
                    raise SystemExit("selection bookkeeping")
                s, _ = eo.policy_stats(sel, acc, phat if pol == "B2" else None, L, D, nf, e, rate, pw, cert, plug)
                if pol == "B2":
                    s["phat_mean_selected_accepted"] = float(phat[ar, sel][acc].mean()) if acc.any() else None
                s["selected_counts"] = [[int(i), int(c)] for i, c in enumerate(np.bincount(sel, minlength=nc)) if c]
                s["strata"], _ = strata_block(cr, strata, acc, L[ar, sel], nf, e)
                s["preregistered"] = pol != "B1_diag"
                res[pol] = s
            out["results"][key] = res
            log(f"policies scored: {key}")
    out["seconds_total"] = time.time() - t0
    out = eo.clean(out)
    if not dry:
        with open(outp, "x") as fh:                  # 'x': never overwrite
            json.dump(out, fh, indent=1)
    return out


def table(out):
    c = out["checks"]
    print(f"\n{os.path.basename(out['file'])}  [{out['label']}]  n={out['n_states']} n_f={out['n_f']} "
          f"cal={out['calib_states']}x{out['n_f_calib']}  regen: Chat {c['main_Chat_max_rel']:.1e} I8 "
          f"{c['main_I8_max_rel']:.1e} d2 {c['main_d2_max_rel']:.1e} cal_plug {c.get('cal_plug_recomputed_max_rel', float('nan')):.1e}")
    for k, v in out["b1_cells"].items():
        print(f"  {k:16s} cells/cfg {v['cells_per_configuration']} cal/cell {v['calib_states_per_cell_min_median_max']} "
              f"min risk {v['min_attainable_conformal_risk_largest_cell']:.3g} cells admitting "
              f"{v['cells_admitting_something']}/{v['cells_total']} states w/ adm. pair {v['states_with_admissible_pair']}")
    print(f"  {'eps|Q':12s} {'policy':10s} {'acc':>5s} {'viol':>5s} {'cp95':>7s} {'rate':>6s} {'gdput':>6s}   "
          f"{'sI10 v/n':>9s} {'sI01 v/n':>9s} {'md10 v/n':>9s}")
    for key, res in out["results"].items():
        for pol, s in res.items():
            st = s["strata"]
            cell = lambda k: f"{st[k]['violations']}/{st[k]['n']}"
            print(f"  {key:12s} {pol:10s} {s['accepted']:5d} {s['violations']:5d} {s['violation_prob_cp95']:7.4f} "
                  f"{s['rate_mean']:6.3f} {s['goodput_mean']:6.3f}   {cell('sumI_q10'):>9s} {cell('sumI_q01'):>9s} "
                  f"{cell('mind2_q10'):>9s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help="oracle prefixes or .npz files of e2_oracle.py")
    ap.add_argument("--label", required=True, choices=("exploratory", "confirmatory-descriptive"))
    ap.add_argument("--dry", action="store_true", help="print only, write nothing")
    ap.add_argument("--no_plug_check", action="store_true", help="skip the cal_plug recomputation check")
    a = ap.parse_args()
    for fpath in a.files:
        table(analyse(fpath, a.label, a.dry, not a.no_plug_check))
