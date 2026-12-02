"""E1-6 and E1-7 (preregistration_E1.md): reliability-guaranteed allocation on Model-B traces, with baselines.

In every slot the certificates of all candidates (Algorithm 1, finest grid, decisions identical to cert_core.c) and
the plug-in values (Theorem 1 at the delayed geometry, marginal laws, no margin) are computed once; every policy
then decides from them, with its own queues, on the same channel (paired comparison):
  ours(eps, V):      drift-plus-penalty over {cert <= eps}; fallback when empty (rejected slot)
  plugin(eps):       same rule with the plug-in value in place of the certificate
  longterm(eps):     drift-plus-penalty with a virtual queue on the realized losses, Z <- [Z + loss - eps]^+, and the
                     static loss probability p_hat(u) of each candidate (from the calibration trace) in the objective
  conformal(eps):    accept u if plug-in <= lambda, lambda calibrated on the calibration trace by conformal risk
                     control: the largest lambda with (n L_hat(lambda) + 1) / (n + 1) <= eps
Power queue for all: Q <- [Q + P(u) - P_bar]^+, P_bar = 0.75 (preregistered).

mode calib: stores plug-in values and per-candidate losses of a separate trace (seed + 1) and derives p_hat and lambda.
mode run:   main trace, all policies; per-chain sums for the one-sided test of (A6).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from scipy import special, stats

import gpu_channel as gc
import rtcert as rt
import alloc_common as ac
from e1_delay import MODESETS, GeoTable, noisy, rho_of, rho_z, sub

PBAR = 0.75
LAMS = (0.25, 0.5, 1.0, 2.0)     # runtime monitor: mixture of betting martingales (Proposition 7)
DELTA_MON = 0.05
EPS = (1e-2, 1e-3)
VS = (1.0, 10.0, 100.0)
TAU = 1
SE = 0.01
OBS = True      # observable model (A5'): certificate from G and the measured per-carrier powers only
import os
STRAT = os.environ.get("STRAT")   # path of a stratified geometry table (deviation 12); None: single margin


def trace(s2, tau_c, n_chains, n_slots, seed, table, on_slot, need_cert=True):
    dev = gc.DEV
    F = gc.Field(s2)
    al, be = F.alpha, F.beta
    rho = rho_of(tau_c)
    sq = math.sqrt(1 - rho * rho)
    rz = rho_z(F, tau_c)
    sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
    tab = rt.Tables(al, be, dev)
    otab = rt.ObsTables(al, be, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]
    geo = GeoTable(table)
    import strat as stm
    stab = stm.StratTable(STRAT) if STRAT else None
    cands, fb = ac.candidates()
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn((n_chains, F.J), generator=gen, dtype=torch.float64, device=dev)
    ux = torch.randn(n_chains, generator=gen, dtype=torch.float64, device=dev)
    uy = torch.randn((n_chains, 8), generator=gen, dtype=torch.float64, device=dev)
    prev = None
    t0 = time.time()
    for t in range(n_slots + TAU):
        if t:
            z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=torch.float64, device=dev)
            ux = rho * ux + sq * torch.randn(ux.shape, generator=gen, dtype=torch.float64, device=dev)
            uy = rho * uy + sq * torch.randn(uy.shape, generator=gen, dtype=torch.float64, device=dev)
        C11 = sub(F.coupling(z), gc.TX8)
        X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=dev)
        Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), be, scale=1 / be), device=dev)
        cur = {"Chat": noisy(C11, SE, gen), "ux": ux.clone(), "uy": uy.clone(), "I8": X[:, None] * Y}
        if prev is not None:
            d2 = {ms: gc.delta2(prev["Chat"][:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
            obs = None if not OBS else {"otab": otab, "I8": prev["I8"], "alpha": al, "beta": be, "J": 16}
            if need_cert:
                cert = ac.all_certificates(cands, d2, prev["ux"], prev["uy"], geo, SE, TAU, rho, tab, grid, max(EPS),
                                           obs=obs, strat=stab,
                                           nested=([lev.grids[K] for K in lev.Ks], EPS) if stab is not None else None)
            else:       # calibration of the baselines needs only plug-in values and losses
                cert = torch.full((n_chains, len(cands)), float("nan"), dtype=torch.float64, device=dev)
            plug = torch.empty_like(cert)
            zero1 = torch.zeros(n_chains, dtype=torch.float64, device=dev)
            for ci, c in enumerate(cands):
                t_ = torch.sqrt(gc.GTH / (c["snr"] * d2[c["ms"]][:, c["ridx"]]))
                U, _ = rt.cond_bound(tab, grid, t_, c["k"], zero1, torch.zeros_like(t_), 0.0)
                plug[:, ci] = U
            # true failures in slot t for every mode set and power level
            loss = torch.empty((n_chains, len(cands)), dtype=torch.bool, device=dev)
            deliv = torch.empty((n_chains, len(cands)), dtype=torch.float64, device=dev)
            fails = {}
            for ms, tx in MODESETS.items():
                cols = [gc.TX8.index(m) for m in tx]
                G = C11[:, :, cols] * (X[:, None] * Y[:, cols])[:, None, :]
                for pw in ac.POWER_LEVELS:
                    fails[(ms, pw)] = gc.sinr_mmse(G, gc.snr0(len(tx)) * pw * pw) < gc.GTH
            for ci, c in enumerate(cands):
                f = fails[(c["ms"], c["pw"])]
                lo = f[:, c["ridx"]].sum(1) >= c["k"]
                out_idx = [i for i in range(c["M"]) if i not in c["ridx"]]
                loss[:, ci] = lo
                deliv[:, ci] = c["r"] * (~lo).double() + (~f[:, out_idx]).double().sum(1)
            on_slot(t - TAU, cert, plug, loss, deliv, cands, fb)
            if (t - TAU) % 50 == 0:
                print(f"tau_c={tau_c} slot {t - TAU + 1}/{n_slots} {time.time() - t0:.0f}s", flush=True)
        prev = cur
    return cands, fb


def calib(a):
    store = {"plug": [], "loss": [], "cert": []}

    def on_slot(t, cert, plug, loss, deliv, cands, fb):
        store["plug"].append(plug.float().cpu().numpy())
        store["cert"].append(cert.float().cpu().numpy())
        store["loss"].append(loss.cpu().numpy())

    cands, fb = trace(a.s2, a.tau_c, a.chains, a.slots, a.seed + 1, a.table, on_slot, need_cert=False)
    plug = np.concatenate(store["plug"]); loss = np.concatenate(store["loss"])
    p_hat = loss.mean(0)
    # conformal risk control on the plug-in score, per eps: loss frequency among accepted (slot, candidate) pairs
    lam = {}
    grid = np.logspace(-8, 0, 161)
    for e in EPS:
        best = 0.0
        for g in grid:
            acc = plug <= g
            n = int(acc.sum())
            if n == 0:
                continue
            Lh = loss[acc].mean()
            if (n * Lh + 1) / (n + 1) <= e:
                best = g
        lam[str(e)] = best
    np.savez_compressed(a.out + "_calib.npz", plug=plug, loss=loss, cert=np.concatenate(store["cert"]), p_hat=p_hat)
    with open(a.out + "_calib.json", "w") as fh:
        json.dump({"p_hat": p_hat.tolist(), "lambda": lam, "chains": a.chains, "slots": a.slots,
                   "seed": a.seed + 1}, fh, indent=1)
    print("calib done; lambda", lam)


def run(a):
    with open(a.out + "_calib.json") as fh:
        cj = json.load(fh)
    p_hat = None
    lam = cj["lambda"]
    pols = [("ours", e, V) for e in EPS for V in VS] + [("plugin", e, 10.0) for e in EPS] + \
           [("longterm", e, 10.0) for e in EPS] + [("conformal", e, 10.0) for e in EPS]
    n = a.chains
    dev = gc.DEV
    st = {p: {"Q": torch.zeros(n, dtype=torch.float64, device=dev), "Z": torch.zeros(n, dtype=torch.float64, device=dev),
              "lastloss": torch.zeros(n, dtype=torch.bool, device=dev)} for p in pols}
    fields = ("slots", "rej", "cert_slots", "cert_loss", "cert_sumB", "loss", "deliv", "power", "after_loss_slots",
              "after_loss_losses", "alarm", "alarm_slot")
    acc = {p: {f: np.zeros(n) for f in fields} for p in pols}
    lams = torch.tensor(LAMS, dtype=torch.float64, device=dev)
    for p in pols:
        st[p]["logM"] = torch.zeros((n, len(LAMS)), dtype=torch.float64, device=dev)
        acc[p]["alarm_slot"][:] = -1

    def on_slot(t, cert, plug, loss, deliv, cands, fb):
        nonlocal p_hat
        if p_hat is None:
            p_hat = torch.tensor(cj["p_hat"], dtype=torch.float64, device=dev)
        pw = torch.tensor([c["pw"] for c in cands], dtype=torch.float64, device=dev)
        rate = torch.tensor([float(c["rate"]) for c in cands], dtype=torch.float64, device=dev)
        ar = torch.arange(n, device=dev)
        for p in pols:
            kind, e, V = p
            s = st[p]
            if kind == "ours":
                ok = cert <= e
            elif kind == "plugin":
                ok = plug <= e
            elif kind == "conformal":
                ok = plug <= lam[str(e)]
            else:
                ok = torch.ones_like(cert, dtype=torch.bool)
            obj = s["Q"][:, None] * pw[None, :] - V * rate[None, :]
            if kind == "longterm":
                obj = obj + s["Z"][:, None] * p_hat[None, :]
            obj = torch.where(ok, obj, torch.full_like(obj, float("inf")))
            u = torch.argmin(obj, 1)
            rej = ~ok.any(1)
            u = torch.where(rej, torch.full_like(u, fb), u)
            lo = loss[ar, u]
            certified = ~rej if kind == "ours" else ~rej
            B = cert[ar, u]
            A = acc[p]
            A["slots"] += 1
            A["rej"] += rej.cpu().numpy()
            A["cert_slots"] += certified.cpu().numpy()
            A["cert_loss"] += (certified & lo).cpu().numpy()
            A["cert_sumB"] += torch.where(certified, torch.clamp(B, max=1.0), torch.zeros_like(B)).cpu().numpy()
            A["loss"] += lo.cpu().numpy()
            A["deliv"] += deliv[ar, u].cpu().numpy()
            A["power"] += pw[u].cpu().numpy()
            A["after_loss_slots"] += s["lastloss"].cpu().numpy()
            A["after_loss_losses"] += (s["lastloss"] & lo).cpu().numpy()
            # runtime monitor on the accepted slots: M = mean_lambda prod (1 + lambda (1{loss} - Bclaim)),
            # Bclaim = value the policy relied on (certificate, plug-in value or eps), capped at eps
            if kind in ("ours", "plugin", "conformal"):
                claim = torch.clamp((cert if kind == "ours" else plug)[ar, u], max=e)
                f_ = 1.0 + lams[None, :] * (lo.double()[:, None] - claim[:, None])
                s["logM"] = s["logM"] + torch.where(certified[:, None], torch.log(f_), torch.zeros_like(f_))
                M = torch.exp(s["logM"]).mean(1)
                newal = (M >= 1.0 / DELTA_MON).cpu().numpy() & (A["alarm"] == 0)
                A["alarm_slot"][newal] = t
                A["alarm"][newal] = 1
            s["Q"] = torch.clamp(s["Q"] + pw[u] - PBAR, min=0.0)
            s["Z"] = torch.clamp(s["Z"] + lo.double() - e, min=0.0)
            s["lastloss"] = lo

    trace(a.s2, a.tau_c, a.chains, a.slots, a.seed, a.table, on_slot)
    flat = {"|".join(map(str, p)) + "|" + f: v for p in pols for f, v in acc[p].items()}
    np.savez_compressed(a.out + "_run.npz", **flat)
    summ = {}
    for p in pols:
        A = acc[p]
        S = A["slots"].sum()
        summ["|".join(map(str, p))] = {
            "rejection_rate": A["rej"].sum() / S, "loss_rate_all": A["loss"].sum() / S,
            "loss_rate_certified": A["cert_loss"].sum() / max(A["cert_slots"].sum(), 1),
            "mean_cert_on_certified": A["cert_sumB"].sum() / max(A["cert_slots"].sum(), 1),
            "goodput_streams": A["deliv"].sum() / S, "power": A["power"].sum() / S,
            "loss_after_loss": A["after_loss_losses"].sum() / max(A["after_loss_slots"].sum(), 1),
            "D_mean": float(np.mean(A["cert_loss"] - A["cert_sumB"])),
            "D_se": float(np.std(A["cert_loss"] - A["cert_sumB"], ddof=1) / math.sqrt(n)),
            "monitor_alarm_fraction_of_chains": float(A["alarm"].mean()),
            "monitor_median_alarm_slot": float(np.median(A["alarm_slot"][A["alarm"] == 1])) if A["alarm"].any() else None}
    with open(a.out + "_run.json", "w") as fh:
        json.dump({"tau_c": a.tau_c, "chains": n, "slots": a.slots, "seed": a.seed, "pbar": PBAR, "tau": TAU,
                   "sig_e": SE, "lambda": lam, "policies": summ}, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("calib", "run"))
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--chains", type=int, default=2000)
    ap.add_argument("--slots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=9601)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (calib if a.mode == "calib" else run)(a)
