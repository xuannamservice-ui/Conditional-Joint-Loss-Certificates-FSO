"""Deviation log item 16 (c), (d) of preregistration_E2.md: scintillation and coupling statistics of split-step data
(E2-1b convergence check) and of the Zernike model under the GG-port and WO laws. Read-only on existing data.

Quantities (n = realizations, statistics over realizations; SI = Var / mean^2):
  aperture  per carrier n: SI of Pap_n (= SI of I_n = Pap_n / Pap_n^vac and of J_n = I_n / eta_n, scale-free); the
            quantity fitted by fit_wo.py ('SI_emp') and modelled by X Y_n in the Zernike model (the power-tap observation).
  self      per mode n: SI of G_tt[r = n, n], the power of mode n in its own sorter port (scintillation, wander and
            crosstalk jointly). Zernike model: G = C diag(X Y), the same entry.
  port      per sorter port r in TX8: SI of sum_n G[r, n] (all 8 modes on at unit power).
  coupling  mean self coupling E G[n, n]; mean crosstalk of mode n into the other TX8 ports sum_{r in TX8, r != n}
            E G[r, n] and into all 13 ports; eta_n = E Pap_n / Pap_n^vac (split-step only); Cov(J_n, J_m), n != m.
  outage    MMSE outage (any stream below gamma_th) at the operating SNR snr0(M) for T8R8, T6R8, T6R11 (stats_G rule).
Bootstrap standard errors (200 resamples of realizations) for the split-step statistics.
Subcommands:
  ss    --data <glob> [--nx --dx --Ns] --out <json>      split-step shards (G_tt, Pap); vacuum Pap on the same grid
  model --law gg|<wo json> --n N --seed S --out <json>  Zernike model (gpu_channel.Field, s2 = 2.5)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np
import torch

import gpu_channel as gc

TXI = {m: gc.TX8.index(m) for m in gc.TX8}
RXI = {m: gc.RX_ALL.index(m) for m in gc.RX_ALL}
CFGS = ("T8R8", "T6R8", "T6R11")


def si(x, axis=0):
    m = x.mean(axis)
    return x.var(axis) / m ** 2


def core(G, P):
    """G (n, 13, 8) power coupling incl. scintillation, P (n, 8) tap/aperture power (None: not available)."""
    out = {}
    self_ = np.stack([G[:, RXI[m], TXI[m]] for m in gc.TX8], 1)
    port = np.stack([G[:, RXI[r], :].sum(1) for r in gc.TX8], 1)
    Gm = G.mean(0)
    out["self_SI"] = si(self_).tolist()
    out["port_SI"] = si(port).tolist()
    out["self_mean"] = [float(Gm[RXI[m], TXI[m]]) for m in gc.TX8]
    out["xt_TX8_mean"] = [float(sum(Gm[RXI[r], TXI[m]] for r in gc.TX8 if r != m)) for m in gc.TX8]
    out["xt_13_mean"] = [float(sum(Gm[RXI[r], TXI[m]] for r in gc.RX_ALL if r != m)) for m in gc.TX8]
    if P is not None:
        out["aperture_SI"] = si(P).tolist()
        J = P / P.mean(0)
        c = np.cov(J.T)
        out["aperture_cov_offdiag_min_mean_max"] = [float(c[~np.eye(8, dtype=bool)].min()),
                                                    float(c[~np.eye(8, dtype=bool)].mean()),
                                                    float(c[~np.eye(8, dtype=bool)].max())]
    return out


def outage(G, chunk=50000):
    res = {}
    for cfg in CFGS:
        rows, cols = gc.cfg_index(cfg)
        snr = gc.snr0(len(cols))
        k = 0
        for i in range(0, G.shape[0], chunk):
            Gs = torch.tensor(G[i:i + chunk][:, rows][:, :, cols], dtype=torch.float64, device=gc.DEV)
            k += int((gc.sinr_mmse(Gs, snr) < gc.GTH).any(1).sum())
        res[cfg] = {"outage_op": k / G.shape[0], "count": k, "n": int(G.shape[0])}
    return res


def boot(G, P, B=200, seed=1):
    rng = np.random.default_rng(seed)
    n = G.shape[0]
    keys = ("self_SI", "port_SI", "self_mean", "xt_TX8_mean", "aperture_SI")
    acc = {k: [] for k in keys}
    for _ in range(B):
        i = rng.integers(0, n, n)
        o = core(G[i], P[i])
        for k in keys:
            acc[k].append(o[k])
    return {k + "_se": np.std(np.array(v), 0, ddof=1).tolist() for k, v in acc.items()}


def cmd_ss(a):
    import splitstep_gpu as sg
    files = sorted(glob.glob(a.data))
    if not files:
        raise SystemExit("no shards")
    G = np.concatenate([np.load(f)["G_tt"] for f in files]).astype(np.float64)
    Pall = np.concatenate([np.load(f)["Pap"] for f in files]).astype(np.float64)
    P = Pall[:, :8]
    link = sg.GPULink(2.5, a.nx, a.dx, a.Ns)
    U = link.U0[None].clone()
    for dz in link.dzs:
        U = link.prop(U, dz)
    pv = link.receive(U)["Pap"][0].double().cpu().numpy()
    out = {"files": files, "n": int(G.shape[0]), "grid": {"N": a.nx, "dx": a.dx, "Ns": a.Ns},
           "vacuum_Pap": pv.tolist(), "eta": (P.mean(0) / pv[:8]).tolist(), "beacon_aperture_SI": float(si(Pall[:, 8])),
           **core(G, P), "outage": outage(G)}
    if a.half:                                    # fit / held-out halves of the original 50-shard data set
        h = len(files) // 2
        nh = sum(np.load(f)["Pap"].shape[0] for f in files[:h])
        out["aperture_SI_fit_half"] = si(P[:nh]).tolist()
        out["aperture_SI_heldout_half"] = si(P[nh:]).tolist()
    if a.boot:
        out.update(boot(G, P, a.boot))
    with open(a.out, "x") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("n", "grid", "aperture_SI", "self_SI", "port_SI", "self_mean", "eta")}))


def cmd_model(a):
    if a.law == "gg":
        os.environ.pop("LAW", None)
    else:
        os.environ["LAW"] = a.law
    F = gc.Field(2.5)
    gen = torch.Generator(device=gc.DEV).manual_seed(a.seed)
    al, be = F.alpha, F.beta
    mom = {}
    Gsum = None
    Gkeep = []
    done = 0
    while done < a.n:
        b = min(a.batch, a.n - done)
        z = torch.randn((b, F.J), generator=gen, dtype=torch.float64, device=gc.DEV)
        C = F.coupling(z)
        X = torch.distributions.Gamma(torch.tensor(al, dtype=torch.float64, device=gc.DEV),
                                      torch.tensor(al, dtype=torch.float64, device=gc.DEV)).sample((b,))
        Y = torch.distributions.Gamma(torch.tensor(be, dtype=torch.float64, device=gc.DEV),
                                      torch.tensor(be, dtype=torch.float64, device=gc.DEV)).sample((b, 8))
        I = X[:, None] * Y
        G = C * I[:, None, :]
        self_ = torch.stack([G[:, RXI[m], TXI[m]] for m in gc.TX8], 1)
        port = torch.stack([G[:, RXI[r], :].sum(1) for r in gc.TX8], 1)
        for k, v in (("self", self_), ("port", port), ("tap", I), ("C_self", torch.stack([C[:, RXI[m], TXI[m]] for m in gc.TX8], 1))):
            s1, s2 = v.sum(0), (v * v).sum(0)
            mom[k] = (mom[k][0] + s1, mom[k][1] + s2) if k in mom else (s1, s2)
        Gsum = G.sum(0) if Gsum is None else Gsum + G.sum(0)
        if len(Gkeep) * a.batch < a.n_outage:
            Gkeep.append(G.cpu().numpy())
        done += b
    res = {"law": F.law, "alpha": al, "beta": be, "eta": None if F.eta is None else F.eta.cpu().tolist(), "n": a.n,
           "seed": a.seed, "SI_law_formula": 1 / al + 1 / be + 1 / (al * be)}
    for k, (s1, s2) in mom.items():
        m = s1 / a.n
        res[k + "_SI"] = ((s2 / a.n - m * m) / (m * m)).cpu().tolist()
        res[k + "_mean"] = m.cpu().tolist()
    Gm = (Gsum / a.n).cpu().numpy()
    res["xt_TX8_mean"] = [float(sum(Gm[RXI[r], TXI[m]] for r in gc.TX8 if r != m)) for m in gc.TX8]
    res["outage"] = outage(np.concatenate(Gkeep)[:a.n_outage])
    with open(a.out, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("law", "alpha", "beta", "SI_law_formula", "tap_SI", "self_SI", "port_SI")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ss")
    p.add_argument("--data", required=True)
    p.add_argument("--nx", type=int, default=512)
    p.add_argument("--dx", type=float, default=2e-3)
    p.add_argument("--Ns", type=int, default=10)
    p.add_argument("--half", action="store_true")
    p.add_argument("--boot", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sp.add_parser("model")
    p.add_argument("--law", default="gg")
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--n_outage", type=int, default=200_000)
    p.add_argument("--batch", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=12491)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"ss": cmd_ss, "model": cmd_model}[a.cmd](a)
