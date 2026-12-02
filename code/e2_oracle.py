"""E2-5 (fix spec D4, D7): scenario verification of the PAC certificate and of the allocator against an oracle.

States: N fresh stationary states of slot t - tau (Zernike vector z, scintillation copulas u_X, u_Y ~ N(0, 1)).
Observations of that slot (spec D1): C_hat = max(C (1 + sigma_e E), 0) on the 11 x 8 sorter matrix, sigma_e = 0.01,
and the powers I_n = X Y_n of all 8 carriers. From the observations only, for every candidate u of
alloc_common.candidates():
  cert(u)   PAC certificate (pac.certificate, finest node set, GIG posterior prepared from all 8 carriers)
  cert1(u)  single-level ablation (K = 1) from the same scintillation bounds and table
  plug(u)   plug-in value: Theorem 1 at the delayed geometry with marginal laws (as in e1_alloc.py)
Oracle: p(u) = P(L_t(u) | exact state of slot t - tau), estimated for all candidates from the same n_f draws of
(z_t, X_t, Y_t) given the state (logic of e1_oracle.py; common random numbers across candidates).
For eps in EPS:
  pairs     every certified pair (state, u) with cert(u) <= eps: exact one-sided binomial p-values of H0: p <= cert(u)
            and H0: p <= eps; distribution of p_oracle / cert (same for the ablation and for plug-in accepted pairs)
  policies  configuration selected for Q in QS, V = 10 (order of Q P(u) - V R(u), first admissible, fallback if none):
              ours       admissible: cert <= eps
              ours_k1    admissible: cert1 <= eps (ablation)
              plugin     admissible: plug <= eps
              conformal  admissible: plug <= lambda; lambda = largest grid value with (n Lhat + 1) / (n + 1) <= eps,
                         n = calibration states in which the rule accepts a candidate, Lhat = mean oracle loss
                         frequency of the SELECTED candidate over them (separate calibration states and seed)
              maxrate    all admissible: the long-term scheduler with an empty loss queue (highest rate)
              oracle_cp  admissible: one-sided 95% Clopper-Pearson upper limit of the oracle loss count <= eps
                         (not implementable; rate benchmark)
            per state: violation = accepted and p-value of H0: p(u_sel) <= eps below ALPHA_TEST; per policy the count
            and the one-sided Clopper-Pearson upper bound (CONF) on the probability of a state-level violation.
All random numbers are drawn per state from seeds keyed by (seed, state index), so results do not depend on batching;
the oracle can be split over processes (--part i/k) and resumed from checkpoint files (<out>_ckpt*.npz).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy import optimize, special, stats

import alloc_common as ac
import gpu_channel as gc
import pac
import rtcert as rt
from e1_delay import MODESETS, RX11, rho_of, rho_z

DT = torch.float64
SE = 0.01                                   # sigma_e of the geometry observation
EPS = (1e-2, 1e-3)
QS = (0.0, 1.0, 10.0, 100.0)                # power-queue values of the allocator order Q P(u) - V R(u)
V = 10.0
ALPHA_TEST = 0.01                           # level of the per-state one-sided binomial tests
CONF = 0.95                                 # confidence of the Clopper-Pearson scenario bounds
LAM_GRID = np.logspace(-8, 0, 161)          # conformal thresholds (grid of e1_alloc.py)
RATIO_Q = (0.0, 0.5, 0.9, 0.99, 0.999, 1.0)
LOG_RATIO_EDGES = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0)     # inner edges of the log10(p_oracle / value) histogram
ROW0 = gc.RX_ALL.index(RX11[0])
assert [gc.RX_ALL.index(m) for m in RX11] == list(range(ROW0, ROW0 + len(RX11)))
POLICIES = ("ours", "ours_k1", "plugin", "conformal", "maxrate", "oracle_cp")


# ---------------------------------------------------------------------------------------------------- random numbers
def seed_int(*key):
    """63-bit seed of a torch generator from an integer key."""
    return int(np.random.SeedSequence([int(k) for k in key]).generate_state(1, np.uint64)[0] >> np.uint64(1))


def draw_states(J, seed, idx):
    """Stationary state of slot t - tau (z, u_X, u_Y) and observation noise E of the states idx, keyed by (seed, s)."""
    n = len(idx)
    z, ux, uy, E = np.empty((n, J)), np.empty(n), np.empty((n, 8)), np.empty((n, len(RX11), 8))
    for i, s in enumerate(idx):
        r = np.random.default_rng([int(seed), int(s), 0])
        z[i] = r.standard_normal(J)
        ux[i] = r.standard_normal()
        uy[i] = r.standard_normal(8)
        E[i] = r.standard_normal((len(RX11), 8))
    return z, ux, uy, E


def gamma_q(u, a):
    """F^{-1}(Phi(u)) of the unit-mean Gamma(a, 1/a) law; same arithmetic as stats.gamma.ppf(ndtr(u), a, scale=1/a)."""
    return special.gammaincinv(a, special.ndtr(u)) * (1.0 / a)


def observe(F, z, ux, uy, E):
    """C_hat of the 11 x 8 matrix (e1_delay.noisy with one observation of the whole matrix, spec D1) and I8 = X Y_n."""
    dev = gc.DEV
    C11 = F.coupling(torch.as_tensor(z, dtype=DT, device=dev))[:, ROW0:ROW0 + len(RX11)]
    Chat = torch.clamp(C11 * (1 + SE * torch.as_tensor(E, dtype=DT, device=dev)), min=0.0)
    I8 = torch.as_tensor(gamma_q(ux, F.alpha)[:, None] * gamma_q(uy, F.beta), dtype=DT, device=dev)
    return Chat, I8


# ------------------------------------------------------------------------------------------- certificates, plug-in
def values(F, cands, ptab, tabs, Chat, I8, tau, rho_tau, batch, need_cert=True):
    """cert, cert1 (K = 1 ablation), plug: (n, n_cand) arrays; d2: delta_hat^2 of every active mode set."""
    tab, otab, grid = tabs
    n, nc = Chat.shape[0], len(cands)
    cert, cert1, plug = np.full((n, nc), np.nan), np.full((n, nc), np.nan), np.empty((n, nc))
    d2all = {ms: np.empty((n, len(tx))) for ms, tx in MODESETS.items()}
    for b0 in range(0, n, batch):
        sl = slice(b0, min(n, b0 + batch))
        C, I = Chat[sl], I8[sl]
        d2 = {ms: gc.delta2(C[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
        prep = rt.obs_prepare(otab, I, F.alpha, F.beta, 16) if need_cert else None     # all 8 carriers
        zero = torch.zeros(C.shape[0], dtype=DT, device=C.device)
        for ci, c in enumerate(cands):
            d = d2[c["ms"]][:, c["ridx"]]
            if need_cert:
                IR = I[:, [gc.TX8.index(m) for m in c["modes"]]]
                cv, c1 = pac.certificate(tab, otab, [grid], prep, IR, c["snr"], c["k"], d.min(1).values, ptab, c["ms"],
                                         c["modes"], SE, tau, rho_tau, ablation=True)
                cert[sl, ci] = cv.cpu().numpy()
                cert1[sl, ci] = c1.cpu().numpy()
            t_ = torch.sqrt(gc.GTH / (c["snr"] * d))
            U, _ = rt.cond_bound(tab, grid, t_, c["k"], zero, torch.zeros_like(t_), 0.0)
            plug[sl, ci] = U.cpu().numpy()
        for ms in d2:
            d2all[ms][sl] = d2[ms].cpu().numpy()
    return cert, cert1, plug, d2all


# ------------------------------------------------------------------------------------------------------------ oracle
def _index(idx, dev):
    """Slice for contiguous indices (a view), else an index tensor on the device (no host copy inside the loop)."""
    idx = [int(i) for i in idx]
    if idx == list(range(idx[0], idx[0] + len(idx))):
        return slice(idx[0], idx[0] + len(idx))
    return torch.tensor(idx, dtype=torch.long, device=dev)


class Oracle:
    """Loss counts and delivered streams of every candidate given the exact state of slot t - tau.

    Same events as e1_oracle.py / e1_alloc.py: mode n fails if its unbiased MMSE SINR (all M modes of the active set
    on) is below gamma_th; candidate u is lost if at least k_u of its protected modes fail; delivered streams
    r_u 1{not lost} + #(non-failed modes outside R_u). The MMSE arithmetic is that of gc.sinr_mmse (G^T G shared by
    the power levels, inverse without the host-side error check). The copula part (Gamma quantiles, CPU) of a chunk
    overlaps with the GPU work of the previous chunks; nothing synchronises the host inside a state."""

    def __init__(self, F, cands, tau, tau_c, chunk, threads):
        dev = gc.DEV
        self.F, self.nc, self.chunk, self.dev = F, len(cands), chunk, dev
        rz = torch.as_tensor(rho_z(F, tau_c), dtype=DT, device=dev) ** tau
        self.rz, self.sz = rz, torch.sqrt(1 - rz * rz)
        rho = rho_of(tau_c)
        self.rho_t, self.s_t = rho ** tau, math.sqrt(1 - rho ** (2 * tau))
        self.groups = []
        for ms, tx in MODESETS.items():
            M = len(tx)
            by_snr = {}
            for ci, c in enumerate(cands):
                if c["ms"] == ms:
                    by_snr.setdefault(c["snr"], []).append(ci)
            grps = []
            for snr, cis in by_snr.items():
                Rm = torch.zeros((M, len(cis)), dtype=DT, device=dev)
                for j, ci in enumerate(cis):
                    Rm[cands[ci]["ridx"], j] = 1.0
                kv = torch.tensor([float(cands[ci]["k"]) for ci in cis], dtype=DT, device=dev)
                rv = torch.tensor([float(cands[ci]["r"]) for ci in cis], dtype=DT, device=dev)
                grps.append((float(snr), torch.tensor(cis, dtype=torch.long, device=dev), Rm, 1.0 - Rm, kv, rv))
            self.groups.append((_index([gc.TX8.index(m) for m in tx], dev), torch.eye(M, dtype=DT, device=dev), grps))
        self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
        self.threads = threads
        self.cuda = dev.type == "cuda"
        if self.cuda:
            self.pin = [torch.empty((chunk, 9), dtype=DT).pin_memory() for _ in range(2)]
            self.ev = [None, None]
            self.k = 0

    def _host(self, b):
        if not self.cuda:
            return np.empty((b, 9))
        self.k ^= 1
        if self.ev[self.k] is not None:
            self.ev[self.k].synchronize()          # the copy that last read this pinned buffer is complete
        return self.pin[self.k].numpy()[:b]

    def _upload(self, b, XY):
        if not self.cuda:
            return torch.as_tensor(XY, device=self.dev)
        t = self.pin[self.k][:b].to(self.dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.ev[self.k] = ev
        return t

    def _quantiles(self, out, u):
        def work(i0, i1):
            out[i0:i1, 0] = gamma_q(u[i0:i1, 0], self.F.alpha)
            out[i0:i1, 1:] = gamma_q(u[i0:i1, 1:], self.F.beta)
        b = u.shape[0]
        if self.pool is None:
            work(0, b)
            return
        step = -(-b // self.threads)
        list(self.pool.map(lambda i0: work(i0, min(b, i0 + step)), range(0, b, step)))

    def run(self, z0, ux0, uy0, nf, key):
        """z0: (J,) device tensor, ux0: float, uy0: (8,) array, key: (seed, state). Returns device tensors (n_cand,)
        of loss counts and of summed delivered streams (float64, exact integers)."""
        dev, F = self.dev, self.F
        g = torch.Generator(device=dev)
        g.manual_seed(seed_int(*key, 1))
        r = np.random.default_rng([int(k) for k in key] + [2])
        cnt = torch.zeros(self.nc, dtype=DT, device=dev)
        dsum = torch.zeros(self.nc, dtype=DT, device=dev)
        for c0 in range(0, nf, self.chunk):
            b = min(self.chunk, nf - c0)
            z = self.rz * z0[None, :] + self.sz * torch.randn((b, F.J), generator=g, dtype=DT, device=dev)
            C11 = F.coupling(z)[:, ROW0:ROW0 + len(RX11)]                 # = e1_delay.sub(., TX8)
            u = r.standard_normal((b, 9))
            u[:, 0] = self.rho_t * ux0 + self.s_t * u[:, 0]
            u[:, 1:] = self.rho_t * uy0[None, :] + self.s_t * u[:, 1:]
            XY = self._host(b)
            self._quantiles(XY, u)
            XYd = self._upload(b, XY)
            I = XYd[:, :1] * XYd[:, 1:]                                     # X_t Y_{n,t}, (b, 8)
            for cols, eye, grps in self.groups:
                G = C11[:, :, cols] * I[:, cols][:, None, :]
                GtG = G.transpose(-1, -2) @ G
                for snr, gidx, Rm, Om, kv, rv in grps:
                    d = torch.diagonal(torch.linalg.inv_ex(GtG + eye / snr)[0], dim1=-2, dim2=-1)
                    f = (snr / d - 1.0 < gc.GTH).to(DT)                    # failed modes, (b, M)
                    lo = (f @ Rm) >= kv                                     # lost candidates of the group
                    cnt.index_add_(0, gidx, lo.sum(0).to(DT))
                    dsum.index_add_(0, gidx, (rv * (~lo).to(DT) + (1.0 - f) @ Om).sum(0))
        return cnt, dsum


# ---------------------------------------------------------------------------------------------------------- analysis
def binom_pv(L, n, p0):
    """Exact one-sided p-value of H0: p <= p0 from L losses in n draws: P(Binom(n, p0) >= L)."""
    return stats.binom.sf(np.asarray(L) - 1, n, np.clip(p0, 0.0, 1.0))


def cp_upper(k, n, conf=CONF):
    """One-sided Clopper-Pearson upper limit of a probability from k events in n trials."""
    k, n = int(k), int(n)
    if n == 0:
        return 1.0
    return 1.0 if k >= n else float(stats.beta.ppf(conf, k + 1, n - k))


def cp_upper_arr(L, n, conf=CONF):
    return np.where(L >= n, 1.0, stats.beta.ppf(conf, L + 1, np.maximum(n - L, 1)))


def detectable(nf, eps):
    """Critical loss count of the per-state test and the loss probability detected with power 0.9."""
    m, sd = nf * eps, math.sqrt(nf * eps * (1 - eps))
    ks = np.arange(max(int(m), 1), int(m + 12 * sd + 30))
    Lc = int(ks[np.argmax(binom_pv(ks, nf, eps) < ALPHA_TEST)])
    f = lambda p: stats.binom.sf(Lc - 1, nf, p) - 0.9
    hi = min(1.0, 100 * eps)
    p90 = optimize.brentq(f, eps, hi) if f(hi) > 0 else None
    return {"n_f": nf, "critical_losses": Lc, "p_detected_power90": p90,
            "ratio_detected_power90": None if p90 is None else p90 / eps}


def ratio_stats(ph, val, L):
    ratio = ph / val
    pos = ratio[ratio > 0]
    hist = np.bincount(np.searchsorted(np.array(LOG_RATIO_EDGES), np.log10(pos), side="right"),
                       minlength=len(LOG_RATIO_EDGES) + 1) if pos.size else np.zeros(len(LOG_RATIO_EDGES) + 1, int)
    return {"quantiles": dict(zip(map(str, RATIO_Q), np.quantile(ratio, RATIO_Q).tolist())),
            "zero_losses": int((L == 0).sum()), "gt_1": int((ratio > 1).sum()),
            "log10_hist_inner_edges": list(LOG_RATIO_EDGES), "log10_hist_counts_positive": hist.tolist(),
            "sum_p_over_sum_value": float(ph.sum() / val.sum()), "mean_p": float(ph.mean()), "mean_value": float(val.mean())}


def pair_stats(val, L, nf, eps):
    """Pairs (state, u) with val <= eps: tests of H0: p <= val and H0: p <= eps, per pair and per state."""
    n = L.shape[0]
    ok = val <= eps
    nst = ok.sum(1)
    npairs = int(ok.sum())
    out = {"pairs": npairs, "states_with_pair": int((nst > 0).sum()), "mean_pairs_per_state": float(nst.mean())}
    if npairs == 0:
        return out
    Lp, vp = L[ok], val[ok]
    m = np.maximum(nst, 1)[:, None]
    for tag, p0 in (("value", vp), ("eps", eps)):
        PV = np.ones(L.shape)
        PV[ok] = binom_pv(Lp, nf, p0)
        sig = PV < ALPHA_TEST
        sgb = PV * m < ALPHA_TEST                    # Bonferroni over the pairs of the state
        ks, kb = int(sig.any(1).sum()), int(sgb.any(1).sum())
        out[f"H0_p_le_{tag}"] = {
            "significant_pairs": int(sig.sum()), "significant_pairs_bonferroni_all": int((PV < ALPHA_TEST / npairs).sum()),
            "states_any_significant": ks, "states_any_significant_cp95": cp_upper(ks, n),
            "states_any_significant_bonferroni_in_state": kb, "states_any_significant_bonferroni_in_state_cp95": cp_upper(kb, n)}
    out["p_oracle_over_value"] = ratio_stats(Lp / nf, vp, Lp)
    return out


def select(score, thr, Q, cands, fb):
    n = score.shape[0]
    sel, rej = ac.decide(torch.as_tensor(score, dtype=DT), cands, torch.full((n,), float(Q), dtype=DT), V, float(thr), fb)
    return sel.numpy(), ~rej.numpy()


def conformal_lambda(plug_c, Lc, nfc, eps, Q, cands, fb):
    """Largest lambda of the grid with (n Lhat + 1) / (n + 1) <= eps for the rule 'first candidate in order with
    plug <= lambda': n = calibration states in which the rule accepts, Lhat = mean oracle loss frequency of the selected
    candidate over them. 0 (accept nothing) if no grid value qualifies."""
    best, curve = 0.0, np.full((LAM_GRID.size, 3), np.nan)
    if plug_c.shape[0] == 0:
        return best, curve
    ar = np.arange(plug_c.shape[0])
    for i, lam in enumerate(LAM_GRID):
        sel, acc = select(plug_c, lam, Q, cands, fb)
        na = int(acc.sum())
        Lh = float((Lc[ar, sel][acc] / nfc).mean()) if na else np.nan
        curve[i] = (lam, na, Lh)
        if na and (na * Lh + 1) / (na + 1) <= eps:
            best = float(lam)
    return best, curve


def policy_stats(sel, acc, score, L, D, nf, eps, rate, pw, cert, plug):
    n = L.shape[0]
    ar = np.arange(n)
    Ls = L[ar, sel]
    ph = Ls / nf
    pv = binom_pv(Ls, nf, eps)
    sig = pv < ALPHA_TEST
    viol = acc & sig
    na, nv, ns = int(acc.sum()), int(viol.sum()), int(sig.sum())
    out = {"accepted": na, "rejection_rate": 1.0 - na / n,
           "violations": nv, "violation_prob_cp95": cp_upper(nv, n), "violation_prob_given_accepted_cp95": cp_upper(nv, na),
           "significant_incl_fallback": ns, "significant_incl_fallback_cp95": cp_upper(ns, n),
           "p_oracle_mean_accepted": float(ph[acc].mean()) if na else None,
           "p_oracle_max_accepted": float(ph[acc].max()) if na else None,
           "p_oracle_gt_eps_accepted": int((acc & (ph > eps)).sum()),
           "p_oracle_mean_all": float(ph.mean()),
           "rate_mean": float(rate[sel].mean()), "rate_mean_accepted": float(rate[sel][acc].mean()) if na else None,
           "goodput_mean": float((D[ar, sel] / nf).mean()), "power_mean": float(pw[sel].mean()),
           "cert_mean_selected_accepted": float(cert[ar, sel][acc].mean()) if na else None,
           "plug_mean_selected_accepted": float(plug[ar, sel][acc].mean()) if na else None,
           "selected_counts": [[int(i), int(c)] for i, c in enumerate(np.bincount(sel, minlength=rate.size)) if c]}
    if score is not None:            # the policy's own claim: H0 p(u_sel) <= value(u_sel) on accepted states
        vs = binom_pv(Ls, nf, score[ar, sel]) < ALPHA_TEST
        k = int((acc & vs).sum())
        out["value_violations"] = k
        out["value_violation_prob_cp95"] = cp_upper(k, n)
    return out, {"sel": sel.astype(np.int16), "acc": acc, "L": Ls, "p_oracle": ph, "pv_eps": pv, "viol": viol}


def analyse(cands, fb, cert, cert1, plug, L, D, nf, plug_c, Lc, nfc):
    rate = np.array([c["rate"] for c in cands], float)
    pw = np.array([c["pw"] for c in cands], float)
    ocp = cp_upper_arr(L, nf)
    res, lam, summ = {}, {}, {}
    arrays = {"pv_cert": binom_pv(L, nf, cert), "pv_cert1": binom_pv(L, nf, cert1), "pv_plug": binom_pv(L, nf, plug),
              "oracle_cp95": ocp}                   # all pairs; the certified ones are those with value <= eps
    for e in EPS:
        arrays[f"pv_eps|{e}"] = binom_pv(L, nf, e)
        r = {"detectable": detectable(nf, e),
             "pairs_certified": pair_stats(cert, L, nf, e), "pairs_certified_k1": pair_stats(cert1, L, nf, e),
             "pairs_plugin": pair_stats(plug, L, nf, e), "policies": {}}
        for Q in QS:
            lq, curve = conformal_lambda(plug_c, Lc, nfc, e, Q, cands, fb)
            lam[f"{e}|Q={Q:g}"] = lq
            arrays[f"{e}|Q={Q:g}|conformal_curve"] = curve
            spec = {"ours": (cert, e), "ours_k1": (cert1, e), "plugin": (plug, e), "conformal": (plug, lq),
                    "maxrate": (np.zeros_like(plug), 1.0), "oracle_cp": (ocp, e)}
            for name in POLICIES:
                score, thr = spec[name]
                sel, acc = select(score, thr, Q, cands, fb)
                s, arr = policy_stats(sel, acc, None if name == "maxrate" else score, L, D, nf, e, rate, pw, cert, plug)
                if name == "conformal":
                    s["lambda"] = lq
                r["policies"][f"{name}|Q={Q:g}"] = s
                summ.setdefault(f"eps={e:g}|Q={Q:g}", {})[name] = {
                    k2: s[k2] for k2 in ("violations", "violation_prob_cp95", "accepted", "rate_mean", "goodput_mean",
                                         "p_oracle_mean_accepted", "p_oracle_max_accepted")}
                for k2, v in arr.items():
                    arrays[f"{e}|{name}|Q={Q:g}|{k2}"] = v
        res[str(e)] = r
    return res, arrays, lam, summ


# ------------------------------------------------------------------------------------------------------- checkpoints
def ckpt_merge(out, meta, store):
    """Merge every checkpoint file of this run (identical settings) into store; returns the files merged."""
    used = []
    for f in sorted(glob.glob(glob.escape(out) + "_ckpt*.npz")):
        try:
            d = np.load(f)
            if json.loads(str(d["meta"])) != meta:
                print("checkpoint with other settings ignored:", f, flush=True)
                continue
            for kind, S in store.items():
                dn = d[kind + "_done"]
                if dn.shape[0] != S["done"].shape[0]:
                    raise ValueError("state count")
                new = dn & ~S["done"]
                S["L"][new], S["D"][new] = d[kind + "_L"][new], d[kind + "_D"][new]
                S["done"] |= dn
            used.append(f)
        except Exception as ex:                                   # unreadable or inconsistent file: not used
            print("checkpoint not used:", f, repr(ex), flush=True)
    return used


def ckpt_save(path, tmp, meta, store):
    arrs = {"meta": np.array(json.dumps(meta))}
    for kind, S in store.items():
        arrs[kind + "_done"], arrs[kind + "_L"], arrs[kind + "_D"] = S["done"], S["L"], S["D"]
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


# -------------------------------------------------------------------------------------------------------------- main
def table_meta(path, F, tau_c, s2, allow):
    j = (path[:-4] if path.endswith(".npz") else path) + ".json"
    if not os.path.exists(j):
        print("warning: no json next to the PAC table, law and tau_c not checked:", j, flush=True)
        return None
    m = json.load(open(j))
    norm = lambda x: x if x == "gg" else os.path.realpath(os.path.expanduser(x))
    bad = []
    if abs(float(m.get("tau_c", tau_c)) - tau_c) > 1e-9:
        bad.append(f"table tau_c {m.get('tau_c')} != {tau_c}")
    if abs(float(m.get("s2", s2)) - s2) > 1e-9:
        bad.append(f"table s2 {m.get('s2')} != {s2}")
    if norm(str(m.get("law", "gg"))) != norm(F.law):
        bad.append(f"table law {m.get('law')} != LAW {F.law}")
    if bad:
        if not allow:
            raise SystemExit("PAC table does not match the run: " + "; ".join(bad))
        print("warning (allowed):", "; ".join(bad), flush=True)
    return {k: m[k] for k in ("s2", "law", "tau_c", "chains", "seed", "zeta", "n_cells", "cp_level") if k in m}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def main(a):
    t_all = time.time()
    dev = gc.DEV
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    F = gc.Field(a.s2)
    al, be = F.alpha, F.beta
    rho = rho_of(a.tau_c)
    cands, fb = ac.candidates(a.snr_offset)
    nc = len(cands)
    assert a.calib_seed != a.seed, "calibration states need their own seed"
    part = None
    if a.part:
        i, k = (int(x) for x in a.part.split("/"))
        assert 0 <= i < k
        part = (i, k)
    tmeta = table_meta(a.pac, F, a.tau_c, a.s2, a.allow_mismatch)
    meta = {"states": a.states, "seed": a.seed, "nf": a.nf, "calib_states": a.conformal_calib, "calib_seed": a.calib_seed,
            "nf_calib": a.nf_calib, "chunk": a.chunk, "tau_c": a.tau_c, "tau": a.tau, "s2": a.s2, "law": F.law,
            "snr_offset": a.snr_offset, "zmodel": os.environ.get("ZMODEL", "single")}
    print(f"e2_oracle: device {dev}, law {F.law} (alpha {al:.4g}, beta {be:.4g}), tau_c {a.tau_c} ms, rho {rho:.6f}, "
          f"tau {a.tau}, table {a.pac} {tmeta}", flush=True)
    timing = {}

    t0 = time.time()
    st = {}
    for kind, n, seed in (("main", a.states, a.seed), ("cal", a.conformal_calib, a.calib_seed)):
        z, ux, uy, E = draw_states(F.J, seed, range(n))
        st[kind] = {"z": z, "ux": ux, "uy": uy, "E": E, "n": n, "seed": seed}
    timing["draw_states_s"] = time.time() - t0

    # certificates and plug-in values (observations only), before the oracle so that problems show up early
    if part is None:
        ptab = pac.PacTable(a.pac)
        lev = rt.Levels(dev)
        tabs = (rt.Tables(al, be, dev), rt.ObsTables(al, be, dev), lev.grids[lev.Ks[-1]])
        t0 = time.time()
        Chat, I8 = observe(F, st["main"]["z"], st["main"]["ux"], st["main"]["uy"], st["main"]["E"])
        cert, cert1, plug, d2 = values(F, cands, ptab, tabs, Chat, I8, a.tau, rho ** a.tau, a.cert_batch)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        timing["cert_plug_main_s"] = time.time() - t0
        t0 = time.time()
        if st["cal"]["n"]:
            Chat_c, I8_c = observe(F, st["cal"]["z"], st["cal"]["ux"], st["cal"]["uy"], st["cal"]["E"])
            _, _, plug_c, _ = values(F, cands, ptab, tabs, Chat_c, I8_c, a.tau, rho ** a.tau, a.cert_batch, need_cert=False)
        else:
            plug_c = np.empty((0, nc))
        timing["plug_cal_s"] = time.time() - t0
        print(f"certificates: {timing['cert_plug_main_s']:.1f}s for {a.states} states; certified pairs "
              + ", ".join(f"eps={e:g}: {int((cert <= e).sum())}" for e in EPS)
              + (f"; GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if dev.type == "cuda" else ""), flush=True)

    # oracle (resumable, splittable)
    store = {kind: {"done": np.zeros(st[kind]["n"], bool), "L": np.zeros((st[kind]["n"], nc), np.int64),
                    "D": np.zeros((st[kind]["n"], nc))} for kind in ("main", "cal")}
    merged = ckpt_merge(a.out, meta, store)
    if merged:
        print("resumed from", merged, {k: int(S["done"].sum()) for k, S in store.items()}, flush=True)
    tag = "" if part is None else f"_p{part[0]}of{part[1]}"
    my_ck, my_tmp = f"{a.out}_ckpt{tag}.npz", f"{a.out}_tmp{tag}.npz"
    orc = Oracle(F, cands, a.tau, a.tau_c, a.chunk, a.threads)
    nf_of = {"main": a.nf, "cal": a.nf_calib}
    for kind in ("main", "cal"):
        S, n = store[kind], st[kind]["n"]
        todo = [s for s in range(n) if not S["done"][s] and (part is None or s % part[1] == part[0])]
        timing[f"oracle_{kind}_states_this_run"] = len(todo)
        if not todo:
            timing[f"oracle_{kind}_s"] = 0.0
            continue
        z0 = torch.as_tensor(st[kind]["z"], dtype=DT, device=dev)
        t0, pend = time.time(), []
        for j, s in enumerate(todo):
            pend.append((s,) + orc.run(z0[s], float(st[kind]["ux"][s]), st[kind]["uy"][s], nf_of[kind], (st[kind]["seed"], s)))
            if len(pend) >= a.ckpt_every or j == len(todo) - 1:
                idx = [p[0] for p in pend]
                S["L"][idx] = np.rint(torch.stack([p[1] for p in pend]).cpu().numpy()).astype(np.int64)
                S["D"][idx] = torch.stack([p[2] for p in pend]).cpu().numpy()
                S["done"][idx] = True
                pend = []
                ckpt_save(my_ck, my_tmp, meta, store)
                el = time.time() - t0
                print(f"oracle {kind}: {j + 1}/{len(todo)} states ({int(S['done'].sum())}/{n} done) {el:.0f}s, "
                      f"{el / (j + 1):.2f} s/state at n_f={nf_of[kind]}", flush=True)
        timing[f"oracle_{kind}_s"] = time.time() - t0
    if part is not None:
        print(f"part {a.part} done in {time.time() - t_all:.0f}s; checkpoint {my_ck}", flush=True)
        return
    assert store["main"]["done"].all() and store["cal"]["done"].all()

    t0 = time.time()
    L, D = store["main"]["L"], store["main"]["D"]
    res, arrays, lam, summ = analyse(cands, fb, cert, cert1, plug, L, D, a.nf, plug_c, store["cal"]["L"], a.nf_calib)
    timing["analysis_s"] = time.time() - t0
    timing["total_s"] = time.time() - t_all
    if dev.type == "cuda":
        timing["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    no = timing["oracle_main_states_this_run"]
    timing["cert_plug_s_per_state"] = timing["cert_plug_main_s"] / a.states
    if no:
        per = timing["oracle_main_s"] / no * (1e5 / a.nf)
        timing["oracle_s_per_state_per_1e5_draws"] = per
        timing["extrapolated_oracle_2000x1e5_h"] = 2000 * per / 3600
        # default run: 2000 states x 1e5 draws, 2000 calibration states x 2e4 draws, certificates of 2000 states
        timing["extrapolated_default_run_h"] = (2000 * per * 1.2 + 2000 * timing["cert_plug_s_per_state"]
                                                + 2000 * timing["plug_cal_s"] / max(a.conformal_calib, 1)) / 3600

    np.savez_compressed(a.out + ".npz", cert=cert, cert1=cert1, plug=plug, losses=L, deliv=D, nf=a.nf,
                        I8=I8.cpu().numpy(), ux=st["main"]["ux"], uy=st["main"]["uy"], z=st["main"]["z"],
                        Chat=Chat.cpu().numpy(), **{f"d2_{ms}": v for ms, v in d2.items()},
                        cal_plug=plug_c, cal_losses=store["cal"]["L"], cal_deliv=store["cal"]["D"], nf_calib=a.nf_calib,
                        rate=np.array([c["rate"] for c in cands]), pw=np.array([c["pw"] for c in cands]),
                        lam_grid=LAM_GRID, **arrays)
    out = {"experiment": "E2-5 scenario verification", "settings": meta, "pac_table": a.pac, "pac_table_meta": tmeta,
           "alpha": al, "beta": be, "rho": rho, "sigma_e": SE, "eps": EPS, "Q": QS, "V": V, "alpha_test": ALPHA_TEST,
           "cp_confidence": CONF, "node_set_K": int(tabs[2][0].numel()), "fallback": fb,
           "lambda_grid": [LAM_GRID[0], LAM_GRID[-1], LAM_GRID.size], "conformal_lambda": lam,
           "candidates": [{"idx": i, "ms": c["ms"], "modes": list(c["modes"]), "r": c["r"], "k": c["k"], "pw": c["pw"],
                           "rate": c["rate"]} for i, c in enumerate(cands)],
           "summary": summ, "results": res, "timing": timing, "torch": torch.__version__,
           "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
    with open(a.out + ".json", "w") as fh:
        json.dump(clean(out), fh, indent=1)
    if not a.keep_ckpt:
        for f in set(merged + [my_ck]):
            if os.path.exists(f):
                os.remove(f)
    for e in EPS:
        r = res[str(e)]
        pc = r["pairs_certified"]
        print(f"eps={e:g}: certified pairs {pc['pairs']} in {pc['states_with_pair']} states; "
              + (f"H0 p<=cert significant {pc['H0_p_le_value']['significant_pairs']}, H0 p<=eps significant "
                 f"{pc['H0_p_le_eps']['significant_pairs']}; p/cert quantiles {pc['p_oracle_over_value']['quantiles']}"
                 if pc["pairs"] else ""), flush=True)
        for key, s in r["policies"].items():
            print(f"  {key:16s} acc {s['accepted']:5d} viol {s['violations']:4d} (cp95 {s['violation_prob_cp95']:.4f}) "
                  f"incl.fallback {s['significant_incl_fallback']:4d} rate {s['rate_mean']:.3f} goodput {s['goodput_mean']:.3f} "
                  f"p_mean_acc {s['p_oracle_mean_accepted'] if s['p_oracle_mean_accepted'] is not None else float('nan'):.2e}",
                  flush=True)
    print("timing", json.dumps(clean(timing)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--pac", required=True, help="PAC table (.npz from pac.py calib) for this law and tau_c")
    ap.add_argument("--out", required=True, help="output prefix (writes .npz and .json)")
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12501)
    ap.add_argument("--nf", type=int, default=100000, help="oracle draws per state")
    ap.add_argument("--conformal_calib", type=int, default=2000, help="calibration states of the conformal baseline")
    ap.add_argument("--calib_seed", type=int, default=12502)
    ap.add_argument("--nf_calib", type=int, default=20000, help="oracle draws per calibration state")
    ap.add_argument("--tau", type=int, default=1, help="observation delay in slots")
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--snr_offset", type=float, default=0.0, help="SNR offset (dB) of all candidates")
    ap.add_argument("--chunk", type=int, default=20000, help="oracle draws per GPU batch")
    ap.add_argument("--cert_batch", type=int, default=50, help="states per certificate batch (GPU memory)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads of the Gamma quantiles")
    ap.add_argument("--ckpt_every", type=int, default=25, help="states between checkpoints")
    ap.add_argument("--part", default=None, help="i/k: oracle of the states s = i mod k only, then exit")
    ap.add_argument("--keep_ckpt", action="store_true")
    ap.add_argument("--allow_mismatch", action="store_true", help="allow a table whose law/tau_c differ from the run")
    ap.add_argument("--eps", type=float, nargs="+", default=None, help="targets (default 1e-2 1e-3); E2-5b uses 1e-4")
    _a = ap.parse_args()
    if _a.eps:
        EPS = tuple(_a.eps)
    main(_a)
