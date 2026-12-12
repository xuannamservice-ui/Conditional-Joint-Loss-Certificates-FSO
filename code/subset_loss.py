"""E2-12 (preregistration_E2.md, section 4): MMSE joint-loss probability versus SNR down to ~1e-12 by subset simulation
(SuS) with preconditioned Crank-Nicolson (pCN) moves in the joint standard-normal space of the channel.

Joint Gaussian space: x = (z, u_X, u_Y) in R^(J + 1 + 8), J = 432 Zernike coordinates of the phase screen,
  C = gpu_channel.Field(s2).coupling(z) restricted to the configuration (gpu_channel.select; with LAW=<wo json> the
      coupling includes the column scaling eta, as in gpu_channel.Field),
  X = F_X^{-1}(Phi(u_X)), Y_n = F_Y^{-1}(Phi(u_Y[n])) (n indexes TX8; a configuration uses its own modes),
      F_X, F_Y = CDFs of Gamma(alpha, 1/alpha), Gamma(beta, 1/beta) of the law (GG or WO; Field.alpha, Field.beta),
  G = C diag(X Y), gamma_n(snr) = unbiased MMSE SINR of stream n (gpu_channel.sinr_mmse, sigma^2 = 1, P = snr).
Loss of the protected set R with code parameter k (e1_mc.SETS; repetition: k = |R|): at least k streams of R have
gamma_n(snr) < gamma_th (gpu_channel.GTH).

One subset simulation gives the whole curve P(loss | snr). For fixed x, every gamma_n(snr) is strictly increasing in
snr (gamma_n = snr a_n + sum_i snr b_i / (1 + snr l_i) with a_n, b_i, l_i >= 0), so stream n fails iff snr < s*_n(x),
the root of gamma_n(s) = gamma_th, and the set is lost iff snr < s*(x) = k-th largest of {s*_n, n in R}. The limit-state
function is the continuous margin
    q(x) = sqrt(gamma_th / s*(x))           (loss at snr  <=>  q(x) < sqrt(gamma_th / snr)),
the analogue of X Y_n delta_n of a single ZF stream (for ZF, s*_n = gamma_th / (X Y_n delta_n)^2 exactly), so the
small-ball structure of E2-2 carries over and P(loss | snr) = P(q <= sqrt(gamma_th / snr)) is the CDF of q.

Evaluation of s*_n: one SVD G = U S V^T per sample; 1 + gamma_n(snr) = 1 / D_n(snr), D_n(snr) = sum_i V_ni^2 /
(1 + snr S_i^2) (decreasing in snr). The root of D_n = 1 / (1 + gamma_th) lies between the matched-filter and ZF
values gamma_th / ||g_n||^2 and gamma_th / delta_n^2(G) (gamma_n is between snr delta_n^2 and snr ||g_n||^2), and is
found by 64 bisection steps in log snr (bracket width <= ~1400 in log, final width < 1e-16 relative). The SVD resolves
small singular values to an absolute error ~ u ||G||, i.e. the Gram-free accuracy that E2-2 obtains with the QR.
Checks: a self-test compares the loss indicator at s*(1 -+ 1e-6) with gpu_channel.sinr_mmse on random draws, and at
the end of every run the final-level samples are re-evaluated with an independent, Gram-free MMSE formula (QR of
[G; I / sqrt(snr)]) and with gpu_channel.sinr_mmse at snr = s* (field "ref_check": |k-th smallest gamma / gamma_th - 1|).

Copula transforms X = F^{-1}(Phi(u)) are evaluated on the GPU by cubic Hermite interpolation of log x on a uniform u
grid (step 0.005 on [-14, 10], exact derivatives d log x / du = phi(u) / (x f(x))) built with scipy.special.gammaincinv
/ gammainccinv; the self-test reports the maximum relative error against scipy (u outside the grid, prior mass
< 1e-23, is clamped).

Algorithm (subset_sim.py, E2-2, with the same level structure, stopping rules and composition of the CDF):
  level 0: N independent draws of x; level l -> l+1: b_{l+1} = Ns-th smallest q (Ns = p0 N); the Ns smallest samples
  seed chains of N / Ns states; each chain step is a pCN move of the z block (step s_z, accepted iff q <= b) followed by
  a pCN move of the (u_X, u_Y) block (step s_u, accepted iff q <= b; the coupling C is cached, so this move costs one
  SVD). Each block move is reversible with respect to the standard normal prior, so the product kernel leaves the
  prior conditioned on {q <= b} invariant (Metropolis-within-Gibbs). s_z and s_u are adapted separately on their own
  acceptance rates (band [0.3, 0.5], factor exp(log(acc / 0.4) / sqrt(k))); at a new level s_z is multiplied by
  (b_{l+1} / b_l)^s_gamma (the z-width of {q <= b} scales with b when the geometry dominates), s_u is carried over.
  Stop when b_{l+1} <= q_min = sqrt(gamma_th / snr_max) ("snr_max"), when P_{l+1} <= p_slack p_min ("p_min"), when
  no sample moved below the threshold ("stalled") or after max_levels.
  CDF on the SNR grid: P(loss | snr) = P_l x fraction of level-l samples with q <= sqrt(gamma_th / snr) for the
  deepest level whose conditioning threshold exceeds sqrt(gamma_th / snr).
R independent repetitions give the standard errors of P(loss | snr) and of the local slopes.

usage:
  python3 subset_loss.py --cfgs T8R11 --N 1000 --R 2 --chunk 2048 --out <prefix>       (smoke test)
  [LAW=<wo json>] python3 subset_loss.py --N 20000 --R 10 --seed <s> --out <prefix>   (full run, one law)
  python3 subset_loss.py --analyze --out <prefix>                                     (analysis only)
Outputs: <prefix>.npz (per key cfg|set: cdf, cnt, lev of shape (R, n_grid); grid snr_dB), <prefix>.json (settings,
per-run level records, timing), <prefix>_summary.json (P vs SNR with SE, local slopes with SE, SNR at target P,
validation against E1-2 importance sampling and E1-1 direct Monte Carlo for the GG law).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from scipy import special, stats

import gpu_channel as gc
from subset_sim import Geometry, merge, type_blocks, ols_slope, log
from e1_mc import SETS as E1_SETS

DT = torch.float64
SETS_DEFAULT = ("(-1,+1)", "Q rep")
CFGS_DEFAULT = ("T8R8", "T8R9", "T8R10", "T8R11", "T6R8", "T6R11")
ACC_LO, ACC_HI, ACC_TARGET = 0.3, 0.5, 0.4
P_TARGETS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
# E4-2 (preregistration_E4.md): XI2 > 0 adds a pointing factor H common to all modes, P(H < h) = h^XI2 on (0, 1]
# (Rayleigh radial displacement, H = exp(-2 r^2 / w_eq^2), XI2 = w_eq^2 / (4 sigma_s^2)), drawn as H = Phi(u_P)^(1/XI2)
# from one more standard-normal coordinate u_P; it multiplies X. XI2 unset or 0: the E2-12 model, unchanged.
XI2 = float(os.environ.get("XI2", "0"))
NU = 9 + (1 if XI2 > 0 else 0)                   # u_X and u_Y (8 modes of TX8) [and u_P]
N_BISECT = 64
RES = os.path.expanduser("~/jsac_paper1/results")
E1_ANALYSIS = os.path.join(RES, "analysis_e1.json")
E1_MC = os.path.join(RES, "e1_mc_s2.5.npz")
MC_OFFS = (0.0, -5.0, -10.0, -15.0)


def snr_grid(db_max):
    """SNR grid in dB (ascending): 0.25 dB steps from 0 to db_max, plus snr0(M) + E1-1 offsets (M = 6, 8), so that
    every E1-1 point and every E1-2 point (multiples of 2.5 dB and snr0(M) + offsets) lies on the grid."""
    base = np.round(np.arange(0.0, db_max + 1e-9, 0.25), 6)
    extra = [10 * math.log10(gc.snr0(M)) + o for M in (6, 8) for o in MC_OFFS]
    return np.unique(np.concatenate((base, extra)))


class GammaQuantile:
    """u -> F^{-1}(Phi(u)) for Gamma(a, 1/a) (mean 1), cubic Hermite interpolation of log x on a uniform u grid."""

    def __init__(self, a, device, lo=-14.0, hi=10.0, h=0.005):
        n = int(round((hi - lo) / h)) + 1
        u = np.linspace(lo, hi, n)
        x = self.exact(a, u)
        dlog = np.exp(stats.norm.logpdf(u) - stats.gamma.logpdf(x, a, scale=1.0 / a)) / x
        self.a, self.lo, self.hi, self.h, self.n = a, lo, hi, (hi - lo) / (n - 1), n
        self.y = torch.tensor(np.log(x), dtype=DT, device=device)
        self.d = torch.tensor(dlog * self.h, dtype=DT, device=device)

    @staticmethod
    def exact(a, u):
        u = np.asarray(u, dtype=float)
        lower = special.gammaincinv(a, stats.norm.cdf(np.minimum(u, 0.0)))
        upper = special.gammainccinv(a, stats.norm.sf(np.maximum(u, 0.0)))
        return np.where(u <= 0, lower, upper) / a

    def __call__(self, u):
        t = (u.clamp(self.lo, self.hi) - self.lo) / self.h
        i = t.floor().clamp(max=self.n - 2)
        t = t - i
        i = i.long()
        t2 = t * t
        t3 = t2 * t
        y = ((2 * t3 - 3 * t2 + 1) * self.y[i] + (t3 - 2 * t2 + t) * self.d[i]
             + (-2 * t3 + 3 * t2) * self.y[i + 1] + (t3 - t2) * self.d[i + 1])
        return torch.exp(y)

    def max_rel_err(self, n=200000, seed=5):
        rng = np.random.default_rng(seed)
        u = np.concatenate((rng.uniform(self.lo, self.hi, n), rng.standard_normal(n)))
        got = self(torch.tensor(u, dtype=DT, device=self.y.device)).cpu().numpy()
        ref = self.exact(self.a, u)
        return float(np.max(np.abs(got / ref - 1)))


def sinr_mmse_qr(G, snr):
    """Unbiased MMSE SINR (as gpu_channel.sinr_mmse) without forming the Gram matrix: R factor of [G; I / sqrt(snr)],
    [(G^T G + I / snr)^{-1}]_nn = squared norm of row n of R^{-1}. snr: (B,) tensor."""
    B, Nr, M = G.shape
    I = torch.eye(M, dtype=G.dtype, device=G.device)
    A = torch.cat((G, I.expand(B, M, M) / torch.sqrt(snr)[:, None, None]), 1)
    R = torch.linalg.qr(A, mode="r")[1]
    Ri = torch.linalg.solve_triangular(R, I.expand(B, M, M), upper=True)
    d = (Ri * Ri).sum(2)
    return snr[:, None] / d - 1.0


class LossStat:
    """Limit-state function q(x) = sqrt(gamma_th / s*(x)) of one configuration."""

    def __init__(self, F, geo, qX, qY):
        self.geo, self.qX, self.qY = geo, qX, qY
        self.J = F.J
        self.D = F.J + NU
        self.gth = gc.GTH
        self.cols = torch.tensor(gc.cfg_index(geo.cfg)[1], device=geo.AZ.device)

    def gains(self, C, u):
        X = self.qX(u[:, 0])
        if XI2 > 0:
            X = X * torch.exp(torch.special.log_ndtr(u[:, 9]) / XI2)
        Y = self.qY(u[:, 1:9][:, self.cols])
        return C * (X[:, None] * Y)[:, None, :]

    def log_sstar(self, G, idx, k):
        """log s* of every sample: k-th largest over n in idx of the per-stream critical SNR (bisection in log snr)."""
        _, S, Vh = torch.linalg.svd(G, full_matrices=False)
        W = Vh.transpose(1, 2)[:, idx, :] ** 2                         # W[b, n, i] = V_ni^2
        s2 = (S * S).clamp(min=1e-300)[:, None, :]
        mf = (W * s2).sum(2)                                           # ||g_n||^2
        zfi = (W / s2).sum(2)                                          # 1 / delta_n^2(G)
        lg = math.log(self.gth)
        lo = lg - torch.log(mf)
        hi = lg + torch.log(zfi)
        hi = torch.maximum(hi, lo)
        target = 1.0 / (1.0 + self.gth)
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            Dn = (W / (1.0 + torch.exp(mid)[:, :, None] * s2)).sum(2)
            up = Dn > target                                           # gamma_n(e^mid) < gamma_th: root above mid
            lo = torch.where(up, mid, lo)
            hi = torch.where(up, hi, mid)
        t = 0.5 * (lo + hi)                                            # (B, |R|)
        return torch.kthvalue(t, len(idx) - k + 1, dim=1).values      # k-th largest

    def q(self, C, u, idx, k):
        t = self.log_sstar(self.gains(C, u), idx, k)
        v = math.sqrt(self.gth) * torch.exp(-0.5 * t)
        bad = ~torch.isfinite(v)
        nbad = int(bad.sum())
        if nbad:
            v = torch.where(bad, torch.full_like(v, float("inf")), v)
        return v, nbad

    def evaluate(self, x, idx, k, C=None):
        if C is None:
            C = self.geo.coupling(x[:, :self.J])
        v, nbad = self.q(C, x[:, self.J:], idx, k)
        return v, C, nbad


def set_info(geo, sname):
    modes, k = E1_SETS[sname]
    return [geo.tx.index(m) for m in modes], k


def ref_check(st, x, sname, rel=1e-6):
    """At snr = s*(x): k-th smallest MMSE SINR / gamma_th - 1 by the Gram-free QR formula and by gpu_channel.sinr_mmse;
    loss indicator (QR formula) at s* (1 - rel) and s* (1 + rel)."""
    idx, k = set_info(st.geo, sname)
    C = st.geo.coupling(x[:, :st.J])
    G = st.gains(C, x[:, st.J:])
    t = st.log_sstar(G, idx, k)
    snr = torch.exp(t)
    out = {"n": int(x.shape[0]), "log10_snr_star_max": float(t.max() / math.log(10)),
           "log10_snr_star_min": float(t.min() / math.log(10))}
    kth = lambda g: torch.kthvalue(g[:, idx], k, dim=1).values
    gq = kth(sinr_mmse_qr(G, snr)) / st.gth - 1
    gg = kth(sinr_mmse_batch(G, snr)) / st.gth - 1
    out["qr_maxrel"] = float(gq.abs().max())
    out["qr_medrel"] = float(gq.abs().median())
    out["gram_maxrel"] = float(torch.nan_to_num(gg.abs(), nan=float("inf")).max())
    lo = kth(sinr_mmse_qr(G, snr * (1 - rel))) < st.gth                # must be a loss
    hi = kth(sinr_mmse_qr(G, snr * (1 + rel))) < st.gth                # must not be a loss
    out[f"mismatch_at_rel_{rel:g}"] = int((~lo).sum() + hi.sum())
    return out


def sinr_mmse_batch(G, snr):
    """gpu_channel.sinr_mmse with a per-sample SNR (same arithmetic)."""
    M = G.shape[-1]
    A = G.transpose(-1, -2) @ G + torch.eye(M, dtype=G.dtype, device=G.device) / snr[:, None, None]
    d = torch.diagonal(torch.linalg.inv(A), dim1=-2, dim2=-1)
    return snr[:, None] / d - 1.0


def self_test(F, st, sets, gen, n=512, rel=1e-6):
    """Coupling vs Field.coupling + select; quantile tables vs scipy; loss indicator from s* vs gpu_channel.sinr_mmse
    (the reference arithmetic) at s* (1 -+ rel) on prior draws, all sets."""
    dev = st.geo.AZ.device
    x = torch.randn((n, st.D), generator=gen, dtype=DT, device=dev)
    ref = gc.select(F.coupling(x[:, :st.J]), st.geo.cfg)
    C = st.geo.coupling(x[:, :st.J])
    out = {"coupling_normwise": float((C - ref).abs().max() / ref.abs().max()),
           "qX_maxrel": st.qX.max_rel_err(), "qY_maxrel": st.qY.max_rel_err()}
    G = st.gains(C, x[:, st.J:])
    for s in sets:
        idx, k = set_info(st.geo, s)
        t = st.log_sstar(G, idx, k)
        snr = torch.exp(t)
        kth = lambda g: torch.kthvalue(g[:, idx], k, dim=1).values
        lo = kth(sinr_mmse_batch(G, snr * (1 - rel))) < st.gth
        hi = kth(sinr_mmse_batch(G, snr * (1 + rel))) < st.gth
        out[s] = {"mismatch": int((~lo).sum() + hi.sum()),
                  "kth_gamma_at_sstar_maxrel": float((kth(sinr_mmse_batch(G, snr)) / st.gth - 1).abs().max()),
                  "snr_star_dB_median": float(10 * torch.log10(snr).median())}
    return out


def draw_step(st, blocks, sinfo, Zc, Gc, Cc, chunk, gen):
    """Level 0: fresh N(0, I) draws of x for all runs."""
    nA, Ns, D = Zc.shape
    Zf, Gf, Cf = Zc.view(nA * Ns, D), Gc.view(-1), Cc.view(nA * Ns, *Cc.shape[2:])
    nbad = 0
    for fs, _, r0, r1 in blocks:
        idx, k = sinfo[fs]
        for a in range(r0 * Ns, r1 * Ns, chunk):
            b = min(a + chunk, r1 * Ns)
            Zf[a:b] = torch.randn((b - a, D), generator=gen, dtype=DT, device=Zc.device)
            Gf[a:b], Cf[a:b], nb = st.evaluate(Zf[a:b], idx, k)
            nbad += nb
    return nbad


def pcn_block(st, blocks, sinfo, Zc, Gc, Cc, thr, s, block, chunk, gen):
    """pCN move of one block ('z' or 'u') of every chain, accepted iff q(x') <= thr of its run."""
    nA, Ns, D = Zc.shape
    J = st.J
    sl = slice(0, J) if block == "z" else slice(J, D)
    w = J if block == "z" else NU
    Zf, Gf, Cf = Zc.view(nA * Ns, D), Gc.view(-1), Cc.view(nA * Ns, *Cc.shape[2:])
    srow = s.repeat_interleave(Ns)
    crow = torch.sqrt(1.0 - srow * srow)
    trow = thr.repeat_interleave(Ns)
    acc = torch.zeros(nA * Ns, dtype=torch.bool, device=Zc.device)
    nbad = 0
    for fs, _, r0, r1 in blocks:
        idx, k = sinfo[fs]
        for a in range(r0 * Ns, r1 * Ns, chunk):
            b = min(a + chunk, r1 * Ns)
            W = torch.randn((b - a, w), generator=gen, dtype=DT, device=Zc.device)
            Xp = Zf[a:b].clone()
            Xp[:, sl] = crow[a:b, None] * Xp[:, sl] + srow[a:b, None] * W
            gp, Cp, nb = st.evaluate(Xp, idx, k, C=None if block == "z" else Cf[a:b])
            nbad += nb
            ok = gp <= trow[a:b]
            Zf[a:b] = torch.where(ok[:, None], Xp, Zf[a:b])
            Gf[a:b] = torch.where(ok, gp, Gf[a:b])
            if block == "z":
                Cf[a:b] = torch.where(ok[:, None, None], Cp, Cf[a:b])
            acc[a:b] = ok
    return acc.view(nA, Ns), nbad


def couple_all(st, Zc, chunk):
    nA, Ns, D = Zc.shape
    Zf = Zc.view(nA * Ns, D)
    out = torch.empty((nA * Ns, st.geo.Nr, st.geo.M), dtype=DT, device=Zc.device)
    for a in range(0, nA * Ns, chunk):
        b = min(a + chunk, nA * Ns)
        out[a:b] = st.geo.coupling(Zf[a:b, :st.J])
    return out.view(nA, Ns, st.geo.Nr, st.geo.M)


def adapt(s, rate, k, a):
    off = (rate < ACC_LO) | (rate > ACC_HI)
    f = torch.log(rate.clamp(min=0.02) / ACC_TARGET).clamp(-2.3, 1.0) / math.sqrt(k)
    return torch.where(off, s * torch.exp(f), s).clamp(a.s_min, 1.0)


def run_group(st, runs, sinfo, qgrid, a, gen):
    """Subset simulation of all runs (set, 'loss', rep) of one configuration, level by level in lockstep."""
    N, p0 = a.N, a.p0
    Ns = int(round(p0 * N))
    Lc = N // Ns
    assert Ns * Lc == N, "N must be a multiple of 1/p0"
    D, J, dev = st.D, st.J, st.geo.AZ.device
    Nr, M = st.geo.Nr, st.geo.M
    q_t = torch.tensor(qgrid, dtype=DT, device=dev)
    q_min = math.sqrt(st.gth / 10 ** (a.db_max / 10))
    nj = min(64, Ns)
    rec = [{"b": [], "b_next": [], "n_below": [], "logP": [0.0], "acc_z": [], "acc_u": [], "s_z": [], "s_u": [],
            "cnt": [], "evals": 0, "ancestors": [], "jump_z": [], "jump_u": [], "moved": [], "stop": None}
           for _ in runs]
    info = {"nonfinite_by_level": [], "seconds_by_level": []}
    act = list(range(len(runs)))
    sz = torch.full((len(runs),), a.s0, dtype=DT, device=dev)
    su = torch.full((len(runs),), a.s0_u, dtype=DT, device=dev)
    thr = torch.full((len(runs),), float("inf"), dtype=DT, device=dev)
    Zb = Gb = Ab = None
    level, t0 = 0, time.time()
    while act:
        nA = len(act)
        blocks = type_blocks([runs[i] for i in act])
        Gall = torch.empty((nA, N), dtype=DT, device=dev)
        accz_steps, accu_steps, sz_steps, su_steps, nbad = [], [], [], [], 0
        jz = ju = moved = None
        if level == 0:
            Zc = torch.empty((nA, Ns, D), dtype=DT, device=dev)
            Gc = torch.empty((nA, Ns), dtype=DT, device=dev)
            Cc = torch.empty((nA, Ns, Nr, M), dtype=DT, device=dev)
            for k in range(Lc):
                nbad += draw_step(st, blocks, sinfo, Zc, Gc, Cc, a.chunk, gen)
                Ac = (k * Ns + torch.arange(Ns, device=dev)).expand(nA, -1).contiguous()
                Gall[:, k * Ns:(k + 1) * Ns] = Gc
                if k == 0:
                    Zb, Gb, Ab = Zc.clone(), Gc.clone(), Ac
                else:
                    merge(Zb, Gb, Ab, Zc, Gc, Ac)
        else:
            Zc, Gc, Ac = Zb.clone(), Gb.clone(), Ab.clone()
            Cc = couple_all(st, Zc, a.chunk)
            X0 = Zc[:, :nj].clone()
            mv = torch.zeros((nA, Ns), dtype=torch.bool, device=dev)
            Gall[:, :Ns] = Gc
            for k in range(1, Lc):
                sz_steps.append(sz.clone())
                su_steps.append(su.clone())
                acz, nb = pcn_block(st, blocks, sinfo, Zc, Gc, Cc, thr, sz, "z", a.chunk, gen)
                nbad += nb
                acu, nb = pcn_block(st, blocks, sinfo, Zc, Gc, Cc, thr, su, "u", a.chunk, gen)
                nbad += nb
                mv |= acz | acu
                Gall[:, k * Ns:(k + 1) * Ns] = Gc
                merge(Zb, Gb, Ab, Zc, Gc, Ac)
                rz, ru = acz.to(DT).mean(1), acu.to(DT).mean(1)
                accz_steps.append(rz)
                accu_steps.append(ru)
                sz = adapt(sz, rz, k, a)
                su = adapt(su, ru, k, a)
            jz = torch.linalg.vector_norm(Zc[:, :nj, :J] - X0[:, :, :J], dim=2).mean(1).cpu().numpy()
            ju = torch.linalg.vector_norm(Zc[:, :nj, J:] - X0[:, :, J:], dim=2).mean(1).cpu().numpy()
            moved = mv.to(DT).mean(1).cpu().numpy()
            del X0, mv
        del Zc, Gc, Ac, Cc
        b_next = Gb.max(1).values
        n_below = (Gall <= b_next[:, None]).sum(1)
        cnt = torch.searchsorted(torch.sort(Gall, 1).values, q_t.expand(nA, -1).contiguous(), right=True)
        sa = torch.sort(Ab, 1).values
        anc = (1 + (sa[:, 1:] != sa[:, :-1]).sum(1)).cpu().numpy()
        b_next_c, n_below_c, cnt_c = b_next.cpu().numpy(), n_below.cpu().numpy(), cnt.cpu().numpy()
        thr_c = thr.cpu().numpy()
        accz_c = torch.stack(accz_steps, 1).cpu().numpy() if accz_steps else None
        accu_c = torch.stack(accu_steps, 1).cpu().numpy() if accu_steps else None
        sz_c = torch.stack(sz_steps, 1).cpu().numpy() if sz_steps else None
        su_c = torch.stack(su_steps, 1).cpu().numpy() if su_steps else None
        keep = []
        for i, o in enumerate(act):
            r = rec[o]
            r["b"].append(None if level == 0 else float(thr_c[i]))
            r["b_next"].append(float(b_next_c[i]))
            r["n_below"].append(int(n_below_c[i]))
            r["cnt"].append(cnt_c[i])
            r["acc_z"].append(None if accz_c is None else accz_c[i].tolist())
            r["acc_u"].append(None if accu_c is None else accu_c[i].tolist())
            r["s_z"].append(None if sz_c is None else sz_c[i].tolist())
            r["s_u"].append(None if su_c is None else su_c[i].tolist())
            r["ancestors"].append(int(anc[i]))
            r["jump_z"].append(None if jz is None else float(jz[i]))
            r["jump_u"].append(None if ju is None else float(ju[i]))
            r["moved"].append(None if moved is None else float(moved[i]))
            r["evals"] += N if level == 0 else 2 * (N - Ns)
            logP_next = r["logP"][-1] + math.log(n_below_c[i] / N)
            if b_next_c[i] <= q_min:
                r["stop"] = "snr_max"
            elif logP_next <= math.log(a.p_slack * a.p_min) + 1e-9:
                r["stop"] = "p_min"
            elif level >= 1 and b_next_c[i] >= thr_c[i]:
                r["stop"] = "stalled"
            elif level + 1 >= a.max_levels:
                r["stop"] = "max_levels"
            if r["stop"] is None:
                r["logP"].append(logP_next)
                keep.append(i)
            else:
                r["logP_end"] = logP_next
                r["ref_check"] = ref_check(st, Zb[i, :min(Ns, a.check_n)], runs[o][0])
        info["nonfinite_by_level"].append(nbad)
        info["seconds_by_level"].append(time.time() - t0)
        snr_b = 10 * np.log10(st.gth / np.maximum(b_next_c, 1e-300) ** 2)
        rate_txt = "" if accz_c is None else (
            f" acc z {np.mean(accz_c):.2f} [{np.min(accz_c.mean(1)):.2f},{np.max(accz_c.mean(1)):.2f}]"
            f" u {np.mean(accu_c):.2f} moved {np.mean(moved):.2f} jump z {np.median(jz):.2g} u {np.median(ju):.2g}")
        log(f"{st.geo.cfg} level {level}: runs {nA}, b_next as SNR dB median {np.median(snr_b):.1f} "
            f"[{snr_b.min():.1f},{snr_b.max():.1f}]{rate_txt} s_z [{float(sz.min()):.2g},{float(sz.max()):.2g}]"
            f" s_u [{float(su.min()):.2g},{float(su.max()):.2g}] ancestors [{anc.min()},{anc.max()}]"
            f" nonfinite {nbad} {time.time() - t0:.1f}s")
        if keep:
            kt = torch.tensor(keep, device=dev)
            Zb, Gb, Ab = Zb[kt].contiguous(), Gb[kt].contiguous(), Ab[kt].contiguous()
            if level >= 1:
                sz = (sz[kt] * (b_next[kt] / thr[kt]) ** a.s_gamma).clamp(a.s_min, 1.0)
            else:
                sz = sz[kt]
            su = su[kt]
            thr = b_next[kt]
        act = [act[i] for i in keep]
        del Gall
        level += 1
    return rec, info


def compose(r, N, qgrid):
    """P(q <= qgrid) from the level records of one run (subset_sim.compose on an arbitrary ascending grid)."""
    b = np.array(r["b"][1:], dtype=float)
    lev = (b[None, :] > qgrid[:, None]).sum(1) if b.size else np.zeros(qgrid.size, int)
    cnt_l = np.stack(r["cnt"])
    logP = np.array(r["logP"])
    cnt = cnt_l[lev, np.arange(qgrid.size)]
    return np.exp(logP[lev]) * cnt / N, cnt, lev


def save(path, snr_db, results, meta):
    arrays = {"snr_dB": snr_db}
    for key, lst in results.items():
        arrays[key + "|cdf"] = np.stack([x[0] for x in lst])
        arrays[key + "|cnt"] = np.stack([x[1] for x in lst]).astype(np.int64)
        arrays[key + "|lev"] = np.stack([x[2] for x in lst]).astype(np.int16)
    np.savez_compressed(path + ".npz", **arrays)
    with open(path + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)


def run(a):
    t_start = time.time()
    F = gc.Field(a.s2)
    AZ = F.A @ F.Z
    qX, qY = GammaQuantile(F.alpha, gc.DEV), GammaQuantile(F.beta, gc.DEV)
    gen = torch.Generator(device=gc.DEV)
    snr_db_asc = snr_grid(a.db_max)
    snr_db = snr_db_asc[::-1].copy()                           # q grid ascending <=> SNR descending
    qgrid = np.sqrt(gc.GTH / 10 ** (snr_db / 10))
    meta = {"experiment": "E2-12 subset simulation of the MMSE joint-loss probability", "s2": a.s2, "law": F.law,
            "alpha": F.alpha, "beta": F.beta, "xi2": XI2, "eta": None if F.eta is None else F.eta.cpu().tolist(),
            "gamma_th": gc.GTH, "N": a.N, "p0": a.p0, "R": a.R, "db_max": a.db_max, "p_min": a.p_min,
            "p_slack": a.p_slack, "max_levels": a.max_levels, "s0": a.s0, "s0_u": a.s0_u, "s_min": a.s_min,
            "s_gamma": a.s_gamma, "seed": a.seed, "chunk": a.chunk, "acc_band": [ACC_LO, ACC_HI],
            "acc_target": ACC_TARGET, "n_bisect": N_BISECT, "sets": {s: [list(E1_SETS[s][0]), E1_SETS[s][1]]
                                                                      for s in a.sets},
            "snr0_dB": {str(M): 10 * math.log10(gc.snr0(M)) for M in (6, 8)},
            "torch": torch.__version__, "device": str(gc.DEV), "groups": {}, "runs": {}}
    results = {}
    for cfg in a.cfgs:
        tx = gc.rm.CFG[cfg][0]
        sets = [s for s in a.sets if all(m in tx for m in E1_SETS[s][0])]
        if not sets:
            continue
        geo = Geometry(F, AZ, cfg)
        st = LossStat(F, geo, qX, qY)
        sinfo = {s: set_info(geo, s) for s in sets}
        gen.manual_seed(a.seed * 1000003 + list(gc.rm.CFG).index(cfg))
        tst = self_test(F, st, sets, gen)
        log(f"{cfg} self-test: {tst}")
        if tst["coupling_normwise"] > 1e-9 or max(tst["qX_maxrel"], tst["qY_maxrel"]) > 1e-8:
            raise RuntimeError(f"self-test failed: {tst}")
        runs = [(s, "loss", rep) for s in sets for rep in range(a.R)]
        if gc.DEV.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rec, info = run_group(st, runs, sinfo, qgrid, a, gen)
        if gc.DEV.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        evals = sum(r["evals"] for r in rec)
        meta["groups"][cfg] = {"runs": len(runs), "seconds": dt, "evals": evals, "evals_per_s": evals / dt,
                               "self_test": tst, "nonfinite_by_level": info["nonfinite_by_level"],
                               "seconds_by_level": info["seconds_by_level"],
                               "peak_mem_GB": (torch.cuda.max_memory_allocated() / 1e9) if gc.DEV.type == "cuda" else None}
        log(f"{cfg}: {len(runs)} runs, {evals} evaluations in {dt:.1f}s ({evals / dt:.0f}/s)")
        for (s, _, rep), r in zip(runs, rec):
            key = f"{cfg}|{s}"
            results.setdefault(key, []).append(compose(r, a.N, qgrid))
            meta["runs"].setdefault(key, []).append(
                {"rep": rep, "levels": len(r["b"]), "stop": r["stop"], "evals": r["evals"], "b": r["b"],
                 "b_next": r["b_next"], "n_below": r["n_below"], "logP": r["logP"], "logP_end": r.get("logP_end"),
                 "acc_z_mean": [None if x is None else float(np.mean(x)) for x in r["acc_z"]],
                 "acc_u_mean": [None if x is None else float(np.mean(x)) for x in r["acc_u"]],
                 "acc_z": r["acc_z"], "acc_u": r["acc_u"], "s_z": r["s_z"], "s_u": r["s_u"],
                 "ancestors": r["ancestors"], "jump_z": r["jump_z"], "jump_u": r["jump_u"], "moved": r["moved"],
                 "ref_check": r.get("ref_check")})
        meta["runtime_s"] = time.time() - t_start
        save(a.out, snr_db, results, meta)
    meta["runtime_s"] = time.time() - t_start
    save(a.out, snr_db, results, meta)
    log(f"done in {meta['runtime_s']:.1f}s")


# ----------------------------------------------------------------------------------------------------------- analysis
def load_refs(law):
    """E1-2 IS points {(cfg, set): [(snr_dB, P, SE)]} and E1-1 MC points (chunk SEs), GG law only."""
    if law != "gg":
        return {}, {}, None
    is_pts, mc_pts, src = {}, {}, {}
    if os.path.exists(E1_ANALYSIS):
        d = json.load(open(E1_ANALYSIS))
        for key, v in d.get("e1_is", {}).get("2.5", {}).get("points", {}).items():
            cfg, snr, s = key.split("|")
            if v.get("mmse") is not None and v.get("cv_mmse") is not None:
                is_pts.setdefault((cfg, s), []).append((float(snr), float(v["mmse"]), float(v["cv_mmse"]) * v["mmse"]))
        src["is"] = E1_ANALYSIS
    if os.path.exists(E1_MC):
        mc = np.load(E1_MC)
        mj = json.load(open(E1_MC.replace(".npz", ".json")))
        n_scr = mj["screens_per_chunk"] * mj["draws_per_screen"]
        for cfg in mj["cfgs"]:
            M = len(gc.rm.CFG[cfg][0])
            for off in mj["offs_dB"]:
                for s in E1_SETS:
                    k = f"{cfg}|{off}|{s}|mmse"
                    if k not in mc.files:
                        continue
                    c = mc[k].astype(float)                 # loss counts per chunk (i.i.d. chunks)
                    p = c.sum() / (c.size * n_scr)
                    se = (c / n_scr).std(ddof=1) / math.sqrt(c.size)
                    mc_pts.setdefault((cfg, s), []).append(
                        (10 * math.log10(gc.snr0(M)) + off, p, se, int(c.sum()), off))
        src["mc"] = E1_MC
    return is_pts, mc_pts, src


def analyze(prefix, win_db=5.0, res_frac=0.1, min_mc=30, targets=P_TARGETS):
    d = np.load(prefix + ".npz")
    meta = json.load(open(prefix + ".json"))
    N, p0 = meta["N"], meta["p0"]
    order = np.argsort(d["snr_dB"])
    snr_db = d["snr_dB"][order]
    x = snr_db / 10.0                                       # log10 snr
    res_min = max(1, int(round(res_frac * p0 * N)))
    is_pts, mc_pts, src = load_refs(meta.get("law", "gg"))
    out = {"settings": {"N": N, "p0": p0, "R": meta["R"], "law": meta.get("law"), "window_dB": win_db,
                        "resolved_min_count": res_min, "mc_min_events": min_mc, "refs": src,
                        "slope": "-d log10 P / d log10 snr, OLS over the window [snr_i - window, snr_i], snr_i = "
                                 "largest grid SNR with resolved mean P >= target"}, "keys": {}}
    for key in sorted(k[:-4] for k in d.files if k.endswith("|cdf")):
        cfg, s = key.split("|")
        M = len(gc.rm.CFG[cfg][0])
        cdf, cnt, lev = d[key + "|cdf"][:, order], d[key + "|cnt"][:, order], d[key + "|lev"][:, order]
        R = cdf.shape[0]
        mean = cdf.mean(0)
        se = cdf.std(0, ddof=1) / math.sqrt(R) if R > 1 else np.full(mean.size, np.nan)
        res = (cnt >= res_min).all(0) & (cdf > 0).all(0) & ~((lev == 0) & ((N - cnt) < res_min)).any(0)
        runs = meta["runs"][key]
        k_out = {"stop": [r["stop"] for r in runs], "levels": [r["levels"] for r in runs],
                 "P_end": [math.exp(r["logP_end"]) for r in runs if r["logP_end"] is not None],
                 "ref_check_qr_maxrel": max((r["ref_check"]["qr_maxrel"] for r in runs if r["ref_check"]), default=None),
                 "ref_check_gram_maxrel": max((r["ref_check"]["gram_maxrel"] for r in runs if r["ref_check"]),
                                              default=None),
                 "ref_check_mismatch": sum(v for r in runs if r["ref_check"] for kk, v in r["ref_check"].items()
                                           if kk.startswith("mismatch")),
                 "ref_check_log10_snr_star_max": max((r["ref_check"]["log10_snr_star_max"] for r in runs
                                                      if r["ref_check"]), default=None)}
        for f in ("acc_z_mean", "acc_u_mean", "ancestors", "moved"):
            L = max(len(r[f]) for r in runs)
            k_out[f + "_by_level"] = [None if not (v := [r[f][l] for r in runs if l < len(r[f]) and r[f][l] is not None])
                                      else float(np.mean(v)) for l in range(L)]
        ok = np.where(res)[0]
        k_out["snr_dB_resolved_max"] = float(snr_db[ok[-1]]) if ok.size else None
        k_out["P_resolved_min"] = float(mean[ok[-1]]) if ok.size else None
        slopes, at_p = {}, {}
        for pt in targets:
            cand = np.where(res & (mean >= pt))[0]
            if not cand.size:
                continue
            i1 = int(cand[-1])
            i0 = int(np.searchsorted(snr_db, snr_db[i1] - win_db - 1e-9))
            if i1 - i0 < 2 or not res[i0:i1 + 1].all():
                continue
            sl = -ols_slope(x[i0:i1 + 1], np.log10(cdf[:, i0:i1 + 1]))
            slopes[f"{pt:.0e}"] = {"snr_dB": float(snr_db[i1]), "P": float(mean[i1]), "slope": float(sl.mean()),
                                   "se": float(sl.std(ddof=1) / math.sqrt(R)) if R > 1 else None,
                                   "reps": [float(v) for v in sl]}
            # SNR at which the mean curve crosses pt (log-linear interpolation between resolved neighbours)
            if i1 + 1 < snr_db.size and res[i1 + 1] and mean[i1 + 1] < pt:
                y0, y1 = math.log10(mean[i1]), math.log10(mean[i1 + 1])
                at_p[f"{pt:.0e}"] = float(snr_db[i1] + (math.log10(pt) - y0) / (y1 - y0) * (snr_db[i1 + 1] - snr_db[i1]))
        k_out["slopes"] = slopes
        k_out["snr_dB_at_P"] = at_p
        if ok.size:
            i1 = int(ok[-1])
            i0 = int(np.searchsorted(snr_db, snr_db[i1] - win_db - 1e-9))
            if i1 - i0 >= 2 and res[i0:i1 + 1].all():
                sl = -ols_slope(x[i0:i1 + 1], np.log10(cdf[:, i0:i1 + 1]))
                k_out["slope_at_smallest_P"] = {"snr_dB": float(snr_db[i1]), "P": float(mean[i1]),
                                                "slope": float(sl.mean()),
                                                "se": float(sl.std(ddof=1) / math.sqrt(R)) if R > 1 else None}
        # validation (GG): z = (SuS - ref) / sqrt(SE_SuS^2 + SE_ref^2) at grid points within 1e-3 dB of the reference
        val = {}
        for name, pts in (("is", is_pts.get((cfg, s), [])), ("mc", mc_pts.get((cfg, s), []))):
            rows = []
            for pt in pts:
                sdb, p, sep = pt[0], pt[1], pt[2]
                j = int(np.argmin(np.abs(snr_db - sdb)))
                if abs(snr_db[j] - sdb) > 1e-3 or not res[j] or p <= 0:
                    continue
                if name == "mc" and pt[3] < min_mc:
                    continue
                z = (mean[j] - p) / math.sqrt(se[j] ** 2 + sep ** 2)
                rows.append({"snr_dB": sdb, "ref": p, "ref_se": sep, "sus": float(mean[j]), "sus_se": float(se[j]),
                             "ratio": float(mean[j] / p), "z": float(z)})
            if rows:
                zs = np.array([r["z"] for r in rows])
                val[name] = {"points": len(rows), "within_2se": int((np.abs(zs) <= 2).sum()),
                             "max_abs_z": float(np.abs(zs).max()), "rows": rows}
        k_out["validation"] = val
        k_out["snr_dB"] = [float(v) for v in snr_db]
        k_out["offset_dB"] = [float(v - 10 * math.log10(gc.snr0(M))) for v in snr_db]
        k_out["P_mean"] = [float(v) for v in mean]
        k_out["P_se"] = [float(v) for v in se]
        k_out["resolved"] = [bool(v) for v in res]
        out["keys"][key] = k_out
    with open(prefix + "_summary.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{'key':18s} {'stop':10s} {'lev':>3s} {'P_min res':>9s} {'at dB':>6s} {'slope@smallest P':>18s} "
          f"{'dB@1e-12':>8s} {'IS (pts,<=2SE,max|z|)':>22s} {'MC (pts,<=2SE,max|z|)':>22s}")
    for key, v in out["keys"].items():
        sp = v.get("slope_at_smallest_P")
        sl = "-" if sp is None else (f"{sp['slope']:.3f}+-{sp['se']:.3f}" if sp["se"] is not None else f"{sp['slope']:.3f}")
        vt = {n: ("-" if n not in v["validation"] else
                  f"{v['validation'][n]['points']}, {v['validation'][n]['within_2se']}, "
                  f"{v['validation'][n]['max_abs_z']:.2f}") for n in ("is", "mc")}
        pr = v["P_resolved_min"]
        print(f"{key:18s} {','.join(sorted(set(v['stop']))):10s} {max(v['levels']):3d} "
              f"{(pr if pr is not None else float('nan')):9.2e} {(v['snr_dB_resolved_max'] or float('nan')):6.1f} "
              f"{sl:>18s} {v['snr_dB_at_P'].get('1e-12', float('nan')):8.1f} {vt['is']:>22s} {vt['mc']:>22s}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--cfgs", nargs="+", default=list(CFGS_DEFAULT))
    ap.add_argument("--sets", nargs="+", default=list(SETS_DEFAULT))
    ap.add_argument("--N", type=int, default=20000, help="samples per level")
    ap.add_argument("--R", type=int, default=10, help="independent repetitions")
    ap.add_argument("--p0", type=float, default=0.1)
    ap.add_argument("--db_max", type=float, default=330.0, help="largest SNR of the grid (dB); stop when b <= "
                                                                 "sqrt(gamma_th / snr_max)")
    ap.add_argument("--p_min", type=float, default=1e-12)
    ap.add_argument("--p_slack", type=float, default=2.0)
    ap.add_argument("--max_levels", type=int, default=30)
    ap.add_argument("--s0", type=float, default=0.5, help="initial pCN step of the z block")
    ap.add_argument("--s0_u", type=float, default=0.5, help="initial pCN step of the (u_X, u_Y) block")
    ap.add_argument("--s_min", type=float, default=1e-14)
    ap.add_argument("--s_gamma", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--check_n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=12121)
    ap.add_argument("--out", default=os.path.join(RES, "e2", "e2_12_gg"))
    ap.add_argument("--win_db", type=float, default=5.0, help="slope window (dB of SNR)")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    for s in a.sets:
        if s not in E1_SETS:
            ap.error(f"unknown set {s}; known: {list(E1_SETS)}")
    if not a.analyze:
        run(a)
    analyze(a.out, a.win_db)


if __name__ == "__main__":
    main()
