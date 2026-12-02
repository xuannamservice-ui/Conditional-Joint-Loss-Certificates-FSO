"""Certified joint-loss bounds for the IM/DD OAM link (paper 1), GPU implementation in float64.

Notation follows main.tex: thresholds t_n = sqrt(gth / (snr theta_n^2 delta_n^2(C))); a ZF stream fails iff
X Y_n < t_n; the layer of an (|R|, r) MDS code is lost iff at least k = |R| - r + 1 modes of R fail.

Two-sided evaluation (Proposition 2): levels p_1 < ... < p_K of X, edges x_i = F_X^{-1}(p_i), masses
m_i = p_{i+1} - p_i (p_{K+1} = 1):  U = p_1 + sum_i m_i h(x_i),  L = sum_{i<K} m_i h(x_{i+1}).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats

DT = torch.float64


class Nodes:
    """Quantile nodes of X ~ Gamma(alpha, 1/alpha): 200 log-spaced levels in [p_min, 0.1] and 200 linear
    levels in [0.1, 1 - 1e-9] (399 unique)."""

    def __init__(self, alpha, n_tail=200, n_body=200, p_min=1e-14, device=None, levels=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if levels is None:
            p = np.unique(np.concatenate((np.logspace(math.log10(p_min), -1, n_tail),
                                          np.linspace(0.1, 1 - 1e-9, n_body))))
        else:
            p = np.asarray(levels, dtype=float)
        self.p = p
        self.x_np = stats.gamma.ppf(p, alpha, scale=1.0 / alpha)
        self.m_np = np.diff(np.concatenate((p, [1.0])))
        self.x = torch.tensor(self.x_np, dtype=DT, device=device)
        self.m = torch.tensor(self.m_np, dtype=DT, device=device)
        self.p1 = float(p[0])
        self.K = p.size
        self.alpha = alpha


def F_Y(y, beta):
    """CDF of Y ~ Gamma(beta, 1/beta) (regularized lower incomplete gamma), torch float64."""
    b = torch.full_like(y, beta)
    return torch.special.gammainc(b, beta * y)


def tail_at_least(P, k):
    """P(at least k of n independent Bernoulli(P[..., j]) are 1), by the Poisson-binomial recursion.
    P: (..., n) tensor; returns (...)."""
    n = P.shape[-1]
    if k <= 0:
        return torch.ones(P.shape[:-1], dtype=P.dtype, device=P.device)
    if k == n:
        return P.prod(-1)
    if k == 1:
        return 1.0 - (1.0 - P).prod(-1)
    f = torch.zeros(P.shape[:-1] + (n + 1,), dtype=P.dtype, device=P.device)
    f[..., 0] = 1.0
    for j in range(n):
        pj = P[..., j:j + 1]
        f = torch.cat((f[..., :1] * (1 - pj), f[..., 1:] * (1 - pj) + f[..., :-1] * pj), dim=-1)
    return f[..., k:].sum(-1)


def two_sided(hK, nodes):
    """hK: (..., K) values h(x_i) at the edges -> (U, L)."""
    U = nodes.p1 + (hK * nodes.m).sum(-1)
    L = (hK[..., 1:] * nodes.m[:-1]).sum(-1)
    return U, L


def zf_thresholds(d2, snr, theta=None, gth=None):
    """d2: (B, n) delta_n^2(C) of the modes concerned; theta: amplitude factors (n,) or None."""
    th2 = 1.0 if theta is None else torch.as_tensor(theta, dtype=DT, device=d2.device) ** 2
    with torch.no_grad():
        t = torch.sqrt(gth / (snr * th2 * torch.clamp(d2, min=1e-300)))
    return t


def zf_bound(t, k, nodes, beta, return_h=False):
    """ZF bound (Theorem 1) with two-sided evaluation. t: (B, n) thresholds; k = |R| - r + 1."""
    P = F_Y(t[:, None, :] / nodes.x[None, :, None], beta)          # (B, K, n)
    hK = tail_at_least(P, k)                                           # (B, K)
    U, L = two_sided(hK, nodes)
    return (U, L, hK) if return_h else (U, L)


def capped_thresholds(C, cols, snr, y_c, nodes, gth, theta=None):
    """Thresholds s_m(x_i) of Proposition 3 for the modes `cols`, shape (B, K, |cols|).
    q_m(x) = (1/[(I + lam C_t^T C_t)^{-1}]_mm - 1)/lam, lam = snr x^2 y_c^2, C_t = C diag(theta); computed in
    the M x M form. Where round-off gives q_m < theta_m^2 delta_m^2 (violating part (ii)) or a non-finite value,
    the ZF value is used (conservative)."""
    B, Nr, M = C.shape
    Ct = C if theta is None else C * torch.as_tensor(theta, dtype=DT, device=C.device)[None, None, :]
    G = Ct.transpose(1, 2) @ Ct                                                # (B, M, M)
    kz = 1.0 / torch.diagonal(torch.linalg.inv(G), dim1=1, dim2=2)[:, cols]     # theta^2 delta^2
    out = torch.empty((B, nodes.K, len(cols)), dtype=DT, device=C.device)
    I = torch.eye(M, dtype=DT, device=C.device)
    for i in range(nodes.K):
        x = float(nodes.x_np[i])
        lam = snr * x * x * y_c * y_c
        d = torch.diagonal(torch.linalg.inv(I + lam * G), dim1=1, dim2=2)[:, cols]
        q = (1.0 / d - 1.0) / lam
        q = torch.where(torch.isfinite(q) & (q >= kz), q, kz)
        out[:, i, :] = torch.sqrt(gth / (snr * x * x * q))
    return out


def capped_bound(C, cols, k, snr, y_c, nodes, beta, gth, M_all=None, theta=None):
    """Capped-interference bound (Proposition 3), two-sided; includes the tail term 1 - F_Y(y_c)^M."""
    S = capped_thresholds(C, cols, snr, y_c, nodes, gth, theta)                 # (B, K, n)
    P = F_Y(S, beta)
    hK = tail_at_least(P, k)
    U, L = two_sided(hK, nodes)
    M = C.shape[2] if M_all is None else M_all
    tail = 1.0 - float(stats.gamma.cdf(y_c, beta, scale=1.0 / beta)) ** M
    return U + tail, L, tail
