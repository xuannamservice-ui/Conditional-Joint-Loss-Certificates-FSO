"""Real-time certificate engine (paper 1, Sections IV-V): table lookups with directed rounding, no special
functions in the slot except Phi (erfc).

Conditional bound of Theorem 2 in Gaussian-copula coordinates. With u' = Phi^{-1}(F_X(X_{t-tau})),
X_t = F_X^{-1}(Phi(rho^tau u' + s W)), s = sqrt(1 - rho^{2 tau}), W ~ N(0, 1); the integrand is non-increasing in W,
so the quantile nodes w_i = Phi^{-1}(p_i) and masses m_i are FIXED and only the node positions shift:
    x_i = xi(rho^tau u' + s w_i),  xi(v) = F_X^{-1}(Phi(v)).
Per mode, with v'_n = Phi^{-1}(F_Y(Y_{n,t-tau})),
    p_n(x) = P(Y_{n,t} < t_n / x | Y_{n,t-tau}) = Phi((psi(t_n / x) - rho^tau v'_n) / s),  psi(y) = Phi^{-1}(F_Y(y)).
Directed rounding keeps the result an upper bound: xi is read at the grid point BELOW its argument (x smaller,
h larger), psi at the grid point ABOVE log y (p larger). Out of range: xi -> 0 below the grid (h <= 1 bound),
psi -> +inf above the grid (p = 1).
The same engine with rho = 0 is the known-geometry bound of Theorem 1 (marginal laws).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import special, stats

DT = torch.float64
SQ2 = math.sqrt(2.0)


def Phi(x):
    return 0.5 * torch.special.erfc(-x / SQ2)


class Tables:
    def __init__(self, alpha, beta, device, nv=1 << 16, vmin=-12.0, vmax=12.0, nly=1 << 16, lymin=-12.0, lymax=3.0):
        self.alpha, self.beta = alpha, beta
        v = np.linspace(vmin, vmax, nv)
        self.v0, self.dv, self.nv = vmin, v[1] - v[0], nv
        xi = stats.gamma.ppf(special.ndtr(v), alpha, scale=1.0 / alpha)
        self.xi = torch.tensor(xi, dtype=DT, device=device)
        ly = np.linspace(lymin, lymax, nly)                        # natural log of y
        self.ly0, self.dly, self.nly = lymin, ly[1] - ly[0], nly
        F = special.gammainc(beta, beta * np.exp(ly))
        with np.errstate(divide="ignore"):
            psi = special.ndtri(F)                                  # -inf where F underflows
        self.psi = torch.tensor(psi, dtype=DT, device=device)
        self.device = device

    def xi_down(self, v):
        """xi at the grid point at or below v; 0 below the grid; xi(vmax) above it."""
        i = torch.floor((v - self.v0) / self.dv)
        below = i < 0
        i = torch.clamp(i, 0, self.nv - 1).long()
        return torch.where(below, torch.zeros_like(v), self.xi[i])

    def psi_up(self, ly):
        """psi at the grid point at or above ly; +inf above the grid; psi(lymin) below it."""
        i = torch.ceil((ly - self.ly0) / self.dly)
        above = i > self.nly - 1
        i = torch.clamp(i, 0, self.nly - 1).long()
        return torch.where(above, torch.full_like(ly, float("inf")), self.psi[i])


class Levels:
    """Nested quantile levels: level sets for K = 25, 50, 100, 399 (each contains the coarser ones), so that
    refinement lowers U and raises L (Proposition 2), and decisions taken on a coarse grid are final."""

    def __init__(self, device, K_fine=(200, 200), p_min=1e-14):
        p = np.unique(np.concatenate((np.logspace(math.log10(p_min), -1, K_fine[0]),
                                      np.linspace(0.1, 1 - 1e-9, K_fine[1]))))
        self.grids = {}
        n = p.size
        for K in (25, 50, 100, n):
            idx = np.unique(np.round(np.linspace(0, n - 1, K)).astype(int))
            q = p[idx]
            self.grids[K] = (torch.tensor(special.ndtri(q), dtype=DT, device=device),
                             torch.tensor(np.diff(np.concatenate((q, [1.0]))), dtype=DT, device=device),
                             float(q[0]))
        self.Ks = sorted(self.grids)


def tail_at_least(P, k):
    n = P.shape[-1]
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


def cond_bound(tab, grid, t, k, ux, vy, rho_tau):
    """Two-sided conditional ZF bound. t: (B, n) thresholds; ux: (B,) copula of X_{t-tau}; vy: (B, n) copulas of
    Y_{n,t-tau}; rho_tau = rho^tau (0 gives the marginal bound). Returns (U, L), each (B,)."""
    w, m, p1 = grid
    s = math.sqrt(1.0 - rho_tau * rho_tau)
    x = tab.xi_down(rho_tau * ux[:, None] + s * w[None, :])               # (B, K)
    with torch.no_grad():
        ly = torch.log(t)[:, None, :] - torch.log(torch.clamp(x, min=1e-300))[:, :, None]   # (B, K, n)
    ps = tab.psi_up(ly)
    P = Phi((ps - rho_tau * vy[:, None, :]) / s)
    P = torch.where(x[:, :, None] <= 0, torch.ones_like(P), P)
    h = tail_at_least(P, k)                                                # (B, K)
    U = p1 + (h * m[None, :]).sum(-1)
    L = (h[:, 1:] * m[None, :-1]).sum(-1)
    return U, L


def certify(tab, levels, t, k, ux, vy, rho_tau, eps, extra=0.0):
    """Nested refinement: returns (decision, U, n_evals) with decision 1 = certified (U + extra <= eps),
    0 = rejected (L + extra > eps, cannot be certified at any K), resolved at the coarsest sufficient grid.
    `extra` is the geometry term (table), added to both sides."""
    B = t.shape[0]
    dec = torch.full((B,), -1, dtype=torch.int8, device=t.device)
    Uout = torch.full((B,), float("nan"), dtype=DT, device=t.device)
    evals = torch.zeros(B, dtype=torch.int32, device=t.device)
    extra = torch.as_tensor(extra, dtype=DT, device=t.device).expand(B)
    act = torch.arange(B, device=t.device)
    for K in levels.Ks:
        if act.numel() == 0:
            break
        U, L = cond_bound(tab, levels.grids[K], t[act], k, ux[act], vy[act], rho_tau)
        U = U + extra[act]
        L = L + extra[act]
        evals[act] += K
        Uout[act] = U
        cert = U <= eps
        rej = L > eps
        dec[act[cert]] = 1
        dec[act[rej & ~cert]] = 0
        act = act[~(cert | rej)]
    if act.numel():
        dec[act] = 0          # still undecided at the finest grid: U > eps, not certified
    return dec, Uout, evals


# ----------------------------------------------------------------------------------------------------------------
# Observable version (assumption A5'): the receiver measures G (pilots) and the per-carrier received powers
# I_n = X Y_n of the active modes (power tap before the sorter). Then C = G diag(1/I) and the posterior of X given
# I is GIG: in u = ln x, l(u) = (alpha - M beta) u - alpha e^u - beta Q e^{-u}, Q = sum_n I_n (concave, MLR in Q).
# The certificate is max_j B(corner_j) + P(X outside S | I), with the corners (lowest X of subinterval j, lowest Y_n
# = I_n / x_{j+1}) and rigorous bounds on the posterior tails (monotone sides + tangent-line tails).

class ObsTables:
    """Phi^{-1}(F_X(x)) on a ln-x grid (read at or below) and Phi^{-1}(F_Y(y)) (read at or below)."""

    def __init__(self, alpha, beta, device, n=1 << 16, lo=-12.0, hi=3.0):
        lx = np.linspace(lo, hi, n)
        self.l0, self.dl, self.n = lo, lx[1] - lx[0], n
        with np.errstate(divide="ignore"):
            self.px = torch.tensor(special.ndtri(special.gammainc(alpha, alpha * np.exp(lx))), dtype=DT, device=device)
            self.py = torch.tensor(special.ndtri(special.gammainc(beta, beta * np.exp(lx))), dtype=DT, device=device)

    def down(self, tab, l):
        i = torch.floor((l - self.l0) / self.dl)
        below = i < 0
        i = torch.clamp(i, 0, self.n - 1).long()
        return torch.where(below, torch.full_like(l, -float("inf")), tab[i])


def _gig_mass(alpha, beta, M, Q, u_cut, side, n_grid=1200, width=14.0):
    """Upper bound on P(U < u_cut) (side='lo') or P(U > u_cut) (side='hi') for the density exp(l(u)) / Z,
    l(u) = (alpha - M beta) u - alpha e^u - beta Q e^{-u}. Q, u_cut: (B,) tensors. Rigorous: bin integrals bounded
    by the monotone sides of the concave l, the mode bin by exp(l(u*)), the outer tails by tangent lines."""
    a = alpha - M * beta
    us = torch.log((a + torch.sqrt(a * a + 4 * alpha * beta * Q)) / (2 * alpha))           # mode (B,)
    l = lambda u: a * u - alpha * torch.exp(u) - beta * Q[:, None] * torch.exp(-u)
    dl = lambda u: a - alpha * torch.exp(u) + beta * Q[:, None] * torch.exp(-u)
    sd = 1.0 / torch.sqrt(alpha * torch.exp(us) + beta * Q * torch.exp(-us))
    k = torch.linspace(-width, width, n_grid, dtype=DT, device=Q.device)
    u = us[:, None] + sd[:, None] * k[None, :]                                               # (B, n)
    lu = l(u)
    lmax = l(us[:, None])[:, 0]
    e = torch.exp(lu - lmax[:, None])
    du = (u[:, 1:] - u[:, :-1])
    left = u[:, 1:] <= us[:, None]                      # bins entirely left of the mode: increasing
    right = u[:, :-1] >= us[:, None]
    up = torch.where(left, e[:, 1:], torch.where(right, e[:, :-1], torch.ones_like(du))) * du
    lowb = torch.minimum(e[:, :-1], e[:, 1:]) * du
    tl = e[:, 0] / dl(u[:, :1])[:, 0]                   # tangent bound of the left outer tail
    tr = e[:, -1] / (-dl(u[:, -1:])[:, 0])
    Zlow = lowb.sum(1)
    if side == "lo":
        inside = (u[:, 1:] <= u_cut[:, None]).double()
        part = (up * inside).sum(1) + tl + torch.where(u_cut > u[:, -1], tr, torch.zeros_like(tr))
        # bin straddling the cut counted fully (upper bound)
        straddle = ((u[:, :-1] < u_cut[:, None]) & (u[:, 1:] > u_cut[:, None])).double()
        part = part + (up * straddle).sum(1)
    else:
        inside = (u[:, :-1] >= u_cut[:, None]).double()
        straddle = ((u[:, :-1] < u_cut[:, None]) & (u[:, 1:] > u_cut[:, None])).double()
        part = (up * (inside + straddle)).sum(1) + tr + torch.where(u_cut < u[:, 0], tl, torch.zeros_like(tl))
    return torch.clamp(part / Zlow, max=1.0), us, sd


def obs_prepare(otab, I_all, alpha, beta, J=16, width=7.0, sub=16):
    """Posterior part of the observable bound, shared by all candidates on one active mode set:
    subinterval edges uj (B, J+1) in ln x, upper masses (B, J), tail mass (B,), corner copulas ux (B, J)."""
    B, M = I_all.shape
    a = alpha - M * beta
    Q = I_all.sum(1)
    us = torch.log((a + torch.sqrt(a * a + 4 * alpha * beta * Q)) / (2 * alpha))
    sd = 1.0 / torch.sqrt(alpha * torch.exp(us) + beta * Q * torch.exp(-us))
    n = J * sub + 1
    u = us[:, None] + sd[:, None] * torch.linspace(-width, width, n, dtype=DT, device=I_all.device)[None, :]
    l = lambda v: a * v - alpha * torch.exp(v) - beta * Q[:, None] * torch.exp(-v)
    dl = lambda v: a - alpha * torch.exp(v) + beta * Q[:, None] * torch.exp(-v)
    e = torch.exp(l(u) - l(us[:, None]))
    du = u[:, 1:] - u[:, :-1]
    left = u[:, 1:] <= us[:, None]
    right = u[:, :-1] >= us[:, None]
    up = torch.where(left, e[:, 1:], torch.where(right, e[:, :-1], torch.ones_like(du))) * du
    lo = torch.minimum(e[:, :-1], e[:, 1:]) * du
    tails = e[:, 0] / dl(u[:, :1])[:, 0] + e[:, -1] / (-dl(u[:, -1:])[:, 0])
    Z = lo.sum(1)
    mass = up.reshape(B, J, sub).sum(2) / Z[:, None]
    tail = torch.clamp(tails / Z, max=1.0)
    uj = u[:, ::sub]
    ux = torch.clamp(otab.down(otab.px, uj[:, :-1]), min=-40.0)
    return {"uj": uj, "mass": mass, "tail": tail, "ux": ux, "J": J}


def obs_bound_prepared(tab, otab, grid, t, k, I_R, prep, rho_tau):
    """Observable bound from a prepared posterior: returns (U_total, L_total) where U_total is the certificate
    (sum_j mass_j U_j + tail) and L_total = sum_j mass_j L_j + tail is a lower bound of the certificate value
    obtainable on finer node sets (used for early rejection)."""
    B, n = t.shape
    J = prep["J"]
    vy = torch.clamp(otab.down(otab.py, torch.log(I_R)[:, None, :] - prep["uj"][:, 1:, None]), min=-40.0)  # (B,J,n)
    U, L = cond_bound(tab, grid, t.repeat_interleave(J, 0), k, prep["ux"].reshape(-1), vy.reshape(B * J, n), rho_tau)
    U = (U.reshape(B, J) * prep["mass"]).sum(1) + prep["tail"]
    L = (L.reshape(B, J) * prep["mass"]).sum(1) + prep["tail"]
    return torch.clamp(U, max=1.0), torch.clamp(L, max=1.0)


def obs_bound(tab, otab, grid, t, k, I_R, I_all, rho_tau, alpha, beta, J=16, width=7.0, sub=16):
    prep = obs_prepare(otab, I_all, alpha, beta, J, width, sub)
    return obs_bound_prepared(tab, otab, grid, t, k, I_R, prep, rho_tau)[0]
