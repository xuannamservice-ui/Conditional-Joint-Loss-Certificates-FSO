"""E2-7 (fix spec D3, D5, D6): inputs of the real-time engine cert_core.c for the PAC conditional certificate, the
Python reference decisions, and the summary of the timing runs.

Slots are stationary Model-B states: Zernike vector z ~ N(0, I) -> coupling C (11 x 8, column scaling eta of the law),
C_hat = C (1 + sigma_e E) clipped at 0 (sigma_e = SE), common and per-mode factors X, Y_n from their copulas, measured
powers I_n = X Y_n of ALL 8 carriers (pilots on every carrier, spec D1). Q is drawn from {0, 1, 10, 100}, V = 10.
The scintillation law comes from gpu_channel.Field (environment variable LAW: unset = Gamma-Gamma port law,
LAW=<wo_law json> = wave-optics law with alpha, beta and the column scaling eta); the PAC table must match it.

Reference decision of a slot (Python, pac.certificate on the finest node set): candidates in increasing order of
Q P(u) - V R(u), ties by index; the first one with pac.certificate <= eps is chosen; none -> fallback (rejected slot).
Certificate of candidate u: f = min_{n in R_u} delta_n^2(C_hat^{M_u}); (Ghat row, lower edge ell) = PacTable.lookup;
thresholds sqrt(GTH / (snr_u c ell)), equal for all modes of R_u; GIG posterior of the common factor from all 8
carriers (rt.obs_prepare(otab, I8, alpha, beta, 16)); pac.combine. The candidates of a slot are evaluated lazily in
the order of the objective (every candidate up to the first certified one). A candidate with Ghat(c_K, bin) > eps or
ell = 0 is not evaluated: pac.combine is then >= min(1, Ghat(c_K)) > eps (non-negative weights), so it is not
certified; its certificate is stored as NaN with skip = True.

Engine tables (Proposition prop:tables, spec D5): every table of xi, psi = Phi^-1 o F_Y (= rtcert ObsTables.py, same
grid), Phi^-1 o F_X and Phi is the table of rtcert (scipy, same grid points) with each entry moved NUDGE ulp in the safe
direction (numpy nextafter); every moved entry is then checked against the function value computed by mpmath with DPS
digits, and moved further if the check fails (the number of extra ulps is reported). Infinite entries of the scipy
tables are kept when they are on the safe side (+inf in an upward table, -inf in a downward one) and otherwise
replaced by the nearest finite checked entry of the same table (valid since every tabulated function is
non-decreasing). Quadrature nodes and masses, rho^tau and s_tau are enclosed in the same way.

Usage:
  [LAW=<wo json>] python3 export_rt.py tables                       (outward tables of the law, cached)
  [LAW=<wo json>] python3 export_rt.py export --pac <pac npz> --tau_c 10 --eps 1e-3 --slots 5000 --seed 12701 --out <dir>
  python3 export_rt.py pairs --dirs <dir> ...                       (pair lists for cert_core --diag)
  python3 export_rt.py summarize --dirs <dir> ... --out <json>
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import time
from multiprocessing import Pool

import numpy as np
from scipy import special, stats

SE = 0.01                  # relative estimation error of the deployment (tables calibrated at sigma_e = 0.01)
TAU = 1                    # lag
J = 16                     # posterior cells
SUB = 16                   # grid intervals per cell (rt.obs_prepare)
M_ALL = 8                  # carriers of the posterior
NPHI, ZPHI = 1 << 16, 9.0  # Phi table on [-ZPHI, ZPHI]
DPS = 50                   # mpmath digits of the table check (Proposition prop:tables: 50-digit arithmetic)
NUDGE = 2                  # ulps moved in the safe direction


# ------------------------------------------------------------------------------------------------ outward tables
def _move(a, k, to):
    a = np.array(a, dtype=np.float64, copy=True)
    for _ in range(k):
        a = np.nextafter(a, to)
    return a


def _key(x):
    """Monotone integer key of a double (+0 and -0 -> 0); consecutive doubles have consecutive keys."""
    b = struct.unpack("<q", struct.pack("<d", float(x)))[0]
    return b if b >= 0 else -(b & 0x7FFFFFFFFFFFFFFF)


def _unkey(k):
    if k >= 0:
        return struct.unpack("<d", struct.pack("<q", k))[0]
    return struct.unpack("<d", struct.pack("<Q", (-k) | (1 << 63)))[0]


def _settle(x, ok, d, lim):
    """Move x by the fewest ulps in direction d (+1 up, -1 down) so that ok holds (ok is monotone along the move);
    lim is a value on the safe side at which ok holds trivially (+-inf, 0 or 1). Doubling, then bisection.
    Returns (value, extra ulps)."""
    if (d > 0 and x >= lim) or (d < 0 and x <= lim) or ok(x):
        return x, 0
    k0, kl = _key(x), _key(lim)

    def at(m):
        k = k0 + d * m
        return lim if (d > 0 and k >= kl) or (d < 0 and k <= kl) else _unkey(k)

    def good(m):
        v = at(m)
        return v == lim or ok(v)
    step = 1
    while not good(step):
        step *= 2
    lo, hi = step // 2, step
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if good(mid):
            hi = mid
        else:
            lo = mid
    return at(hi), hi


def _phi_chunk(z):
    import mpmath as mp
    mp.mp.dps = DPS
    s = special.ndtr(z)
    up = np.minimum(_move(s, NUDGE, np.inf), 1.0)
    dn = np.maximum(_move(s, NUDGE, -np.inf), 0.0)
    extra = 0
    for i, zi in enumerate(z):
        P = mp.ncdf(mp.mpf(float(zi)))
        up[i], e1 = _settle(up[i], lambda v: mp.mpf(v) >= P, +1, 1.0)
        dn[i], e2 = _settle(dn[i], lambda v: mp.mpf(v) <= P, -1, 0.0)
        extra += e1 + e2
    return up, dn, extra


def _icdf_chunk(args):
    """Phi^-1(F(e^l)) for the unit-mean Gamma law of shape a on the ln grid l (as rtcert.Tables.psi / ObsTables)."""
    import mpmath as mp
    mp.mp.dps = DPS
    a, l = args
    with np.errstate(divide="ignore"):
        s = special.ndtri(special.gammainc(a, a * np.exp(l)))
    up = _move(s, NUDGE, np.inf)
    dn = _move(s, NUDGE, -np.inf)
    up[np.isneginf(s)] = np.nan         # replaced by the nearest finite checked entry above (_fill)
    dn[np.isposinf(s)] = np.nan         # replaced by the nearest finite checked entry below
    up[np.isposinf(s)] = np.inf
    dn[np.isneginf(s)] = -np.inf
    extra = 0
    A = mp.mpf(float(a))
    for i, li in enumerate(l):
        need_u, need_d = np.isfinite(up[i]), np.isfinite(dn[i])
        if not (need_u or need_d):
            continue
        x = A * mp.exp(mp.mpf(float(li)))
        lower = not (np.isfinite(s[i]) and s[i] > 0)          # compare in the smaller tail
        T = mp.gammainc(A, 0, x, regularized=True) if lower else mp.gammainc(A, x, mp.inf, regularized=True)

        def ok_up(v):        # Phi(v) >= F
            return mp.ncdf(mp.mpf(v)) >= T if lower else mp.ncdf(-mp.mpf(v)) <= T

        def ok_dn(v):        # Phi(v) <= F
            return mp.ncdf(mp.mpf(v)) <= T if lower else mp.ncdf(-mp.mpf(v)) >= T
        if need_u:
            up[i], e = _settle(up[i], ok_up, +1, np.inf); extra += e
        if need_d:
            dn[i], e = _settle(dn[i], ok_dn, -1, -np.inf); extra += e
    return up, dn, extra


def _xi_chunk(args):
    """xi(v) = F_X^-1(Phi(v)) for the unit-mean Gamma law of shape a (as rtcert.Tables.xi)."""
    import mpmath as mp
    mp.mp.dps = DPS
    a, v = args
    s = stats.gamma.ppf(special.ndtr(v), a, scale=1.0 / a)
    up = _move(s, NUDGE, np.inf)
    dn = np.maximum(_move(s, NUDGE, -np.inf), 0.0)
    dn[~np.isfinite(s)] = np.nan
    up[np.isposinf(s)] = np.inf
    extra = 0
    A = mp.mpf(float(a))
    for i, vi in enumerate(v):
        V = mp.mpf(float(vi))
        lower = vi <= 0
        P = mp.ncdf(V) if lower else mp.ncdf(-V)

        def F(x):            # lower tail F_X(x) (lower) or upper tail 1 - F_X(x)
            X = A * mp.mpf(x)
            return mp.gammainc(A, 0, X, regularized=True) if lower else mp.gammainc(A, X, mp.inf, regularized=True)

        def ok_up(x):        # F_X(x) >= Phi(v)  <=>  x >= xi(v)
            return F(x) >= P if lower else F(x) <= P

        def ok_dn(x):
            return F(x) <= P if lower else F(x) >= P
        if np.isfinite(up[i]):
            up[i], e = _settle(up[i], ok_up, +1, np.inf); extra += e
        if np.isfinite(dn[i]):
            dn[i], e = _settle(dn[i], ok_dn, -1, 0.0); extra += e
    return up, dn, extra


def _fill(up, dn):
    """NaN entries: up <- nearest finite entry above (non-decreasing function), dn <- nearest finite entry below."""
    up, dn = up.copy(), dn.copy()
    nxt = np.inf
    for i in range(up.size - 1, -1, -1):
        if np.isnan(up[i]):
            up[i] = nxt
        elif np.isfinite(up[i]):
            nxt = up[i]
    prv = -np.inf
    for i in range(dn.size):
        if np.isnan(dn[i]):
            dn[i] = prv
        elif np.isfinite(dn[i]):
            prv = dn[i]
    return up, dn


def _pooled(fn, a, grid, procs):
    chunks = np.array_split(grid, 4 * procs)
    with Pool(procs) as pool:
        res = pool.map(fn, [(a, c) for c in chunks] if a is not None else chunks)
    up = np.concatenate([r[0] for r in res])
    dn = np.concatenate([r[1] for r in res])
    return up, dn, int(sum(r[2] for r in res))


def reference_tables(alpha, beta):
    """The scipy tables of rtcert.Tables (xi, psi) and rtcert.ObsTables (px, py = psi), same formulas and grids."""
    n = 1 << 16
    v = np.linspace(-12.0, 12.0, n)
    ly = np.linspace(-12.0, 3.0, n)
    xi = stats.gamma.ppf(special.ndtr(v), alpha, scale=1.0 / alpha)
    with np.errstate(divide="ignore"):
        psi = special.ndtri(special.gammainc(beta, beta * np.exp(ly)))
        px = special.ndtri(special.gammainc(alpha, alpha * np.exp(ly)))
    return v, ly, {"xi": xi, "psi": psi, "px": px}


def engine_tables(alpha, beta, cache, procs):
    """Outward tables of the engine for the law (alpha, beta); cached."""
    if cache and os.path.exists(cache):
        d = np.load(cache)
        if float(d["alpha"]) == alpha and float(d["beta"]) == beta and int(d["nudge"]) == NUDGE and int(d["dps"]) == DPS:
            return {k: d[k] for k in d.files}
    t0 = time.time()
    v, ly, ref = reference_tables(alpha, beta)
    try:                                   # on the server: the reference tables are those of rtcert
        import rtcert as rt
        T, O = rt.Tables(alpha, beta, "cpu"), rt.ObsTables(alpha, beta, "cpu")
        assert v[1] - v[0] == T.dv and ly[1] - ly[0] == T.dly == O.dl and T.nv == O.n == v.size
        for name, arr in (("xi", T.xi), ("psi", T.psi), ("psi", O.py), ("px", O.px)):
            assert np.array_equal(arr.numpy(), ref[name]), name
    except ImportError:
        pass
    out = {"alpha": alpha, "beta": beta, "nudge": NUDGE, "dps": DPS}
    xi_up, xi_dn, e1 = _pooled(_xi_chunk, alpha, v, procs)
    xi_up, xi_dn = _fill(xi_up, xi_dn)
    py_up, py_dn, e2 = _pooled(_icdf_chunk, beta, ly, procs)       # psi (Tables) = py (ObsTables): same function, grid
    py_up, py_dn = _fill(py_up, py_dn)
    px_up, px_dn, e3 = _pooled(_icdf_chunk, alpha, ly, procs)
    px_up, px_dn = _fill(px_up, px_dn)
    z = np.linspace(-ZPHI, ZPHI, NPHI)
    ph_up, ph_dn, e4 = _pooled(_phi_chunk, None, z, procs)
    for name, u, d, r in (("xi", xi_up, xi_dn, ref["xi"]), ("psi", py_up, py_dn, ref["psi"]),
                          ("px", px_up, px_dn, ref["px"]), ("phi", ph_up, ph_dn, special.ndtr(z))):
        assert not np.isnan(u).any() and not np.isnan(d).any(), name
        assert (u >= r).all() and (d <= r).all(), name                # safe side of the reference table
        assert (u[1:] >= u[:-1]).all() and (d[1:] >= d[:-1]).all(), name
        assert not np.isneginf(u).any() and not np.isposinf(d).any(), name
    out.update(xi_up=xi_up, xi_dn=xi_dn, psi_up=py_up, psi_dn=py_dn, px_up=px_up, px_dn=px_dn, phi_up=ph_up,
               phi_dn=ph_dn, grid_xi=np.array([-12.0, 12.0, v.size]), grid_psi=np.array([-12.0, 3.0, ly.size]),
               grid_px=np.array([-12.0, 3.0, ly.size]), grid_phi=np.array([-ZPHI, ZPHI, NPHI]),
               extra_ulps=np.array([e1, e2, e3, e4]), runtime_s=time.time() - t0)
    if cache:
        np.savez_compressed(cache, **out)
    print(f"engine tables alpha={alpha} beta={beta}: extra ulps beyond {NUDGE} (xi, psi, px, phi) = {[e1, e2, e3, e4]}, "
          f"{time.time() - t0:.0f}s", flush=True)
    return out


def node_sets(lev):
    """Levels of rt.Levels (re-derived, checked bit for bit); enclosures of nodes w_i = Phi^-1(q_i) and masses."""
    import mpmath as mp
    mp.mp.dps = DPS
    p = np.unique(np.concatenate((np.logspace(math.log10(1e-14), -1, 200), np.linspace(0.1, 1 - 1e-9, 200))))
    out = []
    for K in lev.Ks:
        idx = np.unique(np.round(np.linspace(0, p.size - 1, K)).astype(int))
        q = p[idx]
        w, m, p1 = lev.grids[K]
        assert np.array_equal(special.ndtri(q), w.cpu().numpy()) and p1 == float(q[0])
        assert np.array_equal(np.diff(np.concatenate((q, [1.0]))), m.cpu().numpy())
        w = w.cpu().numpy()
        w_up, w_dn = _move(w, NUDGE, np.inf), _move(w, NUDGE, -np.inf)
        qq = np.concatenate((q, [1.0]))
        m_ex = [mp.mpf(float(qq[i + 1])) - mp.mpf(float(qq[i])) for i in range(q.size)]
        m = np.array([float(x) for x in m_ex])
        m_up, m_dn = _move(m, NUDGE, np.inf), _move(m, NUDGE, -np.inf)
        for i in range(q.size):
            Q = mp.mpf(float(q[i]))
            w_up[i] = _settle(w_up[i], lambda v: mp.ncdf(mp.mpf(v)) >= Q, +1, np.inf)[0]
            w_dn[i] = _settle(w_dn[i], lambda v: mp.ncdf(mp.mpf(v)) <= Q, -1, -np.inf)[0]
            m_up[i] = _settle(m_up[i], lambda v: mp.mpf(v) >= m_ex[i], +1, np.inf)[0]
            m_dn[i] = _settle(m_dn[i], lambda v: mp.mpf(v) <= m_ex[i], -1, 0.0)[0]
        out.append({"K": q.size, "p1": float(q[0]), "w_up": w_up, "w_dn": w_dn, "m_up": m_up,
                    "m_dn": np.maximum(m_dn, 0.0)})
    return out


def rho_enclosure(tau_c):
    """[lo, hi] of rho^tau and of s_tau = sqrt(1 - rho^{2 tau}), rho = exp(-(T_f / tau_c)^{5/3}), T_f = 1 ms."""
    import mpmath as mp
    mp.mp.dps = DPS
    r = mp.exp(-(mp.mpf(1) / mp.mpf(float(tau_c))) ** (mp.mpf(5) / 3)) ** TAU
    s = mp.sqrt(1 - r * r)
    enc = []
    for x in (r, s):
        lo, hi = float(_move(float(x), NUDGE, -np.inf)), float(_move(float(x), NUDGE, np.inf))
        assert mp.mpf(lo) <= x <= mp.mpf(hi)
        enc.append((lo, hi))
    return enc


def write_engine_inputs(out, tabs, nsets, rho_enc, pd, levels, cands, fb, modesets, tx8, gth, eps, al, be, tau_c,
                        chat, i8, Q, V):
    """Files read by cert_core.c: rt_params.txt and raw little-endian doubles (see cert_core.c: load)."""
    (rlo, rhi), (slo, shi) = rho_enc
    n, nc = chat.shape[0], len(cands)
    sets = []
    for c in cands:
        key = (c["ms"], tuple(c["modes"]))
        if key not in sets:
            sets.append(key)
    nb = len(pd["qb"]) - 1
    K = len(levels)
    blob = []
    for ms, modes in sets:
        tag = f"{ms}|{','.join(map(str, modes))}|{SE}"
        e = np.asarray(pd[tag + "|edges"], float)
        Gt = np.asarray(pd[f"{tag}|{TAU}|G"], float)
        assert e.size == nb + 1 and Gt.shape == (nb, K) and (np.diff(Gt, axis=1) <= 0).all() and (Gt[0] == 1).all()
        assert e[0] == 0 and (np.diff(e) >= 0).all()
        blob.append(e)
        blob.append(Gt.ravel())
    np.concatenate(blob).astype("<f8").tofile(f"{out}/rt_pac.bin")
    for name in ("phi", "xi", "psi", "px"):
        for side in ("up", "dn"):
            tabs[f"{name}_{side}"].astype("<f8").tofile(f"{out}/rt_{name}_{side}.bin")
    for g, ns in enumerate(nsets):
        for key in ("w_up", "w_dn", "m_up", "m_dn"):
            ns[key].astype("<f8").tofile(f"{out}/rt_{key}{g}.bin")
    ms_order = list(modesets)
    with open(f"{out}/rt_params.txt", "w") as fh:
        fh.write(f"{n} {nc} {len(modesets)} {len(sets)} {nb} {K} {len(nsets)} {J} {SUB} {M_ALL} {fb}\n")
        fh.write(" ".join(repr(float(x)) for x in (gth, eps, rlo, rhi, slo, shi, al, be, tau_c)) + "\n")
        for name in ("phi", "xi", "psi", "px"):
            x0, x1, nn = tabs[f"grid_{name}"]
            fh.write(f"{int(nn)} {float(x0)!r} {float(x1)!r} ")
        fh.write("\n" + " ".join(repr(float(c)) for c in levels) + "\n")
        for ns in nsets:
            fh.write(f"{int(ns['K'])} {float(ns['p1'])!r}\n")
        for ms in ms_order:
            tx = modesets[ms]
            fh.write(f"{len(tx)} " + " ".join(str(tx8.index(m)) for m in tx) + "\n")
        for c in cands:
            fh.write(f"{ms_order.index(c['ms'])} {float(c['snr'])!r} {float(c['pw'])!r} {len(c['ridx'])} {int(c['k'])} "
                     f"{float(c['rate'])!r} {sets.index((c['ms'], tuple(c['modes'])))} "
                     + " ".join(map(str, c["ridx"])) + "\n")
    per = np.concatenate((chat, i8, np.asarray(Q, float)[:, None], np.full((n, 1), V)), axis=1)
    assert per.shape[1] == 11 * 8 + 8 + 2
    per.astype("<f8").tofile(f"{out}/rt_slots.bin")


# ------------------------------------------------------------------------------------------------ export
def export(a):
    import torch
    import gpu_channel as gc
    import rtcert as rt
    import alloc_common as ac
    import pac
    from e1_delay import MODESETS, noisy, rho_of, sub

    DT = torch.float64
    t0 = time.time()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    dev = gc.DEV
    F = gc.Field(2.5)
    al, be = float(F.alpha), float(F.beta)
    law = "gg" if F.law == "gg" else "wo"
    tab = rt.Tables(al, be, dev)
    otab = rt.ObsTables(al, be, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]                          # finest node set
    ptab = pac.PacTable(a.pac)
    pmeta = json.load(open(a.pac[:-4] + ".json"))
    assert abs(float(pmeta["tau_c"]) - a.tau_c) < 1e-12 and pmeta["law"] == F.law, (pmeta["law"], F.law)
    rho = rho_of(a.tau_c)
    rho_tau = rho ** TAU
    if a.from_oracle:              # E3-2: the states of an E2-5 oracle file (stored C_hat, I8), Q = 0, its SNR offset
        od = np.load(a.from_oracle + ".npz")
        ost = json.load(open(a.from_oracle + ".json"))["settings"]
        assert abs(ost["tau_c"] - a.tau_c) < 1e-12 and ost["tau"] == TAU and ost["law"] == F.law, ost
        cands, fb = ac.candidates(ost["snr_offset"])
        Chat = torch.as_tensor(od["Chat"], dtype=DT, device=dev)
        I8 = torch.as_tensor(od["I8"], dtype=DT, device=dev)
        n = Chat.shape[0]
        Q = np.zeros(n)
    else:
        cands, fb = ac.candidates()
        n = a.slots
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        z = torch.randn((n, F.J), generator=gen, dtype=DT, device=dev)
        C = torch.cat([sub(F.coupling(z[i:i + 250]), gc.TX8) for i in range(0, n, 250)])
        Chat = noisy(C, SE, gen)                                           # (n, 11, 8)
        ux = torch.randn(n, generator=gen, dtype=DT, device=dev)
        vy = torch.randn((n, 8), generator=gen, dtype=DT, device=dev)
        X0 = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=dev)
        Y0 = torch.tensor(stats.gamma.ppf(special.ndtr(vy.cpu().numpy()), be, scale=1 / be), device=dev)
        I8 = X0[:, None] * Y0
        rng = np.random.default_rng(a.seed)
        Q = rng.choice([0.0, 1.0, 10.0, 100.0], n)
    nc = len(cands)
    V = a.V
    d2 = {ms: gc.delta2(Chat[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
    prep = rt.obs_prepare(otab, I8, al, be, J)                             # GIG posterior of ALL 8 carriers
    print(f"states ready {time.time() - t0:.0f}s", flush=True)

    # ---- reference decisions: lazy evaluation in the order of the objective
    pw = np.array([c["pw"] for c in cands])
    rate = np.array([float(c["rate"]) for c in cands])
    obj = Q[:, None] * pw[None, :] - V * rate[None, :]
    order = np.argsort(obj, axis=1, kind="stable")                         # ties by index (= argmin of ac.decide)
    cert = np.full((n, nc), np.nan)
    skip = np.zeros((n, nc), bool)
    dec = np.full(n, fb)
    rej = np.ones(n, bool)
    active = np.ones(n, bool)
    n_eval = 0
    for r in range(nc):
        act = np.flatnonzero(active)
        if act.size == 0:
            break
        cr = order[act, r]
        for ci in np.unique(cr):
            sl = act[cr == ci]
            c = cands[ci]
            modes = tuple(c["modes"])
            f = d2[c["ms"]][torch.as_tensor(sl, device=dev)][:, c["ridx"]].min(1).values
            G, ell, bi = ptab.lookup(c["ms"], modes, SE, TAU, f)
            sk = ((G[:, -1] > a.eps) | (ell <= 0)).cpu().numpy()
            skip[sl[sk], ci] = True
            ev = sl[~sk]
            vals = np.empty(ev.size)
            step = max(1, int(a.max_elems // (J * grid[0].numel() * len(modes) * len(ptab.levels))))
            for s0 in range(0, ev.size, step):
                idx = torch.as_tensor(ev[s0:s0 + step], device=dev)
                IR = I8[idx][:, [gc.TX8.index(m) for m in modes]]
                fi = d2[c["ms"]][idx][:, c["ridx"]].min(1).values
                vals[s0:s0 + step] = pac.certificate(tab, otab, [grid], ac.prep_sub(prep, idx), IR, c["snr"], c["k"],
                                                     fi, ptab, c["ms"], modes, SE, TAU, rho_tau).cpu().numpy()
            n_eval += ev.size
            cert[ev, ci] = vals
            ok = ev[vals <= a.eps]
            dec[ok] = ci
            rej[ok] = False
            active[ok] = False
        print(f"rank {r}: {active.sum()} slots undecided, {n_eval} certificates, {time.time() - t0:.0f}s", flush=True)

    # ---- engine inputs
    tabs = engine_tables(al, be, os.path.join(a.cache, f"rt_tables_{law}.npz"), a.procs)
    nsets = node_sets(lev)
    rho_enc = rho_enclosure(a.tau_c)
    assert rho_enc[0][0] <= rho_tau <= rho_enc[0][1]
    write_engine_inputs(a.out, tabs, nsets, rho_enc, ptab.d, ptab.levels, cands, fb, MODESETS, gc.TX8, gc.GTH, a.eps,
                        al, be, a.tau_c, Chat.reshape(n, -1).cpu().numpy(), I8.cpu().numpy(), Q, V)
    np.savez_compressed(f"{a.out}/ref.npz", decision=dec, rejected=rej, cert=cert, skip=skip, order=order, Q=Q,
                        rate=rate, pw=pw)
    meta = {"law": law, "law_source": F.law, "alpha": al, "beta": be, "pac": a.pac, "tau_c": a.tau_c, "tau": TAU,
            "sig_e": SE, "eps": a.eps, "slots": n, "V": V, "seed": a.seed, "n_cand": nc, "fallback": fb,
            "from_oracle": a.from_oracle,
            "rho_tau": rho_tau, "rho_tau_enclosure": rho_enc[0], "s_tau_enclosure": rho_enc[1],
            "reference": "pac.certificate, finest node set (K=%d), lazy in objective order" % grid[0].numel(),
            "certificates_evaluated": int(n_eval), "skipped_pairs": int(skip.sum()),
            "reference_rejected_rate": float(rej.mean()), "table_extra_ulps": [int(x) for x in tabs["extra_ulps"]],
            "table_nudge_ulps": NUDGE, "table_check_digits": DPS, "device": str(dev), "runtime_s": time.time() - t0}
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print("exported", n, "slots; reference rejection rate", rej.mean(), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ summary
def _stats(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max()), "mean": float(x.mean())}


def _read_run(path):
    """Engine output, one line per slot: decision code, certify calls, nodes, wall us, cpu us, deadline-affected."""
    d = np.loadtxt(path, ndmin=2)
    return {"code": d[:, 0].astype(np.int64), "calls": d[:, 1], "nodes": d[:, 2], "wall": d[:, 3], "cpu": d[:, 4],
            "affected": d[:, 5].astype(bool)}


def _decode(code, fb):
    """Engine decision code -> (candidate used, certified, stopped by the deadline)."""
    if code >= 200000:
        return code - 200000, True, True
    if code == -1 - fb - 100000:
        return fb, False, True
    if code < 0:
        return fb, False, False
    return code, True, False


def summarize(a):
    out = {"settings": []}
    for d in a.dirs:
        meta = json.load(open(f"{d}/meta.json"))
        ref = np.load(f"{d}/ref.npz")
        fb = meta["fallback"]
        rate = ref["rate"]
        cert, skip = ref["cert"], ref["skip"]
        eps = meta["eps"]
        pos = np.argsort(ref["order"], axis=1)                # pos[t, c] = position of candidate c in slot t
        diag = {}
        dpath = f"{d}/diag_mismatch_out.txt"
        if os.path.exists(dpath) and os.path.getsize(dpath) > 0:
            for row in np.loadtxt(dpath, ndmin=2):
                diag[(int(row[0]), int(row[1]))] = (row[2], row[3])
        s = {"dir": d, "law": meta["law"], "tau_c": meta["tau_c"], "eps": eps, "slots": meta["slots"],
             "reference_rejected": float(ref["rejected"].mean()),
             "reference_mean_streams": float(rate[ref["decision"]].mean()),
             "table_extra_ulps": meta["table_extra_ulps"], "runs": {}}
        cpath = f"{d}/diag_sample_out.txt"
        if os.path.exists(cpath) and os.path.getsize(cpath) > 0:
            rows = np.loadtxt(cpath, ndmin=2)
            py = cert[rows[:, 0].astype(int), rows[:, 1].astype(int)]
            cu = rows[:, 2]
            rel = (cu - py) / py
            s["certificate_comparison"] = {
                "pairs": int(rows.shape[0]), "c_ge_python": int((cu >= py).sum()), "c_lt_python": int((cu < py).sum()),
                "min_rel_excess": float(rel.min()), "median_rel_excess": float(np.median(rel)),
                "p99_rel_excess": float(np.percentile(rel, 99)), "max_rel_excess": float(rel.max()),
                "c_lower_le_python": int((rows[:, 3] <= py).sum())}
        for f in sorted(glob.glob(f"{d}/run_*.txt")):
            name = os.path.basename(f)[4:-4]
            r = _read_run(f)
            used, certd, dl = (np.array(x) for x in zip(*[_decode(int(c), fb) for c in r["code"]]))
            run = {"wall_us": _stats(r["wall"]), "cpu_us": _stats(r["cpu"]), "calls_mean": float(r["calls"].mean()),
                   "nodes_mean": float(r["nodes"].mean()), "rejected_fraction": float((~certd).mean()),
                   "mean_streams": float(rate[used].mean()), "deadline_fraction": float(dl.mean()),
                   "incumbent_fraction": float((dl & certd).mean()),
                   "deadline_no_certified_fraction": float((dl & ~certd).mean()),
                   "affected_fraction": float(r["affected"].mean())}
            if "nodl" in name:                                 # decisions must equal the reference
                refd = np.where(ref["rejected"], -1, ref["decision"])
                cd = np.where(certd, used, -1)
                mis = np.flatnonzero(refd != cd)
                allowed, errors = [], []
                for t in mis:
                    pr, pc = int(refd[t]), int(cd[t])
                    ppos = pos[t, pr] if pr >= 0 else 10 ** 6
                    cpos = pos[t, pc] if pc >= 0 else 10 ** 6
                    item = {"slot": int(t), "python": pr, "c": pc}
                    if cpos < ppos:            # C certified a candidate that the reference rejected
                        item["python_cert"] = "skipped (Ghat_K > eps or ell = 0)" if skip[t, pc] else float(cert[t, pc])
                        errors.append(item)
                        continue
                    pv = float(cert[t, pr])    # C rejected the reference's choice: allowed iff the C value is larger
                    cv = float(diag.get((int(t), pr), (np.nan, np.nan))[0])
                    item.update(python_cert=pv, c_cert=cv, rel_excess=(cv - pv) / pv if pv > 0 else None)
                    (allowed if (np.isfinite(cv) and cv > eps >= pv) else errors).append(item)
                run.update(decisions_equal=int(refd.size - mis.size), mismatches=int(mis.size),
                           allowed_rounding=allowed, errors=errors)
            s["runs"][name] = run
        out["settings"].append(s)
    json.dump(out, open(a.out, "w"), indent=1)
    print("summary written", a.out)


def tables(a):
    """Build the outward tables of the law of gpu_channel.Field (LAW env) into the cache before the exports."""
    import gpu_channel as gc
    F = gc.Field(2.5)
    law = "gg" if F.law == "gg" else "wo"
    os.makedirs(a.cache, exist_ok=True)
    t = engine_tables(float(F.alpha), float(F.beta), os.path.join(a.cache, f"rt_tables_{law}.npz"), a.procs)
    print(law, "alpha", F.alpha, "beta", F.beta, "extra ulps", t["extra_ulps"].tolist())


def pairs(a):
    """Pair lists for cert_core --diag: diag_mismatch.txt (slot, reference decision) of every slot whose no-deadline
    engine decision differs from the reference; diag_sample.txt (slot, candidate) of every pair evaluated by the
    reference in the first --sample slots."""
    for d in a.dirs:
        ref = np.load(f"{d}/ref.npz")
        fb = json.load(open(f"{d}/meta.json"))["fallback"]
        refd = np.where(ref["rejected"], -1, ref["decision"])
        mis = set()
        for f in sorted(glob.glob(f"{d}/run_*nodl*.txt")):
            r = _read_run(f)
            used, certd, _ = (np.array(x) for x in zip(*[_decode(int(c), fb) for c in r["code"]]))
            cd = np.where(certd, used, -1)
            mis |= {(int(t), int(refd[t])) for t in np.flatnonzero(refd != cd) if refd[t] >= 0}
        with open(f"{d}/diag_mismatch.txt", "w") as fh:
            for t, c in sorted(mis):
                fh.write(f"{t} {c}\n")
        ev = np.isfinite(ref["cert"])
        ev[a.sample:] = False
        with open(f"{d}/diag_sample.txt", "w") as fh:
            for t, c in zip(*np.nonzero(ev)):
                fh.write(f"{t} {c}\n")
        print(d, "mismatch pairs", len(mis), "sample pairs", int(ev.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="mode", required=True)
    e = sp.add_parser("export")
    e.add_argument("--pac", required=True)
    e.add_argument("--tau_c", type=float, required=True)
    e.add_argument("--eps", type=float, default=1e-3)
    e.add_argument("--slots", type=int, default=5000)
    e.add_argument("--V", type=float, default=10.0)
    e.add_argument("--seed", type=int, default=12701)
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--procs", type=int, default=8, help="processes of the mpmath table check")
    e.add_argument("--max_elems", type=float, default=1.5e7)
    e.add_argument("--cache", default=os.path.expanduser("~/jsac_paper1/results/e2/e2_7"))
    e.add_argument("--out", required=True)
    e.add_argument("--from_oracle", default=None, help="E3-2: export the states of this E2-5 oracle prefix (Q = 0)")
    s = sp.add_parser("summarize")
    s.add_argument("--dirs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    t = sp.add_parser("tables")
    t.add_argument("--procs", type=int, default=8)
    t.add_argument("--cache", default=os.path.expanduser("~/jsac_paper1/results/e2/e2_7"))
    q = sp.add_parser("pairs")
    q.add_argument("--dirs", nargs="+", required=True)
    q.add_argument("--sample", type=int, default=300)
    a = ap.parse_args()
    {"export": export, "summarize": summarize, "tables": tables, "pairs": pairs}[a.mode](a)
