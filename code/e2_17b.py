"""E2-17b (preregistration_E2.md, deviation log item 14): price of the posterior bracketing. Descriptive, no criterion.

States: the 2000 E2-5 states (seed 12501, offset 0 dB, tau = 1, sigma_e = 0.01) of one oracle file (GG law; tau_c 10 or
2.5 ms), read from the stored file (Chat, I8: the observations the E2-5 certificates were computed from).
For every state and every allocator candidate (66), with the SAME geometry table (bin, lower edge, Ghat rows of
pac.PacTable.lookup) and the SAME scintillation engine (rt.Tables xi_down / psi_up, finest node set of rt.Levels for
the W-integral of Theorem 2), the scintillation bounds Btil(c) at the 17 levels are computed twice:
  cells   as implemented (pac.certificate): GIG posterior of u = ln X_{t-tau} from all 8 carriers bracketed by
          rt.obs_prepare (J = 16 cells on +-7 sd, upper cell masses, tail mass counted as loss 1), each cell evaluated
          at its protected corner (lowest x of the cell, lowest Y_n = I_n / x_upper; copulas read down from
          rt.ObsTables). Evaluated with e2_delay.fast_levels (bitwise equal to ac.strat_levels); combined with Ghat it
          must reproduce the stored certificate `cert`.
  exact   the GIG posterior integral by high-resolution quadrature: composite Gauss-Legendre on
          [u* - W sd, u* + W sd] (u*, sd: mode and curvature scale of rt.obs_prepare), --panels x --gl nodes; weights
          normalised by the same quadrature; at each node u_i the conditional bound at the exact point
          X_{t-tau} = e^{u_i}, Y_{n,t-tau} = I_n e^{-u_i} (copulas Phi^{-1}(F(.)) computed exactly with
          torch.special.gammainc / ndtri). Mass outside +-W sd is not added; its rigorous tangent-line bound
          (formula of rt.obs_prepare at +-W) is reported.
  cert = pac.combine(Btil, Ghat) for both. Convergence of the quadrature: --check_states states are recomputed with
  --check_factor times more panels; the maximal relative change of cert_exact is reported.
Analysis: ratio cert_cells / cert_exact (median, p90) on pair sets fixed before the run:
  primary   pairs with cert_exact <= 1e-2 (the range where certification decisions at eps 1e-3 / 1e-2 are made)
  secondary all pairs with cert_exact < 1; pairs with >= 10 oracle losses (the E2-17 pair set); rate >= 6 candidates
  also value / p_oracle on pairs with >= 10 oracle losses (as E2-17) for both versions;
  allocator ('ours' rule of e2_oracle.py, Q = 1, V = 10): mean rate (incl. fallback) at eps 1e-3 and 1e-2 with each
  version, states whose choice changes, and violations of the exact version (accepted and one-sided exact binomial
  p-value of H0: p(u_sel) <= eps below 0.01, as E2-5).
Usage: python3 e2_17b.py --tau_c 10 --out <prefix>   (law GG: LAW must be unset)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

import alloc_common as ac
import e2_delay as ed
import e2_oracle as eo
import gpu_channel as gc
import pac as pm
import rtcert as rt
from e1_delay import MODESETS, rho_of

DT = torch.float64
SE = 0.01
TAU = 1
EPS = (1e-2, 1e-3)
Q_SEL = 1.0
CLAMP = 38.0


def gl_nodes(W, panels, q, dev):
    """Composite Gauss-Legendre nodes / weights on [-W, W] (standardised u)."""
    x, w = np.polynomial.legendre.leggauss(q)
    e = np.linspace(-W, W, panels + 1)
    h = (e[1:] - e[:-1]) / 2
    c = (e[1:] + e[:-1]) / 2
    xs = (c[:, None] + h[:, None] * x[None, :]).reshape(-1)
    ws = (h[:, None] * w[None, :]).reshape(-1)
    return torch.tensor(xs, dtype=DT, device=dev), torch.tensor(ws, dtype=DT, device=dev)


def exact_nodes(I_all, alpha, beta, xs, ws, W):
    """Quadrature of the GIG posterior of u = ln X given all carriers: nodes u (B, N), normalised weights (B, N),
    tangent-line bound of the mass outside +-W sd (B,)."""
    B, M = I_all.shape
    a = alpha - M * beta
    Q = I_all.sum(1)
    us = torch.log((a + torch.sqrt(a * a + 4 * alpha * beta * Q)) / (2 * alpha))
    sd = 1.0 / torch.sqrt(alpha * torch.exp(us) + beta * Q * torch.exp(-us))
    u = us[:, None] + sd[:, None] * xs[None, :]
    l = lambda v: a * v - alpha * torch.exp(v) - beta * Q[:, None] * torch.exp(-v)
    dl = lambda v: a - alpha * torch.exp(v) + beta * Q[:, None] * torch.exp(-v)
    lmax = l(us[:, None])
    e = torch.exp(l(u) - lmax) * ws[None, :] * sd[:, None]
    Z = e.sum(1)
    ends = us[:, None] + sd[:, None] * torch.tensor([-W, W], dtype=DT, device=I_all.device)[None, :]
    ee = torch.exp(l(ends) - lmax)
    tails = ee[:, 0] / dl(ends[:, :1])[:, 0] + ee[:, 1] / (-dl(ends[:, 1:])[:, 0])
    return u, e / Z[:, None], tails / Z


def copula(shape_a, z):
    """Phi^{-1}(F(z)) of the unit-mean Gamma(shape_a, 1/shape_a) law, clamped to +-CLAMP."""
    return torch.clamp(torch.special.ndtri(torch.special.gammainc(torch.full_like(z, shape_a), shape_a * z)),
                       -CLAMP, CLAMP)


def levels_nodes(tab, grid, t0, k, ux, vy, mass, rho_tau, sqc):
    """Btil at the levels, (B, K), for the exact posterior: ux (B, N) copula of X_{t-tau} at the nodes, vy (B, N, n)
    copulas of Y_{n,t-tau} = I_n / x at the nodes, mass (B, N) normalised quadrature weights. Same elementwise
    operations as e2_delay.fast_levels (thresholds equal over the modes of R), without tail term."""
    B, n = t0.shape
    N = ux.shape[1]
    w, m, p1 = grid
    s = math.sqrt(1.0 - rho_tau * rho_tau)
    x = tab.xi_down(rho_tau * ux.reshape(-1)[:, None] + s * w[None, :])                    # (B N, nodes)
    lx = torch.log(torch.clamp(x, min=1e-300))[:, :, None]
    xle0 = x <= 0
    rv = rho_tau * vy.reshape(B * N, n)[:, None, :]
    out = torch.empty((B, sqc.numel()), dtype=t0.dtype, device=t0.device)
    for ci in range(sqc.numel()):
        tt = (t0[:, :1] / sqc[ci]).repeat_interleave(N, 0)
        ps = tab.psi_up(torch.log(tt)[:, None, :] - lx)
        h = rt.tail_at_least(rt.Phi((ps - rv) / s), k).masked_fill_(xle0, 1.0)
        U = p1 + (h * m[None, :]).sum(-1)
        out[:, ci] = torch.clamp((U.reshape(B, N) * mass).sum(1), max=1.0)
    return out


def compute(o, n, F, cands, ptab, tab, otab, grid, rho_tau, xs, ws, W, batch, chunk_rows, log_every=100):
    dev = gc.DEV
    nc, K = len(cands), len(ptab.levels)
    sqc = torch.sqrt(torch.tensor(ptab.levels, dtype=DT, device=dev))
    Bcell, Bex = np.empty((n, nc, K)), np.empty((n, nc, K))
    ccell, cex = np.empty((n, nc)), np.empty((n, nc))
    tailx = np.empty(n)
    Chat = torch.as_tensor(o["Chat"][:n], dtype=DT, device=dev)
    I8 = torch.as_tensor(o["I8"][:n], dtype=DT, device=dev)
    t0_ = time.time()
    for b0 in range(0, n, batch):
        sl = slice(b0, min(n, b0 + batch))
        C, I = Chat[sl], I8[sl]
        B = C.shape[0]
        d2 = {ms: gc.delta2(C[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
        prep = rt.obs_prepare(otab, I, F.alpha, F.beta, 16)
        u, mass, tl = exact_nodes(I, F.alpha, F.beta, xs, ws, W)
        tailx[sl] = tl.cpu().numpy()
        uxe = copula(F.alpha, torch.exp(u))                                    # (B, N)
        for ci, c in enumerate(cands):
            d = d2[c["ms"]][:, c["ridx"]]
            f = d.min(1).values
            G, ell, bi = ptab.lookup(c["ms"], c["modes"], SE, TAU, f)
            cols = [gc.TX8.index(m) for m in c["modes"]]
            IR = I[:, cols]
            nR = IR.shape[1]
            t0 = torch.where(ell > 0, torch.sqrt(gc.GTH / (c["snr"] * torch.clamp(ell, min=1e-300))),
                             torch.full_like(ell, 1e150))[:, None].expand(-1, nR).contiguous()
            ctx = ed.Ctx(tab, otab, grid, False, 0)
            Bc = ed.scint_levels(ctx, t0, c["k"], IR, prep, rho_tau, ptab.levels, sqc)
            vye = copula(F.beta, IR[:, None, :] * torch.exp(-u)[:, :, None])           # (B, N, n)
            rows = max(1, int(chunk_rows // (u.shape[1] * grid[0].numel() * nR)))
            Be = torch.cat([levels_nodes(tab, grid, t0[i:i + rows], c["k"], uxe[i:i + rows], vye[i:i + rows],
                                         mass[i:i + rows], rho_tau, sqc) for i in range(0, B, rows)], 0)
            Bcell[sl, ci], Bex[sl, ci] = Bc.cpu().numpy(), Be.cpu().numpy()
            ccell[sl, ci] = pm.combine(Bc, G).cpu().numpy()
            cex[sl, ci] = pm.combine(Be, G).cpu().numpy()
        if (b0 // batch) % max(1, log_every // batch) == 0 or sl.stop == n:
            pk = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            print(f"  {sl.stop}/{n} states {time.time() - t0_:.0f}s GPU peak {pk:.2f} GiB", flush=True)
    return Bcell, Bex, ccell, cex, tailx


def qstats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
            "p10": float(np.quantile(x, 0.1)), "min": float(x.min()), "max": float(x.max())}


def main(a):
    t_all = time.time()
    dev = gc.DEV
    torch.backends.cuda.matmul.allow_tf32 = False
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ext in (".json", ".npz"):
        if os.path.exists(a.out + ext):
            raise SystemExit(f"{a.out + ext} exists (never overwritten)")
    F = gc.Field(a.s2)
    assert F.law == "gg", "E2-17b is preregistered for the GG law (unset LAW)"
    o = np.load(a.oracle)
    n = min(a.states, o["Chat"].shape[0])
    cands, fb = ac.candidates(0.0)
    ptab, pmeta = ed.load_pac(a.pac)
    tmeta = eo.table_meta(a.pac, F, a.tau_c, a.s2, False)
    tab, otab = rt.Tables(F.alpha, F.beta, dev), rt.ObsTables(F.alpha, F.beta, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]
    rho_tau = rho_of(a.tau_c) ** TAU
    xs, ws = gl_nodes(a.W, a.panels, a.gl, dev)
    print(f"e2_17b: law {F.law} tau_c {a.tau_c} rho^tau {rho_tau:.6f} states {n} oracle {a.oracle} table {a.pac} "
          f"quadrature {a.panels} x {a.gl} GL nodes on +-{a.W} sd; check {a.check_states} states x{a.check_factor}",
          flush=True)
    t0 = time.time()
    Bcell, Bex, ccell, cex, tailx = compute(o, n, F, cands, ptab, tab, otab, grid, rho_tau, xs, ws, a.W, a.batch,
                                            a.chunk_rows)
    t_main = time.time() - t0
    # quadrature convergence on the first check_states states
    conv = None
    if a.check_states > 0:
        m_ = min(a.check_states, n)
        xs2, ws2 = gl_nodes(a.W, a.panels * a.check_factor, a.gl, dev)
        _, _, _, cex2, tail2 = compute(o, m_, F, cands, ptab, tab, otab, grid, rho_tau, xs2, ws2, a.W, a.batch,
                                       a.chunk_rows)
        rel = np.abs(cex[:m_] - cex2) / np.maximum(cex2, 1e-300)
        relB = rel[cex2 <= 1e-2] if (cex2 <= 1e-2).any() else np.array([0.0])
        conv = {"states": m_, "panels_fine": a.panels * a.check_factor, "max_rel_change_all": float(rel.max()),
                "max_rel_change_cert_le_1e-2": float(relB.max()), "median_rel_change": float(np.median(rel)),
                "same_certified_sets": {str(e): bool(np.array_equal(cex[:m_] <= e, cex2 <= e)) for e in EPS}}
        print("quadrature convergence:", json.dumps(conv), flush=True)
    # ---------------------------------------------------------------------------------------------- analysis
    cert = o["cert"][:n]
    dd = np.abs(ccell - cert)
    repro = {"max_abs_diff": float(dd.max()), "max_rel_diff": float((dd / np.maximum(cert, 1e-300)).max()),
             "identical_fraction": float((ccell == cert).mean()),
             "certified_set_identical": {str(e): bool(np.array_equal(ccell <= e, cert <= e)) for e in EPS}}
    L = o["losses"][:n].astype(float)
    nf = float(o["nf"])
    ph = L / nf
    rate = np.array([c["rate"] for c in cands], float)
    hic = np.broadcast_to(np.array([c["rate"] >= 6 for c in cands]), L.shape)
    ratio = ccell / np.maximum(cex, 1e-300)
    pos = cex > 0
    sets_ = {"primary_cert_exact_le_1e-2": pos & (cex <= 1e-2),
             "cert_exact_lt_1": pos & (cex < 1.0),
             "L_ge_10": pos & (L >= 10),
             "hi_rate_ge_6_cert_exact_le_1e-2": pos & (cex <= 1e-2) & hic,
             "cert_exact_le_1e-3": pos & (cex <= 1e-3)}
    rs = {k: qstats(ratio[m]) for k, m in sets_.items()}
    below1 = {"pairs_ratio_lt_1": int((ratio[pos] < 1.0).sum()),
              "pairs_ratio_lt_1_minus_1e-6": int((ratio[pos] < 1.0 - 1e-6).sum()),
              "min_ratio_all_pairs": float(ratio[pos].min()) if pos.any() else None}
    m10 = L >= 10
    vp = {"cells_over_p_L_ge_10": qstats(ccell[m10] / ph[m10]), "exact_over_p_L_ge_10": qstats(cex[m10] / ph[m10])}
    ar = np.arange(n)
    alloc = {}
    for e in EPS:
        r_ = {}
        sels = {}
        for name, val in (("cells", ccell), ("exact", cex), ("stored", cert)):
            sel, acc = eo.select(val, e, Q_SEL, cands, fb)
            sels[name] = sel
            pv = eo.binom_pv(L[ar, sel], nf, e)
            viol = int((acc & (pv < eo.ALPHA_TEST)).sum())
            r_[name] = {"rate_mean_incl_fallback": float(rate[sel].mean()),
                        "accepted": int(acc.sum()), "violations": viol, "violation_prob_cp95": eo.cp_upper(viol, n),
                        "certified_pairs": int((val <= e).sum()),
                        "p_oracle_mean_selected_accepted": float(ph[ar, sel][acc].mean()) if acc.any() else None}
        r_["rate_change_exact_minus_cells"] = r_["exact"]["rate_mean_incl_fallback"] - r_["cells"]["rate_mean_incl_fallback"]
        r_["states_choice_changed"] = int((sels["exact"] != sels["cells"]).sum())
        r_["cells_equals_stored_selection"] = bool(np.array_equal(sels["cells"], sels["stored"]))
        osel, _ = eo.select(o["oracle_cp95"][:n], e, Q_SEL, cands, fb)
        r_["oracle_cp_rate"] = float(rate[osel].mean())
        alloc[f"eps={e:g}"] = r_
    timing = {"main_s": t_main, "total_s": time.time() - t_all,
              "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None}
    out = {"experiment": "E2-17b price of the posterior bracketing (descriptive; preregistration_E2.md item 14)",
           "law": F.law, "alpha": F.alpha, "beta": F.beta, "tau_c": a.tau_c, "rho_tau": rho_tau, "tau": TAU,
           "sigma_e": SE, "states": n, "oracle_file": a.oracle, "pac_table": a.pac, "pac_table_meta": tmeta,
           "quadrature": {"panels": a.panels, "gl_per_panel": a.gl, "W_sd": a.W, "nodes": int(xs.numel()),
                          "outside_mass_bound": qstats(tailx), "outside_mass_bound_max": float(tailx.max())},
           "convergence": conv, "reproduction_cells_vs_stored_cert": repro,
           "ratio_cells_over_exact": rs, "ratio_below_1": below1, "value_over_p_oracle": vp, "allocation_Q1_V10": alloc,
           "timing": timing}
    np.savez_compressed(a.out + ".npz", cert_cells=ccell, cert_exact=cex, Btil_cells=Bcell, Btil_exact=Bex,
                        outside_mass_bound=tailx, levels=np.array(ptab.levels))
    with open(a.out + ".json", "w") as fh:
        json.dump(eo.clean(out), fh, indent=1)
    print("reproduction (cells vs stored cert):", json.dumps(repro), flush=True)
    for k, v in rs.items():
        print(f"ratio cells/exact {k:34s} {json.dumps(v)}", flush=True)
    print("ratio below 1:", json.dumps(below1), flush=True)
    print("value/p (L>=10):", json.dumps(eo.clean(vp)), flush=True)
    for e, r_ in alloc.items():
        print(f"{e}: rate cells {r_['cells']['rate_mean_incl_fallback']:.4f} exact {r_['exact']['rate_mean_incl_fallback']:.4f} "
              f"(change {r_['rate_change_exact_minus_cells']:+.4f}); choice changed {r_['states_choice_changed']}; "
              f"violations cells {r_['cells']['violations']} exact {r_['exact']['violations']}; "
              f"oracle_cp rate {r_['oracle_cp_rate']:.4f}", flush=True)
    print("timing", json.dumps(timing), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--results", default=os.path.expanduser("~/jsac_paper1/results/e2"))
    ap.add_argument("--oracle", default=None, help="default <results>/e2_oracle_gg_tc<tau_c>.npz")
    ap.add_argument("--pac", default=None, help="default <results>/pac_gg_tc<tau_c>.npz")
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--panels", type=int, default=16)
    ap.add_argument("--gl", type=int, default=8)
    ap.add_argument("--W", type=float, default=10.0)
    ap.add_argument("--check_states", type=int, default=100)
    ap.add_argument("--check_factor", type=int, default=4)
    ap.add_argument("--batch", type=int, default=25, help="states per batch")
    ap.add_argument("--chunk_rows", type=float, default=2e7, help="elements per exact-bound call (GPU memory)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.oracle = a.oracle or os.path.join(a.results, f"e2_oracle_gg_tc{a.tau_c:g}.npz")
    a.pac = a.pac or os.path.join(a.results, f"pac_gg_tc{a.tau_c:g}.npz")
    main(a)
