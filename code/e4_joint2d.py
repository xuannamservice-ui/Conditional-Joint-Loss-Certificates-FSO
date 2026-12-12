"""E4-1: selection-closed certificates from a two-dimensional geometry statistic per protected pair (copy of
e3_joint.py, E3-5, extended; preregistration_E4.md). A spec item 'ms:modes:step:max' adds an auxiliary coordinate,
the bin of f'_j = max_{n in R_j} delta_n^2(C_hat^{ms_j}) on every step-th edge of the same 46-bin edges; it enters the
joint cell Gamma but has no table and no candidates. Items without ':max' are as in E3-5 and must come first.

E3-5 documentation follows.

For a fixed list of protected pairs P = [(ms_1, R_1, step_1), ..., (ms_J, R_J, step_J)], the joint statistic of slot
t - tau is Gamma = (b_1, ..., b_J), b_j the bin of f_j = min_{n in R_j} delta_n^2(C_hat^{ms_j}) on every step_j-th edge
of the 46-bin edges of pac.py (pac.coarse_index). All mode sets use ONE noisy observation C_hat of the 11 x 8 matrix
(spec D1, as e2_oracle.observe). For a candidate u whose pair is P_j, the table entry is
    Ghat_j(c_k, gamma) = one-sided Clopper-Pearson upper limit of P(r_j < c_k | Gamma = gamma),
    r_j = min_{n in R_j} delta_n^2(C_t^{ms_j}) / ell_j,  ell_j = lower edge of b_j,
at level 1 - zeta / N_cells, N_cells = J x (number of joint cells) x (number of levels), running max over the levels,
entry 1 when b_j = 0. The certificate is pac.combine of the scintillation bounds at the thresholds of ell_j (exactly as
pac.certificate) with this row. Every candidate of the restricted allocator conditions on the same Gamma, so the
certified set, and hence the selection of any rule that uses (Gamma, I), is a function of (Gamma, I): on the
calibration event, P(L_t(u_t) | Gamma, I) <= eps on every certified slot (Lemma S8 with Gamma^u = Gamma).

mode calib: chains of Model B (tau = 1, sigma_e = 0.01), LAW from the environment (unset: GG-port).
mode eval:  E2-5 oracle files (stored C_hat-derived d2_*, I8, oracle loss counts of all 66 candidates): the restricted
            allocator with the joint certificates ('joint'), the same restriction with the deployed own-pair
            certificates ('own_restricted'), and the deployed allocator ('ours', stored certificates), scored with
            e2_oracle.policy_stats; pair-level tests of the joint certificates (e2_oracle.pair_stats).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

SE = 0.01
TAU = 1
ZETA = 0.05


def parse_stats(spec):
    """'M8:-1,1:1;M8:-1,1:2:max' -> [(ms, modes, step, kind), ...], kind 'min' (table) or 'max' (auxiliary)."""
    out = []
    for item in spec.split(";"):
        f = item.split(":")
        kind = f[3] if len(f) > 3 else "min"
        if kind not in ("min", "max"):
            raise SystemExit(f"bad statistic kind {kind}")
        out.append((f[0], tuple(int(x) for x in f[1].split(",")), int(f[2]), kind))
    kinds = [k for *_, k in out]
    if "max" in kinds and "min" in kinds[kinds.index("max"):]:
        raise SystemExit("table statistics (min) must precede auxiliary ones (max)")
    return out


def parse_pairs(spec):
    """table statistics only: [(ms, modes, step), ...]"""
    return [(ms, m, st) for ms, m, st, k in parse_stats(spec) if k == "min"]


def stat_of(d2, ix, kind):
    return d2[:, ix].min(1) if kind == "min" else d2[:, ix].max(1)


def pair_edges(edges_path, pairs):
    import pac
    d = np.load(edges_path)
    out = []
    for ms, modes, st in pairs:
        e = np.asarray(d[f"{ms}|{','.join(map(str, modes))}|{SE}"])
        out.append(e[pac.coarse_index(st, e.size)])
    return out


def radix(edges):
    nb = [e.size - 1 for e in edges]
    r = [1] * len(nb)
    for j in range(len(nb) - 2, -1, -1):
        r[j] = r[j + 1] * nb[j + 1]
    return nb, r


def joint_bins(fs, edges_t, nb, rad):
    """fs: list of (B,) tensors; returns per-pair bins (list) and joint cell index (B,)."""
    import torch
    bins, cell = [], None
    for f, e, n, r in zip(fs, edges_t, nb, rad):
        b = torch.clamp(torch.searchsorted(e, f, right=True) - 1, 0, n - 1)
        bins.append(b)
        cell = b * r if cell is None else cell + b * r
    return bins, cell


# ------------------------------------------------------------------------------------------------------- calibration
def calibrate(a):
    import torch
    import gpu_channel as gc
    import pac
    from e1_delay import MODESETS, RX11, noisy, rho_z
    dev = gc.DEV
    stats_all = parse_stats(a.pairs)
    pairs = parse_pairs(a.pairs)
    F = gc.Field(a.s2)
    rz = rho_z(F, a.tau_c)
    sqz = math.sqrt(1 - rz * rz)
    edges = pair_edges(a.edges, [(ms, m, st) for ms, m, st, _ in stats_all])
    nb, rad = radix(edges)
    ncell = int(np.prod(nb))
    K = len(pac.LEVELS)
    cs = torch.tensor(pac.LEVELS, dtype=torch.float64, device=dev)
    et = [torch.tensor(e, dtype=torch.float64, device=dev) for e in edges]
    rows = [gc.RX_ALL.index(m) for m in RX11]
    cols = {ms: [gc.TX8.index(m) for m in tx] for ms, tx in MODESETS.items()}
    idx = [[MODESETS[ms].index(m) for m in modes] for ms, modes, _ in pairs]
    idx_all = [[MODESETS[ms].index(m) for m in modes] for ms, modes, _, _ in stats_all]
    cnt = torch.zeros(ncell, dtype=torch.int64, device=dev)
    below = [torch.zeros((ncell, K), dtype=torch.int64, device=dev) for _ in pairs]
    gen = torch.Generator(device=dev)
    t0 = time.time()
    nbatch = a.chains // a.B
    for b in range(nbatch):
        gen.manual_seed(a.seed * 7919 + b)
        z = torch.randn((a.B, F.J), generator=gen, dtype=torch.float64, device=dev)
        C0 = F.coupling(z)[:, rows]
        z = rz * z + sqz * torch.randn(z.shape, generator=gen, dtype=torch.float64, device=dev)
        C1 = F.coupling(z)[:, rows]
        Ch = noisy(C0, SE, gen)                                    # one observation of the 11 x 8 matrix
        d2h, d2t = {}, {}
        for ms in {p[0] for p in stats_all}:
            d2h[ms] = gc.delta2(Ch[:, :, cols[ms]])
            d2t[ms] = gc.delta2(C1[:, :, cols[ms]])
        fs = [stat_of(d2h[ms], ix, kind).values for (ms, _, _, kind), ix in zip(stats_all, idx_all)]
        bins, cell = joint_bins(fs, et, nb, rad)
        cnt.index_add_(0, cell, torch.ones_like(cell))
        for j, ((ms, _, _), ix) in enumerate(zip(pairs, idx)):
            ell = et[j][bins[j]]
            num = d2t[ms][:, ix].min(1).values
            r = torch.where(ell > 0, num / torch.clamp(ell, min=1e-300), torch.full_like(num, float("inf")))
            below[j].index_add_(0, cell, (r[:, None] < cs[None, :]).to(torch.int64))
        if b % 20 == 0 or b == nbatch - 1:
            print(f"e3_joint calib batch {b + 1}/{nbatch} {time.time() - t0:.0f}s", flush=True)
    cnt = cnt.cpu().numpy()
    below = [x.cpu().numpy() for x in below]
    n_cells = len(pairs) * ncell * K
    lev = 1.0 - ZETA / n_cells
    flat = {"levels": np.array(pac.LEVELS), "nb": np.array(nb), "radix": np.array(rad), "count": cnt}
    own_bin = lambda j: (np.arange(ncell) // rad[j]) % nb[j]
    for j, (ms, modes, st) in enumerate(pairs):
        k, n = below[j], cnt[:, None]
        up = np.where(k >= n, 1.0, stats.beta.ppf(lev, k + 1, np.maximum(n - k, 1)))
        up = np.where(n == 0, 1.0, up)
        up[own_bin(j) == 0, :] = 1.0
        up = np.maximum.accumulate(up[:, ::-1], axis=1)[:, ::-1]
        tag = f"{j}|{ms}|{','.join(map(str, modes))}"
        flat[tag + "|G"] = up.astype(np.float64)
        flat[tag + "|below"] = below[j]
        flat[tag + "|edges"] = edges[j]
    for j in range(len(pairs), len(stats_all)):
        ms, modes, st, kind = stats_all[j]
        flat[f"{j}|{ms}|{','.join(map(str, modes))}|{kind}|edges"] = edges[j]
    np.savez_compressed(a.out + ".npz", **flat)
    occ = cnt[cnt > 0]
    meta = {"experiment": "E4-1 two-dimensional joint geometry tables", "pairs": a.pairs, "s2": a.s2, "law": F.law,
            "tau_c": a.tau_c, "tau": TAU, "sigma_e": SE, "chains": nbatch * a.B, "B": a.B, "seed": a.seed,
            "edges_file": a.edges, "nb": nb, "joint_cells": ncell, "occupied_cells": int(occ.size),
            "chains_per_occupied_cell_median": float(np.median(occ)) if occ.size else 0.0,
            "zeta": ZETA, "n_cells": n_cells, "cp_level": lev, "runtime_s": time.time() - t0}
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print("done", json.dumps(meta), flush=True)


# --------------------------------------------------------------------------------------------------------- evaluation
class JointTable:
    def __init__(self, path):
        self.d = np.load(path)
        self.meta = json.load(open(path[:-4] + ".json"))
        self.stats_all = parse_stats(self.meta["pairs"])
        self.pairs = parse_pairs(self.meta["pairs"])
        self.nb = [int(x) for x in self.d["nb"]]
        self.rad = [int(x) for x in self.d["radix"]]
        self.levels = tuple(float(x) for x in self.d["levels"])
        self.edges = [self.d[f"{j}|{ms}|{','.join(map(str, m))}|edges"] if k == "min" else
                      self.d[f"{j}|{ms}|{','.join(map(str, m))}|{k}|edges"]
                      for j, (ms, m, _, k) in enumerate(self.stats_all)]
        self.G = [self.d[f"{j}|{ms}|{','.join(map(str, m))}|G"] for j, (ms, m, _) in enumerate(self.pairs)]

    def index(self, ms, modes):
        for j, (m_, md, _) in enumerate(self.pairs):
            if m_ == ms and tuple(md) == tuple(modes):
                return j
        return None

    def cells(self, f_by_pair):
        """f_by_pair: list of (n,) arrays in pair order -> bins (list) and joint cells (n,)."""
        bins, cell = [], np.zeros(f_by_pair[0].shape[0], np.int64)
        for f, e, n, r in zip(f_by_pair, self.edges, self.nb, self.rad):
            b = np.clip(np.searchsorted(e, f, side="right") - 1, 0, n - 1)
            bins.append(b)
            cell += b * r
        return bins, cell


def evaluate(a):
    js = json.load(open(a.oracle + ".json"))
    st = js["settings"]
    if st["law"] == "gg":
        os.environ.pop("LAW", None)
    else:
        os.environ["LAW"] = st["law"]
    import torch
    import alloc_common as ac
    import e2_oracle as eo
    import gpu_channel as gc
    import pac
    import rtcert as rt
    dev = gc.DEV
    jt = JointTable(a.table)
    tm = jt.meta
    if abs(tm["tau_c"] - st["tau_c"]) > 1e-9 or abs(tm["s2"] - st["s2"]) > 1e-9 or str(tm["law"]) != str(
            gc.Field(st["s2"]).law) or st["tau"] != TAU:
        raise SystemExit(f"table {a.table} does not match the oracle file {a.oracle}")
    F = gc.Field(st["s2"])
    d = np.load(a.oracle + ".npz")
    cands, fb = ac.candidates(st["snr_offset"])
    nc = len(cands)
    n, nf = d["losses"].shape[0], int(d["nf"])
    L, D, cert_own, plug = d["losses"], d["deliv"], d["cert"], d["plug"]
    rate = np.array([c["rate"] for c in cands], float)
    pw = np.array([c["pw"] for c in cands], float)
    d2 = {ms: d["d2_" + ms] for ms in ("M8", "M6", "M4")}
    fpair = [stat_of(d2[ms], [ac.MODESETS[ms].index(m) for m in modes], kind) for ms, modes, _, kind in jt.stats_all]
    bins, cell = jt.cells(fpair)
    restr = [i for i, c in enumerate(cands) if jt.index(c["ms"], c["modes"]) is not None]
    # joint certificates (pac.certificate with the joint row and the coarse own lower edge)
    t0 = time.time()
    tab, otab = rt.Tables(F.alpha, F.beta, dev), rt.ObsTables(F.alpha, F.beta, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]
    rho_tau = eo.rho_of(st["tau_c"]) ** st["tau"]
    I8 = torch.as_tensor(d["I8"], dtype=torch.float64, device=dev)
    cj = np.full((n, nc), np.inf)
    for b0 in range(0, n, a.batch):
        sl = slice(b0, min(n, b0 + a.batch))
        prep = rt.obs_prepare(otab, I8[sl], F.alpha, F.beta, 16)
        for ci in restr:
            c = cands[ci]
            j = jt.index(c["ms"], c["modes"])
            G = torch.as_tensor(jt.G[j][cell[sl]], dtype=torch.float64, device=dev)
            ell = torch.as_tensor(jt.edges[j][bins[j][sl]], dtype=torch.float64, device=dev)
            IR = I8[sl][:, [gc.TX8.index(m) for m in c["modes"]]]
            t_ = torch.where(ell > 0, torch.sqrt(gc.GTH / (c["snr"] * torch.clamp(ell, min=1e-300))),
                             torch.full_like(ell, 1e150))
            t_ = t_[:, None].expand(-1, IR.shape[1]).contiguous()
            Bc = ac.strat_levels(tab, otab, grid, t_, c["k"], IR, prep, rho_tau, jt.levels)
            cj[sl, ci] = pac.combine(Bc, G).cpu().numpy()
    t_cert = time.time() - t0
    own_r = np.full((n, nc), np.inf)
    own_r[:, restr] = cert_own[:, restr]
    ar = np.arange(n)
    res = {}
    for e in a.eps:
        r = {"pairs_joint": eo.pair_stats(cj, L, nf, e), "policies": {}}
        for Q in a.Q:
            for name, sc in (("joint", cj), ("own_restricted", own_r), ("ours", cert_own)):
                sel, acc = eo.select(sc, e, Q, cands, fb)
                s, arr = eo.policy_stats(sel, acc, sc, L, D, nf, e, rate, pw, cert_own, plug)
                r["policies"][f"{name}|Q={Q:g}"] = s
        res[str(e)] = r
    out = {"experiment": "E4-1 two-dimensional joint-statistic (selection-closed) allocator on an oracle file",
           "oracle": a.oracle, "table": a.table, "table_meta": tm, "settings": st, "n_states": n, "n_f": nf,
           "restricted_candidates": restr, "fallback": fb, "cert_seconds": t_cert,
           "joint_cell_count_quantiles_of_states": np.quantile(np.load(a.table)["count"][cell],
                                                               [0, 0.01, 0.1, 0.5]).tolist(),
           "results": res}
    np.savez_compressed(a.out + ".npz", cert_joint=cj, cell=cell, bins=np.stack(bins, 1))
    with open(a.out + ".json", "w") as fh:
        json.dump(eo.clean(out), fh, indent=1)
    for e in a.eps:
        for key, s in res[str(e)]["policies"].items():
            print(f"eps={e:g} {key:22s} acc {s['accepted']:5d} viol {s['violations']:3d} rate {s['rate_mean']:.3f} "
                  f"goodput {s['goodput_mean']:.3f} value_viol {s.get('value_violations')}", flush=True)
        pj = res[str(e)]["pairs_joint"]
        print(f"eps={e:g} joint pairs {pj['pairs']}", {k: v for k, v in pj.get('H0_p_le_value', {}).items()
                                                        if 'significant' in k}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("calib", "eval"))
    ap.add_argument("--pairs", default="M8:-1,1:1;M6:-1,1:1")
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, default=10.0)
    ap.add_argument("--chains", type=int, default=40000000)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=13501)
    ap.add_argument("--edges", default=None)
    ap.add_argument("--oracle", default=None, help="eval: E2-5 oracle prefix")
    ap.add_argument("--table", default=None, help="eval: joint table .npz")
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-2, 1e-3])
    ap.add_argument("--Q", type=float, nargs="+", default=[0.0])
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for x in (a.out + ".npz", a.out + ".json"):
        if os.path.exists(x):
            raise SystemExit(f"{x} exists; not overwritten")
    calibrate(a) if a.mode == "calib" else evaluate(a)
