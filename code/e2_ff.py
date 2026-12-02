"""E2-9 (preregistration_E2.md, section 4): delayed PAC certificate on wave-optics frozen-flow slot pairs
(splitstep_ff.py run shards), i.e. a cross-model temporal validation: the certificate assumes Model B (Gaussian-copula
AR(1) scintillation with rho = exp(-(T_f / tau_c)^{5/3}), PAC geometry tables calibrated on Model-B chains), the data
come from split-step propagation through Kolmogorov screens translated by Taylor frozen flow.

Per pair (slot t-1, slot t), lag tau = 1, sigma_e = 0.01 (spec D1, A5'):
  observation at t-1   G_hat = max(G_tt(t-1) (1 + 0.01 E), 0) entrywise (E i.i.d. N(0,1), own generator --seed) on the
                       11 ports -5..5 and the 8 carriers; powers I8 = Pap(t-1) / Pap_vac (an_e18b.vacuum_pap)
                       WO law (LAW = wo json): J = I8 / eta, C_hat = G_hat diag(1/J); posterior and I_R use J
                       GG law (LAW unset):     J = I8,       C_hat = G_hat diag(1/I8)
  posterior            GIG posterior of X_{t-1} from all 8 carriers with the law's alpha, beta (rt.obs_prepare, 16
                       subintervals); copula correlation rho^tau with Model B's rho of --tau_c
  configurations       e1_delay.EVAL_CFGS (T8R11 at -5 dB, T6R11 at -10 dB from snr0(M)) x EVAL_SETS ((-1,+1), k = 2;
                       repetition on (+-1,+-2), k = 4)
  certificate          pac.certificate on the finest node set (K = 17 levels of the table); computed with
                       e2_delay.pac_parts + pac.combine (bitwise identical rearrangement, checked against
                       pac.certificate itself on the first CHECK pairs of every configuration; the run stops on a
                       difference > 1e-12). The single-level ablation pac.single_level is stored as pac_k1.
  true loss at t       MMSE SINR of G_tt(t) (ports -5..5, columns of the active set) at the candidate SNR below gamma_th
                       for at least k of the protected modes.
Report per eps in (1e-2, 1e-3) and configuration: fraction certified, losses on certified, mean certificate on
certified; validity test: blocks of --block consecutive pairs (pairs are independent), D_b = sum over certified pairs
of block b of (loss - certificate); one-sided t test of H0: E D_b <= 0 at 5% (and the normal z of sum D against
sqrt(sum B (1 - B)) for reference). Pooled over configurations as well (D_b summed over configurations).
Diagnostic of the geometry part (not a criterion): per configuration, the observed rate of {r < c} with
r = min_{n in R} delta_n^2(C_t) / ell (C_t = G_tt(t) diag(1/J_t), the TRUE coupling at t under the same law) against
the mean table value Ghat(c, S) over the same pairs, for c in DIAG_C.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse                                                                   # noqa: E402
import glob                                                                       # noqa: E402
import json                                                                       # noqa: E402
import math                                                                       # noqa: E402
import time                                                                       # noqa: E402

import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from scipy import stats                                                           # noqa: E402

import an_e18b                                                                    # noqa: E402
import gpu_channel as gc                                                          # noqa: E402
import pac as pm                                                                  # noqa: E402
import rtcert as rt                                                               # noqa: E402
from e1_delay import EPS, EVAL_CFGS, EVAL_SETS, MODESETS, noisy, rho_of, sub      # noqa: E402
from e2_delay import Ctx, law_id, load_pac, pac_parts                             # noqa: E402

TAU = 1
SIG = 0.01
CHECK = 256
CHECK_TOL = 1e-12
DIAG_C = (1.0, 0.5, 0.1)


def load_pairs(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    d = {k: [] for k in ("G_tt0", "G_tt1", "Pap0", "Pap1")}
    for f in files:
        z = np.load(f)
        for k in d:
            d[k].append(z[k])
    return {k: np.concatenate(v) for k, v in d.items()}, files


def block_test(D):
    """One-sided t test of H0: E D_b <= 0 over blocks; returns (mean, sd, t, p)."""
    nb = D.size
    m = float(D.mean())
    sd = float(D.std(ddof=1)) if nb > 1 else float("nan")
    if not (sd > 0):
        return m, sd, (math.inf if m > 0 else -math.inf), (0.0 if m > 0 else 1.0)
    t = m / (sd / math.sqrt(nb))
    return m, sd, t, float(stats.t.sf(t, nb - 1))


def main(a):
    t0 = time.time()
    dev = gc.DEV
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    F = gc.Field(a.s2)
    al, be = F.alpha, F.beta
    eta = F.eta.cpu().numpy() if F.eta is not None else np.ones(8)
    rho = rho_of(a.tau_c)
    tab = rt.Tables(al, be, dev)
    otab = rt.ObsTables(al, be, dev)
    lev = rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]
    ctx = Ctx(tab, otab, grid, False, a.chunk)
    ptab, pmeta = load_pac(a.pac)
    ref = pm.PacTable(a.pac)
    psq = torch.sqrt(torch.tensor(ptab.levels, dtype=torch.float64, device=dev))
    warns = []
    if pmeta:
        if law_id(pmeta.get("law", "gg")) != law_id(F.law):
            warns.append(f"table law {pmeta.get('law')} != evaluated law {F.law}")
        if abs(float(pmeta.get("tau_c", a.tau_c)) - a.tau_c) > 1e-12:
            warns.append(f"table tau_c {pmeta.get('tau_c')} != {a.tau_c}")
        if abs(float(pmeta.get("s2", a.s2)) - a.s2) > 1e-12:
            warns.append(f"table s2 {pmeta.get('s2')} != {a.s2}")
    else:
        warns.append("no json next to the table")
    for w in warns:
        print("WARNING", w, flush=True)

    d, files = load_pairs(a.data)
    meta_path = sorted(glob.glob(a.data))[0].rsplit("_", 1)[0] + ".json"
    dmeta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if dmeta and abs(float(dmeta.get("tau_c_ms", a.tau_c)) - a.tau_c) > 1e-12:
        warns.append(f"data tau_c {dmeta.get('tau_c_ms')} != {a.tau_c}")
        print("WARNING", warns[-1], flush=True)
    n = d["G_tt0"].shape[0]
    if a.n:
        n = min(n, a.n)
    nblk = n // a.block
    if nblk < 2:
        raise ValueError(f"{n} pairs: fewer than 2 blocks of {a.block}")
    n = nblk * a.block                                          # whole blocks only
    pv = an_e18b.vacuum_pap(a.s2)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    print(f"e2_ff law={F.law} alpha={al:.4g} beta={be:.4g} tau_c={a.tau_c} rho={rho:.6f} tau={TAU} sigma_e={SIG} "
          f"pairs={n} blocks={nblk}x{a.block} files={len(files)} pac={a.pac} seed={a.seed}", flush=True)

    combos = []
    for cname, (ms, off) in EVAL_CFGS.items():
        tx = MODESETS[ms]
        for sname, (modes, k) in EVAL_SETS.items():
            if all(m in tx for m in modes):
                combos.append((cname, ms, gc.snr0(len(tx)) * 10 ** (off / 10), sname, tuple(modes), k,
                               [tx.index(m) for m in modes], [gc.TX8.index(m) for m in modes]))
    keys = [f"{c[0]}|{c[3]}" for c in combos]
    store = {key: {q: [] for q in ("pac", "pac_k1", "lost", "f", "bin")} for key in keys}
    dg = {key: {"r_below": np.zeros(len(DIAG_C)), "G_sum": np.zeros(len(DIAG_C)), "n": 0} for key in keys}
    lidx = [list(ptab.levels).index(c) for c in DIAG_C]
    check = {"pairs_per_configuration": min(n, CHECK), "max_abs_diff": {"pac": 0.0, "pac_k1": 0.0}, "tolerance": CHECK_TOL}
    nbad = 0
    eta_t = torch.tensor(eta, dtype=torch.float64, device=dev)
    pv_t = torch.tensor(pv, dtype=torch.float64, device=dev)
    for i0 in range(0, n, a.batch):
        sl = slice(i0, min(n, i0 + a.batch))
        g0 = torch.tensor(d["G_tt0"][sl], dtype=torch.float64, device=dev)
        g1 = torch.tensor(d["G_tt1"][sl], dtype=torch.float64, device=dev)
        J0 = torch.tensor(d["Pap0"][sl], dtype=torch.float64, device=dev) / pv_t / eta_t
        J1 = torch.tensor(d["Pap1"][sl], dtype=torch.float64, device=dev) / pv_t / eta_t
        Ghat = noisy(sub(g0, gc.TX8), SIG, gen)                 # (B, 11, 8), observation of slot t-1
        Chat = Ghat / J0[:, None, :]
        Ct = sub(g1, gc.TX8) / J1[:, None, :]                   # true coupling at t (diagnostic only)
        G1 = sub(g1, gc.TX8)
        prep = rt.obs_prepare(otab, J0, al, be, 16)
        fail, d2h, d2t = {}, {}, {}
        for cname, (ms, off) in EVAL_CFGS.items():
            cols = [gc.TX8.index(m) for m in MODESETS[ms]]
            fail[cname] = gc.sinr_mmse(G1[:, :, cols], gc.snr0(len(cols)) * 10 ** (off / 10)) < gc.GTH
            d2h[ms] = gc.delta2(Chat[:, :, cols])
            d2t[ms] = gc.delta2(Ct[:, :, cols])
        for (cname, ms, snr, sname, modes, k, idx, rcols), key in zip(combos, keys):
            lost = fail[cname][:, idx].sum(1) >= k
            d2 = d2h[ms][:, idx]
            bad = ~(d2 > 0) | ~torch.isfinite(d2)
            nbad += int(bad.sum())
            d2 = torch.where(bad, torch.zeros_like(d2), d2).contiguous()
            f = d2.min(1).values
            IR = J0[:, rcols].contiguous()
            G, ell, bi, Bc = pac_parts(ctx, ptab, psq, ms, modes, SIG, TAU, f, snr, k, IR, prep, rho ** TAU)
            vals = {"pac": pm.combine(Bc, G), "pac_k1": pm.single_level(Bc, G)}
            if i0 == 0:
                for j0 in range(0, min(n, CHECK), 64):
                    s2_ = slice(j0, min(n, CHECK, j0 + 64))
                    from alloc_common import prep_sub
                    rc, rk = pm.certificate(tab, otab, [grid], prep_sub(prep, s2_), IR[s2_], snr, k, f[s2_], ref, ms,
                                            modes, SIG, TAU, rho ** TAU, ablation=True)
                    for nm, rv in (("pac", rc), ("pac_k1", rk)):
                        check["max_abs_diff"][nm] = max(check["max_abs_diff"][nm],
                                                        float((rv - vals[nm][s2_]).abs().max()))
            st = store[key]
            st["pac"].append(vals["pac"].cpu().numpy())
            st["pac_k1"].append(vals["pac_k1"].cpu().numpy())
            st["lost"].append(lost.cpu().numpy())
            st["f"].append(f.cpu().numpy())
            st["bin"].append(bi.cpu().numpy().astype(np.int16))
            ok = ell > 0
            r = d2t[ms][:, idx].min(1).values / torch.clamp(ell, min=1e-300)
            cs = torch.tensor(DIAG_C, dtype=torch.float64, device=dev)
            dg[key]["r_below"] += ((r[:, None] < cs[None, :]) & ok[:, None]).sum(0).cpu().numpy()
            dg[key]["G_sum"] += (G[:, lidx] * ok[:, None]).sum(0).cpu().numpy()
            dg[key]["n"] += int(ok.sum())
        if i0 == 0:
            dm = max(check["max_abs_diff"].values())
            print(f"pac.certificate check on {check['pairs_per_configuration']} pairs x {len(combos)} configurations: "
                  f"max |diff| {check['max_abs_diff']}", flush=True)
            if dm > CHECK_TOL:
                raise RuntimeError(f"certificate differs from pac.certificate by {dm}")
        if (i0 // a.batch) % 10 == 0:
            print(f"{min(n, i0 + a.batch)}/{n} pairs {time.time() - t0:.0f}s", flush=True)

    flat, res = {}, {}
    for key in keys:
        st = {q: np.concatenate(v) for q, v in store[key].items()}
        for q, v in st.items():
            flat[f"{key}|{q}"] = v
    pooled_D = {m: {e: np.zeros(nblk) for e in EPS} for m in ("pac", "pac_k1")}
    for key in keys:
        L = flat[f"{key}|lost"].astype(float)
        res[key] = {"pairs": n, "losses_all": int(L.sum()), "loss_rate_all": float(L.mean()),
                    "geometry_diag": {"levels": list(DIAG_C), "pairs_bin_gt0": dg[key]["n"],
                                      "rate_r_below_c": (dg[key]["r_below"] / max(dg[key]["n"], 1)).tolist(),
                                      "mean_Ghat_c": (dg[key]["G_sum"] / max(dg[key]["n"], 1)).tolist()}}
        for m in ("pac", "pac_k1"):
            B = flat[f"{key}|{m}"]
            res[key][m] = {}
            for e in EPS:
                c = B <= e
                nc = int(c.sum())
                lc = int((L * c).sum())
                sb = float((B * c).sum())
                D = ((L - B) * c).reshape(nblk, a.block).sum(1)
                pooled_D[m][e] += D
                mD, sdD, tD, pD = block_test(D)
                zden = math.sqrt(max(float((B * (1 - B) * c).sum()), 1e-300))
                res[key][m][str(e)] = {
                    "certified": nc, "cert_frac": nc / n, "losses_cert": lc, "loss_rate_cert": lc / max(nc, 1),
                    "mean_cert": sb / max(nc, 1), "sum_cert": sb,
                    "cp95_upper_loss_rate_cert": float(stats.beta.ppf(0.95, lc + 1, max(nc - lc, 1))) if nc else None,
                    "block_mean_D": mD, "block_sd_D": sdD, "t": tD, "p_one_sided": pD, "rejected_5pct": bool(pD < 0.05),
                    "z_sum": float((lc - sb) / zden)}
    pooled = {}
    for m in ("pac", "pac_k1"):
        pooled[m] = {}
        for e in EPS:
            mD, sdD, tD, pD = block_test(pooled_D[m][e])
            nc = sum(res[k][m][str(e)]["certified"] for k in keys)
            lc = sum(res[k][m][str(e)]["losses_cert"] for k in keys)
            sb = sum(res[k][m][str(e)]["sum_cert"] for k in keys)
            pooled[m][str(e)] = {"certified": nc, "losses_cert": lc, "sum_cert": sb, "mean_cert": sb / max(nc, 1),
                                 "block_mean_D": mD, "block_sd_D": sdD, "t": tD, "p_one_sided": pD,
                                 "rejected_5pct": bool(pD < 0.05)}
    crit = {str(e): [k for k in keys if res[k]["pac"][str(e)]["certified"] > 0
                     and res[k]["pac"][str(e)]["rejected_5pct"]] for e in EPS}
    rt_ = time.time() - t0
    np.savez_compressed(a.out + ".npz", **flat)
    out = {"experiment": "E2-9 cross-model temporal validation on wave optics (e2_ff.py)", "s2": a.s2, "law": F.law,
           "alpha": al, "beta": be, "eta": eta.tolist(), "tau_c_ms": a.tau_c, "rho_modelB": rho, "tau": TAU,
           "sigma_e": SIG, "eps": EPS, "pairs": n, "block": a.block, "blocks": nblk, "noise_seed": a.seed,
           "data": a.data, "files": len(files), "data_meta": dmeta, "pac_table": {"path": a.pac, **pmeta},
           "warnings": warns, "vacuum_Pap": pv.tolist(), "cfgs": EVAL_CFGS,
           "sets": {k: [list(v[0]), v[1]] for k, v in EVAL_SETS.items()},
           "test": "blocks of consecutive pairs; D_b = sum over certified pairs of (loss - certificate); one-sided t "
                   "test of E D_b <= 0, rejected if p < 0.05",
           "criterion_rejections_pac": crit, "check_vs_pac_certificate": check,
           "nonpositive_or_nonfinite_delta2": nbad, "runtime_s": rt_,
           "gpu_peak_alloc_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None,
           "results": res, "pooled": pooled}
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    for key in keys:
        r = res[key]
        print(f"{key:16s} losses(all) {r['losses_all']:6d}  " + "  ".join(
            f"eps={e}: cert {r['pac'][str(e)]['cert_frac']:.4f} loss {r['pac'][str(e)]['losses_cert']} "
            f"meanB {r['pac'][str(e)]['mean_cert']:.3g} p {r['pac'][str(e)]['p_one_sided']:.3f}" for e in EPS)
              + f"  geom r<c {np.round(r['geometry_diag']['rate_r_below_c'], 5).tolist()} "
                f"Ghat {np.round(r['geometry_diag']['mean_Ghat_c'], 5).tolist()}", flush=True)
    print("pooled pac", json.dumps(pooled["pac"]), flush=True)
    print(f"rejections (pac): {crit}; done {rt_:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="shard pattern of splitstep_ff.py run, e.g. '.../ff_tc10_*.npz'")
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--pac", required=True)
    ap.add_argument("--seed", type=int, default=12911, help="generator of the estimation noise E")
    ap.add_argument("--block", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4000)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n", type=int, default=0, help="use only the first n pairs (0 = all)")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
