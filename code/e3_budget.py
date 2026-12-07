"""E3-1: budget-matched comparison of the model-free conditional baselines (B1 Mondrian conformal, B2 nearest
neighbours, both as defined in e2_baselines.py) with the certificate.

mode gen:  calibration set of the model-free rules with N_st independent stationary states (seed keyed by
           (seed, state) as e2_oracle.draw_states) and n_c continuations per state; per state the features of
           e2_baselines (plug-in value of every candidate, summed pilot power S, f per protected pair) and the loss
           counts of all 66 candidates over the n_c continuations (MMSE failure events of e2_oracle.Oracle, common
           random numbers across candidates, each continuation drawn from the state's own conditional law).
           Budget: N_st independent states, N_st * n_c simulated continuations.
mode eval: B1 and B2 fitted on a gen file and scored on the main states of an E2-5 oracle file (stored oracle loss
           counts, n_f draws per state) with e2_oracle.policy_stats and the E2-15 strata; plus the deployed
           certificate recomputed with a PAC table of any chain count (--pac; 'ours').
B2 uses an exact k-d tree search (scipy cKDTree) in place of the brute-force search of e2_baselines (same neighbours
up to ties at the k-th distance).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402


def setup_law(law):
    if law in (None, "gg"):
        os.environ.pop("LAW", None)
    else:
        os.environ["LAW"] = law


def pair_list():
    import pac
    out = []
    for ms, lst in pac.all_sets().items():
        for modes, idx in lst:
            out.append((ms, tuple(modes), idx))
    return out


# --------------------------------------------------------------------------------------------------------------- gen
def gen(a):
    setup_law(None if a.law == "gg" else a.law)
    import torch
    import alloc_common as ac
    import e2_oracle as eo
    import gpu_channel as gc
    import rtcert as rt
    from e1_delay import MODESETS
    dev = gc.DEV
    F = gc.Field(a.s2)
    cands, fb = ac.candidates(a.snr_offset)
    nc = len(cands)
    pairs = pair_list()
    tab, lev = rt.Tables(F.alpha, F.beta, dev), rt.Levels(dev)
    grid = lev.grids[lev.Ks[-1]]
    rho = eo.rho_of(a.tau_c)
    orc = eo.Oracle(F, cands, 1, a.tau_c, 1, 1)                 # only its candidate groups and AR coefficients are used
    N, n_c = a.states, a.nc
    plug = np.empty((N, nc), np.float32)
    fpair = np.empty((N, len(pairs)), np.float32)
    S = np.empty(N)
    cnt = np.zeros((N, nc), np.uint16 if n_c > 255 else np.uint8)
    t0 = time.time()
    rows_per = max(1, a.rows // n_c)                              # states per GPU batch
    for s0 in range(0, N, rows_per):
        idx = range(s0, min(N, s0 + rows_per))
        b = len(idx)
        z, ux, uy, E = eo.draw_states(F.J, a.seed, idx)
        Chat, I8 = eo.observe(F, z, ux, uy, E)
        _, _, p, d2 = eo.values(F, cands, None, (tab, None, grid), Chat, I8, 1, rho, b, need_cert=False)
        plug[s0:s0 + b] = p
        S[s0:s0 + b] = I8.sum(1).cpu().numpy()
        for j, (ms, modes, ix) in enumerate(pairs):
            fpair[s0:s0 + b, j] = d2[ms][:, ix].min(1)
        # continuations: n_c per state, from the state's own conditional law (keyed by (seed, state, 3))
        g = torch.Generator(device=dev)
        g.manual_seed(eo.seed_int(a.seed, s0, 3))
        r = np.random.default_rng([int(a.seed), int(s0), 4])
        z0 = torch.as_tensor(z, dtype=torch.float64, device=dev).repeat_interleave(n_c, 0)
        zt = orc.rz * z0 + orc.sz * torch.randn(z0.shape, generator=g, dtype=torch.float64, device=dev)
        del z0
        C11 = F.coupling(zt)[:, eo.ROW0:eo.ROW0 + len(eo.RX11)]
        del zt
        u = r.standard_normal((b * n_c, 9))
        u[:, 0] = orc.rho_t * np.repeat(ux, n_c) + orc.s_t * u[:, 0]
        u[:, 1:] = orc.rho_t * np.repeat(uy, n_c, 0) + orc.s_t * u[:, 1:]
        XY = np.empty_like(u)
        XY[:, 0] = eo.gamma_q(u[:, 0], F.alpha)
        XY[:, 1:] = eo.gamma_q(u[:, 1:], F.beta)
        XYd = torch.as_tensor(XY, dtype=torch.float64, device=dev)
        I = XYd[:, :1] * XYd[:, 1:]
        lost = torch.zeros((b * n_c, nc), dtype=torch.float64, device=dev)
        for cols, eye, grps in orc.groups:
            G = C11[:, :, cols] * I[:, cols][:, None, :]
            GtG = G.transpose(-1, -2) @ G
            for snr, gidx, Rm, Om, kv, rv in grps:
                dd = torch.diagonal(torch.linalg.inv_ex(GtG + eye / snr)[0], dim1=-2, dim2=-1)
                f = (snr / dd - 1.0 < gc.GTH).to(torch.float64)
                lost[:, gidx] = ((f @ Rm) >= kv).to(torch.float64)
        cnt[s0:s0 + b] = lost.reshape(b, n_c, nc).sum(1).round().cpu().numpy().astype(cnt.dtype)
        if (s0 // rows_per) % 20 == 0:
            print(f"gen {s0 + b}/{N} states {time.time() - t0:.0f}s", flush=True)
    meta = {"experiment": "E3-1 calibration set of the model-free rules", "law": F.law, "s2": a.s2, "tau_c": a.tau_c,
            "snr_offset": a.snr_offset, "states": N, "n_c": n_c, "continuations": N * n_c, "seed": a.seed,
            "pairs": [[ms, list(m)] for ms, m, _ in pairs], "runtime_s": time.time() - t0,
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None}
    np.savez(a.out + ".npz", plug=plug, fpair=fpair, S=S, cnt=cnt, n_c=n_c)
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print("done", json.dumps(meta), flush=True)


# -------------------------------------------------------------------------------------------------------------- eval
def b2_tree(feat, cal_feat, cal_freq, k):
    from scipy.spatial import cKDTree
    n, nc, _ = feat.shape
    ph = np.empty((n, nc))
    for u in range(nc):
        xc = cal_feat[:, u, :].astype(np.float64)
        mu, sd = xc.mean(0), xc.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        tr = cKDTree((xc - mu) / sd)
        _, ix = tr.query((feat[:, u, :] - mu) / sd, k=k)
        ph[:, u] = cal_freq[ix, u].mean(1)
    return ph


def evaluate(a):
    js = json.load(open(a.oracle + ".json"))
    st = js["settings"]
    setup_law(st["law"])
    import torch  # noqa: F401  (CUDA chosen before e2_baselines, which hides the GPU for its own CPU-only runs)
    import gpu_channel as gc  # noqa: F401
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    import alloc_common as ac
    import e2_baselines as eb
    if cvd is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = cvd
    import e2_condrel as cr
    import e2_oracle as eo
    d = np.load(a.oracle + ".npz")
    cands, fb = ac.candidates(st["snr_offset"])
    nc = len(cands)
    L, D, plug, cert = d["losses"], d["deliv"], d["plug"], d["cert"]
    nf, n = int(d["nf"]), d["losses"].shape[0]
    rate = np.array([c["rate"] for c in cands], float)
    pw = np.array([c["pw"] for c in cands], float)
    S = d["I8"].sum(1)
    pairs = pair_list()
    pidx = {(ms, tuple(m)): j for j, (ms, m, _) in enumerate(pairs)}
    fmain = eb.fstat(cands, {ms: d["d2_" + ms] for ms in ("M8", "M6", "M4")})
    mind2 = d["d2_M8"].min(1)
    strata = {}
    for name, var, q in cr.STRATA:
        if var is None:
            strata[name] = {"idx": np.arange(n)}
        else:
            idx, _ = cr.lowest(S if var == "sumI" else mind2, q)
            strata[name] = {"idx": idx}
    feat = np.stack([np.broadcast_to(np.log(S)[:, None], plug.shape), np.log(fmain), np.log(plug)], -1)
    out = {"experiment": "E3-1 budget-matched baselines", "oracle": a.oracle, "settings": st, "n_states": n, "n_f": nf,
           "eps": a.eps, "Q": 0.0, "results": {}}
    ar = np.arange(n)

    def score(name, adm_or_cert, e, is_cert=False, extra=None):
        sc = adm_or_cert if is_cert else np.where(adm_or_cert, 0.0, 1.0)
        sel, acc = eo.select(sc, e if is_cert else 0.5, 0.0, cands, fb)
        s, _ = eo.policy_stats(sel, acc, None, L, D, nf, e, rate, pw, cert, plug)
        s.pop("selected_counts", None)
        s["strata"], _ = eb.strata_block(cr, strata, acc, L[ar, sel], nf, e)
        if extra:
            s.update(extra)
        return s

    for gfile in a.gen:
        g = np.load(gfile + ".npz")
        gm = json.load(open(gfile + ".json"))
        if abs(gm["tau_c"] - st["tau_c"]) > 1e-9 or str(gm["law"]) != str(st["law"] if st["law"] != "gg" else "gg") \
                or abs(gm["snr_offset"] - st["snr_offset"]) > 1e-9:
            raise SystemExit(f"{gfile} does not match the oracle settings")
        n_c = int(g["n_c"])
        cal_plug = g["plug"].astype(np.float64)
        cal_freq = g["cnt"].astype(np.float64) / n_c
        cal_S = g["S"]
        cal_f = np.stack([g["fpair"][:, pidx[(c["ms"], tuple(c["modes"]))]] for c in cands], 1).astype(np.float64)
        cal_feat = np.stack([np.broadcast_to(np.log(cal_S)[:, None], cal_plug.shape), np.log(cal_f),
                             np.log(cal_plug)], -1)
        key = f"N={gm['states']}|n_c={n_c}"
        t0 = time.time()
        ph = b2_tree(feat, cal_feat, cal_freq, a.k)
        res = {"states": gm["states"], "n_c": n_c, "continuations": gm["continuations"], "b2_seconds": time.time() - t0}
        for e in a.eps:
            lam, de, qe, ncell = eb.b1_fit(cal_plug, cal_freq, 1, cal_S, e, eo.LAM_GRID, True)
            adm1 = eb.b1_admissible(plug, S, lam, de, qe)
            res[str(e)] = {
                "B1": score("B1", adm1, e, extra={"cells_admitting": int(np.isfinite(lam).sum()),
                                                  "calib_states_per_cell_min_median_max":
                                                      [int(ncell.min()), float(np.median(ncell)), int(ncell.max())]}),
                "B2": score("B2", ph <= e, e)}
        out["results"][key] = res
        print(key, {e: {p: (res[str(e)][p]["accepted"], res[str(e)][p]["violations"], round(res[str(e)][p]["rate_mean"], 3))
                       for p in ("B1", "B2")} for e in a.eps}, flush=True)
    for e in a.eps:
        out["results"].setdefault("ours_stored", {})[str(e)] = score("ours", cert, e, is_cert=True)
    if a.pac:
        out["results"]["ours_pac"] = {}
        import torch
        import gpu_channel as gc
        import pac
        import rtcert as rt
        F = gc.Field(st["s2"])
        dev = gc.DEV
        Chat = torch.as_tensor(d["Chat"], dtype=torch.float64, device=dev)
        I8 = torch.as_tensor(d["I8"], dtype=torch.float64, device=dev)
        lev = rt.Levels(dev)
        tabs = (rt.Tables(F.alpha, F.beta, dev), rt.ObsTables(F.alpha, F.beta, dev), lev.grids[lev.Ks[-1]])
        for p in a.pac:
            pm = json.load(open(p[:-4] + ".json"))
            t0 = time.time()
            c2, _, _, _ = eo.values(F, cands, pac.PacTable(p), tabs, Chat, I8, st["tau"], eo.rho_of(st["tau_c"]) ** st["tau"],
                                    a.batch)
            r = {"chains": pm["chains"], "table": p, "seconds": time.time() - t0}
            for e in a.eps:
                r[str(e)] = score("ours", c2, e, is_cert=True)
            out["results"]["ours_pac"][f"chains={pm['chains']}"] = r
            print("ours", p, {e: (r[str(e)]["accepted"], r[str(e)]["violations"], round(r[str(e)]["rate_mean"], 3))
                              for e in a.eps}, flush=True)
    with open(a.out + ".json", "w") as fh:
        json.dump(eo.clean(out), fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("gen", "eval"))
    ap.add_argument("--law", default="gg", help="gen: 'gg' or the wo law json")
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, default=2.5)
    ap.add_argument("--snr_offset", type=float, default=0.0)
    ap.add_argument("--states", type=int, default=20000)
    ap.add_argument("--nc", type=int, default=2000, help="continuations per state")
    ap.add_argument("--seed", type=int, default=13601)
    ap.add_argument("--rows", type=int, default=20000, help="gen: continuations per GPU batch")
    ap.add_argument("--oracle", default=None)
    ap.add_argument("--gen", nargs="+", default=[])
    ap.add_argument("--pac", nargs="+", default=None)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for x in (a.out + ".npz", a.out + ".json"):
        if os.path.exists(x):
            raise SystemExit(f"{x} exists; not overwritten")
    gen(a) if a.mode == "gen" else evaluate(a)
