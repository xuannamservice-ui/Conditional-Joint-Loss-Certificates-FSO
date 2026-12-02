"""E1-10 re-evaluation with the stratified certificate (deviation 12): same states (same generator calls as e1_oracle.py),
saved oracle loss counts reused."""
import argparse, json, math
import numpy as np, torch
from scipy import special, stats
import gpu_channel as gc, rtcert as rt, alloc_common as ac, strat as stm
from e1_delay import MODESETS, GeoTable, noisy, rho_of, sub

EPS = (1e-2, 1e-3)


def main(tau_c, n_states, seed, table, stable, oracle_npz, out):
    dev = gc.DEV
    F = gc.Field(2.5); al, be = F.alpha, F.beta
    rho = rho_of(tau_c)
    tab = rt.Tables(al, be, dev); lev = rt.Levels(dev); grid = lev.grids[lev.Ks[-1]]; geo = GeoTable(table)
    cands, fb = ac.candidates()
    gen = torch.Generator(device=dev).manual_seed(seed)
    z0 = torch.randn((n_states, F.J), generator=gen, dtype=torch.float64, device=dev)
    ux0 = torch.randn(n_states, generator=gen, dtype=torch.float64, device=dev)
    uy0 = torch.randn((n_states, 8), generator=gen, dtype=torch.float64, device=dev)
    Chat = noisy(sub(F.coupling(z0), gc.TX8), 0.01, gen)
    X0 = torch.tensor(stats.gamma.ppf(special.ndtr(ux0.cpu().numpy()), al, scale=1 / al), device=dev)
    Y0 = torch.tensor(stats.gamma.ppf(special.ndtr(uy0.cpu().numpy()), be, scale=1 / be), device=dev)
    obs = {"otab": rt.ObsTables(al, be, dev), "I8": X0[:, None] * Y0, "alpha": al, "beta": be, "J": 16}
    d2 = {ms: gc.delta2(Chat[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
    cert = ac.all_certificates(cands, d2, ux0, uy0, geo, 0.01, 1, rho, tab, grid, max(EPS), obs=obs,
                               strat=stm.StratTable(stable)).cpu().numpy()
    o = np.load(oracle_npz); losses = o["losses"]; n_f = int(o["n_f"])
    old = o["cert"]
    rate = np.array([c["rate"] for c in cands], float)
    res = {}
    for e in EPS:
        up = stats.beta.ppf(0.95, losses + 1, np.maximum(n_f - losses, 1))
        ok_or = up <= e
        pv = 1 - stats.binom.cdf(losses - 1, n_f, e)
        row = {}
        for name, C in (("single_margin", old), ("stratified", cert)):
            ok = C <= e
            best = np.where(ok.any(1), np.where(ok, rate, -1).max(1), np.nan)
            row[name] = {"rejection": float(1 - ok.any(1).mean()), "mean_rate": float(np.nanmean(best)) if ok.any() else None,
                         "certified_pairs": int(ok.sum()), "violations_vs_oracle": int((ok & (pv < 0.05)).sum())}
        row["oracle"] = {"rejection": float(1 - ok_or.any(1).mean()),
                         "mean_rate": float(np.nanmean(np.where(ok_or.any(1), np.where(ok_or, rate, -1).max(1), np.nan))),
                         "ok_pairs": int(ok_or.sum())}
        res[str(e)] = row
    json.dump({"tau_c": tau_c, "states": n_states, "n_f": n_f, "results": res}, open(out + ".json", "w"), indent=1)
    np.savez_compressed(out + ".npz", cert_strat=cert)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--states", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=9901)
    ap.add_argument("--table", required=True)
    ap.add_argument("--strat", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.tau_c, a.states, a.seed, a.table, a.strat, a.oracle, a.out)
