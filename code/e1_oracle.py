"""E1-10 (preregistration_E1.md): price of certification against an oracle that knows the full Model-B state.

For stationary states (z, u_X, u_Y) of slot t-1, the certificate decisions use C_hat_{t-1} (with sigma_e error) and
the scintillation copulas; the oracle estimates P(loss_t | z, u_X, u_Y) of every candidate from n_f future draws.
"""
import argparse, json, math, time
import numpy as np, torch
from scipy import special, stats
import gpu_channel as gc, rtcert as rt, alloc_common as ac
from e1_delay import MODESETS, GeoTable, noisy, rho_of, rho_z, sub

EPS = (1e-2, 1e-3)


def main(tau_c, n_states, n_f, chunk, seed, table, out):
    t0 = time.time(); dev = gc.DEV
    F = gc.Field(2.5); al, be = F.alpha, F.beta
    rho = rho_of(tau_c); sq = math.sqrt(1 - rho * rho)
    rz = rho_z(F, tau_c); sqz = torch.sqrt(1 - torch.as_tensor(rz, dtype=torch.float64, device=dev) ** 2)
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
    cert = ac.all_certificates(cands, d2, ux0, uy0, geo, 0.01, 1, rho, tab, grid, max(EPS), obs=obs).cpu().numpy()
    losses = np.zeros((n_states, len(cands)), dtype=np.int64)
    for s in range(n_states):
        cnt = torch.zeros(len(cands), dtype=torch.int64, device=dev)
        for c0 in range(0, n_f, chunk):
            b = min(chunk, n_f - c0)
            z = rz * z0[s][None, :] + sqz * torch.randn((b, F.J), generator=gen, dtype=torch.float64, device=dev)
            ux = rho * ux0[s] + sq * torch.randn(b, generator=gen, dtype=torch.float64, device=dev)
            uy = rho * uy0[s][None, :] + sq * torch.randn((b, 8), generator=gen, dtype=torch.float64, device=dev)
            C11 = sub(F.coupling(z), gc.TX8)
            X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=dev)
            Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), be, scale=1 / be), device=dev)
            fails = {}
            for ms, tx in MODESETS.items():
                cols = [gc.TX8.index(m) for m in tx]
                G = C11[:, :, cols] * (X[:, None] * Y[:, cols])[:, None, :]
                for pw in ac.POWER_LEVELS:
                    fails[(ms, pw)] = gc.sinr_mmse(G, gc.snr0(len(tx)) * pw * pw) < gc.GTH
            for ci, c in enumerate(cands):
                cnt[ci] += (fails[(c["ms"], c["pw"])][:, c["ridx"]].sum(1) >= c["k"]).sum()
        losses[s] = cnt.cpu().numpy()
        if s % 50 == 0:
            print(f"tau_c={tau_c} state {s + 1}/{n_states} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out + ".npz", cert=cert[: s + 1], losses=losses[: s + 1], n_f=n_f)
    np.savez_compressed(out + ".npz", cert=cert, losses=losses, n_f=n_f)
    rate = np.array([c["rate"] for c in cands], float)
    res = {}
    for e in EPS:
        up = stats.beta.ppf(0.95, losses + 1, np.maximum(n_f - losses, 1))
        ok_or = up <= e
        ok_c = cert <= e
        pv = 1 - stats.binom.cdf(losses - 1, n_f, e)          # P(Binom(n_f, e) >= losses)
        viol = ok_c & (pv < 0.05)
        best_or = np.where(ok_or.any(1), np.where(ok_or, rate, -1).max(1), np.nan)
        best_c = np.where(ok_c.any(1), np.where(ok_c, rate, -1).max(1), np.nan)
        res[str(e)] = {"oracle_rejection": float(1 - ok_or.any(1).mean()), "cert_rejection": float(1 - ok_c.any(1).mean()),
                       "mean_rate_oracle_on_both": float(np.nanmean(np.where(ok_c.any(1), best_or, np.nan))),
                       "mean_rate_cert": float(np.nanmean(best_c)),
                       "certified_but_oracle_significantly_above_eps": int(viol.sum()),
                       "certified_pairs": int(ok_c.sum()), "oracle_ok_pairs": int(ok_or.sum())}
    json.dump({"tau_c": tau_c, "states": n_states, "n_f": n_f, "seed": seed, "results": res,
               "runtime_s": time.time() - t0}, open(out + ".json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau_c", type=float, required=True)
    ap.add_argument("--states", type=int, default=1000)
    ap.add_argument("--nf", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=9901)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.tau_c, a.states, a.nf, a.chunk, a.seed, a.table, a.out)
