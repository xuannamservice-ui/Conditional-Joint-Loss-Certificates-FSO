"""Sanity check (not part of the confirmatory E2 runs; separate seed): coverage of the PAC certificate on stationary
states: fraction of states with a certified candidate and mean streams of the best certified candidate."""
import json, sys
import numpy as np, torch
from scipy import special, stats
import gpu_channel as gc, rtcert as rt, alloc_common as ac, pac
from e1_delay import MODESETS, noisy, sub, rho_of

def main(tau_c, table, n=1000, seed=777):
    F = gc.Field(2.5); dev = gc.DEV
    tab = rt.Tables(F.alpha, F.beta, dev); otab = rt.ObsTables(F.alpha, F.beta, dev); lev = rt.Levels(dev)
    P = pac.PacTable(table)
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn((n, F.J), generator=gen, dtype=torch.float64, device=dev)
    ux = torch.randn(n, generator=gen, dtype=torch.float64, device=dev); uy = torch.randn((n, 8), generator=gen, dtype=torch.float64, device=dev)
    Chat = noisy(sub(F.coupling(z), gc.TX8), 0.01, gen)
    X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), F.alpha, scale=1 / F.alpha), device=dev)
    Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), F.beta, scale=1 / F.beta), device=dev)
    I8 = X[:, None] * Y
    prep = rt.obs_prepare(otab, I8, F.alpha, F.beta, 16)
    cands, fb = ac.candidates()
    rho = rho_of(tau_c); grids = [lev.grids[K] for K in lev.Ks]
    d2 = {ms: gc.delta2(Chat[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
    cert = torch.empty((n, len(cands)), dtype=torch.float64, device=dev)
    for ci, c in enumerate(cands):
        IR = I8[:, [gc.TX8.index(m) for m in c["modes"]]]
        f = d2[c["ms"]][:, c["ridx"]].min(1).values
        cert[:, ci] = pac.certificate(tab, otab, grids, prep, IR, c["snr"], c["k"], f, P, c["ms"], tuple(c["modes"]), 0.01, 1, rho, thresholds=(1e-2, 1e-3))
    rate = torch.tensor([float(c["rate"]) for c in cands], dtype=torch.float64, device=dev)
    out = {"law": F.law, "tau_c": tau_c}
    for e in (1e-2, 1e-3):
        ok = cert <= e
        best = torch.where(ok, rate[None, :], torch.full_like(cert, -1)).max(1).values
        out[str(e)] = {"frac_states_certified": float(ok.any(1).float().mean()), "mean_streams_best": float(best[best >= 0].mean()) if bool((best >= 0).any()) else None,
                       "certified_pairs": int(ok.sum())}
    print(json.dumps(out))

if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2])
