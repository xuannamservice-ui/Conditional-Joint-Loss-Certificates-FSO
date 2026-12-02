import os
"""Check: nested node-set stratified certificates give the same comparisons with eps as the finest grid."""
import math, time, torch, numpy as np
from scipy import special, stats
import gpu_channel as gc, rtcert as rt, alloc_common as ac, strat as stm
from e1_delay import MODESETS, GeoTable, noisy, rho_of, sub
R = os.environ.get("JSAC_RESULTS", os.path.expanduser("~/jsac_paper1/results"))
F = gc.Field(2.5); dev = gc.DEV; al, be = F.alpha, F.beta
tab = rt.Tables(al, be, dev); otab = rt.ObsTables(al, be, dev); lev = rt.Levels(dev)
geo = GeoTable(f"{R}/e1_calib_tc10.npz"); stab = stm.StratTable(f"{R}/e1_strat_tc10.npz")
cands, fb = ac.candidates(); n = 300
gen = torch.Generator(device=dev).manual_seed(5)
z = torch.randn((n, F.J), generator=gen, dtype=torch.float64, device=dev)
ux = torch.randn(n, generator=gen, dtype=torch.float64, device=dev); uy = torch.randn((n, 8), generator=gen, dtype=torch.float64, device=dev)
Chat = noisy(sub(F.coupling(z), gc.TX8), 0.01, gen)
X = torch.tensor(stats.gamma.ppf(special.ndtr(ux.cpu().numpy()), al, scale=1 / al), device=dev)
Y = torch.tensor(stats.gamma.ppf(special.ndtr(uy.cpu().numpy()), be, scale=1 / be), device=dev)
obs = {"otab": otab, "I8": X[:, None] * Y, "alpha": al, "beta": be, "J": 16}
d2 = {ms: gc.delta2(Chat[:, :, [gc.TX8.index(m) for m in tx]]) for ms, tx in MODESETS.items()}
EPS = (1e-2, 1e-3); rho = rho_of(10.0); grid = lev.grids[lev.Ks[-1]]
t0 = time.time(); A = ac.all_certificates(cands, d2, ux, uy, geo, 0.01, 1, rho, tab, grid, 1e-2, obs=obs, strat=stab); t1 = time.time()
B = ac.all_certificates(cands, d2, ux, uy, geo, 0.01, 1, rho, tab, grid, 1e-2, obs=obs, strat=stab,
                        nested=([lev.grids[K] for K in lev.Ks], EPS)); t2 = time.time()
for e in EPS:
    print(e, "same decisions", bool(((A <= e) == (B <= e)).all()), "certified", int((A <= e).sum()))
print("B >= A", bool((B >= A - 1e-15).all()), "time full", round(t1 - t0, 1), "nested", round(t2 - t1, 1))
