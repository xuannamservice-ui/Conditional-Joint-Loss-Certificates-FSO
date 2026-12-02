"""Accuracy of the two-sided quadrature (Proposition 2) against adaptive quadrature, and of a Gauss-Laguerre rule.
Threshold sets: screens of T8R11 (sigma_R^2 = 2.5) at the operating point minus 10 dB, pair (-1,+1), chosen at
quantiles of the bound. Reference: scipy.integrate.quad of h(x) f_X(x) on (0, inf), split at the Gamma quantiles."""
import json, math, sys
import numpy as np, torch
from scipy import integrate, special, stats
import gpu_channel as gc, certlib as cl

F = gc.Field(2.5, device=torch.device("cpu")); al, be = F.alpha, F.beta
cfg = "T8R11"; tx = gc.rm.CFG[cfg][0]; idx = [tx.index(-1), tx.index(1)]; k = 2
snr = gc.snr0(len(tx)) * 10 ** (-1.0)
gen = torch.Generator().manual_seed(77)
C = gc.select(F.coupling(torch.randn((20000, F.J), generator=gen, dtype=torch.float64)), cfg)
t = torch.sqrt(gc.GTH / (snr * gc.delta2(C)))[:, idx]
n400 = cl.Nodes(al, device="cpu")
U400, L400 = cl.zf_bound(t, k, n400, be)
order = torch.argsort(U400)
pick = [int(order[int(q * (len(order) - 1))]) for q in (0.5, 0.9, 0.99, 0.999)]
p = n400.p
Ks = {}
for K in (25, 50, 100):
    ii = np.unique(np.round(np.linspace(0, p.size - 1, K)).astype(int)); Ks[K] = cl.Nodes(al, device="cpu", levels=p[ii])
Ks[400] = n400
xg, wg = special.roots_genlaguerre(64, al - 1)
res = []
for i in pick:
    ti = t[i].numpy()
    def h(x):
        P = special.gammainc(be, be * ti / x)
        return 1 - (1 - P).prod() if k == 1 else (P.prod() if k == len(ti) else None)
    fx = lambda x: stats.gamma.pdf(x, al, scale=1 / al)
    brk = stats.gamma.ppf([1e-12, 1e-8, 1e-5, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-9], al, scale=1 / al)
    pts = np.concatenate(([0.0], brk, [np.inf]))
    ref = sum(integrate.quad(lambda x: h(x) * fx(x), a, b, epsabs=1e-16, epsrel=1e-13, limit=400)[0] for a, b in zip(pts[:-1], pts[1:]))
    row = {"ref": ref}
    for K, nd in Ks.items():
        U, L = cl.zf_bound(t[i:i + 1], k, nd, be)
        row[f"U{K}"] = float(U); row[f"L{K}"] = float(L)
    gl = sum(w * h(x / al) for x, w in zip(xg, wg)) / math.gamma(al)
    row["GL64"] = gl
    res.append(row)
    print("ref %.4e" % ref, " ".join("K%d [%.4e, %.4e] U/ref-1 %+.2e gap %.2e" % (K, row[f"L{K}"], row[f"U{K}"], row[f"U{K}"] / ref - 1, (row[f"U{K}"] - row[f"L{K}"]) / ref) for K in Ks), "GL %+.2e" % (gl / ref - 1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
