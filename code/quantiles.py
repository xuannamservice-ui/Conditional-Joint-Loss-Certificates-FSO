"""Quantiles of the per-slot certificate U_400(C) (known geometry) over phase screens; recomputes Table III."""
import json, sys
import numpy as np, torch
import gpu_channel as gc, certlib as cl
from e1_mc import SETS
out = {}
for s2 in (2.5,):
    F = gc.Field(s2); nodes = cl.Nodes(F.alpha)
    gen = torch.Generator(device=gc.DEV).manual_seed(9701)
    pts = {"T6R11": (0.0, -10.0), "T8R11": (0.0, -5.0), "T8R8": (0.0,)}
    vals = {}
    for b in range(20):
        z = torch.randn((10000, F.J), generator=gen, dtype=torch.float64, device=gc.DEV)
        Call = F.coupling(z)
        for cfg, offs in pts.items():
            tx = gc.rm.CFG[cfg][0]; C = gc.select(Call, cfg); d2 = gc.delta2(C)
            for off in offs:
                t = torch.sqrt(gc.GTH / (gc.snr0(len(tx)) * 10 ** (off / 10) * d2))
                P = cl.F_Y(t[:, None, :] / nodes.x[None, :, None], F.beta)
                for s in ("(-1,+1)", "Q rep"):
                    modes, k = SETS[s]
                    U, _ = cl.two_sided(cl.tail_at_least(P[:, :, [tx.index(m) for m in modes]], k), nodes)
                    vals.setdefault(f"{cfg}|{off}|{s}", []).append(U.cpu().numpy())
    for k, v in vals.items():
        u = np.concatenate(v)
        out[k] = {"screens": int(u.size), "mean": float(u.mean()),
                  "q": {str(q): float(np.quantile(u, q)) for q in (0.5, 0.9, 0.99, 0.999)},
                  "frac_above": {str(e): float((u > e).mean()) for e in (1e-2, 1e-3, 1e-4)}}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out.items():
    print(k, "mean %.2e" % v["mean"], {q: "%.1e" % x for q, x in v["q"].items()}, {e: "%.4f" % x for e, x in v["frac_above"].items()})
