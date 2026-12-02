"""E1-8b analysis (preregistration_E1.md): GPU split-step realizations (splitstep_gpu.py shards) against the model.

1. Unconditional: MMSE loss counts from G_tt at the SNR offsets 0, -5, -10, -15 dB, per configuration and set
   (compared with E_C[B] of E1-1 in the write-up).
2. Per realization: I_n = P_ap,n / P_ap,n(vacuum), C = G_tt diag(1/I); certificate U_400 of Theorem 1 at C with the
   Gamma-Gamma law of the model; reliability by certificate decile; D = sum(loss - cert), one-sided z test.
3. Model assumptions: scintillation index of I_n against 1/alpha + 1/beta + 1/(alpha beta); Spearman correlation of
   I_n with delta_n(C) (assumption A2).
"""
import glob, json, math, sys
import numpy as np, torch
from scipy import stats

import gpu_channel as gc
import certlib as cl
from e1_mc import SETS

CFGS = ("T8R8", "T6R11", "T8R11", "T6R8")
OFFS = (0.0, -5.0, -10.0, -15.0)


def vacuum_pap(s2):
    import splitstep_gpu as sg
    link = sg.GPULink(s2)
    U = link.U0[None].clone()
    for dz in link.dzs:
        U = link.prop(U, dz)
    return link.receive(U)["Pap"][0, :8].double().cpu().numpy()


def main(pattern, s2, out, B=20000):
    files = sorted(glob.glob(pattern))
    G = np.concatenate([np.load(f)["G_tt"] for f in files]).astype(np.float64)        # (n, 13, 8)
    Pap = np.concatenate([np.load(f)["Pap"] for f in files])[:, :8].astype(np.float64)
    n = G.shape[0]
    pv = vacuum_pap(s2)
    I = Pap / pv[None, :]
    F = gc.Field(s2, device=torch.device("cpu"))
    al, be = F.alpha, F.beta
    res = {"n": n, "files": len(files), "vacuum_Pap": pv.tolist(), "alpha": al, "beta": be,
           "model_SI": 1 / al + 1 / be + 1 / (al * be),
           "I_mean": I.mean(0).tolist(), "I_SI": (I.var(0) / I.mean(0) ** 2).tolist()}
    nodes = cl.Nodes(al, device=gc.DEV)
    res["cfg"] = {}
    for cfg in CFGS:
        tx = gc.rm.CFG[cfg][0]
        rows, cols = gc.cfg_index(cfg)
        M = len(tx)
        Gc = torch.tensor(G[:, rows][:, :, cols], device=gc.DEV)
        Ic = torch.tensor(I[:, cols], device=gc.DEV)
        C = Gc / Ic[:, None, :]
        d2 = gc.delta2(C)
        r = {"spearman_I_delta": [float(stats.spearmanr(I[:, cols[j]], d2[:, j].cpu().numpy())[0]) for j in range(M)]}
        for off in OFFS:
            snr = gc.snr0(M) * 10 ** (off / 10)
            fail = torch.cat([gc.sinr_mmse(Gc[i:i + B], snr) < gc.GTH for i in range(0, n, B)])
            t = torch.sqrt(gc.GTH / (snr * d2))
            for sname, (modes, k) in SETS.items():
                if not all(m in tx for m in modes):
                    continue
                idx = [tx.index(m) for m in modes]
                lost = (fail[:, idx].sum(1) >= k).double().cpu().numpy()
                U = torch.cat([cl.zf_bound(t[i:i + B, idx], k, nodes, be)[0] for i in range(0, n, B)]).cpu().numpy()
                U = np.minimum(U, 1.0)
                D = lost - U
                z = D.sum() / math.sqrt(max((U * (1 - U)).sum(), 1e-300))
                q = np.quantile(U, np.linspace(0, 1, 11)); q[-1] = np.inf
                bi = np.clip(np.searchsorted(q, U, side="right") - 1, 0, 9)
                rel = [{"cert_mean": float(U[bi == b].mean()) if (bi == b).any() else None,
                        "loss_freq": float(lost[bi == b].mean()) if (bi == b).any() else None,
                        "losses": int(lost[bi == b].sum()), "n": int((bi == b).sum())} for b in range(10)]
                r[f"{off}|{sname}"] = {"losses": int(lost.sum()), "freq": float(lost.mean()),
                                       "ci95_upper": float(stats.beta.ppf(0.95, lost.sum() + 1, max(n - lost.sum(), 1))),
                                       "mean_cert": float(U.mean()), "D_sum": float(D.sum()), "z": float(z),
                                       "reliability": rel}
        res["cfg"][cfg] = r
        print(cfg, {k: (v["losses"], round(v["mean_cert"], 6)) for k, v in r.items() if isinstance(v, dict)}, flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("I_SI", np.round(res["I_SI"], 4), "model", round(res["model_SI"], 4))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
