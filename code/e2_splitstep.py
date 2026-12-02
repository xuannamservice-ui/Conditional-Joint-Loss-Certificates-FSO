"""E2-1 (validation part): certificate of the Zernike model against held-out GPU split-step realizations, for the
scintillation law selected by LAW (unset: Gamma-Gamma over the port diameter; path: wave-optics law of fit_wo.py).

A. Unconditional: certificate E_C[B] of the Zernike model (under the selected law; for the WO law the coupling is
   scaled by eta) on N_z independent Zernike screens, per configuration, protected set and SNR offset.
B. Held-out split-step shards (second half): MMSE loss counts of the same sets; one-sided exact binomial test of
   H0: frequency <= E_C[B] at points with at least 30 losses.
C. Per realization: J_n = I_n / eta_n (WO) or I_n (GG), C_eff = G_tt diag(1/J); certificate of Theorem 1 at C_eff
   under the selected law; sum of (loss - certificate) and one-sided z test; reliability by certificate decile.
"""
import glob, json, math, sys
import numpy as np, torch
from scipy import stats

import gpu_channel as gc
import certlib as cl
from e1_mc import SETS
import an_e18b

CFGS = ("T8R8", "T6R11", "T8R11", "T6R8")
OFFS = (0.0, -5.0, -10.0, -15.0)


def main(pattern, s2, out, n_z=1_000_000, B=20000, seed=12101):
    F = gc.Field(s2)
    al, be = F.alpha, F.beta
    eta = F.eta.cpu().numpy() if F.eta is not None else np.ones(8)
    nodes = cl.Nodes(al, device=gc.DEV)
    files = sorted(glob.glob(pattern))
    val = files[len(files) // 2:]
    G = np.concatenate([np.load(f)["G_tt"] for f in val]).astype(np.float64)
    Pap = np.concatenate([np.load(f)["Pap"] for f in val])[:, :8].astype(np.float64)
    pv = an_e18b.vacuum_pap(s2)
    J = (Pap / pv) / eta[None, :]
    n = G.shape[0]
    # A: certificate of the Zernike model
    gen = torch.Generator(device=gc.DEV).manual_seed(seed)
    acc = {}
    for b in range(n_z // B):
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=gc.DEV)
        Call = F.coupling(z)
        for cfg in CFGS:
            tx = gc.rm.CFG[cfg][0]
            d2 = gc.delta2(gc.select(Call, cfg))
            for off in OFFS:
                snr = gc.snr0(len(tx)) * 10 ** (off / 10)
                t = torch.sqrt(gc.GTH / (snr * d2))
                for s, (modes, k) in SETS.items():
                    if not all(m in tx for m in modes):
                        continue
                    idx = [tx.index(m) for m in modes]
                    U, _ = cl.zf_bound(t[:, idx], k, nodes, be)
                    acc[(cfg, off, s)] = acc.get((cfg, off, s), 0.0) + float(torch.clamp(U, max=1.0).sum())
    ecb = {k: v / (n_z // B * B) for k, v in acc.items()}
    res = {"law": F.law, "alpha": al, "beta": be, "eta": eta.tolist(), "n_split_step": n, "n_zernike": n_z, "points": {}}
    fails_A, tested_A, fails_C, tested_C = [], 0, [], 0
    for cfg in CFGS:
        tx = gc.rm.CFG[cfg][0]
        rows, cols = gc.cfg_index(cfg)
        Gc = torch.tensor(G[:, rows][:, :, cols], device=gc.DEV)
        Jc = torch.tensor(J[:, cols], device=gc.DEV)
        Ceff = Gc / Jc[:, None, :]
        d2 = gc.delta2(Ceff)
        for off in OFFS:
            snr = gc.snr0(len(tx)) * 10 ** (off / 10)
            fail = torch.cat([gc.sinr_mmse(Gc[i:i + B], snr) < gc.GTH for i in range(0, n, B)])
            t = torch.sqrt(gc.GTH / (snr * d2))
            for s, (modes, k) in SETS.items():
                if not all(m in tx for m in modes):
                    continue
                idx = [tx.index(m) for m in modes]
                lost = (fail[:, idx].sum(1) >= k).double().cpu().numpy()
                L = int(lost.sum())
                cert = ecb[(cfg, off, s)]
                pA = float(stats.binom.sf(L - 1, n, cert)) if L > 0 else 1.0
                U = torch.cat([cl.zf_bound(t[i:i + B, idx], k, nodes, be)[0] for i in range(0, n, B)]).cpu().numpy()
                U = np.minimum(U, 1.0)
                D = lost - U
                z = D.sum() / math.sqrt(max((U * (1 - U)).sum(), 1e-300))
                row = {"losses": L, "freq": L / n, "cert_zernike": cert, "p_A": pA, "mean_cert_C": float(U.mean()), "D_sum": float(D.sum()), "z_C": float(z)}
                if L >= 30:
                    tested_A += 1
                    if pA < 0.05:
                        fails_A.append(f"{cfg}|{off}|{s}")
                    tested_C += 1
                    if z > 1.645:
                        fails_C.append(f"{cfg}|{off}|{s}")
                res["points"][f"{cfg}|{off}|{s}"] = row
    res.update({"tested_A": tested_A, "fails_A": fails_A, "tested_C": tested_C, "fails_C": fails_C})
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("law", "alpha", "beta", "tested_A", "fails_A", "tested_C", "fails_C")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])
