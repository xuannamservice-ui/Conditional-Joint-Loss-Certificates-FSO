"""E1-11: constants of the exact asymptotics (Proposition 9) in the common-fade regime.

Xi_n: stream n fails iff X < a Xi_n, a = sqrt(gth / snr0). ZF: Xi_n = 1/(Y_n delta_n); MMSE: root of
SINR_n(snr = gth xi^2, G = C diag(Y)) = gth, found by bisection in ln xi on [Xi_ZF e^-20, Xi_ZF]. Xi = k-th largest over R.
Reports E[Xi^alpha] for both receivers with standard errors over chunks, R_inf, and the predicted asymptote
gamma0^{alpha/2} P = (alpha^2 gth)^{alpha/2} / Gamma(alpha + 1) E[Xi^alpha].
"""
import argparse, json, math, time
import numpy as np, torch
import gpu_channel as gc
from e1_mc import SETS

CFGS = ("T6R11", "T8R11", "T8R8", "T6R8", "T8R9", "T8R10")
SETS_A = ("(-1,+1)", "(-2,+2)", "Q rep", "Q MDS(4,2)", "S MDS(6,3)")


def sinr_mmse_vec(G, snr):
    M = G.shape[-1]
    A = G.transpose(-1, -2) @ G + torch.eye(M, dtype=G.dtype, device=G.device) / snr[:, None, None]
    d = torch.diagonal(torch.linalg.inv(A), dim1=-2, dim2=-1)
    return snr[:, None] / d - 1.0


def main(s2, n_chunks, B, D, seed, out):
    t0 = time.time()
    F = gc.Field(s2); al, be = F.alpha, F.beta; gth = gc.GTH
    gen = torch.Generator(device=gc.DEV)
    acc = {}
    for ch in range(n_chunks):
        gen.manual_seed(seed * 7907 + ch)
        Call = F.coupling(torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=gc.DEV))
        Y8 = torch.distributions.Gamma(torch.tensor(be, dtype=torch.float64, device=gc.DEV),
                                       torch.tensor(be, dtype=torch.float64, device=gc.DEV)).sample((B, D, 8))
        for cfg in CFGS:
            tx = gc.rm.CFG[cfg][0]; M = len(tx)
            C = gc.select(Call, cfg)
            d = torch.sqrt(gc.delta2(C))                                           # (B, M)
            Y = Y8[:, :, [gc.TX8.index(m) for m in tx]]                             # (B, D, M)
            G = (C[:, None, :, :] * Y[:, :, None, :]).reshape(B * D, C.shape[1], M)
            xz = (1.0 / (Y * d[:, None, :])).reshape(B * D, M)                     # Xi_ZF per stream
            # MMSE Xi per stream by bisection in ln xi (each stream with its own xi)
            lo = torch.log(xz) - 20.0; hi = torch.log(xz)
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                snr = gth * torch.exp(2 * mid)                                      # (BD, M)
                g = torch.stack([sinr_mmse_vec(G, snr[:, n])[:, n] for n in range(M)], 1)
                fail = g < gth
                lo = torch.where(fail, mid, lo); hi = torch.where(fail, hi, mid)
            xm = torch.exp(lo)                                                      # lower end: conservative for MMSE
            for sname in SETS_A:
                modes, k = SETS[sname]
                if not all(m in tx for m in modes):
                    continue
                idx = [tx.index(m) for m in modes]
                for rx, X_ in (("zf", xz), ("mmse", xm)):
                    Xi = torch.sort(X_[:, idx], dim=1, descending=True).values[:, k - 1]
                    v = (Xi ** al).reshape(B, D).mean(1)
                    key = f"{cfg}|{sname}|{rx}"
                    acc.setdefault(key, []).append(float(v.mean()))
        if ch % 10 == 0 or ch == n_chunks - 1:
            print(f"s2={s2} chunk {ch + 1}/{n_chunks} {time.time() - t0:.0f}s", flush=True)
    pref = (al * al * gth) ** (al / 2) / math.gamma(al + 1)
    res = {}
    for key, v in acc.items():
        v = np.array(v)
        res[key] = {"E_Xi_alpha": v.mean(), "se": v.std(ddof=1) / math.sqrt(v.size), "chunk_max_over_mean": v.max() / v.mean(),
                    "asymptote_gamma0^(a/2)P": pref * v.mean()}
    for key in list(res):
        if key.endswith("|zf"):
            km = key[:-3] + "|mmse"
            if km in res:
                res[key[:-3] + "|R_inf"] = {"value": res[key]["E_Xi_alpha"] / res[km]["E_Xi_alpha"]}
    json.dump({"s2": s2, "alpha": al, "beta": be, "screens": n_chunks * B, "draws_per_screen": D, "seed": seed,
               "results": res, "runtime_s": time.time() - t0}, open(out + ".json", "w"), indent=1, default=float)
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--chunks", type=int, default=200)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--D", type=int, default=10)
    ap.add_argument("--seed", type=int, default=9951)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.s2, a.chunks, a.B, a.D, a.seed, a.out)
