"""E1-9 (preregistration_E1.md): small-ball exponents of joint near-singularity.

For each configuration and set F, counts of max_{n in F} delta_n(C) <= eps and max_{n in F} delta'_n(C) <= eps on a
log grid of eps, where delta_n is the distance of column n from the span of all other columns and delta'_n the
distance from the span of the columns outside F (the interferers that the lower bound of Proposition 4 keeps).
"""
import argparse, json, time
import numpy as np, torch
import gpu_channel as gc

CFGS = ("T8R8", "T8R9", "T8R10", "T8R11", "T6R8", "T6R11")
FSETS = {"(-1,+1)": (-1, 1), "(-2,+2)": (-2, 2), "(-2,+1)": (-2, 1), "Q": (-2, -1, 1, 2),
         # E2-2b: three-mode subsets of (+-1,+-2) (MDS (4,2) loses its data when three of four modes fail)
         "T(-2,-1,+1)": (-2, -1, 1), "T(-2,-1,+2)": (-2, -1, 2), "T(-2,+1,+2)": (-2, 1, 2), "T(-1,+1,+2)": (-1, 1, 2)}
EPS = np.logspace(-6, 0, 121)


def dist_to_span(C, idx, out_idx):
    """Distance of columns idx of C from the span of columns out_idx; (B, |idx|)."""
    A = C[:, :, out_idx]
    Q, _ = torch.linalg.qr(A)                                     # (B, Nr, |out|)
    V = C[:, :, idx]
    R = V - Q @ (Q.transpose(1, 2) @ V)
    return torch.linalg.norm(R, dim=1)


def main(s2, n_chunks, B, seed, out):
    t0 = time.time()
    F = gc.Field(s2)
    gen = torch.Generator(device=gc.DEV)
    eps_t = torch.tensor(EPS, dtype=torch.float64, device=gc.DEV)
    cnt = {}
    for ch in range(n_chunks):
        gen.manual_seed(seed * 1000003 + ch)
        Call = F.coupling(torch.randn((B, F.J), generator=gen, dtype=torch.float64, device=gc.DEV))
        for cfg in CFGS:
            tx = gc.rm.CFG[cfg][0]
            C = gc.select(Call, cfg)
            d = torch.sqrt(gc.delta2(C))
            for fn, modes in FSETS.items():
                if not all(m in tx for m in modes):
                    continue
                idx = [tx.index(m) for m in modes]
                out_idx = [i for i in range(len(tx)) if i not in idx]
                mx = d[:, idx].max(1).values
                mxp = dist_to_span(C, idx, out_idx).max(1).values
                for tag, v in (("delta", mx), ("deltap", mxp)):
                    k = f"{cfg}|{fn}|{tag}"
                    c = (v[:, None] <= eps_t[None, :]).sum(0).cpu().numpy()
                    cnt[k] = cnt.get(k, 0) + c
        if ch % 200 == 0 or ch == n_chunks - 1:
            print(f"chunk {ch + 1}/{n_chunks} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out + ".npz", eps=EPS, n=(ch + 1) * B, **cnt)
    with open(out + ".json", "w") as fh:
        json.dump({"s2": s2, "screens": n_chunks * B, "seed": seed, "cfgs": CFGS, "sets": FSETS,
                   "runtime_s": time.time() - t0}, fh, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--chunks", type=int, default=10000)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=9801)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.s2, a.chunks, a.B, a.seed, a.out)
