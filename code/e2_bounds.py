"""E2-13: the certificate against other joint-loss bounds on the same phase screens (known geometry, GG law).
(a) ours E_C[B_{R,r}(C)]; (b) min-bound E_C[min_{n in R} P_n(C)] (valid for repetition); (c) union bound for MDS:
E_C[sum_{F subset R, |F| = k} min_{n in F} P_n(C)]; (d) independence approximation (not a bound): Poisson-binomial
tail of the unconditional marginals E_C[P_n(C)]. P_n(C) is the single-mode ZF failure probability given C.
Reference: MMSE loss of E1-1 (1e8 draws) from analysis_e1.json."""
import itertools, json, sys
import numpy as np, torch
import gpu_channel as gc, certlib as cl
from e1_mc import SETS

CFGS = ("T6R11", "T8R11", "T8R8")
OFFS = (0.0, -5.0, -10.0)


def tail_indep(p, k):
    f = np.zeros(len(p) + 1); f[0] = 1.0
    for q in p:
        f[1:] = f[1:] * (1 - q) + f[:-1] * q; f[0] *= 1 - q
    return f[k:].sum()


def main(n, B, seed, ref_json, out):
    dev = torch.device("cpu")
    F = gc.Field(2.5, device=dev)
    nodes = cl.Nodes(F.alpha, device=dev)
    gen = torch.Generator().manual_seed(seed)
    acc = {}
    for b in range(n // B):
        z = torch.randn((B, F.J), generator=gen, dtype=torch.float64)
        Call = F.coupling(z)
        for cfg in CFGS:
            tx = gc.rm.CFG[cfg][0]
            d2 = gc.delta2(gc.select(Call, cfg))
            for off in OFFS:
                snr = gc.snr0(len(tx)) * 10 ** (off / 10)
                t = torch.sqrt(gc.GTH / (snr * d2))
                Pn = torch.stack([cl.zf_bound(t[:, [j]], 1, nodes, F.beta)[0] for j in range(len(tx))], 1).clamp(max=1.0)
                for s, (modes, k) in SETS.items():
                    if not all(m in tx for m in modes):
                        continue
                    idx = [tx.index(m) for m in modes]
                    U = cl.zf_bound(t[:, idx], k, nodes, F.beta)[0].clamp(max=1.0)
                    P = Pn[:, idx]
                    mn = P.min(1).values
                    uni = sum(P[:, list(Fs)].min(1).values for Fs in itertools.combinations(range(len(idx)), k)).clamp(max=1.0)
                    a = acc.setdefault((cfg, off, s), {"ours": 0.0, "min": 0.0, "union": 0.0, "marg": np.zeros(len(idx)), "n": 0})
                    a["ours"] += float(U.sum()); a["min"] += float(mn.sum()); a["union"] += float(uni.sum())
                    a["marg"] += P.sum(0).numpy(); a["n"] += B
        print(f"batch {b + 1}/{n // B}", flush=True)
    ref = json.load(open(ref_json))["e1_mc"]["2.5"]["points"]
    res = {}
    for (cfg, off, s), a in acc.items():
        modes, k = SETS[s]
        m = a["marg"] / a["n"]
        row = {"ours": a["ours"] / a["n"], "min_bound": a["min"] / a["n"], "union_bound": a["union"] / a["n"], "indep_approx": tail_indep(m, k)}
        r = ref.get(f"{cfg}|{off}|{s}")
        if r and r.get("mmse_events", 0) >= 30:
            row.update({"mmse_mc": r["mmse"], "events": r["mmse_events"]})
            for key in ("ours", "min_bound", "union_bound", "indep_approx"):
                row[key + "_ratio"] = row[key] / r["mmse"]
        res[f"{cfg}|{off}|{s}"] = row
    json.dump(res, open(out, "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
