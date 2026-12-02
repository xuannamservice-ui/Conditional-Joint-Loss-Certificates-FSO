"""E2-9 data (preregistration_E2.md, section 4): frozen-flow pairs of GPU split-step realizations.

For every pair, the Ns Kolmogorov screens of slot t-1 are generated exactly as splitstep_gpu.GPULink.screens does (same
random numbers in the same order: with the same generator state, slot t-1 is bitwise the GPULink realization). The
screens of slot t are the SAME screens translated by d = v T_f along +x (Taylor frozen flow; transverse wind, the same
v for all screens): phi_t(x, y) = phi_{t-1}(x - d, y). The translation is exact (no interpolation):
  FFT part          S(x) = sum_f c_f exp(i 2 pi f.x)  ->  c_f exp(-i 2 pi f_x d)   (Fourier phase ramp, sub-pixel)
  subharmonics      explicit complex exponentials     ->  c_ab exp(-i 2 pi fx_b d)
The real and imaginary parts of one complex screen are two independent screens; translating the complex screen
translates both. The ramp has unit modulus and the coefficients are circularly symmetric Gaussians, so the screens of
slot t have exactly the law of those of slot t-1. The grid mean of the subharmonic part is removed in each slot
(piston only, no effect on intensities or on the Zernike coefficients j >= 2).

Wind speed. Coherence time tau_0 = 0.314 r0 / v (Fried/Greenwood definition: the temporal phase structure function
6.88 (v tau / r0)^{5/3} equals 1 rad^2 at tau_0; 6.88^{-3/5} = 0.3142), r0 the path-integrated plane-wave Fried
parameter of the simulator's screen layout, r0 = (0.423 k^2 sum_i Cn2_i dz_i)^{-3/5} (= 0.021062 m at
sigma_R^2 = 2.5, equal to the continuous-path value by construction of split_step.screen_layout). v = 0.314 r0 / tau_c,
d = v T_f with T_f = 1 ms (tau_c = 10 ms: v = 0.661 m/s, d = 0.331 dx; tau_c = 2.5 ms: v = 2.645 m/s, d = 1.32 dx).

Both slots are propagated (one batch of 2b fields) and received as in GPULink.receive.
Output shards <out>_<k>.npz: G_tt0, G_tt1 (n, 13, 8) float32 (tip/tilt corrected power coupling incl. scintillation,
slots t-1 and t), Pap0, Pap1 (n, 8) aperture power of the 8 data carriers, tilt0, tilt1 (n, 2); <out>.json metadata.

Modes
  run    pairs (main data)
  check  (i) slot t-1 screens equal GPULink.screens from the same generator state; (ii) an integer shift d = dx equals
         np.roll of the slot t-1 screen (FFT part exactly; full screen in the interior up to piston)
  zern   translation validation: Zernike coefficients j = 2..10 of the aperture phase (geometric optics: sum of the Ns
         screens scaled by r0_i^{-5/6}, least-squares fit with piston on the receive aperture) for several tau_c;
         empirical correlation between slots against the exact expectation for the screen generator,
         rho_j(d) = sum_f P(f) |q_j(f)|^2 cos(2 pi f_x d) / sum_f P(f) |q_j(f)|^2 over the FFT and subharmonic
         frequencies of the generator (P = PSD df^2, q_j = Fourier transform of the fit weights of coefficient j);
         empirical and theoretical variances; Model B rho = exp(-(T_f / tau_c)^{5/3}) for reference
  marg   marginal statistics of slot t against slot t-1 from pair shards (paired differences)
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")    # before CUDA initialisation

import argparse
import glob
import json
import math
import time

import numpy as np
import torch

import splitstep_gpu as sg
from splitstep_gpu import CD, DEV

TF_S = 1e-3                      # slot duration T_f
C_TAU0 = 0.314                   # tau_0 = 0.314 r0 / v


def r0_layout(link):
    """Path-integrated plane-wave Fried parameter of the screen layout (m)."""
    return float((0.423 * link.K ** 2 * np.sum(link.cpu.w)) ** (-3 / 5))


def wind(link, tau_c_ms):
    r0 = r0_layout(link)
    v = C_TAU0 * r0 / (tau_c_ms * 1e-3)
    return {"r0_pw_m": r0, "v_m_s": v, "d_m": v * TF_S, "d_over_dx": v * TF_S / link.dx}


class FFLink(sg.GPULink):
    def screens_pair(self, b, gen, d):
        """(scr0, scr1), each (b, Ns, N, N) float32: scr0 identical to GPULink.screens(b, gen) (same draws, same
        order), scr1 the same screens translated by d metres along +x."""
        N = self.N
        npair = (self.Ns + 1) // 2
        cn = torch.complex(torch.randn((b, npair, N, N), generator=gen, device=DEV),
                           torch.randn((b, npair, N, N), generator=gen, device=DEV)) * self.sqrt_psd
        fx = torch.fft.fftfreq(N, self.dx, dtype=torch.float64, device=DEV)
        ramp = torch.exp(-2j * math.pi * fx * d).to(CD)                    # along x (last axis)
        s0 = torch.fft.ifft2(cn) * (N * N)
        s1 = torch.fft.ifft2(cn * ramp) * (N * N)
        del cn
        lo0 = torch.zeros((b, npair, N, N), dtype=torch.complex128, device=DEV)
        lo1 = torch.zeros_like(lo0)
        df = 1.0 / (N * self.dx)
        for p in range(1, self.nsub + 1):
            dfp = df / 3 ** p
            f3 = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64, device=DEV) * dfp
            FXs, FYs = torch.meshgrid(f3, f3, indexing="xy")
            f2 = FXs ** 2 + FYs ** 2
            psd = torch.where(f2 > 0, 0.023 * f2.clamp(min=1e-300) ** (-11 / 6), torch.zeros_like(f2))
            c = torch.complex(torch.randn((b, npair, 3, 3), generator=gen, device=DEV, dtype=torch.float64),
                              torch.randn((b, npair, 3, 3), generator=gen, device=DEV, dtype=torch.float64)) \
                * torch.sqrt(psd) * dfp
            ex = torch.exp(2j * math.pi * f3[:, None] * self.x[None, :])     # (3, N)
            lo0 = lo0 + torch.einsum("ay,bpac,cx->bpyx", ex, c, ex)
            c1 = c * torch.exp(-2j * math.pi * f3 * d)                       # last index of c = x frequency
            lo1 = lo1 + torch.einsum("ay,bpac,cx->bpyx", ex, c1, ex)
        outs = []
        for s, lo in ((s0, lo0), (s1, lo1)):
            lo = lo - lo.mean(dim=(-2, -1), keepdim=True)
            scr = s.to(torch.complex128) + lo
            out = torch.empty((b, self.Ns, N, N), dtype=torch.float32, device=DEV)
            for i in range(self.Ns):
                part = scr[:, i // 2]
                out[:, i] = (part.real if i % 2 == 0 else part.imag).float()
            outs.append(out)
            del scr, lo
        return outs[0], outs[1]

    def propagate(self, scr):
        """Same operations as GPULink.realize after the screens."""
        b = scr.shape[0]
        U = self.U0[None].expand(b, -1, -1, -1).clone()
        U = self.prop(U, self.dzs[0])
        for i in range(self.Ns):
            ph = scr[:, i] * self.r0[i] ** (-5 / 6)
            U = U * torch.exp(1j * ph.to(CD))[:, None]
            U = self.prop(U, self.dzs[i + 1])
        return self.receive(U)

    def realize_pair(self, b, gen, d):
        s0, s1 = self.screens_pair(b, gen, d)
        r = self.propagate(torch.cat((s0, s1), 0))
        del s0, s1
        return {f"{k}{t}": (v[:b] if t == 0 else v[b:]) for k, v in r.items() if k in ("G_tt", "Pap", "tilt")
                for t in (0, 1)}


def run(s2, tau_c, n_pairs, batch, seed, out, shard=20000):
    t0 = time.time()
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    link = FFLink(s2)
    w = wind(link, tau_c)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    keys = ("G_tt0", "G_tt1", "Pap0", "Pap1", "tilt0", "tilt1")
    acc = {k: [] for k in keys}
    done, k, inshard = 0, 0, 0
    print(f"splitstep_ff s2={s2} tau_c={tau_c} ms seed={seed} pairs={n_pairs} batch={batch} {w}", flush=True)
    while done < n_pairs:
        b = min(batch, n_pairs - done)
        r = link.realize_pair(b, gen, w["d_m"])
        for key in keys:
            v = r[key]
            if key.startswith("Pap"):
                v = v[:, :8]
            acc[key].append(v.cpu().numpy())
        done += b; inshard += b
        if inshard >= shard or done == n_pairs:
            np.savez_compressed(f"{out}_{k:03d}.npz", **{key: np.concatenate(v) for key, v in acc.items()})
            acc = {key: [] for key in keys}; inshard = 0; k += 1
            el = time.time() - t0
            print(f"tau_c={tau_c} {done}/{n_pairs} {el:.0f}s ({el / done * 1e3:.1f} ms/pair)", flush=True)
    rt_ = time.time() - t0
    meta = {"experiment": "E2-9 frozen-flow split-step pairs (splitstep_ff.py)", "s2": s2, "tau_c_ms": tau_c,
            "T_f_s": TF_S, "tau0_definition": "tau_0 = 0.314 r0 / v, r0 = path-integrated plane-wave Fried parameter "
            "of the screen layout", **w, "wind_direction": "+x, same v for all screens",
            "n_pairs": n_pairs, "batch": batch, "seed": seed, "N": link.N, "dx": link.dx, "Ns": link.Ns,
            "nsub": link.nsub, "r0_screens_m": link.r0, "shards": k, "shard_size": shard, "runtime_s": rt_,
            "ms_per_pair": rt_ / n_pairs * 1e3, "torch": torch.__version__,
            "gpu_peak_alloc_GB": torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else None,
            "gpu_peak_reserved_GB": torch.cuda.max_memory_reserved() / 2 ** 30 if DEV.type == "cuda" else None}
    json.dump(meta, open(out + ".json", "w"), indent=1)
    print("done", json.dumps(meta), flush=True)


# ---------------------------------------------------------------------------------------------- checks
def check(s2=2.5, b=2, seed=777):
    link = FFLink(s2)
    g1 = torch.Generator(device=DEV).manual_seed(seed)
    ref = link.screens(b, g1)
    g2 = torch.Generator(device=DEV).manual_seed(seed)
    s0, s1 = link.screens_pair(b, g2, link.dx)
    res = {"slot0_equals_GPULink_screens_max_abs": float((ref - s0).abs().max()),
           "screen_rms": float(ref.std())}
    # integer shift d = dx: FFT part is an exact roll; the subharmonic part is not periodic, compare in the interior
    # and remove the piston (grid mean) difference
    rolled = torch.roll(s0, shifts=1, dims=-1)
    inner = (slice(None), slice(None), slice(4, -4), slice(4, -4))
    diff = (s1 - rolled)[inner]
    diff = diff - diff.mean(dim=(-2, -1), keepdim=True)
    res["int_shift_vs_roll_interior_max_abs_minus_piston"] = float(diff.abs().max())
    # FFT part alone, exact roll including the wrapped column
    N = link.N
    gen = torch.Generator(device=DEV).manual_seed(seed)
    cn = torch.complex(torch.randn((1, N, N), generator=gen, device=DEV),
                       torch.randn((1, N, N), generator=gen, device=DEV)) * link.sqrt_psd
    fx = torch.fft.fftfreq(N, link.dx, dtype=torch.float64, device=DEV)
    a = torch.fft.ifft2(cn) * N * N
    a1 = torch.fft.ifft2(cn * torch.exp(-2j * math.pi * fx * link.dx).to(CD)) * N * N
    res["fft_part_int_shift_vs_roll_max_abs_rel"] = float((a1 - torch.roll(a, 1, -1)).abs().max() / a.abs().std())
    print(json.dumps(res, indent=1), flush=True)
    return res


def _zernike_weights(link, jmax=10):
    """Least-squares fit weights P (jmax, nc, nc) on the receive aperture (Noll j = 1..jmax, radius A): coefficient
    a_j = sum_pix P_j phi; rows j >= 2 annihilate constants."""
    import oamfso as of
    A = float(np.max(np.hypot(link.cpu.Xc, link.cpu.Yc)[link.cpu.ap > 0]))
    A = max(A, of.A_R)
    Xc, Yc, ap = link.cpu.Xc, link.cpu.Yc, link.cpu.ap > 0
    rho = np.hypot(Xc, Yc) / of.A_R
    th = np.arctan2(Yc, Xc)
    cols = []
    for j in range(1, jmax + 1):
        n, m, trig = of.noll_nm(j)
        R = sum((-1) ** s * math.factorial(n - s) / (math.factorial(s) * math.factorial((n + m) // 2 - s)
                                                    * math.factorial((n - m) // 2 - s)) * rho ** (n - 2 * s)
                for s in range((n - m) // 2 + 1))
        Z = R * (np.cos(m * th) if trig == "cos" else np.sin(m * th) if trig == "sin" else 1.0)
        cols.append(Z[ap])
    Amat = np.stack(cols, 1)                                    # (npix, jmax)
    Pinv = np.linalg.pinv(Amat)                                 # (jmax, npix)
    P = np.zeros((jmax,) + Xc.shape)
    P[:, ap] = Pinv
    return P


def _zern_theory(link, P, ds):
    """Exact covariance of the fit coefficients for the generator (one screen, r0 = 1 m): var_j and rho_j(d)."""
    N, dx = link.N, link.dx
    sl = link.sl
    J = P.shape[0]
    full = np.zeros((J, N, N))
    full[:, sl, sl] = P
    q = np.fft.fft2(full)                                      # q(f) up to a phase; |q|^2 matters
    f = np.fft.fftfreq(N, dx)
    FX, FY = np.meshgrid(f, f, indexing="xy")
    F2 = FX ** 2 + FY ** 2
    with np.errstate(divide="ignore"):
        psd = 0.023 * F2 ** (-11 / 6)
    psd[0, 0] = 0.0
    W = psd / (N * dx) ** 2                                    # PSD df^2
    q2 = np.abs(q) ** 2
    var = (W * q2).sum((-2, -1))
    cov = {d: (W * q2 * np.cos(2 * math.pi * FX * d)).sum((-2, -1)) for d in ds}
    xg = link.cpu.Xc, link.cpu.Yc
    df = 1.0 / (N * dx)
    for p in range(1, link.nsub + 1):
        dfp = df / 3 ** p
        for a in (-1, 0, 1):
            for c in (-1, 0, 1):
                if a == 0 and c == 0:
                    continue
                fxv, fyv = c * dfp, a * dfp
                wgt = 0.023 * (fxv ** 2 + fyv ** 2) ** (-11 / 6) * dfp ** 2
                e = np.exp(2j * math.pi * (fxv * xg[0] + fyv * xg[1]))
                qq = np.abs((P * e).sum((-2, -1))) ** 2
                var = var + wgt * qq
                for d in ds:
                    cov[d] = cov[d] + wgt * qq * math.cos(2 * math.pi * fxv * d)
    return var, {d: cov[d] / var for d in ds}


def zern(s2, tau_cs, n, batch, seed, out):
    from e1_delay import rho_of
    t0 = time.time()
    link = FFLink(s2)
    P = _zernike_weights(link)
    Pt = torch.tensor(P, dtype=torch.float64, device=DEV)
    sl = link.sl
    scale = torch.tensor([r ** (-5 / 6) for r in link.r0], dtype=torch.float64, device=DEV)
    res = {"s2": s2, "n": n, "seed": seed, "j": list(range(2, 11)), "rows": []}
    ws = {tc: wind(link, tc) for tc in tau_cs}
    var_th, rho_th = _zern_theory(link, P, [w["d_m"] for w in ws.values()])
    var_th_path = var_th * float((scale ** 2).sum())           # independent screens, scaled by r0_i^{-5/6}
    for tc in tau_cs:
        w = ws[tc]
        gen = torch.Generator(device=DEV).manual_seed(seed)
        A0, A1 = [], []
        done = 0
        while done < n:
            b = min(batch, n - done)
            s0, s1 = link.screens_pair(b, gen, w["d_m"])
            for s, acc in ((s0, A0), (s1, A1)):
                ph = (s[:, :, sl, sl].double() * scale[None, :, None, None]).sum(1)   # aperture phase (b, nc, nc)
                acc.append(torch.einsum("jyx,byx->bj", Pt, ph).cpu().numpy())
            done += b
        A0, A1 = np.concatenate(A0)[:, 1:], np.concatenate(A1)[:, 1:]
        corr = np.array([np.corrcoef(A0[:, j], A1[:, j])[0, 1] for j in range(A0.shape[1])])
        se = (1 - corr ** 2) / math.sqrt(n - 3)                # delta-method SE of a correlation
        row = {"tau_c_ms": tc, **w, "rho_modelB": rho_of(tc), "corr_emp": corr.tolist(), "corr_se": se.tolist(),
               "corr_theory": rho_th[w["d_m"]][1:].tolist(),
               "var_emp_slot0": A0.var(0).tolist(), "var_emp_slot1": A1.var(0).tolist(),
               "var_theory": var_th_path[1:].tolist()}
        res["rows"].append(row)
        print(f"tau_c={tc:5.2f} ms d/dx={w['d_over_dx']:.3f} rhoB={row['rho_modelB']:.4f}  "
              + " ".join(f"j{j}:{c:.4f}({t:.4f})" for j, c, t in zip(range(2, 11), corr, row["corr_theory"])),
              flush=True)
    res["runtime_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1)
    return res


def marg(pattern, s2, out):
    """Slot t vs slot t-1: means and scintillation indices of I_n = Pap_n / Pap_n^vac, mean diagonal G_tt of the 8
    modes on their own ports, mean total coupled power; paired-difference z scores (pairs are independent)."""
    import an_e18b
    files = sorted(glob.glob(pattern))
    d = {k: np.concatenate([np.load(f)[k] for f in files]).astype(np.float64)
         for k in ("G_tt0", "G_tt1", "Pap0", "Pap1")}
    n = d["Pap0"].shape[0]
    pv = an_e18b.vacuum_pap(s2)
    I0, I1 = d["Pap0"] / pv, d["Pap1"] / pv
    import gpu_channel as gc
    own = [gc.RX_ALL.index(m) for m in gc.TX8]
    g0 = d["G_tt0"][:, own, range(8)]
    g1 = d["G_tt1"][:, own, range(8)]
    def z(a, b):
        dd = b - a
        return (dd.mean(0) / (dd.std(0, ddof=1) / math.sqrt(n))).tolist()
    def zsi(a, b):                                             # SI difference by the delta method on paired data
        out_ = []
        for j in range(a.shape[1]):
            x, y = a[:, j], b[:, j]
            si = lambda v: v.var() / v.mean() ** 2
            # influence functions of SI = E[v^2]/E[v]^2 - 1
            inf = lambda v: (v ** 2 - (v ** 2).mean()) / v.mean() ** 2 - 2 * (v ** 2).mean() / v.mean() ** 3 * (v - v.mean())
            dd = inf(y) - inf(x)
            out_.append(float((si(y) - si(x)) / (dd.std(ddof=1) / math.sqrt(n))))
        return out_
    from scipy import stats
    res = {"n_pairs": n, "files": len(files),
           "I_mean": [I0.mean(0).tolist(), I1.mean(0).tolist()], "I_mean_z": z(I0, I1),
           "I_SI": [(I0.var(0) / I0.mean(0) ** 2).tolist(), (I1.var(0) / I1.mean(0) ** 2).tolist()],
           "I_SI_z": zsi(I0, I1),
           "Gdiag_mean": [g0.mean(0).tolist(), g1.mean(0).tolist()], "Gdiag_mean_z": z(g0, g1),
           "Gtot_mean": [float(d["G_tt0"].sum((1, 2)).mean()), float(d["G_tt1"].sum((1, 2)).mean())],
           "Gtot_z": z(d["G_tt0"].sum((1, 2))[:, None], d["G_tt1"].sum((1, 2))[:, None])[0],
           "ks_I_pvalue_marginal_note": "two-sample KS treats the slots as independent (they are correlated): "
                                        "conservative only as a descriptive check",
           "ks_I_pvalue": [float(stats.ks_2samp(I0[:, j], I1[:, j]).pvalue) for j in range(8)],
           "spearman_I_t_minus_1_vs_t": [float(stats.spearmanr(I0[:, j], I1[:, j])[0]) for j in range(8)],
           "spearman_Gdiag_t_minus_1_vs_t": [float(stats.spearmanr(g0[:, j], g1[:, j])[0]) for j in range(8)]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in res.items()}), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "check", "zern", "marg"))
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--tau_c", type=float, default=10.0)
    ap.add_argument("--tau_cs", default="40,10,5,2.5,1")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=12999)
    ap.add_argument("--data", default=None, help="shard pattern (marg)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "run":
        run(a.s2, a.tau_c, a.n, a.batch, a.seed, a.out)
    elif a.mode == "check":
        check(a.s2)
    elif a.mode == "zern":
        zern(a.s2, [float(x) for x in a.tau_cs.split(",")], a.n, a.batch, a.seed, a.out)
    else:
        marg(a.data, a.s2, a.out)
