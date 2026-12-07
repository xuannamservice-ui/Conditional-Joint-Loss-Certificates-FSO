"""GPU (PyTorch) port of phy_sim/splitstep/split_step.py: multi-screen wave-optics propagation of the eight OAM
modes and the Gaussian beacon, batched over realizations. Physics and parameters are those of split_step.py
(imported): screen layout matching the plane-wave r0 and Rytov variance, Kolmogorov FFT screens with three levels of
3 x 3 subharmonics, angular-spectrum steps with a super-Gaussian absorber, receive-side tip/tilt correction by the
beacon, projection on the 13 sorter modes. complex64 fields as in the CPU code.

Output per realization: G_tt (13 x 8) power coupling including scintillation (the channel itself), G_raw, Pap (9)
power in the aperture per carrier (the power-tap observation of A5'), beacon tilt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.environ.get("SPLITSTEP", os.path.join(HERE, "..", "phy_sim", "splitstep"))
sys.path.insert(0, os.path.abspath(SS))
import split_step as ss        # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CD = torch.complex64


class GPULink:
    def __init__(self, s2, N=ss.N_DEF, dx=ss.DX_DEF, Ns=ss.NS_DEF, nsub=3):
        self.cpu = ss.Link(s2, N, dx, Ns, nsub=nsub)            # CPU reference objects (grid, layout, fields)
        g = self.cpu.g
        self.N, self.dx, self.Ns, self.nsub = N, dx, Ns, nsub
        t = lambda a, dt=CD: torch.tensor(np.asarray(a), dtype=dt, device=DEV)
        self.U0 = t(self.cpu.U0)                                   # (9, N, N)
        self.sg = t(g.sg, torch.float32)
        self.sqrt_psd = t(g.sqrt_psd_df, torch.float32)
        self.H = {round(float(dz), 9): t(g.H(dz)) for dz in set(np.round(self.cpu.dzs, 9))}
        self.dzs = [round(float(d), 9) for d in self.cpu.dzs]
        self.r0 = [float(r) for r in self.cpu.r0]
        self.x = torch.tensor(g.x, dtype=torch.float64, device=DEV)
        sl = self.cpu.sl
        self.sl = sl
        self.Xc = t(self.cpu.Xc, torch.float32)
        self.Yc = t(self.cpu.Yc, torch.float32)
        self.ap = t(self.cpu.ap, torch.float32)
        self.curv = t(self.cpu.curv)
        self.Ur = t(self.cpu.Ur)                                   # (13, nc, nc), masked
        self.K = ss.K

    def screens(self, b, gen):
        """b x Ns screens for r0 = 1 m (real and imaginary parts of complex screens), float32 (b, Ns, N, N)."""
        N = self.N
        npair = (self.Ns + 1) // 2
        cn = torch.complex(torch.randn((b, npair, N, N), generator=gen, device=DEV),
                           torch.randn((b, npair, N, N), generator=gen, device=DEV)) * self.sqrt_psd
        scr = torch.fft.ifft2(cn) * (N * N)
        lo = torch.zeros((b, npair, N, N), dtype=torch.complex128, device=DEV)
        df = 1.0 / (N * self.dx)
        for p in range(1, self.nsub + 1):
            dfp = df / 3 ** p
            fx = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64, device=DEV) * dfp
            FXs, FYs = torch.meshgrid(fx, fx, indexing="xy")
            f2 = FXs ** 2 + FYs ** 2
            psd = torch.where(f2 > 0, 0.023 * f2.clamp(min=1e-300) ** (-11 / 6), torch.zeros_like(f2))
            c = torch.complex(torch.randn((b, npair, 3, 3), generator=gen, device=DEV, dtype=torch.float64),
                              torch.randn((b, npair, 3, 3), generator=gen, device=DEV, dtype=torch.float64)) \
                * torch.sqrt(psd) * dfp
            ex = torch.exp(2j * math.pi * fx[:, None] * self.x[None, :])     # (3, N)
            lo = lo + torch.einsum("ay,bpac,cx->bpyx", ex, c, ex)
        lo = lo - lo.mean(dim=(-2, -1), keepdim=True)
        scr = scr.to(torch.complex128) + lo
        out = torch.empty((b, self.Ns, N, N), dtype=torch.float32, device=DEV)
        for i in range(self.Ns):
            part = scr[:, i // 2]
            out[:, i] = (part.real if i % 2 == 0 else part.imag).float()
        return out

    def prop(self, U, dz):
        F = torch.fft.fft2(U)
        F = F * self.H[dz]
        return torch.fft.ifft2(F) * self.sg

    def realize(self, b, gen):
        scr = self.screens(b, gen)                                  # (b, Ns, N, N)
        U = self.U0[None].expand(b, -1, -1, -1).clone()             # (b, 9, N, N)
        U = self.prop(U, self.dzs[0])
        for i in range(self.Ns):
            ph = scr[:, i] * self.r0[i] ** (-5 / 6)
            U = U * torch.exp(1j * ph.to(CD))[:, None]
            U = self.prop(U, self.dzs[i + 1])
        return self.receive(U)

    def receive(self, U):
        dx2 = self.dx ** 2
        sl = self.sl
        Uc = U[:, :, sl, sl] * self.curv                            # (b, 9, nc, nc)
        Pap = ((Uc.abs() ** 2) * self.ap).sum((-2, -1)) * dx2
        bfield = Uc[:, -1]
        wb = (bfield.abs() ** 2) * self.ap
        gy, gx = torch.gradient(bfield, spacing=self.dx, dim=(-2, -1))
        tx = ((torch.conj(bfield) * gx).imag * self.ap).sum((-2, -1)) / (self.K * wb.sum((-2, -1)))
        ty = ((torch.conj(bfield) * gy).imag * self.ap).sum((-2, -1)) / (self.K * wb.sum((-2, -1)))
        Um = Uc[:, :8]
        h_raw = torch.einsum("rij,bnij->brn", torch.conj(self.Ur), Um) * dx2
        corr = torch.exp(-1j * self.K * (tx[:, None, None] * self.Xc + ty[:, None, None] * self.Yc).to(CD))
        h_tt = torch.einsum("rij,bnij->brn", torch.conj(self.Ur), Um * corr[:, None]) * dx2
        return {"G_tt": (h_tt.abs() ** 2).float(), "G_raw": (h_raw.abs() ** 2).float(), "Pap": Pap.float(),
                "tilt": torch.stack((tx, ty), 1).float()}


def run(s2, n_real, batch, seed, out, shard=20000, N=ss.N_DEF, dx=ss.DX_DEF, Ns=ss.NS_DEF):
    """Writes shards out_<k>.npz with G_tt (float32), Pap and tilt; G_raw is not stored.
    N, dx, Ns: grid points per side, grid spacing, number of screens (E2-1b convergence check; defaults unchanged)."""
    t0 = time.time()
    link = GPULink(s2, N, dx, Ns)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    acc = {"G_tt": [], "Pap": [], "tilt": []}
    done, k, inshard = 0, 0, 0
    while done < n_real:
        b = min(batch, n_real - done)
        r = link.realize(b, gen)
        for key in acc:
            acc[key].append(r[key].cpu().numpy())
        done += b; inshard += b
        if inshard >= shard or done == n_real:
            np.savez_compressed(f"{out}_{k:03d}.npz", **{key: np.concatenate(v) for key, v in acc.items()})
            acc = {key: [] for key in acc}; inshard = 0; k += 1
            print(f"s2={s2} {done}/{n_real} {time.time() - t0:.0f}s", flush=True)
    meta = {"s2": s2, "n_real": n_real, "batch": batch, "seed": seed, "N": link.N, "dx": link.dx, "Ns": link.Ns,
            "nsub": link.nsub, "shards": k, "runtime_s": time.time() - t0, "torch": torch.__version__}
    json.dump(meta, open(out + ".json", "w"), indent=1)
    print("done", meta["runtime_s"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", type=float, default=2.5)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--nx", type=int, default=ss.N_DEF, help="grid points per side (E2-1b; default N_DEF)")
    ap.add_argument("--dx", type=float, default=ss.DX_DEF, help="grid spacing in m (E2-1b; default DX_DEF)")
    ap.add_argument("--Ns", type=int, default=ss.NS_DEF, help="number of phase screens (E2-1b; default NS_DEF)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.s2, a.n, a.batch, a.seed, a.out, N=a.nx, dx=a.dx, Ns=a.Ns)
