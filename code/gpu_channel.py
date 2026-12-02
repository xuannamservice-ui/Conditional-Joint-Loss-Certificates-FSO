"""GPU (PyTorch, float64) implementation of the OAM channel of the 3DGS paper's simulator (phy_sim/oamfso.py).

The field of the eight transmitted modes TX8 = (-4..-1, 1..4) is projected on the 13 sorter ports -6..6 for
every phase screen, so that all configurations of run_modeset.CFG are taken from the same screen (common
random numbers), exactly as run_traces_corr.py does. The arithmetic follows oamfso.OAMChannel.power_coupling;
check_equivalence() compares the two implementations on the same normal vectors.
"""
from __future__ import annotations

import math
import os
import sys

import json
import os

import numpy as np
import torch

PHY = os.environ.get("PHY_SIM", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phy_sim"))
sys.path.insert(0, os.path.abspath(PHY))
import oamfso as of            # noqa: E402
import run_modeset as rm       # noqa: E402

TX8 = tuple(rm.TX8)
RX_ALL = tuple(range(-6, 7))
GTH = of.gamma_th_from_ber()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def cfg_index(cfg):
    """Row (port) and column (mode) indices of a configuration within the 13 x 8 field."""
    tx, rx = rm.CFG[cfg]
    return [RX_ALL.index(m) for m in rx], [TX8.index(m) for m in tx]


def snr0(M):
    return rm.snr0(M)


class Field:
    """Power coupling |h_rn|^2 for r in RX_ALL, n in TX8, from standard-normal Zernike vectors z."""

    def __init__(self, s2, device=DEV):
        base = of.OAMChannel()
        gr = base.grid
        U = {m: of.lg_mode(m, gr["r"], gr["phi"], base.w) for m in RX_ALL}
        Q = (np.conj(np.stack([U[m] for m in RX_ALL]))[:, None, :] * np.stack([U[m] for m in TX8])[None, :, :]
             * gr["dA"]).reshape(len(RX_ALL) * len(TX8), -1).T
        scale = of.turbulence(s2)["D_over_r0"] ** (5 / 6)
        self.A = torch.tensor(base.Lc.T * scale, dtype=DT, device=device)        # z -> a
        self.Z = torch.tensor(base.Z, dtype=DT, device=device)                   # a -> Phi
        self.Qr = torch.tensor(np.ascontiguousarray(Q.real), dtype=DT, device=device)
        self.Qi = torch.tensor(np.ascontiguousarray(Q.imag), dtype=DT, device=device)
        self.J = base.j_list.size
        self.alpha, self.beta = base.gg_params(s2)
        # scintillation law (spec D2): LAW unset or "gg" -> Gamma-Gamma over the port collecting diameter;
        # LAW=<path of a wo_law json> -> wave-optics-calibrated law: Gamma(alpha), Gamma(beta) fitted to the split-step
        # aperture power, deterministic mean eta_n absorbed into the coupling columns
        self.law = os.environ.get("LAW", "gg")
        self.eta = None
        if self.law != "gg":
            wo = json.load(open(self.law))
            self.alpha, self.beta = float(wo["alpha"]), float(wo["beta"])
            self.eta = torch.tensor(wo["eta"], dtype=DT, device=device)
        self.s2 = s2
        self.device = device

    def coupling(self, z):
        """z: (B, J) tensor or array of standard normals -> (B, 13, 8) power coupling (float64 tensor)."""
        z = torch.as_tensor(z, dtype=DT, device=self.device)
        Phi = (z @ self.A) @ self.Z
        c, s = torch.cos(Phi), torch.sin(Phi)
        hr = c @ self.Qr - s @ self.Qi
        hi = c @ self.Qi + s @ self.Qr
        P = (hr * hr + hi * hi).reshape(z.shape[0], len(RX_ALL), len(TX8))
        return P if self.eta is None else P * self.eta


def select(Call, cfg):
    rows, cols = cfg_index(cfg)
    return Call[:, rows][:, :, cols]


def delta2(C):
    """Squared distance of every column from the span of the others, 1/[(C^T C)^{-1}]_nn; (B, M)."""
    A = C.transpose(-1, -2) @ C
    return 1.0 / torch.diagonal(torch.linalg.inv(A), dim1=-2, dim2=-1)


def sinr_mmse(G, snr):
    """Unbiased MMSE SINR at uniform power, identical to oamfso.sinr_mmse (sigma2 = 1, P = snr)."""
    M = G.shape[-1]
    A = G.transpose(-1, -2) @ G + torch.eye(M, dtype=G.dtype, device=G.device) / snr
    d = torch.diagonal(torch.linalg.inv(A), dim1=-2, dim2=-1)
    return snr / d - 1.0


def check_equivalence(s2=2.5, n=64, seed=1):
    """Max relative difference between Field.coupling and oamfso.OAMChannel(TX8, RX_ALL).power_coupling."""
    rng = np.random.default_rng(seed)
    ch = of.OAMChannel(modes=TX8, rx_modes=RX_ALL)
    z = rng.standard_normal((n, ch.j_list.size))
    ref = ch.power_coupling(ch.coeffs(z, s2))
    got = Field(s2).coupling(z).cpu().numpy()
    I = ch.scint(rng, n, s2)
    G = ref * I[:, None, :]
    snr = snr0(8)
    g_ref = of.sinr_mmse(G, snr)
    g_got = sinr_mmse(torch.tensor(G, dtype=DT, device=DEV), snr).cpu().numpy()
    return {"coupling_max_rel": float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300))),
            "sinr_mmse_max_rel": float(np.max(np.abs(g_got - g_ref) / np.abs(g_ref)))}


if __name__ == "__main__":
    print("device", DEV, "max rel/abs diff vs oamfso:", check_equivalence())
