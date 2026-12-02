"""Fixed rule (written before the IS runs) for the SNR grid of E1-2/E1-3 from the pilot bound curves:
for each configuration, the 2.5-dB grid points at which the ZF bound of the pair (-1,+1) lies in [1e-8, 3e-2],
thinned to at most 10 points evenly spaced in index; the E1-1 points (offsets 0, -5, -10, -15 dB from snr0(M)) are
added for the unbiasedness check against direct Monte Carlo."""
import json, sys
import numpy as np
import gpu_channel as gc

pil = json.load(open(sys.argv[1]))
snr = np.array(pil["snr_dB"])
grid = {}
for cfg, sets in pil["bound"].items():
    b = np.array(sets["(-1,+1)"])
    idx = np.flatnonzero((b >= 1e-8) & (b <= 3e-2))
    if idx.size > 10:
        idx = idx[np.round(np.linspace(0, idx.size - 1, 10)).astype(int)]
    pts = [float(s) for s in snr[idx]]
    if cfg in ("T6R11", "T8R11", "T8R8"):
        M = len(gc.rm.CFG[cfg][0])
        base = 10 * np.log10(gc.snr0(M))
        pts += [round(base + o, 4) for o in (0.0, -5.0, -10.0, -15.0)]
    grid[cfg] = sorted(set(pts))
json.dump(grid, open(sys.argv[2], "w"), indent=1)
print({k: len(v) for k, v in grid.items()})
