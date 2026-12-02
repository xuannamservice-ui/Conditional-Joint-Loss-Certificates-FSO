"""LaTeX rows for the S-IX sensitivity and design-rule tables (imports beat_sensitivity.py)."""
import numpy as np
from scipy.optimize import brentq
from beat_sensitivity import kappa, pen, model, kmax, H2, intH2, GHz_per_01nm, Bo
fast, p4, lz = model('RO', 10.0), model('P4', 20.0), model('L2')
out = []
def fmt(v):
    return r'$>\!50$' if v > 50 else f'{v:.2f}' if v < 10 else f'{v:.1f}'
out.append('% Table: penalty (dB), centre convention; columns dnu=0,10,20 for M=8 then M=6')
for D0 in (75, 100, 125, 150, 200):
    for lab, L in (('RO', fast), ('$f^{-4}$', p4), ('Lor.', lz)):
        cells = [fmt(pen(sum(kappa(D0, d, L)), M)) for M in (8, 6) for d in (0, 10, 20)]
        out.append(f'{D0} & {lab} & ' + ' & '.join(cells) + r' \\')
out.append('% Design rule rows: D0 & M & max dnu fast & max dnu f^-4 (edge) & Lorentz FWHM max (dnu=10, centre) & floor dB/0.1nm (dnu=10) & SMSR d=50 & SMSR d=62.5 & span nm & window left nm')
def maxdrift(D0, L, M, edge):
    f = lambda d: pen(sum(kappa(D0, d, L, edge)), M) - 1.0
    if f(0.0) > 0: return None
    hi = D0 - 2*Bo - 2*Bo*edge - 1.5
    return hi if f(hi) <= 0 else brentq(f, 0.0, hi, xtol=0.01)
for D0 in (100, 125, 150, 200):
    for M in (8, 6):
        a = maxdrift(D0, fast, M, False); b = maxdrift(D0, p4, M, True)
        kf, kw = kappa(D0, 10.0, lz); bud = kmax[M] - kf
        fw = 1e3*1e-3*bud/kw if bud > 0 else 0
        rho = bud/(2*intH2); rdb = 10*np.log10(rho*GHz_per_01nm) if bud > 0 else float('nan')
        sm = []
        for dist in (50, 62.5):
            fb = dist - 2*Bo - 10; h = H2(fb) if fb > 0 else 1.0
            sm.append(10*np.log10(2*h/bud))
        span = (M-1)*D0/GHz_per_01nm*0.1
        s = lambda v: '--' if v is None else f'{v:.1f}'
        out.append(f'{D0} & {M} & {s(a)} & {s(b)} & {fw:.2f} & {rdb:.0f} & {sm[0]:.0f} & {sm[1]:.0f} & {span:.1f} & {13-span:.1f}' + r' \\')
open('tables.tex', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
