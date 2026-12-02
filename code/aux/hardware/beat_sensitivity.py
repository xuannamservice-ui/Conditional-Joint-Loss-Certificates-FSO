"""Sensitivity of the beat-product SNR penalty (Supplement S-IX, Prop. 'Carrier spacing') to
(a) the differential drift Delta_nu between array elements, (b) the decay of the laser line wings,
(c) the nominal spacing Delta_0, for M = 6 and M = 8.

Formulas are those of S-IX:
  penalty = 10 log10(1 + gamma_lb * kappa * Q_d),   Q_d = 1
  kappa   = |H(f_A)|^2 + kappa_wing,                f_A = Delta_0 - 2 B_o - Delta_nu
  |H(f)|^2 = 1 / (1 + (f/B_e)^8)                    (4th-order Butterworth, B_e = 10 GHz)
  kappa_wing = in-band share of the beat of the two line wings at separation Delta_w
             = int |H(f)|^2 L_b(f - Delta_w) df,  L_b ~ 2 L in the wings (L: two-sided field PSD of one line)
S-IX evaluates kappa_wing at Delta_w = Delta_0 - Delta_nu ("central"); we also give the conservative
"edge" value Delta_w = Delta_0 - Delta_nu - 2 B_o (nearest edge of the band-limited modulated spectra).

Line models (FWHM 1 MHz core in all cases):
  L2   Lorentzian, wings ~ 1/f^2 (Schawlow-Townes-Henry, white FM noise)
  P4   Lorentzian core, wings ~ 1/f^4 beyond corner f_c       L(x) = Lor(x) / (1 + (x/f_c)^2)
  P6   Lorentzian core, wings ~ 1/f^6 beyond corner f_c       L(x) = Lor(x) / (1 + (x/f_c)^4)
  RO   Lorentzian core times relaxation-oscillation transfer   L(x) = Lor(x) f_R^4 / ((f_R^2-x^2)^2 + (g x)^2)
       (FM-noise spectrum of a single-mode laser shaped by the RO response; wings ~ 1/f^6 beyond f_R,
        sideband peak (f_R/g)^2 = 9 at f_R); f_R = 10 GHz, g = f_R/3
  G    Gaussian core (e.g. 1/f frequency noise), wings negligible at tens of GHz
Small-phase approximation: far from the core the field PSD equals the phase-noise PSD S_nu(f)/f^2.
"""
import numpy as np
from scipy.integrate import quad

Be, NB, Bo = 10.0, 4, 10.0          # GHz
dnuL = 1e-3                         # 1 MHz FWHM in GHz
gam = {8: 10 ** 6.006, 6: 10 ** 6.165}   # gamma_lb of Table I (60.06 dB, 61.65 dB)
Qd = 1.0
lam_nm, c = 1550.0, 299792.458      # nm, GHz*nm... c in nm*GHz: nu[GHz] = c/lam
GHz_per_01nm = c / lam_nm ** 2 * 0.1 * 1e3 / 1e3  # d nu = c dlam / lam^2 ; c=2.998e8 m/s
GHz_per_01nm = 2.99792458e8 * 0.1e-9 / (1550e-9) ** 2 / 1e9   # = 12.48 GHz

H2 = lambda f: 1.0 / (1.0 + (np.abs(f) / Be) ** (2 * NB))
intH2 = quad(H2, -np.inf, np.inf)[0]

def lor(x):
    return (dnuL / (2 * np.pi)) / (x ** 2 + (dnuL / 2) ** 2)

def model(name, fc=10.0):
    if name == 'L2':
        return lambda x: lor(x)
    if name == 'P4':
        return lambda x: lor(x) / (1 + (x / fc) ** 2)
    if name == 'P6':
        return lambda x: lor(x) / (1 + (x / fc) ** 4)
    if name == 'RO':
        fR, g = fc, fc / 3
        return lambda x: lor(x) * fR ** 4 / ((fR ** 2 - x ** 2) ** 2 + (g * x) ** 2)
    if name == 'G':
        return lambda x: 0.0 * x
    raise ValueError(name)

def kappa_wing(L, Dw):
    """int |H(f)|^2 * 2 L(f - Dw) df, excluding the core |f - Dw| < 1 GHz (core term is in |H(f_A)|^2)."""
    if Dw <= 1.0:
        return np.inf
    g = lambda f: H2(f) * 2 * L(f - Dw)
    a = quad(g, -np.inf, Dw - 1.0, points=None, limit=400)[0] if False else \
        quad(g, -200, Dw - 1.0, limit=400, points=[-Be, 0.0, Be])[0] + quad(g, -np.inf, -200, limit=200)[0]
    b = quad(g, Dw + 1.0, Dw + 400, limit=400)[0] + quad(g, Dw + 400, np.inf, limit=200)[0]
    return a + b

def kappa(D0, dnu, L, edge=False):
    fA = D0 - 2 * Bo - dnu
    kf = H2(fA) if fA > 0 else 1.0
    Dw = D0 - dnu - (2 * Bo if edge else 0.0)
    return kf, kappa_wing(L, Dw)

def pen(k, M):
    return 10 * np.log10(1 + gam[M] * k * Qd)

kmax = {M: (10 ** 0.1 - 1) / (gam[M] * Qd) for M in (6, 8)}

if __name__ == '__main__':
    out = []
    P = lambda *a: (print(*a), out.append(' '.join(str(x) for x in a)))
    P(f"int|H|^2 df (two-sided) = {intH2:.2f} GHz;  1 dB budget kappa_max: M=8 {kmax[8]:.3e}, M=6 {kmax[6]:.3e};  0.1 nm = {GHz_per_01nm:.2f} GHz")
    # reproduce S-IX numbers
    kf, kw = kappa(100, 10, model('L2'))
    P(f"check S-IX: |H(70)|^2 = {kf:.3e} (paper 1.73e-7); Lorentzian wing at 90 GHz = {kw:.2e} (paper 8.2e-7); "
      f"pen M=8 filter only {pen(kf,8):.2f} dB (paper 0.70), M=6 {pen(kf,6):.2f} dB (paper 0.98)")

    models = [('G', 'G', 10), ('RO', 'RO f_R=10', 10), ('P6', 'P6 f_c=10', 10), ('P4', 'P4 f_c=10', 10),
              ('P4', 'P4 f_c=20', 20), ('L2', 'L2 (Lorentz)', 10)]
    D0s = [50, 75, 100, 125, 150, 200]
    dnus = [0, 5, 10, 15, 20]
    for edge in (False, True):
        P(f"\n=== Penalty (dB), wing evaluated at {'edge Delta_0-Delta_nu-2B_o' if edge else 'centre Delta_0-Delta_nu (S-IX convention)'} ===")
        for M in (8, 6):
            P(f"-- M = {M} (gamma_lb = {10*np.log10(gam[M]):.2f} dB) --")
            P("model".ljust(14) + "D0\\dnu " + ''.join(f"{d:>8}" for d in dnus))
            for key, lab, fc in models:
                L = model(key, fc)
                for D0 in D0s:
                    row = []
                    for d in dnus:
                        kf, kw = kappa(D0, d, L, edge)
                        row.append(pen(kf + kw, M))
                    P(lab.ljust(14) + f"{D0:>6} " + ''.join(f"{v:8.2f}" if v < 99 else f"{'>99':>8}" for v in row))

    # Design rule: largest drift with penalty <= 1 dB, per model / spacing / M
    P("\n=== Largest differential drift Delta_nu (GHz) with penalty <= 1 dB (centre / edge) ===")
    from scipy.optimize import brentq
    def maxdrift(D0, L, M, edge):
        f = lambda d: pen(sum(kappa(D0, d, L, edge)), M) - 1.0
        if f(0.0) > 0: return None
        hi = D0 - 2 * Bo - 1e-6 - (2 * Bo if edge else 0) - 1.5
        hi = min(hi, D0 - 2 * Bo - 0.01)
        if f(hi) <= 0: return hi
        return brentq(f, 0.0, hi, xtol=0.01)
    P("model".ljust(14) + "M  " + ''.join(f"{D0:>14}" for D0 in D0s))
    for M in (8, 6):
        for key, lab, fc in models:
            L = model(key, fc)
            cells = []
            for D0 in D0s:
                a, b = maxdrift(D0, L, M, False), maxdrift(D0, L, M, True)
                s = lambda v: '--' if v is None else f"{v:.1f}"
                cells.append(f"{s(a)}/{s(b)}")
            P(lab.ljust(14) + f"{M}  " + ''.join(f"{c:>14}" for c in cells))

    # Smallest spacing at drift 10 GHz with <= 1 dB
    P("\n=== Smallest spacing Delta_0 (GHz) with penalty <= 1 dB at Delta_nu = 10 GHz (centre / edge) ===")
    for M in (8, 6):
        for key, lab, fc in models:
            L = model(key, fc)
            r = []
            for edge in (False, True):
                f = lambda D0: pen(sum(kappa(D0, 10.0, L, edge)), M) - 1.0
                r.append(brentq(f, 2 * Bo + 10 + 2 * Bo * edge + 3, 2000, xtol=0.1))
            P(f"{lab:14s} M={M}: {r[0]:7.1f} / {r[1]:7.1f}")

    # Lorentzian linewidth requirement
    P("\n=== Largest Lorentzian FWHM (MHz) with penalty <= 1 dB (kappa_wing scales with FWHM) ===")
    for M in (8, 6):
        for D0 in (100, 125, 150, 200):
            for d in (5, 10, 20):
                kf, kw1 = kappa(D0, d, model('L2'))
                _, kw1e = kappa(D0, d, model('L2'), True)
                bud = kmax[M] - kf
                s = lambda kw: (f"{1e3*dnuL*bud/kw:.3f}" if bud > 0 else 'none')
                P(f"M={M} D0={D0} dnu={d}: budget for wings {bud:.2e}; FWHM_max centre {s(kw1)} MHz, edge {s(kw1e)} MHz")

    # Flat spectral floor (wings + background) requirement near the other carriers
    P("\n=== Max relative spectral density of a laser near the other carriers (dB per 0.1 nm rel. carrier) ===")
    P("kappa_floor = 2 rho int|H|^2 ; rho in 1/GHz")
    for M in (8, 6):
        for D0 in (75, 100, 125, 150, 200):
            for d in (0, 10, 20):
                kf, _ = kappa(D0, d, model('G'))
                bud = kmax[M] - kf
                if bud <= 0:
                    P(f"M={M} D0={D0} dnu={d}: no budget"); continue
                rho = bud / (2 * intH2)
                P(f"M={M} D0={D0} dnu={d}: wing budget {bud:.2e} -> rho <= {rho:.2e}/GHz = {10*np.log10(rho*GHz_per_01nm):.1f} dB/0.1nm")
    rL = lor(90.0)
    P(f"Lorentzian 1 MHz at 90 GHz: {rL:.2e}/GHz = {10*np.log10(rL*GHz_per_01nm):.1f} dB/0.1nm")

    # Side modes: SMSR requirement vs distance of a side mode from the nearest other carrier
    P("\n=== Required SMSR (dB) of a side mode at distance d from another carrier (beat at d, smeared by +-2B_o and drift) ===")
    for M in (8, 6):
        for D0, dnu in ((100, 5), (100, 10), (125, 10), (125, 20)):
            kf, _ = kappa(D0, dnu, model('G'))
            bud = kmax[M] - kf
            for dist in (0, 40, 50, 62.5):
                fb = dist - 2 * Bo - dnu
                h = H2(fb) if fb > 0 else 1.0
                P(f"M={M} D0={D0} dnu={dnu}: d={dist:5.1f} GHz -> beat edge {max(fb,0):4.0f} GHz, |H|^2={h:.2e}, SMSR >= {10*np.log10(2*h/bud):.1f} dB (two-sided: n with m and m with n)")

    # CWDM band fit
    P("\n=== Span of M carriers (nm) at 1550 nm; plus common drift 0.1 nm/K over 70 K = 7 nm ===")
    for M in (6, 8):
        for D0 in (100, 125, 150, 200):
            span = (M - 1) * D0 / GHz_per_01nm * 0.1
            P(f"M={M} D0={D0}: span {span:.1f} nm; span + 7 nm common drift = {span+7:.1f} nm")

    open(__file__.replace('.py', '.txt'), 'w').write('\n'.join(out) + '\n')
