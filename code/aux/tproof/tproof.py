"""Computer-assisted proof of the transversality condition (T) of Theorem S1(i) (thm:smallball) for the Zernike
coupling map of the paper, by ball arithmetic (Arb via python-flint) and the Krawczyk operator.

Model (exactly as implemented in phy_sim/oamfso.py and code/gpu_channel.py, with the stored double-precision
constants taken as exact model data):
    Phi(z) = s * (Lc z)^T Zg            (Zernike phase on the G aperture grid points; s = (D/r0)^(5/6))
    h_{i,n}(z) = sum_g Q_{(i,n),g} exp(j Phi_g(z)),   C_{i,n}(z) = |h_{i,n}(z)|^2.
All arithmetic below on these data is rigorous (outward-rounded balls, prec 128 bits); numpy is used only to find
approximate points and preconditioners, whose values are then taken as exact inputs.

Square system (gauge fixed): unknowns x = (t, q) in R^{kappa*} x R^M, z = z0 + W t, with W (d x kappa*) the leading
right singular vectors of the numerical J*, and the linear normalisation v^T q = 1:
    F(t, q) = [ C(z0 + W t) q ; v^T q - 1 ]  in R^{N_r + 1},   N_r + 1 = kappa* + M.
At a zero, F'(x*) is nonsingular  <=>  C(z*) has rank exactly M-1 (kernel spanned by q*) and U^T (dC/dz W) q* is
nonsingular, so J* has rank kappa*.  Krawczyk: K(X) = x~ - R F(x~) + (I - R F'(X))(X - x~) contained in int X proves
a unique zero in X and the nonsingularity of every matrix in F'(X).

The symmetry C[b,a] = C[-a,-b] reduces the rank of the derivative of vec C (e.g. 36 free entries of 64 for T8R8) but
not that of this square system: the unknowns are (t, q), not the entries of C, so no equation is a consequence of
another, and the certified nonsingularity of F'(X) is the proof that the symmetry does not obstruct (T).
"""
import hashlib
import json
import math
import sys
import time

import numpy as np

PHY = ("<local> Paper/Semantic_Aware_Generative_Error_Concealment_for_Resilient_Real_Time_"
       "3D_Gaussian_Splatting_Streaming_over_Turbulent_FSO_Backhaul-2/sim")
sys.path.insert(0, PHY)
import oamfso as of            # noqa: E402
import run_modeset as rm       # noqa: E402
from flint import arb, arb_mat, ctx   # noqa: E402

ctx.prec = 128
S2 = 2.5
TX8 = list(rm.TX8)
RXALL = list(range(-6, 7))
import os                       # noqa: E402
NGRID = int(os.environ.get("NGRID", of.N_GRID))   # 64 = the model of all simulations; finer grids for the cross-check
START_NPZ = os.environ.get("START_NPZ")           # e.g. tproof_final2_{cfg}_{st}.npz: start from a certified screen
ch = of.OAMChannel(N=NGRID, modes=TX8, rx_modes=RXALL)
d = ch.j_list.size
s_sc = float(of.turbulence(S2)["D_over_r0"] ** (5 / 6))
Lc = np.ascontiguousarray(ch.Lc)
Zg = np.ascontiguousarray(ch.Z)
QT = np.ascontiguousarray(ch.QT)                 # (G, 13*8) complex
G = Zg.shape[1]
Mphi = s_sc * (Lc.T @ Zg)                        # double model only for the approximate (numpy) stage
DATA_MD5 = hashlib.md5(b"".join(np.ascontiguousarray(a).tobytes() for a in (Lc, Zg, QT.real, QT.imag))
                       + np.float64(s_sc).tobytes()).hexdigest()


# ------------------------------------------------------------------ approximate (double) stage
def h_and_dh(z):
    e = np.exp(1j * (z @ Mphi))
    h = e @ QT
    dh = (1j * Mphi * e[None, :]) @ QT             # (d, 104)
    return h, dh


def Cfull(z, rows, cols):
    h, dh = h_and_dh(z)
    C = (np.abs(h) ** 2).reshape(13, 8)[np.ix_(rows, cols)]
    dC = (2 * np.real(np.conj(h)[None, :] * dh)).reshape(d, 13, 8)[:, rows][:, :, cols]
    return C, dC


def newton_T(z, rows, cols, iters=40):
    M = len(cols)
    for it in range(iters):
        C, dC = Cfull(z, rows, cols)
        U_, S_, Vt = np.linalg.svd(C)
        q = Vt[-1]
        Uq = U_[:, M - 1:]
        T = np.einsum('rk,jrn,n->kj', Uq, dC, q)
        r = Uq.T @ C @ q
        if S_[-1] < 1e-15:
            break
        z = z - np.linalg.pinv(T) @ r
    return z, q, T, S_, it


def square_F(z0, W, x, v, rows, cols):
    kap = W.shape[1]
    t, q = x[:kap], x[kap:]
    C, dC = Cfull(z0 + W @ t, rows, cols)
    F = np.concatenate([C @ q, [v @ q - 1.0]])
    Jt = np.einsum('jrn,n,jk->rk', dC, q, W)
    J = np.block([[Jt, C], [np.zeros((1, kap)), v[None, :]]])
    return F, J


# ------------------------------------------------------------------ rigorous (ball) stage
def amat(A):
    A = np.atleast_2d(np.asarray(A, dtype=float))
    return arb_mat(A.shape[0], A.shape[1], [float(a) for a in A.ravel()])


def up(x):      # rigorous upper bound of |x| as a float (rounded up)
    return float(abs(x).upper().mid()) * (1 + 2 ** -50) + 1e-300


def lo(x):      # rigorous lower bound of x as a float (rounded down)
    v = float(x.lower().mid())
    return v - abs(v) * 2 ** -50 - 1e-300


class Ball:
    def __init__(self):
        t0 = time.time()
        self.Lc = amat(Lc)
        self.Zg = amat(Zg)
        self.Qr = amat(QT.real)
        self.Qi = amat(QT.imag)
        self.s = arb(s_sc)
        self.setup = time.time() - t0

    def prepare(self, z0, W):
        self.Phi0 = (amat(z0[None, :]) * self.Lc.transpose()) * self.Zg * self.s       # 1 x G
        self.Bt = (amat(W.T) * self.Lc.transpose()) * self.Zg * self.s                  # kap x G
        self.kap = W.shape[1]

    def coupling(self, tb):
        """tb: list of arb (point or ball) -> hr, hi (1 x 104), dhr, dhi (kap x 104) enclosing all t in tb."""
        kap = self.kap
        c = []
        sn = []
        cb = []
        sb = []
        for g in range(G):
            ph = self.Phi0[0, g]
            for k in range(kap):
                ph += tb[k] * self.Bt[k, g]
            sg, cg = ph.sin_cos()
            c.append(cg)
            sn.append(sg)
            for k in range(kap):
                cb.append(cg * self.Bt[k, g])
                sb.append(sg * self.Bt[k, g])
        cv = arb_mat(1, G, c)
        sv = arb_mat(1, G, sn)
        CB = arb_mat(G, kap, cb).transpose()
        SB = arb_mat(G, kap, sb).transpose()
        hr = cv * self.Qr - sv * self.Qi
        hi = cv * self.Qi + sv * self.Qr
        dhr = -(SB * self.Qr) - CB * self.Qi
        dhi = -(SB * self.Qi) + CB * self.Qr
        return hr, hi, dhr, dhi


def certify(name, z0, W, xt, v, rows, cols, ball, r, aux=True):
    """Krawczyk test on X = xt +- r (all coordinates).  Returns dict of rigorous quantities."""
    kap = W.shape[1]
    Nr, M = len(rows), len(cols)
    n = kap + M
    idx = [[i * 8 + c for c in cols] for i in rows]

    # F at the centre (point t, point q)
    hr, hi, _, _ = ball.coupling([arb(float(a)) for a in xt[:kap]])
    qc = [arb(float(a)) for a in xt[kap:]]
    Fc = []
    for i in range(Nr):
        acc = arb(0)
        for m in range(M):
            e = idx[i][m]
            acc += (hr[0, e] ** 2 + hi[0, e] ** 2) * qc[m]
        Fc.append(acc)
    acc = arb(-1)
    for m in range(M):
        acc += arb(float(v[m])) * qc[m]
    Fc.append(acc)

    # interval Jacobian over X
    tb = [arb(float(xt[k]), r) for k in range(kap)]
    qb = [arb(float(xt[kap + m]), r) for m in range(M)]
    hr, hi, dhr, dhi = ball.coupling(tb)
    Cb = [[hr[0, idx[i][m]] ** 2 + hi[0, idx[i][m]] ** 2 for m in range(M)] for i in range(Nr)]
    Gm = []
    for i in range(Nr):
        row = []
        for k in range(kap):
            acc = arb(0)
            for m in range(M):
                e = idx[i][m]
                acc += 2 * (hr[0, e] * dhr[k, e] + hi[0, e] * dhi[k, e]) * qb[m]
            row.append(acc)
        Gm.append(row)
    JX = arb_mat(n, n)
    for i in range(Nr):
        for k in range(kap):
            JX[i, k] = Gm[i][k]
        for m in range(M):
            JX[i, kap + m] = Cb[i][m]
    for m in range(M):
        JX[Nr, kap + m] = arb(float(v[m]))

    _, Jmid = square_F(z0, W, xt, v, rows, cols)
    Rn = np.linalg.inv(Jmid)
    R = amat(Rn)
    Fcm = arb_mat(n, 1, Fc)
    E = arb_mat(n, n)
    RJ = R * JX
    for i in range(n):
        for j in range(n):
            E[i, j] = (1 if i == j else 0) - RJ[i, j]
    dX = arb_mat(n, 1, [arb(0, r) for _ in range(n)])
    Kdev = -(R * Fcm) + E * dX                                   # K(X) - xt
    kdev = max(up(Kdev[i, 0]) for i in range(n))
    contract = kdev < r
    normE_inf = max(sum(up(E[i, j]) for j in range(n)) for i in range(n))
    normE_1 = max(sum(up(E[i, j]) for i in range(n)) for j in range(n))
    normE_F = math.sqrt(sum(up(E[i, j]) ** 2 for i in range(n) for j in range(n)))
    normE_2 = min(normE_F, math.sqrt(normE_1 * normE_inf))
    RtR = R.transpose() * R
    normR_2 = math.sqrt(max(sum(up(RtR[i, j]) for j in range(n)) for i in range(n)))
    res = dict(cfg=name, r=r, kap=kap, contract=bool(contract), K_dev=kdev, ratio=kdev / r,
               normE_inf=normE_inf, normE_2=normE_2, resid=max(up(f) for f in Fc))
    if not contract or not aux:
        return res
    res["sigmin_FX_lb"] = (1 - normE_2) / normR_2 if normE_2 < 1 else None

    # full support of the null vector: |q_n| >= |q~_n| - r on X, and q* lies in X
    qabs_lb = [abs(float(xt[kap + m])) - r for m in range(M)]
    qnorm_ub = math.sqrt(sum((abs(float(xt[kap + m])) + r) ** 2 for m in range(M)))
    res["min_abs_qhat_lb"] = min(qabs_lb) / qnorm_ub * (1 - 2 ** -50)

    # rank of C(z*) = M - 1: columns other than n0 independent (sigma_min lower bound), on the whole box
    n0 = int(np.argmax(np.abs(xt[kap:])))
    oth = [m for m in range(M) if m != n0]
    B0 = arb_mat(Nr, M - 1)
    for i in range(Nr):
        for jj, m in enumerate(oth):
            B0[i, jj] = Cb[i][m]
    Gram = B0.transpose() * B0
    res["sigmin_C_minus_n0_lb"] = math.sqrt(max(lam_min_lb(Gram), 0.0))
    # J* bound: sigma_min(U^T Gm) with U U^T = I - P*, P* the projector onto range(C*) = range(B0(z*))
    P = B0 * Gram.inv() * B0.transpose()
    IP = arb_mat(Nr, Nr)
    for i in range(Nr):
        for j in range(Nr):
            IP[i, j] = (1 if i == j else 0) - P[i, j]
    Gmat = arb_mat(Nr, kap)
    for i in range(Nr):
        for k in range(kap):
            Gmat[i, k] = Gm[i][k]
    Smat = Gmat.transpose() * IP * Gmat
    lam = lam_min_lb(Smat)
    WtW = amat(W.T) * amat(W)
    epsW = math.sqrt(sum(up(WtW[i, j] - (1 if i == j else 0)) ** 2 for i in range(kap) for j in range(kap)))
    if lam > 0:
        res["sigmin_JstarW_lb"] = math.sqrt(lam) / qnorm_ub * (1 - 2 ** -48)
        res["sigma_kap_Jstar_lb"] = res["sigmin_JstarW_lb"] / math.sqrt(1 + epsW) * (1 - 2 ** -48)
    else:
        res["sigmin_JstarW_lb"] = None
    return res


def lam_min_lb(S):
    """Rigorous lower bound on lambda_min of every symmetric matrix enclosed by the ball matrix S (n x n)."""
    n = S.nrows()
    Sm = np.array([[float(S[i, j].mid()) for j in range(n)] for i in range(n)])
    Sm = (Sm + Sm.T) / 2
    _, V = np.linalg.eigh(Sm)
    Va = amat(V)
    T = Va.transpose() * S * Va
    gl = min(lo(T[i, i]) - sum(up(T[i, j]) for j in range(n) if j != i) for i in range(n))
    VtV = Va.transpose() * Va
    eps = math.sqrt(sum(up(VtV[i, j] - (1 if i == j else 0)) ** 2 for i in range(n) for j in range(n)))
    if gl > 0:
        return gl / (1 + eps) * (1 - 2 ** -48)
    return gl * (1 + eps)


def run(name, start, ball, radii):
    tx, rx = rm.CFG[name]
    rows = [RXALL.index(m) for m in rx]
    cols = [TX8.index(m) for m in tx]
    Nr, M = len(rows), len(cols)
    kap = Nr - M + 1
    rng = np.random.default_rng(7)
    for _ in range(start + 1):          # same start screens as transcheck2.py (seed 7, 4000 draws per start)
        Z = rng.standard_normal((4000, d))
        CC = ch.power_coupling(ch.coeffs(Z, S2))[:, rows, :][:, :, cols]
        z = Z[np.argmin(np.linalg.svd(CC, compute_uv=False)[:, -1])].copy()
    if START_NPZ:
        f = np.load(START_NPZ.format(cfg=name, st=start))
        z = f["z0"] + f["W"] @ f["x"][:f["W"].shape[1]]
    z, q, T, S_, it = newton_T(z, rows, cols)
    _, sv, Vt = np.linalg.svd(T)
    W = Vt[:kap].T.copy()
    v = q / np.linalg.norm(q)
    x = np.concatenate([np.zeros(kap), v / (v @ v)])
    for _ in range(8):
        F, J = square_F(z, W, x, v, rows, cols)
        x = x - np.linalg.solve(J, F)
    F, J = square_F(z, W, x, v, rows, cols)
    ball.prepare(z, W)
    # quantities for the robustness margin (perturbed models C + dC, see eta_margin): ||R||_inf, ||q||_1 on X, ||W_k||
    Ra = amat(np.linalg.inv(J))
    normR_inf = max(sum(up(Ra[i, j]) for j in range(Ra.ncols())) for i in range(Ra.nrows()))
    WtW = amat(W.T) * amat(W)
    wmax = math.sqrt(max(up(WtW[k, k]) for k in range(kap)))
    out = dict(cfg=name, start=start, kap=kap, newton_iters=it, sigmin_num=float(S_[-1]),
               Jstar_sv_num=[float(a) for a in sv], min_abs_q_num=float(np.min(np.abs(v))),
               resid_num=float(np.max(np.abs(F))), sigmin_FJ_num=float(np.linalg.svd(J, compute_uv=False)[-1]),
               z_norm=float(np.linalg.norm(z)), tests=[])
    best = None
    for j, r in enumerate(radii):
        t0 = time.time()
        res = certify(name, z, W, x, v, rows, cols, ball, r, aux=False)
        res["sec"] = time.time() - t0
        out["tests"].append(res)
        if j == 0 and res["contract"]:
            # the zero lies in K(X), i.e. within K_dev of x~: re-run on the tight box x~ +- 2 K_dev and evaluate the
            # auxiliary bounds (support of q, rank of C, J*) there; fall back to X itself if it does not contract
            tight = certify(name, z, W, x, v, rows, cols, ball, 2 * res["K_dev"], aux=True)
            if not tight["contract"]:
                tight = certify(name, z, W, x, v, rows, cols, ball, r, aux=True)
            out["tight"] = tight
            print("TIGHT", json.dumps(tight), flush=True)
        if not res["contract"]:
            break
        best = res
        print(json.dumps({k: (round(v_, 6) if isinstance(v_, float) and abs(v_) > 1e-3 else v_)
                          for k, v_ in res.items()}), flush=True)
    out["best"] = best
    # robustness: Krawczyk still contracts on X = x~ +- r for every model C^ = C + dC with |dC_in| <= eta and
    # ||grad_z dC_in||_2 <= eta on the box, if Kdev(r) + ||R||_inf (eta Q1 + r eta (kap Q1 wmax + M)) < r, r < min|q~|
    M = len(cols)
    etas = []
    for res in out["tests"]:
        r = res["r"]
        if not res["contract"] or r >= 0.5 * np.min(np.abs(x[kap:])):
            continue
        Q1 = float(np.sum(np.abs(x[kap:]))) + M * r
        eta = (r - res["K_dev"]) / (normR_inf * (Q1 + r * (kap * Q1 * wmax + M))) * (1 - 1e-12)
        etas.append((eta, r))
    out["normR_inf"] = normR_inf
    out["eta_margin"], out["eta_r"] = max(etas) if etas else (None, None)
    out["v"] = [float(a) for a in v]
    print("ETA", name, start, out["eta_margin"], out["eta_r"], "normR_inf", normR_inf, flush=True)
    return out, z, x, W


if __name__ == "__main__":
    cfgs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["T8R8", "T8R9", "T8R10", "T8R11", "T6R8", "T6R11"]
    starts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    radii = [float(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3]
    tag = sys.argv[4] if len(sys.argv) > 4 else "run"
    ball = Ball()
    print("NGRID", NGRID, "data md5", DATA_MD5, "G", G, "d", d, "s", s_sc, "setup %.1fs" % ball.setup, flush=True)
    allres = []
    for name in cfgs:
        for st in range(starts):
            out, z, x, W = run(name, st, ball, radii)
            np.savez(f"tproof_{tag}_{name}_{st}.npz", z0=z, x=x, W=W, v=np.array(out["v"]))
            allres.append(out)
            b = out["best"]
            print("SUMMARY", name, st, "kap", out["kap"], "largest contracting r", None if b is None else b["r"],
                  flush=True)
    json.dump(dict(ngrid=NGRID, data_md5=DATA_MD5, prec=ctx.prec, s2=S2, results=allres), open(f"tproof_{tag}.json", "w"), indent=1)
