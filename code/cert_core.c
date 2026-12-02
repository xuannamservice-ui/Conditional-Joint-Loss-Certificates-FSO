/* Real-time decision engine of the reliability-guaranteed allocator with the PAC conditional certificate
 * (paper 1, Sections IV-V; fix spec D3, D5, D6). Python reference: pac.certificate with rtcert.obs_prepare;
 * export_rt.py writes the inputs of this program and the reference decisions.
 *
 * Certificate of candidate u (active set M_u, protected set R_u, code k_u, SNR snr_u):
 *   f = min_{n in R_u} delta_n^2(C_hat^{M_u}): lower end of an interval Cholesky enclosure; the bin of the lower end
 *   is used, so that a value within its rounding error of an edge goes to the lower bin. S = bin, ell = lower edge of
 *   S; ell = 0 -> not certified. Row G_k = Ghat(c_k, S), k = 1..K (K = 17), non-increasing in k.
 *   Thresholds t(c) = sqrt(gth / (snr_u c ell)), EQUAL for all modes of R_u (one psi read per node and level).
 *   Btil(c) = min{1, m_0 + sum_j m_j B(c; x_{j-1}, (I_n / x_j)_n)}: GIG posterior of the common factor from ALL M = 8
 *   carriers, J = 16 cells, corner (lower edge of the cell, I_n / upper edge).
 *   B(c; x', y') = E_W[Pi_{R,r}((Phi((psi(t / xi(rho u' + s W)) - rho v'_n) / s))_n)], two-sided quantile sums
 *   U = p_1 + sum_i m_i h(x_i), L = sum_{i<K} m_i h(x_{i+1}) on nested node sets P25 < P50 < P100 < P400.
 *   Certificate = sum_{k=1}^{K+1} w_k Btil(c_k), w_1 = 1 - G_1, w_k = G_{k-1} - G_k, w_{K+1} = G_K, Btil(c_{K+1}) = 1.
 *
 * Directed rounding (Proposition prop:tables). The FPU runs in FE_UPWARD during the evaluation; a quantity rounded
 * downward is computed as -RU(-x) = RD(x) (dadd, dsub, dmul, ddiv), which is bit for bit an operation rounded toward
 * -infinity, so the two ends of every interval are those of an upward and a downward pass:
 *   tables xi, psi = Phi^-1 o F_Y, Phi^-1 o F_X, Phi: entries outward (export_rt.py: 2 ulp, checked in mpmath); the
 *     upper end is read at the grid point at or above the argument, the lower end at the grid point at or below (index
 *     with a margin of 1e-9 grid steps, which covers the rounding of the index and of the grid points); beyond the
 *     grid, the limit of the function on the outer side;
 *   library exp and log: results widened by a relative 1e-12;
 *   nodes w_i, masses m_i, rho^tau, s_tau: outward enclosures from the export; in products with rho^tau and s_tau the
 *     end follows the sign of the other factor;
 *   Poisson-binomial recursion: upper end with p_n at its upper end and 1 - p_n as one minus the LOWER end of p_n,
 *     rounded upward; lower end the reverse, rounded downward;
 *   posterior: log-density in interval arithmetic; cell masses and tail mass computed as upper bounds (numerators
 *     rounded up, denominator rounded down), then inflated by (1 + 1e-12);
 *   corner copulas u'_j, v'_n: lower ends (read down) in the upper evaluation, upper ends in the lower evaluation.
 * Hence every upper value is >= the certificate and every lower value <= the value of the last stage (all levels
 * with w_k > 0, fine cells, P400), irrespective of rounding errors. Btil of a level is clipped at 1 in both values
 * (the mass bounds may sum to more than one).
 *
 * Staged evaluation (Section V, Lemma lem:nested): node sets coarse to fine; levels in stages K1 (the largest c with
 * G <= eps/2 and the largest with G < 1/2), K2 (+ levels with w_k >= 0.05 eps), K3 (+ all levels with w_k > 0);
 * within a stage, 4 coarse cells (4 fine cells each) first, then the 16 fine cells. A level not evaluated is bounded
 * above by the next evaluated smaller level (or 1) and below by the next evaluated larger level (or 0). A candidate is
 * certified as soon as an upper value is <= eps and rejected as soon as a lower value is > eps.
 *
 * Decision (Algorithm alg:alloc): candidates in increasing order of Q P(u) - V R(u), ties by index; the first
 * certified one; none -> fallback (rejected slot). NTHREADS > 1: speculative evaluation (OpenMP): each thread takes
 * the next candidate in this order and tests it with its own rounding mode; the slot uses the first certified
 * position once all positions ahead of it are rejected (tests behind it are abandoned): the decision of the serial rule.
 * Deadline (anytime rule): the fallback is tested first, then the candidates are swept in order with the first stage on
 * the coarsest node set and the coarse cells only; the first one certified is the incumbent, and the full test is run
 * only for the positions ahead of it. When the budget is exhausted, the slot uses the first certified position found
 * (the incumbent or a better one), or the fallback without a guarantee.
 *
 * Usage: cert_core DIR [BUDGET_US [OUTFILE]]            (env NTHREADS, default 1; PROF=1 prints node counts)
 *        cert_core DIR --diag PAIRS OUTFILE             (last-stage values of each "slot candidate" pair)
 *        cert_core DIR --trace SLOT CANDIDATE           (staged values of one test, to stderr)
 * Ablations (env; the defaults are the rule of the paper, and none of them changes a no-deadline decision, because
 * every lower value is <= the last-stage value <= every upper value): PERLEVEL=1 checks both values after every
 * level; QUICK_STAGES=2 runs the anytime sweep through K2; SKIP_K1=1 starts every node set at K2.
 * Output per slot: decision code, certify calls, nodes, wall us, CPU us (sum of the busy time of all threads),
 * deadline-affected flag (some position ahead of the chosen one unresolved). Decision code: candidate index
 * (certified); -1 - FALLBACK (rejected); 200000 + candidate (deadline, certified candidate used);
 * -1 - FALLBACK - 100000 (deadline, nothing certified).
 * Build: gcc -O3 -march=native -frounding-math -fno-fast-math -ffp-contract=off -fopenmp -o cert_core cert_core.c -lm
 */
#define _GNU_SOURCE
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#pragma STDC FENV_ACCESS ON

#define MAXM 8
#define NROW 11
#define NCOL 8
#define MAXG 4
#define MAXK 400
#define MAXJ 16
#define MAXSUB 16
#define MAXL 24
#define MAXB 64
#define MAXS 32
#define MAXC 256
#define MAXT 16
#define LWID 1e-12          /* relative widening of library exp and log */
#define MARG 1e-9           /* table index margin, in grid steps */
#define ABORT (-2)

/* ------------------------------------------------------------------ directed rounding (FPU in FE_UPWARD) */
static inline double dadd(double a, double b) { return -((-a) - b); }
static inline double dsub(double a, double b) { return -(b - a); }
static inline double dmul(double a, double b) { return -((-a) * b); }
static inline double ddiv(double a, double b) { return -((-a) / b); }
static inline double dsqrt(double x) { double s = sqrt(x); return s > 0 ? nextafter(s, 0.0) : 0.0; }
static inline double log_up(double x) { double r = log(x); return isinf(r) ? r : r + fabs(r) * LWID; }
static inline double log_dn(double x) { double r = log(x); return isinf(r) ? r : dsub(r, fabs(r) * LWID); }
static inline double exp_up(double x) { double r = exp(x); return r + r * LWID + DBL_MIN; }
static inline double exp_dn(double x) { double r = exp(x); r = dsub(dsub(r, r * LWID), DBL_MIN); return r > 0 ? r : 0.0; }

typedef struct { double lo, hi; } Iv;
static inline Iv iv(double a) { Iv r = {a, a}; return r; }
static inline Iv iv_add(Iv a, Iv b) { Iv r = {dadd(a.lo, b.lo), a.hi + b.hi}; return r; }
static inline Iv iv_sub(Iv a, Iv b) { Iv r = {dsub(a.lo, b.hi), a.hi - b.lo}; return r; }
static inline Iv iv_neg(Iv a) { Iv r = {-a.hi, -a.lo}; return r; }
static inline Iv iv_mul(Iv a, Iv b) {
    double h1 = a.lo * b.lo, h2 = a.lo * b.hi, h3 = a.hi * b.lo, h4 = a.hi * b.hi;
    double l1 = dmul(a.lo, b.lo), l2 = dmul(a.lo, b.hi), l3 = dmul(a.hi, b.lo), l4 = dmul(a.hi, b.hi);
    Iv r = {fmin(fmin(l1, l2), fmin(l3, l4)), fmax(fmax(h1, h2), fmax(h3, h4))}; return r;
}
static inline Iv iv_div(Iv a, Iv b) {      /* b.lo > 0 */
    double h1 = a.lo / b.lo, h2 = a.lo / b.hi, h3 = a.hi / b.lo, h4 = a.hi / b.hi;
    double l1 = ddiv(a.lo, b.lo), l2 = ddiv(a.lo, b.hi), l3 = ddiv(a.hi, b.lo), l4 = ddiv(a.hi, b.hi);
    Iv r = {fmin(fmin(l1, l2), fmin(l3, l4)), fmax(fmax(h1, h2), fmax(h3, h4))}; return r;
}
static inline Iv iv_sq(Iv a) {
    double m = fmax(fabs(a.lo), fabs(a.hi)), n = (a.lo > 0 || a.hi < 0) ? fmin(fabs(a.lo), fabs(a.hi)) : 0.0;
    Iv r = {dmul(n, n), m * m}; return r;
}
static inline Iv iv_sqrt(Iv a) { Iv r = {dsqrt(a.lo), sqrt(a.hi)}; return r; }   /* a.lo >= 0 */
/* rho v (or s w): the end of the enclosure [rlo, rhi] follows the sign of v */
static inline double rmul_dn(double rlo, double rhi, double v) { return v >= 0 ? dmul(rlo, v) : dmul(rhi, v); }
static inline double rmul_up(double rlo, double rhi, double v) { return v >= 0 ? rhi * v : rlo * v; }

/* ------------------------------------------------------------------ tables with directed reads */
typedef struct { long n; double x0, inv; double *up, *dn; double up_above, dn_below; } Tab;
static inline double rd_up(const Tab *t, double x) {     /* upper table at the grid point at or above x */
    double c = ceil((x - t->x0) * t->inv + MARG);
    if (c > (double)(t->n - 1)) return t->up_above;
    return t->up[c > 0 ? (long)c : 0];
}
static inline double rd_dn(const Tab *t, double x) {     /* lower table at the grid point at or below x */
    double f = floor((x - t->x0) * t->inv - MARG);
    if (f < 0) return t->dn_below;
    return t->dn[f < (double)(t->n - 1) ? (long)f : t->n - 1];
}
static Tab TPHI, TXI, TPSI, TPX;    /* Phi; xi; psi = Phi^-1 o F_Y (also the copula of Y); Phi^-1 o F_X */

/* ------------------------------------------------------------------ static data */
typedef struct { int K; double p1; double *wup, *wdn, *mup, *mdn; } Grid;
typedef struct { int ms, nR, k, sidx; double snr, pw, rate; int ridx[MAXM]; int car[MAXM]; } Cand;
static Grid GR[MAXG]; static int NG;
static Cand CAND[MAXC]; static int NC, NMS, NSETS, NB, KL, JC, SUBC, MALL, FALLBACK, NSLOTS;
static int MS_M[3], MS_COLS[3][MAXM];
static double LEVC[MAXL], EDGE[MAXS][MAXB + 1], PG[MAXS][MAXB][MAXL];
static double GTH, EPS, RHO_LO, RHO_HI, S_LO, S_HI, IS_LO, IS_HI, ALPHA, BETA;
static double BUDGET_US = 0; static int NT = 1;
static int QUICK_STAGES = 1;   /* stages of the anytime sweep (paper: 1 = K1); ablation via env QUICK_STAGES */
static int SKIP_K1 = 0;        /* ablation via env SKIP_K1 = 1: start at K2 (the paper evaluates K1 first) */
static int PERLEVEL = 0;       /* ablation via env PERLEVEL = 1: certify / reject checks after every level */

/* ------------------------------------------------------------------ per-slot shared state */
static double D2LO[3][MAXM];                         /* lower ends of delta_n^2 per active set */
static double PU[MAXJ * MAXSUB + 1];                 /* posterior grid in ln x (cell edges every SUBC points) */
static double MU[MAXJ], MCU[MAXJ / 4], MCD[MAXJ / 4], TAILU;   /* cell masses, coarse sums (up / down), tail */
static double RUXLO[MAXJ], RUXHI[MAXJ];              /* rho u'_j: lower end (upper eval), upper end (lower eval) */
static double AL[MAXJ + 1][NCOL], AH[MAXJ + 1][NCOL]; /* rho v'_n at edge e: lower end, upper end */
static double OBJ[MAXC]; static int ORD[MAXC], POSFB;
static signed char RES[MAXC];
static atomic_int NEXTA, NEXTQ, INCPOS, BESTPOS, TIMEOUT;
static long STAMP = 0;
static struct timespec T_START;
static inline double elapsed_us(void) { struct timespec b; clock_gettime(CLOCK_MONOTONIC, &b);
    return (b.tv_sec - T_START.tv_sec) * 1e6 + (b.tv_nsec - T_START.tv_nsec) * 1e-3; }

/* ------------------------------------------------------------------ per-thread context */
typedef struct {
    double LXLO[MAXJ][MAXG][MAXK], LXHI[MAXJ][MAXG][MAXK];   /* log x of the nodes: lower end, upper end */
    unsigned char XZ[MAXJ][MAXG][MAXK];                       /* lower end of x is 0: h = 1 in the upper value */
    long rdy[MAXJ][MAXG];
    int mypos; atomic_int *spec; int timed_out;
    long nodes, calls; double cpu;
    long prof[MAXG][3][3];                                    /* nodes by node set, stage, pass (coarse U, coarse L, fine) */
    long outc[MAXG][3][4];                                    /* decisions by node set, stage, step */
    double fbus; long fbn;                                    /* time at the end of the fallback test (anytime) */
    int pstage;                                               /* stage being evaluated (profile) */
} Ctx;
static Ctx *CTX;

static int TRACE = 0;
static int abort_check(Ctx *x) {
    if (BUDGET_US > 0 && elapsed_us() > BUDGET_US) { x->timed_out = 1; return 1; }
    if (x->spec && x->mypos > atomic_load_explicit(x->spec, memory_order_relaxed)) return 1;
    return 0;
}

/* ------------------------------------------------------------------ interval Cholesky: lower ends of delta_n^2 */
static void delta2_lo(const double *Chat, const int *cols, int M, double *d2) {
    Iv A[MAXM][MAXM], L[MAXM][MAXM], Li[MAXM][MAXM];
    for (int a = 0; a < M; a++) for (int b = 0; b <= a; b++) {
        Iv s = iv(0.0);
        for (int r = 0; r < NROW; r++) { double u = Chat[r * NCOL + cols[a]], v = Chat[r * NCOL + cols[b]];
            Iv p = {dmul(u, v), u * v}; s = iv_add(s, p); }
        A[a][b] = A[b][a] = s; }
    for (int i = 0; i < M; i++) for (int j = 0; j <= i; j++) {
        Iv s = A[i][j];
        for (int q = 0; q < j; q++) s = iv_sub(s, iv_mul(L[i][q], L[j][q]));
        if (i == j) {
            if (!(s.lo > 0)) { for (int n = 0; n < M; n++) d2[n] = 0.0; return; }   /* modes count as failed */
            L[i][i] = iv_sqrt(s);
        } else L[i][j] = iv_div(s, L[j][j]);
    }
    for (int i = 0; i < M; i++) {
        Li[i][i] = iv_div(iv(1.0), L[i][i]);
        for (int j = 0; j < i; j++) {
            Iv s = iv(0.0);
            for (int q = j; q < i; q++) s = iv_add(s, iv_mul(L[i][q], Li[q][j]));
            Li[i][j] = iv_div(iv_neg(s), L[i][i]);
        }
    }
    for (int n = 0; n < M; n++) {        /* (A^-1)_nn = sum_i (L^-1)_in^2 */
        Iv S = iv(0.0);
        for (int i = n; i < M; i++) S = iv_add(S, iv_sq(Li[i][n]));
        d2[n] = S.hi > 0 ? ddiv(1.0, S.hi) : 0.0;
    }
}

/* ------------------------------------------------------------------ GIG posterior of ln X from all carriers */
static Iv PA, PQ, PBQ;                   /* a = alpha - M beta, Q = sum of the carrier powers, beta Q */
static Iv phi_at(double u, Iv *dphi) {   /* log-density (up to a constant) and its derivative at the point u */
    Iv au = iv_mul(PA, iv(u));
    double eul = exp_dn(u), euh = exp_up(u), eml = exp_dn(-u), emh = exp_up(-u);
    Iv t1 = {dmul(ALPHA, eul), ALPHA * euh}, t2 = {dmul(PBQ.lo, eml), PBQ.hi * emh};
    Iv r = {dsub(dsub(au.lo, t1.hi), t2.hi), au.hi - t1.lo - t2.lo};
    dphi->lo = dadd(dsub(PA.lo, t1.hi), t2.lo); dphi->hi = PA.hi - t1.lo + t2.hi;
    return r;
}

static int post_masses(double cn) {
    int n = JC * SUBC + 1;
    Iv c4 = {dmul(dmul(4.0, ALPHA), BETA), 4.0 * ALPHA * BETA};
    Iv disc = iv_add(iv_sq(PA), iv_mul(c4, PQ));
    if (!(disc.lo >= 0)) return 0;
    Iv num = iv_add(PA, iv_sqrt(disc));
    if (!(num.lo > 0)) return 0;
    Iv ratio = iv_div(num, iv(2.0 * ALPHA));                  /* e^{v*}, v* = mode of the log-density */
    double vlo = log_dn(ratio.lo), vhi = log_up(ratio.hi);
    Iv au = iv_mul(PA, (Iv){vlo, vhi});                         /* sup of the log-density on [vlo, vhi] */
    double phim = au.hi - dmul(ALPHA, exp_dn(vlo)) - dmul(PBQ.lo, exp_dn(-vhi));
    double emode = exp_up(phim - cn);
    double ehi[MAXJ * MAXSUB + 1], elo[MAXJ * MAXSUB + 1];
    Iv dl0 = {0, 0}, dln = {0, 0};
    for (int i = 0; i < n; i++) {
        Iv d, ph = phi_at(PU[i], &d);
        ehi[i] = exp_up(ph.hi - cn); elo[i] = exp_dn(dsub(ph.lo, cn));
        if (i == 0) dl0 = d;
        if (i == n - 1) dln = d;
    }
    double Z = 0, cell[MAXJ] = {0};
    for (int i = 0; i < n - 1; i++) {
        double duh = PU[i + 1] - PU[i], dul = dsub(PU[i + 1], PU[i]);
        double e = PU[i + 1] <= vlo ? ehi[i + 1] : (PU[i] >= vhi ? ehi[i] : emode);   /* left / right / mode */
        cell[i / SUBC] += e * duh;
        Z = dadd(Z, dmul(fmin(elo[i], elo[i + 1]), dul));
    }
    if (!(Z > 0)) return 0;
    for (int j = 0; j < JC; j++) MU[j] = (cell[j] / Z) * (1.0 + LWID);
    double gl = dl0.lo, gr = -dln.hi;                          /* tangent tails need phi'(u_0) > 0 > phi'(u_n) */
    if (gl > 0 && gr > 0) TAILU = fmin(1.0, ((ehi[0] / gl + ehi[n - 1] / gr) / Z) * (1.0 + LWID));
    else TAILU = 1.0;
    return 1;
}

static void posterior(const double *I8) {
    int n = JC * SUBC + 1;
    fesetround(FE_TONEAREST);           /* the cell grid is a definition (as rt.obs_prepare): round to nearest */
    double Qn = 0; for (int c = 0; c < MALL; c++) Qn += I8[c];
    double an = ALPHA - MALL * BETA;
    double usn = log((an + sqrt(an * an + 4 * ALPHA * BETA * Qn)) / (2 * ALPHA));
    double sdn = 1.0 / sqrt(ALPHA * exp(usn) + BETA * Qn * exp(-usn));
    for (int i = 0; i < n; i++) PU[i] = usn + sdn * (-7.0 + 14.0 * i / (n - 1));
    double cn = an * usn - ALPHA * exp(usn) - BETA * Qn * exp(-usn);   /* normalizing constant (any value) */
    fesetround(FE_UPWARD);
    PQ = iv(0.0); for (int c = 0; c < MALL; c++) PQ = iv_add(PQ, iv(I8[c]));
    PA.lo = dsub(ALPHA, MALL * BETA); PA.hi = ALPHA - dmul((double)MALL, BETA);
    PBQ.lo = dmul(BETA, PQ.lo); PBQ.hi = BETA * PQ.hi;
    if (!post_masses(cn)) { for (int j = 0; j < JC; j++) MU[j] = 0; TAILU = 1.0; }
    for (int c = 0; c < JC / 4; c++) {
        double su = 0, sd = 0;
        for (int q = 0; q < 4; q++) { su += MU[4 * c + q]; sd = dadd(sd, MU[4 * c + q]); }
        MCU[c] = su; MCD[c] = sd;
    }
    /* corner copulas: u'_j at the lower edge of cell j, v'_n at the upper edge (ln y = ln I_n - ln x_e) */
    for (int j = 0; j < JC; j++) {
        double u = PU[j * SUBC];
        RUXLO[j] = rmul_dn(RHO_LO, RHO_HI, rd_dn(&TPX, u));
        RUXHI[j] = rmul_up(RHO_LO, RHO_HI, rd_up(&TPX, u));
    }
    double lil[NCOL], lih[NCOL];
    for (int c = 0; c < NCOL; c++) { lil[c] = log_dn(I8[c]); lih[c] = log_up(I8[c]); }
    for (int e = 1; e <= JC; e++) {
        double u = PU[e * SUBC];
        for (int c = 0; c < NCOL; c++) {
            AL[e][c] = rmul_dn(RHO_LO, RHO_HI, rd_dn(&TPSI, dsub(lil[c], u)));
            AH[e][c] = rmul_up(RHO_LO, RHO_HI, rd_up(&TPSI, lih[c] - u));
        }
    }
}

/* ------------------------------------------------------------------ node positions of cell j on node set g */
static inline void ensure_nodes(Ctx *x, int j, int g) {
    if (x->rdy[j][g] == STAMP) return;
    const Grid *G = &GR[g];
    for (int i = 0; i < G->K; i++) {
        double xl = rd_dn(&TXI, dadd(RUXLO[j], rmul_dn(S_LO, S_HI, G->wdn[i])));
        x->XZ[j][g][i] = !(xl > 0);
        x->LXLO[j][g][i] = xl > 0 ? log_dn(xl) : -INFINITY;
        x->LXHI[j][g][i] = log_up(rd_up(&TXI, RUXHI[j] + rmul_up(S_LO, S_HI, G->wup[i])));
    }
    x->rdy[j][g] = STAMP;
}

/* Poisson-binomial tail P(at least k of n): upper end (p at its upper end, 1 - p = one minus the lower end, rounded
   upward) and lower end (p at its lower end, 1 - p = one minus the upper end, rounded downward). */
static inline double tail_up(const double *ph, const double *pl, int n, int k) {
    if (k == n) { double r = 1; for (int j = 0; j < n; j++) r *= ph[j]; return r; }
    double f[MAXM + 1]; f[0] = 1; for (int s = 1; s <= n; s++) f[s] = 0;
    for (int j = 0; j < n; j++) {
        double om = 1.0 - pl[j];
        for (int s = j + 1; s >= 1; s--) f[s] = f[s] * om + f[s - 1] * ph[j];
        f[0] = f[0] * om;
    }
    double r = 0; for (int s = k; s <= n; s++) r += f[s];
    return r < 1.0 ? r : 1.0;
}
static inline double tail_dn(const double *pl, const double *ph, int n, int k) {
    if (k == n) { double r = 1; for (int j = 0; j < n; j++) r = dmul(r, pl[j]); return r; }
    double f[MAXM + 1]; f[0] = 1; for (int s = 1; s <= n; s++) f[s] = 0;
    for (int j = 0; j < n; j++) {
        double om = dsub(1.0, ph[j]);
        for (int s = j + 1; s >= 1; s--) f[s] = dadd(dmul(f[s], om), dmul(f[s - 1], pl[j]));
        f[0] = dmul(f[0], om);
    }
    double r = 0; for (int s = k; s <= n; s++) r = dadd(r, f[s]);
    return r;
}

/* Quantile sums of B(c; corner) for one cell: x' = lower edge of cell j (node array j), y' = I / edge e.
   want: WANT_U upper value, WANT_L lower value. */
#define WANT_U 1
#define WANT_L 2
static void cell_eval(Ctx *x, int j, int e, int g, double lth, double ltl, const Cand *c, int want, double *U, double *L) {
    ensure_nodes(x, j, g);
    const Grid *G = &GR[g];
    const double *lxl = x->LXLO[j][g], *lxh = x->LXHI[j][g];
    const unsigned char *xz = x->XZ[j][g];
    int n = c->nR, k = c->k;
    double al[MAXM], ah[MAXM];
    for (int q = 0; q < n; q++) { al[q] = AL[e][c->car[q]]; ah[q] = AH[e][c->car[q]]; }
    int need_hi = (want & WANT_U) || ((want & WANT_L) && k < n);   /* upper ends of p */
    int need_lo = (want & WANT_L) || ((want & WANT_U) && k < n);   /* lower ends of p */
    double u = G->p1, l = 0;
    for (int i = 0; i < G->K; i++) {
        double ph[MAXM], pl[MAXM];
        int z = xz[i];
        if (need_hi) {
            if (z) for (int q = 0; q < n; q++) ph[q] = 1.0;
            else {
                double ps = rd_up(&TPSI, lth - lxl[i]);                   /* one psi read for all modes */
                for (int q = 0; q < n; q++) {
                    double num = ps - al[q];
                    ph[q] = rd_up(&TPHI, num >= 0 ? num * IS_HI : num * IS_LO);
                }
            }
        }
        if (need_lo) {
            double ps = rd_dn(&TPSI, dsub(ltl, lxh[i]));
            for (int q = 0; q < n; q++) {
                double num = dsub(ps, ah[q]);
                pl[q] = rd_dn(&TPHI, num >= 0 ? dmul(num, IS_LO) : dmul(num, IS_HI));
            }
        }
        if (want & WANT_U) u += G->mup[i] * (z ? 1.0 : tail_up(ph, pl, n, k));
        if ((want & WANT_L) && i > 0) l = dadd(l, dmul(G->mdn[i - 1], tail_dn(pl, ph, n, k)));
    }
    x->nodes += G->K;
    *U = u < 1.0 ? u : 1.0; *L = l;
}

/* thresholds of level c: log t = 0.5 log(gth / (snr c ell)), both ends */
static inline void level_logt(const Cand *c, double cl, double ell, double *lth, double *ltl) {
    double dlo = dmul(dmul(c->snr, cl), ell), dhi = c->snr * cl * ell;
    *lth = 0.5 * log_up(GTH / dlo);
    *ltl = 0.5 * log_dn(ddiv(GTH, dhi));
}

/* Btil at one level: coarse upper, coarse lower, fine upper and lower (abort -> return 1) */
static int lev_coarse_up(Ctx *x, const Cand *c, int g, double lth, double ltl, double *U) {
    long n0 = x->nodes;
    double s = TAILU;      /* corner of the coarse cell: lower edge of its first fine cell, upper edge of its last */
    for (int cc = 0; cc < JC / 4; cc++) {
        if (abort_check(x)) return 1;
        double Uj, Lj; cell_eval(x, 4 * cc, 4 * cc + 4, g, lth, ltl, c, WANT_U, &Uj, &Lj);
        s += MCU[cc] * Uj;
    }
    x->prof[g][x->pstage][0] += x->nodes - n0;
    *U = s < 1.0 ? s : 1.0; return 0;
}
static int lev_coarse_lo(Ctx *x, const Cand *c, int g, double lth, double ltl, double *L) {
    long n0 = x->nodes;
    double s = TAILU;      /* dominating point: largest lower edge (cell 4cc+3), largest I / x_j (edge 4cc+1) */
    for (int cc = 0; cc < JC / 4; cc++) {
        if (abort_check(x)) return 1;
        double Uj, Lj; cell_eval(x, 4 * cc + 3, 4 * cc + 1, g, lth, ltl, c, WANT_L, &Uj, &Lj);
        s = dadd(s, dmul(MCD[cc], Lj));
    }
    x->prof[g][x->pstage][1] += x->nodes - n0;
    *L = s < 1.0 ? s : 1.0; return 0;      /* the last-stage value of a level is min(1, .) */
}
static int lev_fine(Ctx *x, const Cand *c, int g, double lth, double ltl, double *U, double *L) {
    long n0 = x->nodes;
    double su = TAILU, sl = TAILU;
    for (int j = 0; j < JC; j++) {
        if (abort_check(x)) return 1;
        double Uj, Lj; cell_eval(x, j, j + 1, g, lth, ltl, c, WANT_U | WANT_L, &Uj, &Lj);
        su += MU[j] * Uj; sl = dadd(sl, dmul(MU[j], Lj));
    }
    x->prof[g][x->pstage][2] += x->nodes - n0;
    *U = su < 1.0 ? su : 1.0; *L = sl < 1.0 ? sl : 1.0; return 0;
}

/* combination over the levels. Upper: level k takes the value of the next evaluated level at or below c_k (else 1),
   made non-decreasing in k by a running maximum. Lower: the previous evaluated level at or above c_k (else 0). */
static double comb_up(const double *wu, const double *Uv, const unsigned char *have) {
    double V[MAXL], nxt = 1.0;
    for (int k = KL - 1; k >= 0; k--) { if (have[k]) nxt = Uv[k]; V[k] = nxt; }
    for (int k = 1; k < KL; k++) if (V[k] < V[k - 1]) V[k] = V[k - 1];
    double s = wu[KL];
    for (int k = 0; k < KL; k++) s += wu[k] * V[k];
    return s;
}
static double comb_lo(const double *wd, const double *Lv, const unsigned char *have) {
    double prv = 0.0, s = 0.0;
    for (int k = 0; k < KL; k++) { if (have[k]) prv = Lv[k]; s = dadd(s, dmul(wd[k], prv)); }
    return dadd(s, wd[KL]);
}

typedef struct { int b; double ell; const double *G; double wu[MAXL + 1], wd[MAXL + 1]; int ka, kb; } Row;
static int cand_row(const Cand *c, Row *r) {
    double f = INFINITY;
    for (int q = 0; q < c->nR; q++) f = fmin(f, D2LO[c->ms][c->ridx[q]]);
    int s = c->sidx, b = 0;
    while (b < NB - 1 && f >= EDGE[s][b + 1]) b++;       /* largest b with e_b <= f (lower end of f) */
    r->b = b; r->ell = EDGE[s][b]; r->G = PG[s][b];
    const double *G = r->G;
    r->wu[0] = 1.0 - G[0]; r->wd[0] = dsub(1.0, G[0]);
    for (int k = 1; k < KL; k++) { r->wu[k] = G[k - 1] - G[k]; r->wd[k] = dsub(G[k - 1], G[k]); }
    r->wu[KL] = r->wd[KL] = G[KL - 1];
    r->ka = -1; for (int k = 0; k < KL; k++) if (G[k] <= 0.5 * EPS) { r->ka = k; break; }
    r->kb = 0; for (int k = 0; k < KL; k++) if (G[k] < 0.5) { r->kb = k; break; }
    return r->ell > 0;
}

/* staged test of candidate c: 1 certified, 0 rejected, -1 undecided (quick), ABORT */
static int certify(Ctx *x, const Cand *c, int quick) {
    Row R;
    if (!cand_row(c, &R)) return 0;                 /* ell = 0: thresholds infinite, certificate 1 */
    if (R.G[KL - 1] > EPS) return 0;                /* w_{K+1} > eps */
    double lth[MAXL], ltl[MAXL]; unsigned char hlv[MAXL] = {0};
    for (int g = 0; g < NG; g++) {
        double Uc[MAXL], Lc[MAXL], Uf[MAXL], Lf[MAXL];
        unsigned char hc[MAXL] = {0}, hlc[MAXL] = {0}, hf[MAXL] = {0};
        if (quick && g > 0) return -1;
        for (int stage = SKIP_K1; stage < (quick ? QUICK_STAGES : 3); stage++) {
            unsigned char in[MAXL];
            x->pstage = stage;
            for (int k = 0; k < KL; k++)
                in[k] = k == R.ka || k == R.kb || (stage == 1 && R.wu[k] >= 0.05 * EPS) || (stage == 2 && R.wu[k] > 0);
            for (int k = 0; k < KL; k++) if (in[k] && !hlv[k]) { level_logt(c, LEVC[k], R.ell, &lth[k], &ltl[k]); hlv[k] = 1; }
            if (PERLEVEL) {        /* ablation: both checks after every level (decisions unchanged, see header) */
                for (int k = 0; k < KL; k++) if (in[k] && !hc[k]) {
                    if (lev_coarse_up(x, c, g, lth[k], ltl[k], &Uc[k])) return ABORT;
                    hc[k] = 1;
                    if (comb_up(R.wu, Uc, hc) <= EPS) { x->outc[g][stage][0]++; return 1; }
                    if (lev_coarse_lo(x, c, g, lth[k], ltl[k], &Lc[k])) return ABORT;
                    hlc[k] = 1;
                    if (comb_lo(R.wd, Lc, hlc) > EPS) { x->outc[g][stage][1]++; return 0; }
                }
            }
            for (int k = 0; k < KL; k++) if (in[k] && !hc[k]) {              /* coarse cells */
                if (lev_coarse_up(x, c, g, lth[k], ltl[k], &Uc[k])) return ABORT;
                hc[k] = 1; }
            if (TRACE) fprintf(stderr, "g%d s%d coarse U %.9g\n", g, stage, comb_up(R.wu, Uc, hc));
            if (comb_up(R.wu, Uc, hc) <= EPS) { x->outc[g][stage][0]++; return 1; }
            for (int k = 0; k < KL; k++) if (in[k] && !hlc[k]) {
                if (lev_coarse_lo(x, c, g, lth[k], ltl[k], &Lc[k])) return ABORT;
                hlc[k] = 1; }
            if (TRACE) { fprintf(stderr, "g%d s%d coarse L %.9g |", g, stage, comb_lo(R.wd, Lc, hlc));
                for (int k = 0; k < KL; k++) if (hlc[k]) fprintf(stderr, " k%d w%.3g Uc%.4g Lc%.4g", k, R.wu[k], Uc[k], Lc[k]);
                fprintf(stderr, "\n"); }
            if (comb_lo(R.wd, Lc, hlc) > EPS) { x->outc[g][stage][1]++; return 0; }
            if (quick) continue;
            for (int k = 0; k < KL; k++) if (in[k] && !hf[k]) {              /* fine cells */
                if (lev_fine(x, c, g, lth[k], ltl[k], &Uf[k], &Lf[k])) return ABORT;
                hf[k] = 1;
                if (PERLEVEL && comb_up(R.wu, Uf, hf) <= EPS) { x->outc[g][stage][2]++; return 1; }
                if (PERLEVEL && comb_lo(R.wd, Lf, hf) > EPS) { x->outc[g][stage][3]++; return 0; } }
            if (TRACE) { fprintf(stderr, "g%d s%d fine U %.9g L %.9g |", g, stage, comb_up(R.wu, Uf, hf), comb_lo(R.wd, Lf, hf));
                for (int k = 0; k < KL; k++) if (hf[k]) fprintf(stderr, " k%d Uf%.4g Lf%.4g", k, Uf[k], Lf[k]);
                fprintf(stderr, "\n"); }
            if (comb_up(R.wu, Uf, hf) <= EPS) { x->outc[g][stage][2]++; return 1; }
            if (comb_lo(R.wd, Lf, hf) > EPS) { x->outc[g][stage][3]++; return 0; }
        }
    }
    return 0;
}

/* value of the last stage (levels with w_k > 0 and ka, kb; fine cells; finest node set) and its lower value */
static void full_cert(Ctx *x, const Cand *c, double *U, double *L) {
    Row R;
    if (!cand_row(c, &R)) { *U = 1.0; *L = 1.0; return; }
    double Uf[MAXL], Lf[MAXL]; unsigned char hf[MAXL] = {0};
    for (int k = 0; k < KL; k++) if (k == R.ka || k == R.kb || R.wu[k] > 0) {
        double lth, ltl; level_logt(c, LEVC[k], R.ell, &lth, &ltl);
        lev_fine(x, c, NG - 1, lth, ltl, &Uf[k], &Lf[k]); hf[k] = 1; }
    *U = fmin(1.0, comb_up(R.wu, Uf, hf)); *L = comb_lo(R.wd, Lf, hf);
}

/* ------------------------------------------------------------------ slot */
static int cmpo(const void *a, const void *b) { double x = OBJ[*(const int *)a], y = OBJ[*(const int *)b];
    return x < y ? -1 : x > y ? 1 : (*(const int *)a - *(const int *)b); }

static void slot_prepare(const double *sl) {
    const double *Chat = sl, *I8 = sl + NROW * NCOL;
    double Q = sl[NROW * NCOL + NCOL], V = sl[NROW * NCOL + NCOL + 1];
    fesetround(FE_TONEAREST);                        /* objective as in the reference (a definition) */
    for (int i = 0; i < NC; i++) { OBJ[i] = Q * CAND[i].pw - V * CAND[i].rate; ORD[i] = i; }
    qsort(ORD, NC, sizeof(int), cmpo);
    for (int q = 0; q < NC; q++) if (ORD[q] == FALLBACK) POSFB = q;
    fesetround(FE_UPWARD);
    for (int s = 0; s < NMS; s++) delta2_lo(Chat, MS_COLS[s], MS_M[s], D2LO[s]);
    posterior(I8);
    fesetround(FE_UPWARD);
    STAMP++;
}

static inline void atomic_min_int(atomic_int *a, int v) {
    int cur = atomic_load(a);
    while (v < cur && !atomic_compare_exchange_weak(a, &cur, v)) {}
}

/* anytime phase: item 0 = full test of the fallback; item q + 1 = quick test of position q */
static void work_quick(Ctx *x) {
    for (;;) {
        if (atomic_load(&TIMEOUT)) break;
        int it = atomic_fetch_add(&NEXTA, 1);
        if (it == 0) {
            x->mypos = -1; x->spec = NULL; x->calls++;
            int r = certify(x, &CAND[FALLBACK], 0);
            x->fbus += elapsed_us(); x->fbn++;
            if (r == ABORT) { atomic_store(&TIMEOUT, 1); break; }
            RES[POSFB] = (signed char)r;
            if (r == 1) atomic_min_int(&INCPOS, POSFB);
            continue;
        }
        int q = it - 1;
        if (q >= NC || q > atomic_load(&INCPOS)) break;
        if (q == POSFB) continue;                    /* tested in full by item 0 */
        x->mypos = q; x->spec = &INCPOS; x->calls++;
        int r = certify(x, &CAND[ORD[q]], 1);
        if (r == ABORT) { if (x->timed_out) { atomic_store(&TIMEOUT, 1); break; } continue; }
        if (r >= 0) RES[q] = (signed char)r;
        if (r == 1) atomic_min_int(&INCPOS, q);
    }
}

/* full tests of the positions ahead of BESTPOS, in order (speculative with several threads) */
static void work_full(Ctx *x) {
    for (;;) {
        if (atomic_load(&TIMEOUT)) break;
        int q = atomic_fetch_add(&NEXTQ, 1);
        if (q >= atomic_load(&BESTPOS)) break;
        if (RES[q] == 0) continue;                   /* rejected by the anytime phase */
        x->mypos = q; x->spec = &BESTPOS; x->calls++;
        int r = certify(x, &CAND[ORD[q]], 0);
        if (r == ABORT) { if (x->timed_out) { atomic_store(&TIMEOUT, 1); break; } continue; }
        RES[q] = (signed char)r;
        if (r == 1) atomic_min_int(&BESTPOS, q);
    }
}

static inline double thread_cpu_us(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }

/* returns the decision code; *affected = some position ahead of the chosen one is unresolved */
static int decide(const double *sl, long *nodes, long *calls, double *cpu, int *affected) {
    double c0 = thread_cpu_us();
    slot_prepare(sl);
    for (int q = 0; q < NC; q++) RES[q] = -1;
    int anytime = BUDGET_US > 0;
    atomic_store(&NEXTA, 0); atomic_store(&NEXTQ, 0); atomic_store(&TIMEOUT, 0);
    atomic_store(&INCPOS, NC); atomic_store(&BESTPOS, NC);
    for (int t = 0; t < NT; t++) { CTX[t].nodes = 0; CTX[t].calls = 0; CTX[t].cpu = 0; CTX[t].timed_out = 0; }
    double prep = thread_cpu_us() - c0;
    if (NT == 1) {
        Ctx *x = &CTX[0];
        if (anytime) { work_quick(x); atomic_store(&BESTPOS, atomic_load(&INCPOS)); }
        work_full(x);
        x->cpu = thread_cpu_us() - c0 - prep;
    } else {
#ifdef _OPENMP
#pragma omp parallel num_threads(NT)
        {
            Ctx *x = &CTX[omp_get_thread_num()];
            fesetround(FE_UPWARD);
            double c1 = thread_cpu_us();
            if (anytime) work_quick(x);
            x->cpu += thread_cpu_us() - c1;
#pragma omp barrier
#pragma omp single
            atomic_store(&BESTPOS, atomic_load(&INCPOS));
            c1 = thread_cpu_us();
            work_full(x);
            x->cpu += thread_cpu_us() - c1;
        }
#endif
        fesetround(FE_UPWARD);
    }
    *nodes = 0; *calls = 0; *cpu = prep;
    for (int t = 0; t < NT; t++) { *nodes += CTX[t].nodes; *calls += CTX[t].calls; *cpu += CTX[t].cpu; }
    int best = atomic_load(&BESTPOS), to = atomic_load(&TIMEOUT);
    *affected = 0;
    for (int q = 0; q < (best < NC ? best : NC); q++) if (RES[q] != 0) *affected = 1;
    if (!to || !*affected) return best < NC ? ORD[best] : -1 - FALLBACK;
    return best < NC ? 200000 + ORD[best] : -1 - FALLBACK - 100000;
}

/* ------------------------------------------------------------------ input */
static double *readbin(const char *dir, const char *name, long n) {
    char path[2048]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    double *b = malloc(sizeof(double) * n);
    if (fread(b, sizeof(double), n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f); return b;
}
static void load_tab(Tab *t, const char *dir, const char *name, long n, double x0, double x1,
                     double up_above, double dn_below) {
    char a[256], b[256]; snprintf(a, sizeof a, "rt_%s_up.bin", name); snprintf(b, sizeof b, "rt_%s_dn.bin", name);
    t->n = n; t->x0 = x0; t->inv = (double)(n - 1) / (x1 - x0);
    t->up = readbin(dir, a, n); t->dn = readbin(dir, b, n);
    t->up_above = up_above; t->dn_below = dn_below;
    for (long i = 0; i < n; i++) {
        double u = t->up[i], d = t->dn[i];
        if (isnan(u) || isnan(d) || u < d || (isinf(u) && u < 0) || (isinf(d) && d > 0)
            || (i && (u < t->up[i - 1] || d < t->dn[i - 1]))) { fprintf(stderr, "bad table %s at %ld\n", name, i); exit(1); }
    }
}

static void load(const char *dir) {
    char path[2048]; snprintf(path, sizeof path, "%s/rt_params.txt", dir);
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
#define RD(n, ...) do { if (fscanf(f, __VA_ARGS__) != (n)) { fprintf(stderr, "bad params (%d)\n", __LINE__); exit(1); } } while (0)
    RD(11, "%d %d %d %d %d %d %d %d %d %d %d", &NSLOTS, &NC, &NMS, &NSETS, &NB, &KL, &NG, &JC, &SUBC, &MALL, &FALLBACK);
    double TAUC;
    RD(9, "%lf %lf %lf %lf %lf %lf %lf %lf %lf", &GTH, &EPS, &RHO_LO, &RHO_HI, &S_LO, &S_HI, &ALPHA, &BETA, &TAUC);
    if (NC > MAXC || NSETS > MAXS || NB > MAXB || KL > MAXL || NG > MAXG || JC != MAXJ || SUBC > MAXSUB
        || MALL != NCOL || NMS > 3) { fprintf(stderr, "sizes\n"); exit(1); }
    long tn[4]; double tx0[4], tx1[4];
    for (int i = 0; i < 4; i++) RD(3, "%ld %lf %lf", &tn[i], &tx0[i], &tx1[i]);
    for (int k = 0; k < KL; k++) RD(1, "%lf", &LEVC[k]);
    for (int g = 0; g < NG; g++) { RD(2, "%d %lf", &GR[g].K, &GR[g].p1); if (GR[g].K > MAXK) { fprintf(stderr, "K\n"); exit(1); } }
    for (int s = 0; s < NMS; s++) { RD(1, "%d", &MS_M[s]); for (int j = 0; j < MS_M[s]; j++) RD(1, "%d", &MS_COLS[s][j]); }
    for (int i = 0; i < NC; i++) { Cand *c = &CAND[i];
        RD(7, "%d %lf %lf %d %d %lf %d", &c->ms, &c->snr, &c->pw, &c->nR, &c->k, &c->rate, &c->sidx);
        for (int j = 0; j < c->nR; j++) { RD(1, "%d", &c->ridx[j]); c->car[j] = MS_COLS[c->ms][c->ridx[j]]; } }
    fclose(f);
    /* limits beyond the grids: Phi in [0, 1]; xi >= 0, unbounded; Phi^-1 of a CDF unbounded */
    load_tab(&TPHI, dir, "phi", tn[0], tx0[0], tx1[0], 1.0, 0.0);
    load_tab(&TXI, dir, "xi", tn[1], tx0[1], tx1[1], INFINITY, 0.0);
    load_tab(&TPSI, dir, "psi", tn[2], tx0[2], tx1[2], INFINITY, -INFINITY);
    load_tab(&TPX, dir, "px", tn[3], tx0[3], tx1[3], INFINITY, -INFINITY);
    for (int g = 0; g < NG; g++) {
        char n1[64]; long K = GR[g].K;
        snprintf(n1, sizeof n1, "rt_w_up%d.bin", g); GR[g].wup = readbin(dir, n1, K);
        snprintf(n1, sizeof n1, "rt_w_dn%d.bin", g); GR[g].wdn = readbin(dir, n1, K);
        snprintf(n1, sizeof n1, "rt_m_up%d.bin", g); GR[g].mup = readbin(dir, n1, K);
        snprintf(n1, sizeof n1, "rt_m_dn%d.bin", g); GR[g].mdn = readbin(dir, n1, K);
    }
    double *pb = readbin(dir, "rt_pac.bin", (long)NSETS * ((NB + 1) + NB * KL)); long o = 0;
    for (int s = 0; s < NSETS; s++) {
        for (int b = 0; b <= NB; b++) EDGE[s][b] = pb[o++];
        for (int b = 0; b < NB; b++) for (int k = 0; k < KL; k++) PG[s][b][k] = pb[o++];
    }
    free(pb);
    fesetround(FE_UPWARD);
    IS_HI = 1.0 / S_LO; IS_LO = ddiv(1.0, S_HI);
}

/* the compiler must keep the directed operations (gcc -frounding-math) */
static void self_test(void) {
    volatile double a = 1.0, b = 3.0, c = 0.1, d = 0.2;
    fesetround(FE_UPWARD);
    double hi = a / b, lo = ddiv(a, b), s1 = c + d, s2 = dadd(c, d), m1 = c * d, m2 = dmul(c, d);
    double d1 = c - b, d2 = dsub(c, b), q1 = sqrt(d), q2 = dsqrt(d);
    if (!(lo < hi && nextafter(lo, 1.0) == hi && s2 < s1 && m2 < m1 && d2 < d1 && q2 < q1 && q2 * q2 <= d)) {
        fprintf(stderr, "directed rounding self-test failed (%.17g %.17g)\n", lo, hi); exit(2); }
    double l = log(2.0), e = exp(1.0);
    if (fabs(l - M_LN2) > 1e-15 || fabs(e - M_E) > 1e-15) { fprintf(stderr, "libm in FE_UPWARD\n"); exit(2); }
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    int diag = argc > 2 && !strcmp(argv[2], "--diag");
    if (!diag && argc > 2 && strcmp(argv[2], "--trace")) BUDGET_US = atof(argv[2]);
    if (getenv("NTHREADS")) NT = atoi(getenv("NTHREADS"));
    if (getenv("QUICK_STAGES")) QUICK_STAGES = atoi(getenv("QUICK_STAGES"));
    if (getenv("SKIP_K1")) SKIP_K1 = atoi(getenv("SKIP_K1"));
    if (getenv("PERLEVEL")) PERLEVEL = atoi(getenv("PERLEVEL")) == 1;
    if (QUICK_STAGES < 1 || QUICK_STAGES > 3) QUICK_STAGES = 1;
    if (SKIP_K1 != 1) SKIP_K1 = 0;
    if (QUICK_STAGES <= SKIP_K1) QUICK_STAGES = SKIP_K1 + 1;
    if (NT < 1 || NT > MAXT) NT = 1;
#ifndef _OPENMP
    if (NT > 1) { fprintf(stderr, "built without OpenMP: NTHREADS ignored\n"); NT = 1; }
#endif
    self_test();
    load(dir);
    CTX = calloc(NT, sizeof(Ctx));
    if (!CTX) { perror("calloc"); return 1; }
    for (int t = 0; t < NT; t++) for (int j = 0; j < MAXJ; j++) for (int g = 0; g < MAXG; g++) CTX[t].rdy[j][g] = -1;
    long per = NROW * NCOL + NCOL + 2;              /* C_hat (11 x 8), I (8), Q, V */
    double *sl = readbin(dir, "rt_slots.bin", per * NSLOTS);
    if (argc > 4 && !strcmp(argv[2], "--trace")) {      /* staged test of one candidate in one slot, to stderr */
        int t = atoi(argv[3]), ci = atoi(argv[4]);
        slot_prepare(sl + per * t); TRACE = 1; CTX[0].spec = NULL;
        Row R; cand_row(&CAND[ci], &R);
        fprintf(stderr, "slot %d cand %d bin %d ell %.6g G_K %.4g ka %d kb %d tail %.4g\n", t, ci, R.b, R.ell, R.G[KL - 1], R.ka, R.kb, TAILU);
        int r = certify(&CTX[0], &CAND[ci], 0);
        double U, L; full_cert(&CTX[0], &CAND[ci], &U, &L);
        fesetround(FE_TONEAREST);
        fprintf(stderr, "result %d; last stage U %.9g L %.9g\n", r, U, L);
        return 0;
    }
    if (diag) {
        if (argc < 5) { fprintf(stderr, "usage: cert_core DIR --diag PAIRS OUT\n"); return 1; }
        FILE *fi = fopen(argv[3], "r"), *fo = fopen(argv[4], "w");
        if (!fi || !fo) { perror("diag"); return 1; }
        int t, ci, last = -1;
        Ctx *x = &CTX[0]; x->spec = NULL;
        while (fscanf(fi, "%d %d", &t, &ci) == 2) {
            if (t != last) { slot_prepare(sl + per * t); last = t; }
            fesetround(FE_UPWARD);
            double U, L; full_cert(x, &CAND[ci], &U, &L);
            Row R; cand_row(&CAND[ci], &R);
            fesetround(FE_TONEAREST);
            fprintf(fo, "%d %d %.17g %.17g %d %.17g\n", t, ci, U, L, R.b, R.G[KL - 1]);
        }
        fclose(fo); fclose(fi);
        return 0;
    }
    char def[2048];
    snprintf(def, sizeof def, "%s/run_%s_%s.txt", dir, NT == 1 ? "s" : "t", BUDGET_US > 0 ? "dl" : "nodl");
    FILE *fo = fopen(argc > 3 ? argv[3] : def, "w"); if (!fo) { perror("out"); return 1; }
    int *dec = malloc(sizeof(int) * NSLOTS), *aff = malloc(sizeof(int) * NSLOTS);
    long *nod = malloc(sizeof(long) * NSLOTS), *cal = malloc(sizeof(long) * NSLOTS);
    double *wall = malloc(sizeof(double) * NSLOTS), *cpu = malloc(sizeof(double) * NSLOTS);
    for (int rep = 0; rep < 2; rep++)               /* the first pass warms the caches; the second is timed */
        for (int t = 0; t < NSLOTS; t++) {
            struct timespec a, b;
            clock_gettime(CLOCK_MONOTONIC, &a); T_START = a;
            dec[t] = decide(sl + per * t, &nod[t], &cal[t], &cpu[t], &aff[t]);
            clock_gettime(CLOCK_MONOTONIC, &b);
            wall[t] = (b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) * 1e-3;
        }
    fesetround(FE_TONEAREST);
    for (int t = 0; t < NSLOTS; t++) fprintf(fo, "%d %ld %ld %.3f %.3f %d\n", dec[t], cal[t], nod[t], wall[t], cpu[t], aff[t]);
    fclose(fo);
    printf("slots %d threads %d budget %g quick_stages %d skip_k1 %d perlevel %d\n", NSLOTS, NT, BUDGET_US, QUICK_STAGES,
           SKIP_K1, PERLEVEL);
    if (getenv("PROF")) {          /* both passes; nodes per slot by node set, stage, pass; decisions per slot */
        for (int g = 0; g < NG; g++) for (int st = 0; st < 3; st++) {
            long a[3] = {0}, o[4] = {0};
            for (int t = 0; t < NT; t++) for (int p = 0; p < 3; p++) a[p] += CTX[t].prof[g][st][p];
            for (int t = 0; t < NT; t++) for (int p = 0; p < 4; p++) o[p] += CTX[t].outc[g][st][p];
            if (g == 0 && st == 0) { double fs = 0; long fn = 0; for (int t = 0; t < NT; t++) { fs += CTX[t].fbus; fn += CTX[t].fbn; }
                if (fn) printf("anytime: mean wall time at the end of the fallback test %.1f us\n", fs / fn); }
            printf("P%d stage %d nodes/slot coarseU %.0f coarseL %.0f fine %.0f | per slot: cert coarse %.3f rej coarse %.3f cert fine %.3f rej fine %.3f\n",
                   GR[g].K, st + 1, a[0] / (2.0 * NSLOTS), a[1] / (2.0 * NSLOTS), a[2] / (2.0 * NSLOTS),
                   o[0] / (2.0 * NSLOTS), o[1] / (2.0 * NSLOTS), o[2] / (2.0 * NSLOTS), o[3] / (2.0 * NSLOTS));
        }
    }
    return 0;
}
