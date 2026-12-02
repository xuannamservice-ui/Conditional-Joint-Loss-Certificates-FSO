# Noisy power taps, v2: a certificate that keeps the column norms

Status: theory and smoke check. Nothing in main.tex or supplementary.tex was edited. LaTeX blocks are in `noisytap_v2_blocks.tex` (same folder). Smoke code and outputs are on the server in `~/jsac_paper1/scratch_noisytap/` (scripts `nt2.py`, `nt2b.py`, `run_ev.sh`, `run_ev2.sh`; chains `pilot_v2`, `cal_v2_1e5`, `cal_v2_1e6`; tables `tab_v3`, `tab_v5_1e6`; evaluations `ev3_*`, `ev5_*`). Local copies: `scratchpad/noisytap/` (scripts) and `scratchpad/noisytap/results/` (evaluation JSONs and table logs). Peak GPU memory 0.23 GB; no running job was touched and no E2 confirmatory output was read.

## 0. Recommendation in one paragraph

Keep the measured-power statistic, but calibrate its tables so that they hold for every noise realisation in the error box. The receiver computes f^m = min_{n in R} delta_n^2(G_hat diag(I^-)^{-1}) from the same noisy powers that feed the posterior; column n of that matrix is a_n c_hat_n with a_n = I_n / I^-_n in a known box, so f^m = min_n a_n^2 d_n with d_n = delta_n^2(C_hat). The table entry of bin b is computed from noise-free chains by a *window* (sandwich) ratio: it counts geometry draws whose exact statistic lies in the widened window W+ with a small future ratio, against those in the narrowed window W- with a large ratio. Theorem R below proves that this certificate is valid conditional on (S^m, I^m) for **every** joint law of the noise that respects the box: shared with the posterior or not, persistent or fresh, multiplicative or additive, signal-dependent; no law has to be known. It costs coarser bins, a factor (Upsilon_c Upsilon)^2 on the lower edge and a window inflation of about 1.25 per bin, and it converges to the exact-power certificate when the box shrinks. In the smoke run (1e5-chain tables, reduced E2-4 setting, E2-11c box eta_m = 0.01 with a common gain within 2%, 5632 slots per configuration), the 12-bin version certifies 92.7% (T8R11) and 95.6% (T6R11) of slots at eps = 0.01. The exact-power statistic with the same 12 bins, which the receiver cannot compute, certifies 94.1% and 96.5%. The paper's 46-bin exact-power table certifies 88.0% and 92.3%, and the scale-free f~ certifies 0%. A 7-bin version also certifies at eps = 1e-3 (27.7% and 53.4%, against 35.0% and 60.3% with exact powers). With 1e6-chain tables, the 12-bin version certifies 94.2/96.2% at eps = 1e-2 and 70.8/81.8% at eps = 1e-3. The 46-bin exact-power table gives 94.1/95.7% and 40.8/76.1%, the exact-power statistic with the same 12 bins 95.4/96.9% and 75.1/85.1%, and f~ 0/2.6% and 0/0%. Validity under stress (2-5% loss rate) shows losses below the certificates in every reliability bin. Full numbers are in Section 6; the preregistration for E2-11d is in Section 7.

## 1. Setting and notation

Fix a configuration u with active set M, protected set R and k = |R| - r + 1, and a slot t with lag tau. Write

- d_n = delta_n^2(C_hat^M_{t-tau}), n in R (exact-power geometry, not computable under noisy taps), f = min_{n in R} d_n;
- m_t = min_{n in R} delta_n^2(C^M_t) (future geometry);
- I = I_{t-tau} (true powers), I^m (measured), I^- = I^-(I^m) (lower powers of condition (E));
- a_n = I_n / I^-_n, the true-over-lower factor of carrier n (a function of (I, nu)).

Under (E) of the paper, I_n = I^-_n e^{iota_c + iota_n}, iota_c >= 0, iota_n in [0, ln Upsilon]. For the multiplicative model I^m_n = kappa upsilon_n I_n with kappa in [kappa^-, kappa^+], upsilon_n in [1 - eta, 1 + eta], and I^- = I^m / (kappa^+ (1 + eta)), the factors are a_n = s u'_n with s = kappa^+/kappa in [1, Upsilon_c] (common) and u'_n = (1+eta)/upsilon_n in [1, Upsilon] (per carrier), Upsilon_c = kappa^+/kappa^-, Upsilon = (1+eta)/(1-eta).

Scaling. Column n of G_hat diag(I^-)^{-1} is a_n c_hat_n, and scaling the other columns leaves their span unchanged, so delta_n(G_hat^M diag(I^-)^{-1}) = a_n delta_n(C_hat^M) and

    f^m := min_{n in R} delta_n^2(G_hat^M_{t-tau} diag(I^-)^{-1}) = min_{n in R} a_n^2 d_n.            (1)

The receiver computes f^m. It depends on the geometry through d and on the noise and the scintillation through a. This is the round-1 FATAL: with the exact-power tables, the bin of f^m is read as if it were the bin of f.

Independence used throughout: by (A2), (A4), (A5) and (E), the geometry (C_t, C_hat_{t-tau}), the scintillation process and nu are mutually independent. Hence the geometry is independent of the pair (a, I^m), which is a function of (I, nu). The pair (a, I^m) itself is **not** independent of anything else (a carries I), and nothing below needs that.

## 2. Analysis of the candidates

### 2.1 A lemma on what a box-only calibration can achieve (answers part of (a))

**Lemma A (point masses are the worst case).** Let a' be a random vector with values in a set A in (0, inf)^R, independent of the geometry, with law mu, and let S'_mu be the bin of min_n a'_n^2 d_n. For fixed a in A, let G_a(c, b) = P(m_t < c ell_b | bin(min_n a_n^2 d_n) = b). Then for every mu, P(m_t < c ell_b | S'_mu = b) <= sup_{a in A} G_a(c, b), with equality for point masses.

*Proof.* By independence, P(m_t < c ell_b, S' = b) = int q_a mu(da) and P(S' = b) = int p_a mu(da) with q_a = G_a p_a, and a ratio of mixtures is at most the largest ratio. Point masses attain the supremum. QED

Consequence. A table that must be valid whatever the noise law on the box must dominate the deterministic worst case sup_a G_a. The window tables of Theorem R give a computable upper bound on it, which converges to it as the cover of the box is refined (when G_a is continuous in a, which holds for a law of d without atoms on the bin edges).

### 2.2 (a) Independent normalising measurement

Let the geometry be normalised by a second power reading I'^m with error independent of the nu of the posterior.

- **Factorisation.** It is exact only if a'_n = I_n / I'^m_n does not depend on I, i.e. the normaliser error is purely multiplicative, I'^m_n = I_n kappa' (1 + nu'_n). Then X_g' = (C_t, C_hat, a') and X_s' = (scintillation, nu) are independent, f^m is a function of X_g', I^m of X_s', and the proof of (S-factor) holds verbatim. For an additive or signal-dependent error (the lock-in noise of Section S-IX is additive: sigma_a = 3.2e-4 in units of I), a' = I/(I + noise) depends on I; f^m then carries information about I_{t-tau} that the posterior also uses, and the factorisation fails even with independent windows.
- **What must be known.** With an exactly known law of a' (multiplicative case), drawing a' in the calibration chains gives exactly calibrated tables (no extra price; smoke method `indep_known`). With only a box, Lemma A says that no table smaller than sup_a G_a is valid, and Theorem R applies anyway, with or without the independence. The independent measurement then buys nothing.
- **Monotonicity in the noise.** For a common deterministic factor s, G_s(c, b) = P(m_t < c ell_b | f in [e_b/s^2, e_{b+1}/s^2)). It is monotone in s if and only if H(y | x) = P(m_t < y | f = x) is monotone in x over the relevant range. Nothing in (A2)-(A5) implies this: the map from the Zernike vector to delta_n is not monotone, and f is a minimum of noisy estimates. So "the extreme of the box is the worst case" is an assumption, not a theorem. Theorem R does not use it.

Verdict on (a): valid with an exactly known multiplicative law; not realistic for lock-in noise; dominated by Theorem R under a box.

### 2.3 (b) The same measurement for both

Theorem R covers it directly. The proof never needs the noise in f^m to be independent of the noise in I^m. It only needs the geometry to be independent of the pair (a, I^m), which (E) gives.

### 2.4 (c) Compatible-bin max rule with the exact-power tables

Rule: certify u if max_{b in K(f^m)} B_bar(b, I^m) <= eps, with K(f^m) the bins of f compatible with f^m (f in [f^m / Lambda, f^m], Lambda = (Upsilon_c Upsilon)^2).

- **What holds.** On the box, the true bin S of f lies in K(f^m), so the certified set U^cert is contained in U^sharp = {u : B_bar(S^u, I^m) <= eps}. Theorem S3(i) applies to the exact statistic S, which is a function of C_hat (computability is not needed for validity), so P(L | S, I^m) <= B_bar(S, I^m). Hence P(L_t(u), u in U^cert) <= P(L_t(u), u in U^sharp) <= eps P(u in U^sharp). This is the union bound (ii) with E|U^sharp| in place of E|U^cert|, a weaker right-hand side.
- **What does not hold.** The conditional guarantee of Theorem alloc(i), given what the rule uses, does not follow. Given (S, I^m), the event "certified" also depends on f within its bin (geometry beyond S, informative about C_t) and on the noise (informative about I given I^m). It is therefore not a function of (S, I^m) plus an independent randomisation. The previous agent's verdict is right for (i) and too strong for (ii).
- **Under an extra assumption.** Assume (M): for every y and bin b, P(m_t < y | d = v) <= P(m_t < y | f in bin b) for every v with min_n v_n >= e_{b+1}. Then the rule "bin of f^m / Lambda, minus one" is conditionally valid given (f^m, I^m): every compatible v has min v >= e_{b+1}, and the scintillation step is that of Theorem R. Componentwise monotonicity of P(m_t < y | d = v) in v is not enough, because min v >= min v' does not order v and v'.
- **Can (M) be tested with a PAC guarantee?** No. (M) is a pointwise statement over a continuum of v. A finite calibration sample can refute it (by a cell whose upper CP limit falls below another's lower limit) but cannot certify it: any test on finitely many cells leaves the within-cell variation unconstrained, and a discretised version of (M) does not imply the pointwise one the proof needs. Theorem R removes the need for (M) and, in the smoke run, the max rule certifies fewer slots than Theorem R at the same box.

Verdict on (c): valid for (ii) only; (i) needs an uncheckable assumption; dominated.

### 2.5 (d) Two-dimensional statistic

Theorem R holds for any statistic whose bin events are sandwiched, for a in each cell of a cover of the box, between two geometry events (condition (W) below). (bin of f~, bin of min_n a_n^2 ||c_hat_n||^2) satisfies it with windows in the second coordinate only, since f~ is exactly scale-free. It splits the chains over more cells. The 1-D f^m already combines both pieces (f = min_n ||c_hat_n||^2 sin^2 angle_n), so the 2-D variant was not run.

### 2.6 (e) Sorter-port pilot powers

The ports give ||g_hat_n|| = I_n ||c_hat_n||, so the column norms are confounded exactly with I_n = X Y_n. A tap-free statistic that recovered ||c_n|| would identify I_n, which the supplement shows the ports cannot do (sum_i G_in = I_n ||c_n||_1). Treating I_n ||c_n|| as the scintillation observation does not work either: ||c_n|| is a function of the Zernike state, so the factorisation with the geometry ratio fails, and its dynamics are not the Gamma-AR(1) of the posterior. A fully empirical, tap-free table (conditioning on a statistic of G_hat only and calibrating the loss event itself) is valid by the same binomial argument. Its entries are bounded below by ln(N_cells/zeta)/n_b, however, so it cannot certify eps much below ln(N_cells/zeta)/n_b (about 1e-4 at 4e6 chains and 46 bins). The analytic posterior exists to avoid exactly that. Not recommended.

### 2.7 A further option: a common-gain-invariant statistic

f-nat^m = f^m / mean_{m in M}(||g_hat_m||^2 / (I^-_m)^2) = min_n a_n^2 d_n / mean_m a_m^2 ||c_hat_m||^2. The common factor s cancels exactly, so f-nat^m / f-nat is in [Upsilon^{-2}, Upsilon^2] pointwise, with f-nat the exact-power value. The window tables then need only the per-carrier box, which is exactly condition (E) of the paper (one-sided common part). It keeps the relative column-norm information and loses the common part. In the smoke run it certifies fewer slots than the f^m design (Section 6), so it is the fallback when the common gain cannot be bounded on both sides.

## 3. The recommended design: Theorem R (box-robust geometry tables)

### 3.1 Assumptions

(E) of the paper, unchanged: I^m = Psi(I, nu) with nu independent of the processes of (A4), of the estimation errors and of the calibration data; I^-_n > 0 and Upsilon >= 1 are functions of I^m; a.s. I_n = I^-_n e^{iota_c + iota_n} with iota_c >= 0 and iota_n in [0, ln Upsilon]. This is what the posterior part (Theorem S3) uses.

(G) Geometry box. The factor vector a = (I_n / I^-_n)_n lies a.s. in a set A fixed before the calibration chains.

(W) Window condition. The receiver's statistic S^m (finitely many values) is a function of (C_hat_{t-tau}, a). There are a finite cover {Q_j}, j = 1..J, of A and, for each bin b and each j, two events E^-_{bj} and E^+_{bj} determined by C_hat_{t-tau} alone, such that

    E^-_{bj} subset {S^m = b} subset E^+_{bj}   whenever a in Q_j.

Lower edges ell_b >= 0 are fixed per bin (ell_0 = 0: never certified). Validity does not need ell_b <= f.

Instance used here (statistic (1), multiplicative box). a_n = s u'_n with s in [1, Upsilon_c] and u'_n in [1, Upsilon]. Cover: Q_j = [alpha_j, alpha'_j]^R with alpha_j = Upsilon_c^{(j-1)/J} and alpha'_j = Upsilon_c^{j/J} Upsilon. Because min_n a_n^2 d_n is non-decreasing in every a_n,

    E^+_{bj} = { f >= e_b / alpha'_j^2,  f < e_{b+1} / alpha_j^2 },
    E^-_{bj} = { f >= e_b / alpha_j^2,   f < e_{b+1} / alpha'_j^2 },     ell_b = e_b / (Upsilon_c Upsilon)^2.

(For a box that is not isotropic, use min_n alpha_{jn}^2 d_n and min_n alpha'_{jn}^2 d_n in place of alpha_j^2 f and alpha'_j^2 f.)

Instance f-nat (Section 2.7): a single cell, E^+_b = {f-nat in [e_b Upsilon^{-2}, e_{b+1} Upsilon^2)}, E^-_b = {f-nat in [e_b Upsilon^2, e_{b+1} Upsilon^{-2})}; only the per-carrier part of (E) is used.

### 3.2 Tables

For each bin b >= 1, cover cell j and level c_k, let V_{bk} = {m_t < c_k ell_b} and

    rho_{bjk} = P(V ∩ E^+_{bj}) / [ P(V ∩ E^+_{bj}) + P(V^c ∩ E^-_{bj}) ]     (0/0 := 0),
    G^#(c_k, b) = max_j rho_{bjk}.

From N_cal independent stationary noise-free chains of (C_hat_{t-tau}, C_t) (the existing calibration chains: no powers, no tap noise), count nu_{bjk} chains in V ∩ E^+ and n_{bjk} chains in T_{bjk} = (V ∩ E^+) ∪ (V^c ∩ E^-). The table entry G_hat^#(c_k, b) is the running maximum, from the smallest level up, of max_j CP^+(nu_{bjk}, n_{bjk}; 1 - zeta/N_cells), with N_cells = sum over tables of N_bin x N_lev x J. Bin 0 gets 1.

The entry is a one-sided Clopper-Pearson limit of a *conditional* proportion: each chain lands independently in V ∩ E^+ with probability p_1, in V^c ∩ E^- with probability p_2, or elsewhere. Given n_{bjk}, nu_{bjk} is therefore Binomial(n_{bjk}, p_1/(p_1 + p_2)) = Binomial(n_{bjk}, rho_{bjk}).

### 3.3 Statement in plain words

Measure the carrier powers once, with whatever noise. Compute the geometry statistic from the channel estimate normalised by the lower powers I^-, and look up a table built from noise-free calibration chains, in which each bin's entry compares a widened window (draws that might have landed in the bin) with a narrowed window (draws that certainly did). Use the posterior and the lowered corners of Proposition noisytap for the scintillation. Then, with probability at least 1 - zeta over the calibration chains, the loss probability of every configuration in every slot, given the bin of the measured statistic and the measured powers, is at most the certificate. This holds for every noise law within the box, so no noise law has to be known. The noise may be shared by the statistic and the posterior, fixed over the deployment (a calibration offset), additive or signal-dependent. The certificate converges to the exact-power certificate as the box shrinks.

### 3.4 Theorem R

**Theorem R.** Assume (A1)-(A4); (A5) with the exact powers replaced by I^m satisfying (E) and (G); log-concave densities of ln X and ln Y_n; and a statistic S^m satisfying (W), with tables G_hat^# as in 3.2. Let Btil^m(c) be (Btilde) with the thresholds at ell_{S^m}, the posterior cells and mass bounds computed from I^- and the corners (I^-_n / (Upsilon x_j))_{n in R}, and let U~(c_k) be functions of (S^m, I^m) with Btil^m(c_k) <= U~(c_k) <= 1, non-increasing in c, and U~(c_{K+1}) = 1. Let

    Bbar^m_t(u) = U~(c_1) + sum_{k=1}^{K} G_hat^#(c_k, S^m) [ U~(c_{k+1}) - U~(c_k) ].

(i) With probability at least 1 - zeta over the calibration chains, G_hat^# >= G^# in every cell. On this event, for every configuration u and every slot t, almost surely,

    P( L_t(u) | S^m_t, I^m_{t-tau} ) <= Bbar^m_t(u) <= 1,

for every joint law of (I, nu) satisfying (E) and (G).

(ii) Theorem alloc(i) and (ii) hold with (S^m, I^m) in place of (S, I). If (E) and (G) hold only on an event Omega_nu, determined by (I, nu), with P(Omega_nu^c) <= zeta_nu, then (union) holds with zeta_nu added to its right-hand side.

(iii) Price. rho_{bjk} <= varpi_{bj} P(V_{bk} | E^+_{bj}), with varpi_{bj} = P(E^+_{bj}) / P(E^-_{bj}). For the instance (1), if f has no atoms, then as Upsilon_c and Upsilon tend to 1 with fixed edges and J, E^+_{bj} and E^-_{bj} tend to {S = b} (the exact-power bin) up to null sets, ell_b tends to e_b, and G^# tends to the exact-power entry G(c_k, b). Together with Theorem S3(iii) for the posterior part, the certificate tends to the exact-power certificate of Theorem pac with the same bins.

(iv) Lower limit. No table valid for every noise law on A is smaller than sup_{a in A} G_a(c, b) (Lemma A). The bound max_j rho_{bjk} tends to this supremum as the cover is refined, when G_a is continuous in a.

### 3.5 Proof

**Lemma W (sandwich).** Let V, E^-, E, E^+ be events with E^- ⊆ E ⊆ E^+, and let rho = P(V ∩ E^+) / [P(V ∩ E^+) + P(V^c ∩ E^-)] (rho = 0 if the denominator vanishes). Then P(V ∩ E) <= rho P(E).

*Proof.* If the denominator vanishes, P(V ∩ E) <= P(V ∩ E^+) = 0. Otherwise rho is in [0, 1], and P(E) = P(V ∩ E) + P(V^c ∩ E) >= P(V ∩ E) + P(V^c ∩ E^-). Hence

    rho P(E) - P(V ∩ E) >= rho P(V^c ∩ E^-) - (1 - rho) P(V ∩ E) >= rho P(V^c ∩ E^-) - (1 - rho) P(V ∩ E^+) = 0,

where the second step uses 1 - rho >= 0 and E ⊆ E^+, and the last equality is the definition of rho. QED

The lemma needs nothing about how E is generated, only the pointwise inclusions. This is why the noise law can be arbitrary.

*Step 0 (the statistic).* Equation (1) shows that S^m is a function of (d, a). Its bin events satisfy (W) by monotonicity of min_n a_n^2 d_n in each a_n. Also, a and I^m are functions of (I, nu).

*Step 1 (scintillation part, finest conditioning).* Fix u and t, and let F = sigma(C_t, C_hat_{t-tau}, I, nu) and H = sigma(S^m, I^m), so H ⊆ F. For a bin b, let D^b(c) be the event that at least k modes n in R have X_t Y_{n,t} < chi_check^b_n(c), with the thresholds at ell_b, and let A_k be the partition of the ratio r^m = m_t / ell_{S^m} as in Appendix delayed. On {S^m = b} ∩ {m_t >= c ell_b}, chi_n(C^M_t) <= chi_check^b_n(c), so 1_L <= sum_k 1_{A_k} 1_{D^b(c_k)} on {S^m = b}. By (A2), (A4), (A5) and (E), the geometry, the scintillation process and nu are mutually independent. Given (X_{t-tau}, Y_{t-tau}), the factors of slot t are independent of everything else in F, so

    E[1_{D^b(c)} | F] = E[ B^{(tau)}_b(c; X_{t-tau}, Y_{t-tau}) | F ] = Bbrev_{b,c}(I).

The last step holds because the conditional law of (X_{t-tau}, Y_{t-tau}) given F equals that given I. Lemma S-coupling and the cell argument of the proof of S3(i) give Bbrev_{b,c}(I) <= Btil^m_b(c) pointwise for every I compatible with (E). A_k and {S^m = b} are F-measurable, so on {S^m = b}

    P(L_t(u) | F) <= sum_k 1_{A_k} U~(c_k).

*Step 2 (summation by parts).* The values U~(c_k) are H-measurable. Conditioning on H gives, on {S^m = b},

    P(L_t(u) | H) <= sum_k P(A_k | H) U~(c_k) = U~(c_1) + sum_k P(r^m < c_k | H) [U~(c_{k+1}) - U~(c_k)],

with non-negative coefficients.

*Step 3 (geometry part).* Claim: P(r^m < c_k | H) <= G^#(c_k, S^m) a.s. Every set in H is a finite disjoint union of sets {S^m = b} ∩ {I^m in B} with B Borel. It therefore suffices to show

    P(V_{bk} ∩ {S^m = b} ∩ {I^m in B}) <= G^#(c_k, b) P({S^m = b} ∩ {I^m in B})   for all b, B,    (2)

because {r^m < c_k} = V_{bk} on {S^m = b}. Choose a measurable partition {Q'_j} of A with Q'_j ⊆ Q_j. For each j with P(I^m in B, a in Q'_j) > 0, let P_j = P( . | I^m in B, a in Q'_j). The events V_{bk} and E^±_{bj} are determined by the geometry, which is independent of (I, nu) and hence of the conditioning event. Under P_j they therefore have their unconditional probabilities, and rho_{bjk} computed under P_j equals rho_{bjk}. Under P_j, a is in Q_j, so (W) gives E^-_{bj} ⊆ {S^m = b} ⊆ E^+_{bj}. Lemma W gives P_j(V ∩ {S^m = b}) <= rho_{bjk} P_j(S^m = b) <= G^#(c_k, b) P_j(S^m = b). Multiplying by P(I^m in B, a in Q'_j) and summing over j gives (2).

*Step 4 (calibration).* The edges, the cover and the levels are fixed before the chains, and the chains are independent. For each cell, nu_{bjk} given n_{bjk} is Binomial(n_{bjk}, rho_{bjk}), so CP^+ falls below rho_{bjk} with probability at most zeta/N_cells, given n_{bjk} and hence unconditionally. The union bound over all cells gives E_cal with probability at least 1 - zeta. On E_cal, the maximum over j and the running maximum give G_hat^# >= G^# >= P(r^m < c_k | H), non-increasing in k. Replacing P(r^m < c_k | H) by G_hat^# in Step 2 (non-negative coefficients) gives (i). Bbar <= 1 follows as in the proof of Theorem pac. E_cal depends on the calibration chains only.

*Proof of (ii).* As in Theorem alloc and S3(ii). On Omega_nu, Steps 1 and 3 apply, with Omega_nu added to the conditioning events of Step 3: it is a function of (I, nu), so the geometry keeps its law under P_j. This gives P(L_t(u), u in U^ok, Omega_nu) <= eps P(u in U^ok, Omega_nu), and summing over u gives (union) + zeta_nu.

*Proof of (iii).* P(V ∩ E^+) + P(V^c ∩ E^-) >= P(V ∩ E^-) + P(V^c ∩ E^-) = P(E^-), since E^- ⊆ E^+. Hence rho <= P(V ∩ E^+)/P(E^-) = P(V | E^+) varpi. For the limit, with Upsilon_c, Upsilon -> 1, alpha_j and alpha'_j -> 1 uniformly in j. The windows E^±_{bj} then converge monotonically to {e_b <= f < e_{b+1}}, up to {f in {e_b, e_{b+1}}}, which is null when f has no atoms. ell_b -> e_b, and V_{bk} converges to {m_t < c_k e_b}, up to the null set {m_t = c_k e_b} when m_t has no atoms. Continuity of probability gives rho_{bjk} -> P(m_t < c_k e_b | S = b) = G(c_k, b).

*Proof of (iv).* Lemma A, and for a in Q_j the true G_a is at most rho_{bjk} by Lemma W applied under a point mass. QED

### 3.6 Remarks

1. *Slot-adaptive boxes (additive lock-in noise).* With additive noise |w_n| <= a_m, I^-_n = I^m_n - a_m and a_n is in [1, (I^m_n + a_m)/(I^m_n - a_m)], a box that depends on I^m. Use a finite nested family A_1 ⊂ A_2 ⊂ ..., one table set per member, and let the slot read the smallest member that contains its box. With S^m = (index, bin), Step 3 is applied on {index = i} ∩ {I^m in B}, which is in H. All table sets count in N_cells. Slots whose box exceeds the largest member are not certified.
2. *Persistent offsets.* The guarantee holds for every law, including a point mass. It is therefore conditional on the deployed values of the calibration offsets, whatever they are within the box. This also settles the scoping gap of round-2 m8 for the per-slot certificate.
3. *Same chains as the exact tables.* The tables need only the exact-power quantities f (or d) and m_t of the existing calibration chains, so pac.py needs no noise model, only the window counts.
4. *Rounding (round-2 m1).* Lemma W tolerates any perturbation of the statistic that stays pointwise inside the windows. The enclosure fix of round 2 carries over unchanged: bin by the enclosure, and take the maximum over both bins when the enclosure straddles an edge.
5. *Two-sided common bound.* Instance (1) needs Upsilon_c, an upper bound on kappa^+/kappa, for validity, whereas S3(i) needs it only for the price. If the common gain cannot be bounded on both sides, use f-nat (Section 2.7), which needs exactly (E).

## 4. Price in numbers

For instance (1) at the E2-11c box (eta = 0.01, kc = 0.02): Upsilon = 1.0202, Upsilon_c = 1.0408, Lambda = (Upsilon_c Upsilon)^2 = 1.1275 (ln Lambda = 0.120).

- The lower edge drops by Lambda, which raises the thresholds by Upsilon_c Upsilon = 1.062 (0.26 dB of SNR margin). The levels c_k partly absorb this.
- Window inflation: with bins of log-width w_b and sub-box log-dilation lambda_j = 2 ln(alpha'_j/alpha_j), varpi_{bj} is about (w_b + lambda_j)/(w_b - lambda_j) when the log-density of f is flat over the window. With J = 4, lambda_j = 2 ln(1.0408^{1/4} x 1.0202) = 0.060. With the 12 quantile bins (w_b about 0.3 to 1 in the bulk), varpi is about 1.1 to 1.5. With 46 bins (w_b about 0.1), W^- is nearly empty, which is why fine bins fail.
- The binning must be coarser than for exact powers: the smoke run uses 12 bins (every 4th edge of QB). At 1e5 chains this is no loss, because coarser bins also tighten the Clopper-Pearson limits (Section 6).
- For realistic lock-in noise (Section 5), ln Lambda is below 0.01 and the price is negligible.

## 5. How realistic the assumptions are for a pilot-tone lock-in receiver

The receiver of Section S-IX takes one photodiode on a tap before the sorter, runs one lock-in per pilot tone over the slot and divides by per-carrier normalising constants. Theorem R needs no second tap and no second window: the statistic and the posterior use the same I^-.

- **Independence of nu from the channel ((E)).** Thermal noise of the tap receiver: yes. Shot noise of the tap photodiode depends on the received power. (E) allows this, since I^m = Psi(I, nu) with nu a standard variable and Psi depending on I. Tone leakage from within-slot amplitude variation is a function of the channel and violates (E) strictly; Section S-IX bounds it at 6e-4 of a neighbouring amplitude. Absorb it into the additive bound a_m (a deterministic worst case is allowed by Remark 2), or reduce it with a tapered window.
- **Normalising-constant errors.** These are persistent, i.e. deterministic and unknown. Theorem R covers every law, so it holds conditionally on the deployed offsets. Per-carrier parts go into Upsilon. The common part (tap ratio, tap responsivity, ADC gain) needs a two-sided bound Upsilon_c for instance (1). That is a calibration accuracy spec (for example +-2% between recalibrations, the E2-11c box). If no two-sided bound can be given, f-nat needs only the one-sided bound of (E).
- **Lock-in noise.** Additive, sigma_a = 3.2e-4 in units of I at mu_p q_p = 1e-3 and gamma = 60 dB (S-IX). With a 6 sigma box (zeta_nu <= 1.6e-8 for M = 8), the per-carrier factor is (I^m + a_m)/(I^m - a_m) with a_m = 1.9e-3. That gives ln Upsilon^2 = 0.0076 at I^m = 1 and 0.038 at I^m = 0.2. Slot-adaptive boxes (Remark 1) with, e.g., four nested boxes ln Lambda in {0.01, 0.02, 0.04, 0.08} cover it; slots with I^m_n < 0.05 on a carrier (box above the largest member) are not certified. That is a rejection rule decided by I^m alone, so it is allowed; its cost has not been measured. At these sizes the window price is small even with the 23-bin edges (ln Lambda <= 0.08 is below the 12-bin log-widths of 0.3 to 1).
- **Atmospheric loss drift.** Between recalibrations, a change of the mean received power is reported as a change of X, not as a tap error. That is a model question (stationarity of X) outside (E), and the same for every statistic.
- **(W) for instance (1).** Exact: it follows from (1) and monotonicity, with no assumption on the channel.

Overall: the only assumption beyond the paper's (E) is the two-sided common-gain bound Upsilon_c, and only for instance (1). It is a hardware calibration spec, and f-nat removes it at a price in informativeness.

## 6. Smoke check

Code: `~/jsac_paper1/scratch_noisytap/nt2.py` (and `nt2b.py`, the same plus a scenario filter). It imports the pipeline's own scintillation engine: `e2_delay.scint_levels`, `pac.combine`, `rtcert.obs_prepare`. Copies of the code are in `scratch_noisytap/code` (md5-identical to `~/jsac_paper1/code`). Setting: reduced E2-4 (pair (-1,+1), k = 2, tau = 1, sigma_e = 0.01, tau_c = 10 ms, GG law at sigma_R^2 = 2.5, T8R11 at -5 dB and T6R11 at -10 dB). Tap noise as in E2-11c: I^m = g I (1 + nu), g ~ U[1-kc, 1+kc] per slot and chain, nu ~ U[-eta, eta] per carrier; I^- = I^m/((1+kc)(1+eta)); posterior from I^-, protected corners I^-/Upsilon. Tables from independent noise-free chains (pilot 2e4, seed 31011; calibration 1e5, seed 31021; 1e6, seed 31022). zeta = 0.05 and N_cells = 19 x bins x 17 x J, the paper's convention. Peak GPU memory 0.15 GB.

Methods (all with the same posterior part and the same traces):
- abs_exact: exact-power f with the paper's 46-bin table. Not computable under noisy taps; this is the information reference.
- absN: the same with N+1 quantile bins (every 46/N-th edge of QB).
- sf46: scale-free f~ with its 46-bin table (as in E2-11c). sf46s: the same with the level grid rescaled by the pilot median of min_n ||c_hat_n||^2 (round-2 m11).
- naive_fm: f^m read with the exact-power 46-bin table (round-1 FATAL; invalid).
- maxrule: f^m with the max over the compatible exact-power bins (candidate (c)).
- robN_KJ: Theorem R, N+1 bins, J cover boxes along the common gain.
- natN: f-nat with window tables for the per-carrier box only (Section 2.7).
- indep_known: candidate (a) with an independent normaliser of exactly known law, tables drawn with that law.

### 6.1 Nominal SNR, E2-11c box (eta = 0.01, kc = 0.02), 1e5-chain tables, 512 chains x 11 evaluated slots = 5632 slots per configuration (`ev3_e1k2_nom`)

Certified fraction (no losses occurred in any slot of this run, certified or not):

| method | T8R11 eps=1e-2 | T6R11 eps=1e-2 | T8R11 eps=1e-3 | T6R11 eps=1e-3 |
|---|---|---|---|---|
| abs_exact (46 bins, exact powers) | 0.880 | 0.923 | 0 | 0 |
| abs6 (7 bins, exact powers) | 0.950 | 0.959 | 0.350 | 0.603 |
| abs11 (12 bins, exact powers) | 0.941 | 0.965 | 0 | 0 |
| abs23 (23 bins, exact powers) | 0.929 | 0.949 | 0 | 0 |
| sf46 (scale-free) | 0 | 0 | 0 | 0 |
| sf46s (scale-free, rescaled levels) | 0.727 | 0.746 | 0 | 0 |
| naive_fm (invalid) | 0.888 | 0.928 | 0 | 0 |
| maxrule (c) | 0.860 | 0.912 | 0 | 0 |
| **rob6_K4** (Theorem R, 7 bins) | **0.944** | **0.954** | **0.277** | **0.534** |
| rob11_K1 | 0.917 | 0.951 | 0 | 0 |
| **rob11_K4** (Theorem R, 12 bins) | **0.927** | **0.956** | 0 | 0 |
| rob23_K4 | 0.864 | 0.913 | 0 | 0 |
| nat6 (no two-sided common bound) | 0.868 | 0.883 | 0 | 0 |
| nat11 | 0.853 | 0.828 | 0 | 0 |
| indep_known (a) | 0.880 | 0.921 | 0 | 0 |

Reading:
1. Price of noisy taps at equal bins: rob11_K4 vs abs11 costs 1.4 and 0.9 points at eps = 1e-2; rob6_K4 vs abs6 costs 0.6 and 0.5 points at 1e-2, and 7.3 and 6.9 points at 1e-3.
2. Theorem R beats f~ by 93-96 points (0% to 93-96%) and the rescaled f~ by 20 points.
3. At 1e5 chains, coarse bins help every design, because of the tighter Clopper-Pearson limits. With these tables, the robust design with 7 or 12 bins certifies more than the paper's 46-bin exact-power table. The 1e6-chain check (6.3) addresses whether that persists at larger N_cal.
4. maxrule (c) certifies fewer slots than Theorem R (86.0/91.2% vs 92.7/95.6%) and has no conditional guarantee. The cover (J = 4 vs J = 1) is worth 0.5-1 point at 12 bins (this run) and 12-15 points at 23 bins (first smoke run `ev_e1k2_s256`, 256 chains: rob23_K1 75.8/78.0% vs rob23_K4 88.2/92.5%).
5. The common-gain-invariant f-nat costs 7-13 points against rob at the same bins: the common part of the column-norm variation carries real information.
6. Box check: 0 of 49152 draws outside the box (max I/I^- = 1.0615 <= Upsilon_c Upsilon = 1.0619).

### 6.2 Validity under stress: SNR offsets -20 dB (T8R11) and -25 dB (T6R11), same tables and box (`ev3_e1k2_str`)

5632 slots per configuration, with 135 (T8R11) and 291 (T6R11) losses in all.

| method | cert. frac. eps=1e-2 (T8 / T6) | losses on certified slots / sum of certificates (T8 / T6) |
|---|---|---|
| abs_exact (46) | 0.103 / 0.128 | 0 / 3.9, 0 / 5.1 |
| abs11 | 0.201 / 0.218 | 0 / 6.2, 0 / 5.9 |
| sf46 | 0 / 0 | - |
| sf46s | 0.053 / 0.034 | 0 / 2.0, 0 / 1.4 |
| maxrule | 0.092 / 0.116 | 0 / 3.5, 0 / 4.7 |
| rob6_K4 | 0.183 / 0.193 | 0 / 5.1, 1 / 4.7 |
| **rob11_K4** | **0.167 / 0.181** | 0 / 5.4, 0 / 5.5 |
| nat6 | 0.096 / 0.074 | 0 / 3.5, 0 / 2.6 |

Reliability over all slots (losses / sum of certificates per certificate bin [0, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1]), rob11_K4, T6R11: 0/0, 0/5.5, 1/21.2, 3/72.9, 11/164.8, 276/1056.6. Every bin of every method has losses at most the sum of its certificates (smallest one-sided Poisson p-value over all methods and bins: 0.991). The certificate is conservative by a factor of about 4 (top bin) to 25 in the bins where losses occur. Box check: 0 of 49152 draws outside.

### 6.3 Negative control: common gain within +-50% (kc = 0.5, eta = 0.01; Lambda = 9.4), stressed SNR (`ev3_k50_str`)

| method | cert. frac. eps=1e-2 (T8 / T6) | losses on certified slots |
|---|---|---|
| abs_exact (oracle statistic, posterior at I^-) | 0.044 / 0.061 | 0 / 0 |
| naive_fm (invalid, round-1 FATAL) | 0.089 / 0.124 | 0 / 0 |
| maxrule | 0.002 / 0.002 | 0 / 0 |
| rob6_K8 | 0.006 / 0.010 | 0 / 0 |
| rob11_K8 | 0.010 / 0.011 | 0 / 0 |
| nat6 | 0.028 / 0.019 | 0 / 0 |

Reading:
1. The naive reading certifies twice as many slots as the exact-power oracle with the same posterior. It reads bins up to Lambda = 9.4 times too optimistic, which is the round-1 mechanism. No loss falls on its certified slots, because the bound is conservative by a factor of 4 to 25 (6.2), which hides an anti-conservative bin shift of this size at 5632 slots. The smoke check therefore cannot demonstrate a violation; validity rests on the proof, and E2-11d should not promise a detectable violation in its negative control.
2. With a large common error, f-nat (invariant to the common gain) beats instance (1): 2.8/1.9% vs 0.6/1.0%. With the E2-11c box, instance (1) wins (6.1). The crossover is the expected one.
3. Box check: 0 of 49152 draws outside (max I/I^- = 3.057 <= 3.0606).

### 6.4 Larger tables: 1e6 chains (seed 31022), E2-11c box, nominal SNR (`ev5_1e6_e1k2_nom`, 5632 slots per configuration, no losses)

| method | T8 eps=1e-2 | T6 eps=1e-2 | T8 eps=1e-3 | T6 eps=1e-3 |
|---|---|---|---|---|
| abs_exact (46 bins, exact powers) | 0.941 | 0.957 | 0.408 | 0.761 |
| abs6 (exact powers) | 0.945 | 0.955 | 0.765 | 0.861 |
| abs11 (exact powers) | 0.954 | 0.969 | 0.751 | 0.851 |
| abs23 (exact powers) | 0.949 | 0.964 | 0.739 | 0.831 |
| sf46 | 0 | 0.026 | 0 | 0 |
| sf46s | 0.897 | 0.892 | 0.055 | 0.137 |
| naive_fm (invalid) | 0.945 | 0.960 | 0.405 | 0.771 |
| maxrule | 0.937 | 0.955 | 0.280 | 0.743 |
| rob6_K4 | 0.940 | 0.953 | 0.740 | 0.848 |
| **rob11_K4** | **0.942** | **0.962** | **0.708** | **0.818** |
| rob23_K4 | 0.924 | 0.951 | 0.416 | 0.736 |
| rob23_K8 | 0.928 | 0.953 | 0.430 | 0.742 |
| indep_known (a) | 0.941 | 0.957 | 0.360 | 0.762 |

Reading:
1. At 1e6 chains, the 12-bin robust design matches the paper's 46-bin exact-power table at eps = 1e-2 (94.2/96.2% vs 94.1/95.7%). At eps = 1e-3 it is well ahead (70.8/81.8% vs 40.8/76.1%), because the coarse bins still have tighter Clopper-Pearson limits at the level c_K = 0.01 that dominates a 1e-3 certificate.
2. Price of noisy taps at equal bins (rob vs abs): 12 bins, 1.2/0.7 points at 1e-2 and 4.3/3.4 points at 1e-3; 7 bins, 0.4/0.3 and 2.5/1.3 points.
3. 23 bins lose (ϖ about 1.7 at J = 4; J = 8 helps little, because the per-carrier part 2 ln Upsilon = 0.04 dominates the sub-box dilation).
4. The scale-free statistic stays useless (0-2.6%). Rescaling its levels gives 89% at 1e-2 but 5.5/13.7% at 1e-3, against 70.8/81.8% for Theorem R.
5. Between 1e5 and 1e6 chains, the gap between coarse and 46-bin exact tables narrows at 1e-2 (from 6 to 1 point) but not at 1e-3. At 4e6 chains, the 46-bin exact table may overtake at 1e-2, so E2-11d reports the comparison as measured and makes no claim in advance.

## 7. Proposed preregistration: E2-11d (English text, to be added to preregistration_E2.md, Section 5, before any E2-11d run)

**E2-11d. Noisy power taps with the measured-power statistic and box-robust tables (Proposition noisytap v2 / Theorem S4).**

*Status and prior information.* Registered before any E2-11d run. The bin count and the cover were chosen on smoke runs with independent seeds (pilot 31011, calibration 31021 and 31022, evaluation 31401 to 31604; `~/jsac_paper1/scratch_noisytap/`). They are exploratory and are not part of the confirmatory evidence. No E2-11b or E2-11c outcome was consulted.

*Purpose.* E2-11c tests the scale-free statistic f~, which needs no powers but discards the column norms; smoke runs certify 0% of slots with it. E2-11d tests the replacement: the geometry statistic computed from the same noisy powers as the posterior, f^m = min_{n in R} delta_n^2(G_hat diag(I^-)^{-1}), with tables calibrated to hold for every error in the box (window counts on noise-free chains; Theorem S4 of the draft `noisytap_v2_blocks.tex`).

*Code.* 
- pac.py: a new statistic `--stat robust` with `--ups`, `--ups_c`, `--J` and `--edge_step`. Calibration chains, edges, levels and zeta are as for pac_gg_tc10. For every bin b >= 1, cover box j and level c_k, count nu+ = #{f in W+_bj, m_t < c_k ell_b} and n = nu+ + #{f in W-_bj, m_t >= c_k ell_b}, with f the exact-power statistic, W+- as in (windows) and ell_b = e_b/(Upsilon_c Upsilon)^2. The entry is the running maximum over levels of max_j CP^+(nu+, n; 1 - zeta/N_cells), with N_cells = 19 x N_bin x 17 x J.
- e2_delay.py: `--stat robust` computes f^m = min_n d_n (I_n/I^-_n)^2 from the d2h of C_hat and the same I^- that enters the posterior, and looks up bin, ell_b and entries.
- Default paths stay bitwise unchanged (checked as for E2-11c).
- Unit check before the runs: on 1e5 chains, the robust tables of pac.py equal those of `nt2.py table_robust` exactly.

*Tables.* tau_c = 10 ms, GG law, sigma_R^2 = 2.5, N_cal = 4e6 chains, seed 12021 (the chains of pac_gg_tc10), edges from pac_edges_gg. Primary: 12 bins (every 4th edge of QB). Secondary: 7 bins (every 7th edge). Cover: J = 4 boxes along the common gain when kc > 0, J = 1 otherwise. One table set per error box. Exact-power reference tables with the same 12 and 7 bins come from the same chains (`--stat abs` with the coarse edges).

*Runs.* Each run is e2_delay.py --reduced --tau_c 10 --chains 4000 --slots 250 --seed 12401 --tap_noise_cert --stat robust, with the noise model of E2-11b/c and its own generators. Arms:
- R1-R3: eta_m in {0.005, 0.01, 0.02}, kc = 0;
- R4: eta_m = 0.01, kc = 0.02 (the E2-11c common-gain box);
- R5: R4 at the stressed SNR offsets T8R11 -20 dB, T6R11 -25 dB (validity arm with frequent losses);
- R6: R4 with the 7-bin tables;
- Ref-12 and Ref-7: no tap noise, exact powers, exact-power tables with 12 and 7 bins.

E2-4 reduced (46 bins, exact powers) and E2-11c (f~) are used as they are.

*Primary criterion (validity), as in E2-4.* In every arm, configuration and eps in {1e-2, 1e-3} with certified slots, a one-sided test of the per-chain mean of (losses - sum of certificates) on certified slots is not rejected at 5%. Also a Poisson test of the losses against the sum of certificates in each reliability bin [0, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1] over all slots, with Holm correction over all bins and arms. The box check (draws with I/I^- outside [1, Upsilon_c Upsilon]) must count 0. E2-11d supports Proposition noisytap v2 if all of these hold. Any rejection is reported with its arm, configuration and table cells.

*Secondary endpoints (descriptive, no pass/fail).* Certified fraction at eps = 1e-2 and 1e-3, with 95% chain-bootstrap intervals (2000 resamples; chains are independent), for:
- R2 and R4 against Ref-12 (price of noisy taps at equal bins);
- R2 and R4 against E2-4 reduced (the paper's 46-bin exact-power table);
- R2 and R4 against E2-11c (f~).

Also: mean certificate on certified slots; the subgroups of E2-4 (afterloss, lowbin, deepfade); per table, the minimum n per cell and the window inflation varpi_bj = P(W+)/P(W-) (from the chains).

*Negative control (to measure the power of the test, not a pass criterion).* The measured statistic read with the 46-bin exact-power table (the reading that round 1 found invalid) at a common gain within +-50% and eta_m = 0.01, stressed SNR. Report its certified fraction against the exact-power oracle and its losses on certified slots. The smoke run gives no detectable violation at 5632 slots, so no detection is promised.

*Analysis rules.* Section 3 of this preregistration applies. No change of bins, cover, levels or criteria after any E2-11d outcome is seen. If a run fails because of a code error, fix it, rerun with the same seed and record the change in the deviation log.
