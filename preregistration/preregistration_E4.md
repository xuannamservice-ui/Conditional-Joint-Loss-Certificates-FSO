# Preregistration E4 (written 2026-12-07 13:38 UTC, before any E4 run; smoke runs excepted)

Purpose: answer two questions of the external reviews of version -15/-16 within 1-2 days of computation:
(E4-1) can a richer geometry statistic narrow the price of certification at 2.5 ms; (E4-2) does the diversity law
hold with a pointing error common to all modes. Code: e4_joint2d.py (copy of e3_joint.py with an auxiliary
coordinate), subset_loss.py with XI2 (unset: bitwise the E2-12 model). Smoke runs (prefix smoke_e4_) are not results.

What was seen before this file: all E1-E3 results; nothing of E4.

## E4-1 Two-dimensional geometry statistic (selection-closed, one pair)
- Statistic: for the pair M8 (-1,+1), Gamma = (b_min, b_max), b_min the bin of min_n delta_n^2(C_hat) on the 46 bins
  of the paper, b_max the bin of max_n delta_n^2(C_hat) on 23 bins (every second edge of the same edges);
  1,058 joint cells, 17 levels, N_cells = 17,986, zeta = 0.05. The threshold ell is the lower edge of b_min, as in E3-5.
- Tables: 2e8 Model-B chains each (tau = 1, sigma_e = 0.01, B = 20,000), WO and GG-port at tau_c = 10 and 2.5 ms,
  seeds 14101 (WO 10), 14102 (WO 2.5), 14103 (GG 10), 14104 (GG 2.5); edges pac_edges_{wo,gg}.npz.
- Allocator: the 3 candidates of this pair (3 power levels), order Q P - V R at Q = 0, fallback as E2; compared with
  the same 3 candidates on their own (one-dimensional) statistic and with the 66-candidate allocator.
- Theorem claimed: Proposition 4 of the paper with Gamma = (b_min, b_max) (it determines S^u = b_min of every
  candidate). This is a proof, not a test.
- Exploratory: the eight E2-5 files (main 2,000 states). Confirmatory: fresh WO oracle files, 0 dB, 2,000 states,
  n_f = 1e5, tau_c = 10 ms (seed 14201, calibration seed 14251) and 2.5 ms (14202, 14252), tables pac_wo_tc*.npz.
- Criterion C6: on each fresh file, the one-sided 95% Clopper-Pearson limit of the violating fraction of the
  two-dimensional allocator at eps = 1e-3 is at most 0.5%. Descriptive (no pass/fail, reported whatever the sign):
  streams and rejected fraction at eps = 1e-2 and 1e-3 against the one-dimensional restriction and the 66-candidate
  allocator; significant (state, candidate) exceedances.

## E4-2 Diversity law with a common pointing error
- Model: H = exp(-2 r^2 / w_eq^2) with Rayleigh r (jitter sigma_s), normalized to H <= 1, P(H < h) = h^xi2,
  xi2 = w_eq^2 / (4 sigma_s^2); H multiplies the common fade X of every mode. Lateral misalignment does not change
  the coupling matrix in this model (no misalignment-induced crosstalk); this is stated as a limitation.
- Claim to test: the MMSE joint-loss order of a configuration is 1/2 min{alpha, xi2, N_r - M + 1} (Theorem 2 with X
  replaced by X H, whose lower tail has exponent min{alpha, xi2} when alpha != xi2).
- Runs: subset_loss.py, WO law (alpha = 36.07), N = 2e4, R = 10, p_min = 1e-13, sets (-1,+1) for T8R11 and T6R11,
  xi2 in {1, 2, 3, 8}, seeds 14301 (xi2 = 1), 14302 (2), 14303 (3), 14308 (8).
- Criterion C7, per (configuration, xi2): the mean-curve slope at the smallest resolved probability (jackknife SE, as
  E2-12 after deviation 11) lies within 2 SE of 1/2 min{xi2, N_r - M + 1}, or falls monotonically toward it over the
  last three levels. Every case is reported; a failure is reported as a failure.

## Reporting
- Results go to the paper only through the criteria above; deviations are logged below with their time (UTC).

## Deviations and notes
- 2026-12-07 13:38 UTC (server clock): copy of this file written to the server (~/jsac_paper1/preregistration_E4.md). Smoke runs smoke_e4_ss (XI2 = 2, N = 2,000, R = 2), smoke_e4_joint (4e5 chains) and smoke_e4_eval checked that the code runs; they are not results.
- 2026-12-07 13:39 UTC: run_e4.sh launched all runs as specified above (tables, fresh oracle files and E4-2 in parallel, then the evaluations).
- 2026-12-07 ~14:00 UTC: E4-2 finished (e4_2_xi{1,2,3,8}); analysis e4_2_slopes.py -> e4_2_analysis.json. Criterion C7 passes in 5 of 8 cases and fails in 3: xi2 = 2 T6R11 (slope 1.043 +- 0.016, z = +2.68, rising away from 1.00 over the last three levels), xi2 = 2 T8R11 (0.974 +- 0.012, z = -2.05, flat), xi2 = 3 T8R11 (1.538 +- 0.015, z = +2.59, flat). All eight slopes lie within 4.3% of 1/2 min{xi2, N_r - M + 1}. Reported as is.

## E4-3 Real-time engine on a dedicated machine (added 2026-12-07 14:56 UTC, before any E4-3 run)
- Purpose: the E2-7 and E3-2 timings ran on a shared server (isolated slots up to 0.30 s through preemption). E4-3
  repeats the E2-7 timing on a dedicated virtual machine (sim-q1, Proxmox VM 120, no other user jobs) with a
  different CPU, and checks that the decisions do not depend on the machine.
- Inputs: the eight E2-7 export directories {wo, gg} x {tau_c 10, 2.5 ms} x {eps 1e-2 (e2), 1e-3 (e3)}, 5,000 slots
  each, 66 candidates, copied unchanged (the old run files removed); cert_core.c unchanged, built with the documented
  flags (gcc -O3 -march=native -frounding-math -fno-fast-math -ffp-contract=off -fopenmp).
- Runs: per directory, NTHREADS = 1 and 4, without deadline and with BUDGET_US = 180 (run_s_nodl, run_s_dl180,
  run_t4_nodl, run_t4_dl180), one directory at a time, nothing else running on the VM; machine description (CPU model,
  vCPUs, kernel, load average before and after) recorded. Summary with export_rt.py summarize, unchanged.
- Criterion C8a (correctness): every decision without deadline equals the reference decision (0 mismatches in all
  eight directories, both thread counts).
- Criterion C8b (timing): with the 180-us deadline on one core, the 99% quantile of the wall time is at most 200 us
  and no decision exceeds 1 ms, in every directory. Four threads, medians and maxima: descriptive.
- A virtual machine is not an embedded platform; the paper will say so. The Jetson TX2 measurement, if done, is a
  separate item (E4-4) to be registered before it runs.
- 2026-12-07 17:13 UTC: run_e4.sh finished (E4 done); e4_1_summarize.py wrote e4_1_summary.{json,txt}. Criterion C6 met on both fresh files (0 violating states at eps = 1e-3). Descriptive: the two-dimensional statistic never lowers the rate of the T8R11 pair and raises it in 19 of 20 (file, target) rows; at eps = 1e-3 and 2.5 ms by 0.38 to 0.65 streams (fresh WO: 3.439 against 2.833), at 10 ms by 0.02 to 0.11; the pair alone stays below the 66-candidate allocator (fresh WO 2.5 ms: 5.625). Read and entered into the paper on 2026-12-12.
- E4-3 (registered 14:56 UTC) had not run by 2026-12-12: no access to the dedicated machine yet. Stated as such in the Supplementary Material.
