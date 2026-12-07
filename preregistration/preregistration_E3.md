# Preregistration E3 (written 2026-12-05, before any E3 evaluation result was seen)

Purpose: answer the external review of version -8 (guarantee after selection; data budget of the baselines;
joint operating point; NACK in closed loop; decision boundary under wave optics). Code: e3_joint.py, e3_budget.py,
export_rt.py --from_oracle + e3_oppoint.py, e3_alloc.py, e3_ffboundary.py. Smoke runs (prefix smoke_) are not results.

What was seen before this file: the E2-5 selection counts per (M,R) pair (used to choose the pair sets of E3-5);
the smoke outputs (2e5-chain joint table: certifies nothing at 1e-3; 2,000-state budget smoke). Nothing else of E3.

## E3-5 Selection-closed allocator (joint geometry statistic)
- Tables: pairs M8 (-1,+1) on the 46 bins and M6 (-1,+1) on 23 bins (every 2nd edge), 2e8 Model-B chains per
  (law, tau_c), tau = 1, sigma_e = 0.01, zeta = 0.05 over all cells of the tables read; seeds 13511-13514.
- Allocator: the 6 candidates of these two pairs (3 power levels each), order of Q P - V R at Q = 0, fallback as E2.
- Theorem claimed: on the calibration event, P(loss of u_t | Gamma_t, I_{t-1}) <= eps on every certified slot
  (Lemma S8 with a statistic common to all candidates). This is a proof, not a test.
- Evaluation (exploratory on the E2-5 files, because the pair choice used their selection counts): violating states,
  streams, rejection, pair-level exceedances, against the deployed 66-candidate allocator and against the same
  restriction with own-pair certificates.
- Confirmatory: fresh oracle files WO tau_c 10 and 2.5 ms, 0 dB, 2,000 states, seeds 13801 and 13802, n_f = 1e5.
  Criterion C5: violating states of the joint allocator at eps = 1e-3 with one-sided 95% CP limit <= 1e-3... (as
  E2-5: limit at most 0.5% of the states); reported quantities: streams, rejection, gap to the 66-candidate allocator.

## E3-1 Budget-matched baselines
- Settings: WO and GG at 2.5 ms, -5 dB; WO at 10 ms, 0 dB (test states: the 2,000 main states of the E2-5 files).
- Model-free calibration sets (N_st states x n_c continuations): total 4e6: (2e3, 2e3), (2e4, 200), (2e5, 20),
  (2e6, 2); total 4e7: (2e4, 2e3), (2e5, 200), (2e6, 20); the E2 file itself is (2e3, 2e4). B1 and B2 exactly as
  e2_baselines (B2 with an exact k-d tree), k = 50.
- Certificate with tables of 4e4, 4e5 chains (new) and 4e6 (E2), same edges.
- Reported (descriptive, no pass/fail): per budget point, streams, rejected fraction, violating states (one-sided
  exact binomial p < 0.01 against eps) at eps = 1e-3 (and 1e-2), in all states and in the E2-15 strata.

## E3-2 Joint operating point
- States: the 2,000 main states of each of the 8 E2-5 files of Table II, Q = 0, eps 1e-2 and 1e-3.
- Engine: cert_core on one core, no deadline and 180 us; decisions scored with the stored oracle counts.
- Reported: streams, goodput, fallback fraction, deadline-stopped fraction, fraction of decisions > 1 ms, 99% wall
  time, loss probability averaged over all slots (fallback included), violating states.
- Criterion C2: violating states of the 180-us run within the E2-5 limit (CP95 of the fraction <= 0.5%).

## E3-3 NACK fallback in closed loop
- e3_alloc.py: 500 chains x 600 slots, GG 2.5 ms tau = 2 and 5 (seeds 13702, 13701), WO 2.5 ms tau = 5 (13703),
  0 dB, all 66 candidates, policies ours and ours_nack (V = 10, Pbar = 0.75), eps 1e-2 and 1e-3.
- Criterion C3 (primary): per-chain test of E2-6 (D = losses - claims on certified slots, one-sided z at 5%) not
  rejected for ours_nack; secondary: in the 'post' group of ours_nack, losses against summed certificates, exact
  one-sided Poisson-binomial bound approximated by Poisson with the summed certificate as mean, p >= 0.01.
- Descriptive: the 'nackable' group of ours (losses vs claims), fallback fraction caused by NACK, streams.

## E3-4 Decision boundary under wave optics
- Data: E2-9 frozen-flow pairs (200,000 per tau_c), certificates and losses as stored.
- Cells: certificate bins [eps/10, eps/3), [eps/3, eps], (eps, 3 eps]; groups all, lowest 10% summed pilot power,
  lowest 10% geometry statistic; eps 1e-2 and 1e-3; both laws, both tau_c, all stored configurations.
- Criterion C4: no certified cell (first two bins) with exact one-sided Poisson-binomial p < 0.01 after a Holm
  correction over the certified cells with at least one expected loss; the (eps, 3 eps] bin is descriptive.

## Execution notes (07/12/2026)
- E3-1 eval: the three settings were launched together (run_e3_1_eval.sh). The WO 10-ms process was killed by the host after 13 minutes, before writing any output, most likely for lack of host memory. It is rerun alone, unchanged, after the other two finish (run_e3_1_eval_wo10.sh).
- E3-3: run as preregistered (seeds 13701-13703, 500 x 600 slots); no deviation.
- E3-1 eval finished for all three settings (eval_wo_tc10, eval_m5_wo_tc2.5, eval_m5_gg_tc2.5); reported in the paper (Section VI-B) and in Table S-budget of the Supplementary Material.
- E3-5: tables, exploratory runs on the eight E2-5 files and the confirmatory fresh runs (seeds 13801, 13802) finished; criterion C5 met (0 violating states at eps = 1e-3 in both fresh files, CP95 limit 1.5e-3 <= 0.5%).
- Timing (checked 07/12/2026 against the server queue log, UTC): this file is time-stamped 2026-12-05 05:24 UTC. The E3 jobs launched before that minute: joint2_wo_tc10 (05:15), joint2_wo_tc2.5 (05:18), nack_gg_tc2.5_tau5 (05:21), nack_gg_tc2.5_tau2 and nack_wo_tc2.5_tau5 (05:22), joint2_gg_tc10 (05:23); joint2_gg_tc2.5 at 05:24. The first E3 output file was written at 06:46 UTC (bud_wo_tc10_N2000_c2000), the joint tables at about 10:28 UTC. Reported in the Supplementary Material, Section S-VI.
