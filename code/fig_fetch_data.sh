#!/bin/sh
# Copy the (small) result files the figure scripts read from the server into the local cache $FIGDATA (read-only on
# the server; uses the existing SSH master through r.sh, never logs in). Missing optional files (runs still going:
# E2-12d deep run, E2-14 analysis, E2-7 timing, E2-8) are skipped with a warning; rerun this and run_figs.sh later.
# Usage: FIGDATA=<cache dir> R=<path to r.sh> sh fig_fetch_data.sh
set -e
: "${FIGDATA:?set FIGDATA}"; : "${R:?set R to r.sh}"
mkdir -p "$FIGDATA"
perl -e 'alarm 600; exec @ARGV' "$R" 'cd ~/jsac_paper1/results; tar czf - --ignore-failed-read \
  e2/e2_12_gg_summary.json e2/e2_12_wo_summary.json e2/e2_12_gg.npz e2/e2_12_wo.npz \
  e2/e2_12_deep_gg_T8R11_summary.json e2/e2_12_deep_gg_T8R11.npz \
  e2/e2_subset_s2.5.log e2/e2_13_bounds.json e2/e2_1_gg.json e2/e2_1_wo.json \
  e2/digest/sum_e2_5.json e2/digest/sum_e2_6.json e2/digest/reliab_E2-4.json \
  e2/digest/an_E2-11.json e2/digest/an_E2-11b.json e2/digest/an_E2-11c.json e2/digest/an_E2-11d.json \
  e2/digest/an_E2-14.json e2/digest/e2_9_recheck.json \
  e2/e2_oracle_*_baselines.json e2/e2_oracle_*_condrel.json e2/e2_17_decomp_gg.json e2/e2_17_decomp_wo.json \
   e2/ff/e2_ff_*.json \
  e2/e2_7_timing.json 2>/dev/null' | tar xzf - -C "$FIGDATA"
echo "cache: $FIGDATA"; find "$FIGDATA" -type f | wc -l
