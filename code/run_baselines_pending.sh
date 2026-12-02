#!/bin/bash
# Baselines B1/B2 (preregistration_E2.md, deviation log item 8) on the E2-5 oracle runs that were still running when
# item 8 was written: label "confirmatory-descriptive" (baselines have no pass criterion).
#   e2_oracle_eps4_{gg,wo}_tc10 (E2-5b, eps 1e-4), e2_oracle_m5_{gg,wo}_tc2.5 (E2-5c, -5 dB, tau_c 2.5 ms)
# Not scheduled: run by hand. A run is used only when its log's last line is the 'timing {...}' line of e2_oracle.py
# and its json is not older than its npz (e2_baselines.py checks this again and refuses otherwise). Nothing is read
# from an unfinished run. Writes <prefix>_baselines.json next to the npz; an existing _baselines.json is never
# overwritten (the run is skipped). CPU only, numpy (+ torch on the CPU for the observation regeneration).
set -u
cd ~/jsac_paper1/code || exit 1
R=~/jsac_paper1/results/e2
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$R/e2_baselines_confirmatory_$STAMP.log
PENDING="e2_oracle_eps4_gg_tc10 e2_oracle_eps4_wo_tc10 e2_oracle_m5_gg_tc2.5 e2_oracle_m5_wo_tc2.5"

echo "B1/B2 confirmatory-descriptive $STAMP" | tee "$LOG"
for f in $PENDING; do
  p=$R/$f
  if [ -e "$p"_baselines.json ]; then echo "already done (not overwritten): $f" | tee -a "$LOG"; continue; fi
  last=$(grep -v '^[[:space:]]*$' "$p.log" 2>/dev/null | tail -n 1 | cut -c1-8)
  if [ "$last" = "timing {" ] && [ -f "$p.npz" ] && [ -f "$p.json" ] && [ ! "$p.json" -ot "$p.npz" ]; then
    nice -n 10 python3 e2_baselines.py --label confirmatory-descriptive "$p" 2>&1 | tee -a "$LOG"
  else
    echo "NOT FINISHED (skipped, not read): $f" | tee -a "$LOG"
  fi
done
echo "done; log: $LOG"
