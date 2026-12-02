#!/bin/bash
# Confirmatory E2-15 / E2-16 analyses (preregistration_E2.md, section 4b) on the runs that were not seen when 4b was
# written. Not scheduled: run by hand once the runs below have finished. CPU only, numpy/scipy; reads finished result
# files and writes <prefix>_condrel.json / <out>_run_afterloss.json next to them; never touches a running job.
#   E2-15: e2_oracle_m5_{gg,wo}_tc2.5 (E2-5c, -5 dB, tau_c 2.5 ms), e2_oracle_eps4_{gg,wo}_tc10 (E2-5b, eps 1e-4),
#          e2_oracle_s1_gg_tc{10,2.5} (E2-10, sigma_R^2 = 1.0)
#   E2-16: every results/e2/e2_6_*_run.npz (E2-6, including the monitor run)
# A run counts as finished when its json exists (e2_oracle and e2_alloc write the json after the npz).
# The six oracle files seen before 4b (gg/wo tc10/tc2.5 at 0 dB, m5 gg/wo tc10) are analysed as 'exploratory'
# elsewhere (results/e2/e2_condrel_exploratory.log) and are refused here.
set -u
cd ~/jsac_paper1/code || exit 1
R=~/jsac_paper1/results/e2
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG15=$R/e2_condrel_confirmatory_$STAMP.log
LOG16=$R/e2_afterloss_confirmatory_$STAMP.log

ORACLE="e2_oracle_m5_gg_tc2.5 e2_oracle_m5_wo_tc2.5 e2_oracle_eps4_gg_tc10 e2_oracle_eps4_wo_tc10 \
e2_oracle_s1_gg_tc10 e2_oracle_s1_gg_tc2.5"
SEEN="e2_oracle_gg_tc10 e2_oracle_gg_tc2.5 e2_oracle_wo_tc10 e2_oracle_wo_tc2.5 e2_oracle_m5_gg_tc10 e2_oracle_m5_wo_tc10"
E26="e2_6_gg_tc10_o0 e2_6_gg_tc2.5_o0 e2_6_wo_tc10_o0 e2_6_wo_tc2.5_o0 e2_6_wo_tc10_m5 e2_6_wo_tc2.5_m5 \
e2_6_gg_tc2.5_monitor"

echo "E2-15 confirmatory $STAMP" | tee "$LOG15"
todo=()
for f in $ORACLE; do
  case " $SEEN " in *" $f "*) echo "refused (seen before 4b): $f" | tee -a "$LOG15"; continue;; esac
  if [ -f "$R/$f.npz" ] && [ -f "$R/$f.json" ] && [ ! "$R/$f.json" -ot "$R/$f.npz" ]; then
    todo+=("$R/$f")
  else
    echo "NOT FINISHED (skipped): $f" | tee -a "$LOG15"
  fi
done
if [ ${#todo[@]} -gt 0 ]; then
  nice -n 10 python3 e2_condrel.py --label confirmatory "${todo[@]}" 2>&1 | tee -a "$LOG15"
fi

echo "E2-16 confirmatory $STAMP" | tee "$LOG16"
for f in $E26; do
  [ -f "$R/${f}_run.npz" ] && [ -f "$R/${f}_run.json" ] || echo "NOT FINISHED (expected): $f" | tee -a "$LOG16"
done
todo=()
for npz in "$R"/e2_6_*_run.npz; do
  [ -e "$npz" ] || continue
  js="${npz%.npz}.json"
  if [ -f "$js" ] && [ ! "$js" -ot "$npz" ]; then todo+=("$npz"); else echo "NOT FINISHED (skipped): $npz" | tee -a "$LOG16"; fi
done
if [ ${#todo[@]} -gt 0 ]; then
  nice -n 10 python3 e2_afterloss.py --label confirmatory "${todo[@]}" 2>&1 | tee -a "$LOG16"
fi
echo "done; logs: $LOG15 $LOG16"
