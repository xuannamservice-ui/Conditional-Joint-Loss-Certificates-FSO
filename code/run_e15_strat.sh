#!/bin/bash
# E1-5 with the stratified certificate (deviations 12, 15): export 5000 slots per setting, time the C engine without
# deadline (decisions must equal the reference) and with the 180 us deadline under the anytime rule.
cd ~/jsac_paper1/code
R=~/jsac_paper1/results
gcc -O3 -march=native -o cert_core_strat cert_core.c -lm
for tc in 10 2.5; do for eps in 0.001 0.01; do
  d=$R/rt_strat_tc${tc}_e${eps}
  STRAT=$R/e1_strat_tc$tc.npz python3 export_rt.py --table $R/e1_calib_tc$tc.npz --tau_c $tc --eps $eps --slots 5000 --seed 9501 --out $d > $d.log 2>&1
  taskset -c 30 ./cert_core_strat $d >> $d.log 2>&1
  taskset -c 30 ./cert_core_strat $d 180 >> $d.log 2>&1
done; done
echo "done $(date)"
