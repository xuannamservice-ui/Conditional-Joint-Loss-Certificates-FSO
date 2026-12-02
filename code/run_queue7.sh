#!/bin/bash
# Reduced-size continuation (deviation 11): E1-6 run with 500 chains after each calibration; E1-2/E1-3 IS with 150 chunks.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
for tc in 2.5 10; do (while [ ! -f $R/e1_alloc_tc${tc}_calib.json ]; do sleep 120; done
  python3 e1_alloc.py run --tau_c $tc --chains 500 --slots 1000 --seed 9601 --table $R/e1_calib_tc$tc.npz --out $R/e1_alloc_tc$tc > $R/e1_alloc_run_tc$tc.log 2>&1) & done
(while [ ! -f $R/e1_pilot_s2.5.json ]; do sleep 120; done
 python3 make_grid.py $R/e1_pilot_s2.5.json $R/e1_grid_s2.5.json >> $R/e1_pilot_s2.5.log 2>&1
 for s in 1.0 2.5; do python3 e1_is.py --s2 $s --grid $R/e1_grid_s$s.json --chunks 150 --cpr 15 --B 10000 --nc 400 --seed 9201 --out $R/e1_is_s$s > $R/e1_is_s$s.log 2>&1 & done; wait) &
wait
