#!/bin/bash
# Runs after E1-1: E1-2/E1-3 importance sampling, E1-4 evaluation, E1-6/E1-7 allocation. Logs in ../results.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
while pgrep -f "python3 e1_mc.py" >/dev/null; do sleep 60; done
for s in 1.0 2.5; do python3 e1_is.py --s2 $s --pilot --out $R/e1_pilot_s$s.json > $R/e1_pilot_s$s.log 2>&1; python3 make_grid.py $R/e1_pilot_s$s.json $R/e1_grid_s$s.json >> $R/e1_pilot_s$s.log 2>&1; done
for s in 1.0 2.5; do nohup python3 e1_is.py --s2 $s --grid $R/e1_grid_s$s.json --chunks 400 --cpr 40 --B 10000 --nc 400 --seed 9201 --out $R/e1_is_s$s > $R/e1_is_s$s.log 2>&1 & done
for tc in 2.5 10; do nohup python3 e1_delay.py eval --tau_c $tc --chains 4000 --slots 250 --seed 9401 --table $R/e1_calib_tc$tc.npz --out $R/e1_delay_tc$tc > $R/e1_delay_tc$tc.log 2>&1 & done
for tc in 2.5 10; do (python3 e1_alloc.py calib --tau_c $tc --chains 500 --slots 1000 --seed 9601 --table $R/e1_calib_tc$tc.npz --out $R/e1_alloc_tc$tc > $R/e1_alloc_calib_tc$tc.log 2>&1 && python3 e1_alloc.py run --tau_c $tc --chains 2000 --slots 1000 --seed 9601 --table $R/e1_calib_tc$tc.npz --out $R/e1_alloc_tc$tc > $R/e1_alloc_run_tc$tc.log 2>&1) & done
wait
echo "queue done $(date)" > $R/queue_done.txt
