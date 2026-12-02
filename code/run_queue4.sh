#!/bin/bash
# After E1-1: E1-4 (observable, genie, plug-in), E1-6/E1-7 (observable certificate), E1-10 (oracle vs observable).
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
while pgrep -f "python3 e1_mc.py" >/dev/null; do sleep 60; done
for tc in 2.5 10; do nohup python3 e1_delay.py eval --tau_c $tc --chains 4000 --slots 250 --seed 9401 --table $R/e1_calib_tc$tc.npz --out $R/e1_delay_tc$tc > $R/e1_delay_tc$tc.log 2>&1 & done
for tc in 2.5 10; do (python3 e1_alloc.py calib --tau_c $tc --chains 500 --slots 1000 --seed 9601 --table $R/e1_calib_tc$tc.npz --out $R/e1_alloc_tc$tc > $R/e1_alloc_calib_tc$tc.log 2>&1 && python3 e1_alloc.py run --tau_c $tc --chains 2000 --slots 1000 --seed 9601 --table $R/e1_calib_tc$tc.npz --out $R/e1_alloc_tc$tc > $R/e1_alloc_run_tc$tc.log 2>&1) & done
(for tc in 10 2.5; do python3 e1_oracle.py --tau_c $tc --states 1000 --nf 100000 --chunk 20000 --seed 9901 --table $R/e1_calib_tc$tc.npz --out $R/e1_oracle_tc$tc > $R/e1_oracle_tc$tc.log 2>&1; done) &
wait
echo "queue4 done $(date)" > $R/queue4_done.txt
