#!/bin/bash
# E1-12 (order-dependent temporal model) after queue 4.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim ZMODEL=taylor; R=~/jsac_paper1/results
while [ ! -f $R/queue4_done.txt ]; do sleep 120; done
for tc in 2.5 10; do python3 e1_delay.py calib --tau_c $tc --chains 1000000 --B 20000 --seed 9301 --out $R/e1_calib_taylor_tc$tc > $R/e1_calib_taylor_tc$tc.log 2>&1; done
for tc in 2.5 10; do nohup python3 e1_delay.py eval --tau_c $tc --chains 4000 --slots 250 --seed 9401 --table $R/e1_calib_taylor_tc$tc.npz --out $R/e1_delay_taylor_tc$tc > $R/e1_delay_taylor_tc$tc.log 2>&1 & done
for tc in 2.5 10; do (python3 e1_alloc.py calib --tau_c $tc --chains 500 --slots 1000 --seed 9601 --table $R/e1_calib_taylor_tc$tc.npz --out $R/e1_alloc_taylor_tc$tc > $R/e1_alloc_taylor_calib_tc$tc.log 2>&1 && python3 e1_alloc.py run --tau_c $tc --chains 2000 --slots 1000 --seed 9601 --table $R/e1_calib_taylor_tc$tc.npz --out $R/e1_alloc_taylor_tc$tc > $R/e1_alloc_taylor_run_tc$tc.log 2>&1) & done
(for tc in 10 2.5; do python3 e1_oracle.py --tau_c $tc --states 1000 --nf 100000 --chunk 20000 --seed 9901 --table $R/e1_calib_taylor_tc$tc.npz --out $R/e1_oracle_taylor_tc$tc > $R/e1_oracle_taylor_tc$tc.log 2>&1; done) &
wait
echo "queue6 done $(date)" > $R/queue6_done.txt
