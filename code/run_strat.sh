#!/bin/bash
# Deviation 12: after the stratified tables exist, re-evaluate E1-10 (oracle), E1-4 (stratified only) and run E1-6.
cd ~/jsac_paper1/code
R=~/jsac_paper1/results
for tc in 2.5 10; do
  while ! grep -q "^done" $R/e1_strat_tc$tc.log 2>/dev/null; do sleep 60; done
done
echo "tables ready $(date)"
for tc in 10 2.5; do
  python3 e1_oracle_recert.py --tau_c $tc --table $R/e1_calib_tc$tc.npz --strat $R/e1_strat_tc$tc.npz \
    --oracle $R/e1_oracle_tc$tc.npz --out $R/e1_oracle_strat_tc$tc > $R/e1_oracle_strat_tc$tc.log 2>&1
done
echo "recert done $(date)"
for tc in 2.5 10; do
  STRAT=$R/e1_strat_tc$tc.npz STRAT_ONLY=1 nohup python3 e1_delay.py eval --tau_c $tc --chains 4000 --slots 250 --seed 9401 \
    --table $R/e1_calib_tc$tc.npz --out $R/e1_delay_strat_tc$tc > $R/e1_delay_strat_tc$tc.log 2>&1 &
  (python3 e1_alloc.py calib --tau_c $tc --chains 500 --slots 1000 --seed 9601 --table $R/e1_calib_tc$tc.npz \
     --out $R/e1_alloc_strat_tc$tc > $R/e1_alloc_strat_calib_tc$tc.log 2>&1 && \
   STRAT=$R/e1_strat_tc$tc.npz python3 e1_alloc.py run --tau_c $tc --chains 500 --slots 1000 --seed 9601 \
     --table $R/e1_calib_tc$tc.npz --out $R/e1_alloc_strat_tc$tc > $R/e1_alloc_strat_run_tc$tc.log 2>&1) &
done
wait
echo "all done $(date)"
