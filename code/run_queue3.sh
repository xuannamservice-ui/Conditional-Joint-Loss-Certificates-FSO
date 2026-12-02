#!/bin/bash
# E1-10 after E1-1.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
while pgrep -f "python3 e1_mc.py" >/dev/null; do sleep 60; done
for tc in 10 2.5; do python3 e1_oracle.py --tau_c $tc --states 1000 --nf 100000 --chunk 20000 --seed 9901 --table $R/e1_calib_tc$tc.npz --out $R/e1_oracle_tc$tc > $R/e1_oracle_tc$tc.log 2>&1; done
