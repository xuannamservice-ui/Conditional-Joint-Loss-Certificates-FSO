#!/bin/bash
# E1-5 with the observable certificate (A5'): timing on one core, agreement with the Python reference.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6; R=~/jsac_paper1/results
gcc -O3 -march=native -o cert_core_obs cert_core.c -lm
for tc in 10 2.5; do for eps in 1e-3 1e-2; do
  d=$R/e15obs_tc${tc}_eps${eps}
  python3 export_rt.py --table $R/e1_calib_tc$tc.npz --tau_c $tc --eps $eps --slots 5000 --seed 9501 --out $d > $d.log 2>&1
  taskset -c 30 ./cert_core_obs $d >> $d.log 2>&1
  taskset -c 30 ./cert_core_obs $d 180 >> $d.log 2>&1
done; done
echo done > $R/e15obs_done.txt
