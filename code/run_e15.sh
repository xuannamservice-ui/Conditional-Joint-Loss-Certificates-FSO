#!/bin/bash
# E1-5: real-time engine timing (one core) and decision agreement with the Python reference.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8; R=~/jsac_paper1/results
gcc -O3 -march=native -Wall -o cert_core cert_core.c -lm
core=30
for tc in 10 2.5; do for eps in 1e-3 1e-2; do
  d=$R/e15_tc${tc}_eps${eps}
  python3 export_rt.py --table $R/e1_calib_tc$tc.npz --tau_c $tc --eps $eps --slots 20000 --seed 9501 --out $d > $d.log 2>&1
  taskset -c $core ./cert_core $d >> $d.log 2>&1
done; done
echo done > $R/e15_done.txt
