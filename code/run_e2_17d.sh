#!/bin/bash
# E2-17 extra diagnostic f_min (all modes of R at min_n delta_n^2(C_t)), first 500 states, rate >= 6 candidates.
# Starts after the (f) chain (run_e2_17c.sh) has finished and when > 4000 MiB GPU memory are free.
cd ~/jsac_paper1/code
R=~/jsac_paper1/results/e2
WO=~/jsac_paper1/results/wo_law_s2.5.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "chain c done" $R/e2_17_f_rest_wo.log 2>/dev/null; do sleep 30; done
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)" -gt 4000 ]; do sleep 60; done
env -u LAW python3 e2_decomp.py f --fmode min --fpass hi --states 500 --ckpt_every 10 --law gg > $R/e2_17_fmin_gg.log 2>&1
LAW=$WO python3 e2_decomp.py f --fmode min --fpass hi --states 500 --ckpt_every 10 --law wo > $R/e2_17_fmin_wo.log 2>&1
echo "chain d done $(date)" >> $R/e2_17_fmin_wo.log
