#!/bin/bash
# E2-17, second GPU chain (after run_e2_17.sh setup): midpoint scintillation bounds, then the Monte Carlo of (f).
# usage: run_e2_17b.sh [smoke]
cd ~/jsac_paper1/code
R=~/jsac_paper1/results/e2
WO=~/jsac_paper1/results/wo_law_s2.5.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gg () { env -u LAW python3 e2_decomp.py "$@" --law gg; }
wo () { LAW=$WO python3 e2_decomp.py "$@" --law wo; }
if [ "$1" = smoke ]; then
  gg f --states 30 --ckpt_every 5 > $R/e2_17_f_smoke2_gg.log 2>&1
  exit
fi
gg cert --which mid --cert_batch 25 > $R/e2_17_cert_mid_gg.log 2>&1
wo cert --which mid --cert_batch 25 > $R/e2_17_cert_mid_wo.log 2>&1
gg f > $R/e2_17_f_gg.log 2>&1
wo f > $R/e2_17_f_wo.log 2>&1
echo "chain b done $(date)" >> $R/e2_17_f_wo.log
