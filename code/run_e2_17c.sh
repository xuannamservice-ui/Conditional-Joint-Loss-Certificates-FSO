#!/bin/bash
# E2-17, GPU chain for the Monte Carlo of (f) (the midpoint bounds run on CPU in parallel).
# Pass "hi" (rate >= 6 candidates, every state) for both laws, then pass "rest" where needed.
cd ~/jsac_paper1/code
R=~/jsac_paper1/results/e2
WO=~/jsac_paper1/results/wo_law_s2.5.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for p in hi rest; do
  env -u LAW python3 e2_decomp.py f --fpass $p --law gg "$@" > $R/e2_17_f_${p}_gg.log 2>&1
  LAW=$WO python3 e2_decomp.py f --fpass $p --law wo "$@" > $R/e2_17_f_${p}_wo.log 2>&1
done
echo "chain c done $(date)" >> $R/e2_17_f_rest_wo.log
