#!/bin/bash
# E3-1 eval, WO 10 ms, rerun alone: the first run was killed (host memory) while three evals ran together.
while pgrep -f "e3_budget.py eval" > /dev/null; do sleep 60; done
cd ~/jsac_paper1/code
R=$HOME/jsac_paper1/results
G=$(ls $R/e3/bud_wo_tc10_N*.npz | sed "s/\.npz$//")
export LAW=$R/wo_law_s2.5.json
python3 e3_budget.py eval --oracle $R/e2/e2_oracle_wo_tc10 --gen $G --pac $R/e3/pac_wo_tc10_ch40000.npz $R/e3/pac_wo_tc10_ch400000.npz $R/e2/pac_wo_tc10.npz \
  --eps 1e-3 1e-2 --k 50 --out $R/e3/eval_wo_tc10 > $R/e3/eval_wo_tc10.log 2>&1
