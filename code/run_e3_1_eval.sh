#!/bin/bash
# E3-1 eval (preregistration_E3.md): B1/B2 on each budget-matched gen file + certificate with 4e4/4e5/4e6-chain tables.
cd ~/jsac_paper1/code
R=$HOME/jsac_paper1/results
ev() { # tag oracle genprefix pacprefix e2pac law
  G=$(ls $R/e3/$3_N*.npz | sed "s/\.npz$//")
  if [ "$6" = gg ]; then unset LAW; else export LAW=$R/wo_law_s2.5.json; fi
  python3 e3_budget.py eval --oracle $R/e2/$2 --gen $G --pac $R/e3/$4_ch40000.npz $R/e3/$4_ch400000.npz $R/e2/$5.npz \
    --eps 1e-3 1e-2 --k 50 --out $R/e3/eval_$1 > $R/e3/eval_$1.log 2>&1
}
ev wo_tc10 e2_oracle_wo_tc10 bud_wo_tc10 pac_wo_tc10 pac_wo_tc10 wo &
ev m5_wo_tc2.5 e2_oracle_m5_wo_tc2.5 bud_m5_wo_tc2.5 pac_wo_tc2.5 pac_wo_tc2.5 wo &
ev m5_gg_tc2.5 e2_oracle_m5_gg_tc2.5 bud_m5_gg_tc2.5 pac_gg_tc2.5 pac_gg_tc2.5 gg &
wait
