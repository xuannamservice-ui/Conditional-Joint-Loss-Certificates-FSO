#!/bin/bash
# E2-17 (preregistration_E2.md 4b): decomposition of the PAC conservatism at tau_c = 2.5 ms. One GPU process at a time.
# usage: run_e2_17.sh setup | f
cd ~/jsac_paper1/code
R=~/jsac_paper1/results/e2
WO=~/jsac_paper1/results/wo_law_s2.5.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gg () { env -u LAW python3 e2_decomp.py "$@" --law gg; }
wo () { LAW=$WO python3 e2_decomp.py "$@" --law wo; }
case "$1" in
  setup)
    gg pilot > $R/e2_17_pilot_gg.log 2>&1
    wo pilot > $R/e2_17_pilot_wo.log 2>&1
    gg f --states 50 > $R/e2_17_f_smoke_gg.log 2>&1
    gg calib > $R/e2_17_calib_gg.log 2>&1
    wo calib > $R/e2_17_calib_wo.log 2>&1
    echo "setup done $(date)" >> $R/e2_17_calib_wo.log ;;
  f)
    gg f > $R/e2_17_f_gg.log 2>&1
    wo f > $R/e2_17_f_wo.log 2>&1 ;;
esac
