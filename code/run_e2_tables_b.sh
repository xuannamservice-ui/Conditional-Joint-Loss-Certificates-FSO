#!/bin/bash
# E2-3b: PAC tables with 4e7 chains (eps = 1e-4), tau_c = 10 ms, both laws; E2-10: tables for sigma_R^2 = 1.0 (GG).
cd ~/jsac_paper1/code
R=~/jsac_paper1/results/e2
WO=~/jsac_paper1/results/wo_law_s2.5.json
(unset LAW; python3 pac.py calib --tau_c 10 --chains 40000000 --B 20000 --seed 12031 --edges $R/pac_edges_gg.npz --out $R/pac40m_gg_tc10 > $R/pac40m_gg_tc10.log 2>&1) &
(LAW=$WO python3 pac.py calib --tau_c 10 --chains 40000000 --B 20000 --seed 12031 --edges $R/pac_edges_wo.npz --out $R/pac40m_wo_tc10 > $R/pac40m_wo_tc10.log 2>&1) &
(unset LAW; python3 pac.py edges --s2 1.0 --pilot 200000 --B 20000 --seed 12013 --out $R/pac_edges_gg_s1.0 > $R/pac_edges_gg_s1.0.log 2>&1 && \
  for tc in 10 2.5; do python3 pac.py calib --s2 1.0 --tau_c $tc --chains 4000000 --B 20000 --seed 12041 --edges $R/pac_edges_gg_s1.0.npz --out $R/pac_gg_s1.0_tc$tc > $R/pac_gg_s1.0_tc$tc.log 2>&1; done) &
wait
echo "tables b done $(date)"
