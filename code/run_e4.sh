#!/bin/bash
# E4 round (preregistration_E4.md, written 2026-12-07 13:38 UTC).
cd ~/jsac_paper1/code
R=$HOME/jsac_paper1/results; E=$R/e4; WO=$R/wo_law_s2.5.json
tab() { # law tc seed
  if [ $1 = gg ]; then unset LAW; else export LAW=$WO; fi
  python3 e4_joint2d.py calib --tau_c $2 --chains 200000000 --B 20000 --seed $3 --pairs "M8:-1,1:1;M8:-1,1:2:max" \
    --edges $R/e2/pac_edges_$1.npz --out $E/j2d_$1_tc$2 > $E/j2d_$1_tc$2.log 2>&1
}
orc() { # tc seed calibseed
  LAW=$WO python3 e2_oracle.py --tau_c $1 --pac $R/e2/pac_wo_tc$1.npz --states 2000 --seed $2 --calib_seed $3 \
    --conformal_calib 0 --out $E/oracle4_wo_tc$1 > $E/oracle4_wo_tc$1.log 2>&1
}
ss() { # xi2 seed
  XI2=$1 LAW=$WO python3 subset_loss.py --cfgs T8R11 T6R11 --sets "(-1,+1)" --N 20000 --R 10 --p_min 1e-13 \
    --seed $2 --out $E/e4_2_xi$1 > $E/e4_2_xi$1.log 2>&1
}
tab wo 10 14101 & tab wo 2.5 14102 & tab gg 10 14103 & tab gg 2.5 14104 &
orc 10 14201 14251 & orc 2.5 14202 14252 &
ss 1 14301 & ss 2 14302 & ss 3 14303 & ss 8 14308 &
wait
ev() { # law tc oraclepath tag
  if [ $1 = gg ]; then unset LAW; else export LAW=$WO; fi
  python3 e4_joint2d.py eval --oracle $3 --table $E/j2d_$1_tc$2.npz --out $E/e4_1_$4 > $E/e4_1_$4.log 2>&1
}
for law in wo gg; do for tc in 10 2.5; do
  ev $law $tc $R/e2/e2_oracle_${law}_tc$tc ${law}_tc$tc &
  ev $law $tc $R/e2/e2_oracle_m5_${law}_tc$tc m5_${law}_tc$tc &
  wait
done; done
ev wo 10 $E/oracle4_wo_tc10 fresh_wo_tc10 & ev wo 2.5 $E/oracle4_wo_tc2.5 fresh_wo_tc2.5 & wait
echo E4 done
