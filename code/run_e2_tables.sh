#!/bin/bash
# E2-3: PAC tables (spec D3) for both scintillation laws and both coherence times; bin edges from an independent pilot.
cd ~/jsac_paper1/code
R=~/jsac_paper1/results/e2
mkdir -p $R
WO=~/jsac_paper1/results/wo_law_s2.5.json
run_law () {   # $1 = law tag, $2 = LAW value ("" for gg), $3 = pilot seed
  if [ -n "$2" ]; then export LAW=$2; else unset LAW; fi
  python3 pac.py edges --pilot 200000 --B 20000 --seed $3 --out $R/pac_edges_$1 > $R/pac_edges_$1.log 2>&1
  for tc in 10 2.5; do
    python3 pac.py calib --tau_c $tc --chains 4000000 --B 20000 --seed 12021 --edges $R/pac_edges_$1.npz \
      --out $R/pac_$1_tc$tc > $R/pac_$1_tc$tc.log 2>&1 &
  done
  wait
}
run_law gg "" 12011 &
run_law wo $WO 12012 &
wait
echo "tables done $(date)"
