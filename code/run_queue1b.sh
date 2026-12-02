#!/bin/bash
# E1-2/E1-3 importance sampling after E1-1 (independent of the observation model).
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
while pgrep -f "python3 e1_mc.py" >/dev/null; do sleep 60; done
for s in 1.0 2.5; do python3 e1_is.py --s2 $s --pilot --out $R/e1_pilot_s$s.json > $R/e1_pilot_s$s.log 2>&1; python3 make_grid.py $R/e1_pilot_s$s.json $R/e1_grid_s$s.json >> $R/e1_pilot_s$s.log 2>&1; done
for s in 1.0 2.5; do python3 e1_is.py --s2 $s --grid $R/e1_grid_s$s.json --chunks 400 --cpr 40 --B 10000 --nc 400 --seed 9201 --out $R/e1_is_s$s > $R/e1_is_s$s.log 2>&1 & done
wait
