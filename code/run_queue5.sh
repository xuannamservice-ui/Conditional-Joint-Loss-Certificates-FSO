#!/bin/bash
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
while pgrep -f "python3 e1_mc.py" >/dev/null; do sleep 60; done
for s in 2.5 1.0; do python3 e1_asym.py --s2 $s --chunks 200 --B 5000 --D 10 --seed 9951 --out $R/e1_asym_s$s > $R/e1_asym_s$s.log 2>&1; done
