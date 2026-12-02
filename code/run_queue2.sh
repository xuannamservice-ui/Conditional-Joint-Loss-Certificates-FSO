#!/bin/bash
# E1-9 after E1-1.
cd ~/jsac_paper1/code; export PHY_SIM=~/jsac_paper1/phy_sim; R=~/jsac_paper1/results
while pgrep -f "python3 e1_mc.py" >/dev/null; do sleep 60; done
python3 e1_smallball.py --s2 2.5 --chunks 10000 --B 10000 --seed 9801 --out $R/e1_smallball_s2.5 > $R/e1_smallball_s2.5.log 2>&1
