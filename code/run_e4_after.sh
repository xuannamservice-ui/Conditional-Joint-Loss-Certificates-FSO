#!/bin/bash
# waits for run_e4.sh, then writes the E4-1 summary (no new computation).
while pgrep -f run_e4.sh > /dev/null; do sleep 120; done
cd ~/jsac_paper1/code && python3 e4_1_summarize.py > ~/jsac_paper1/results/e4/e4_1_summarize.log 2>&1
date -u > ~/jsac_paper1/results/e4/E4_ALL_DONE
