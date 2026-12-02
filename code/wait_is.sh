#!/bin/bash
# restart IS s2.5 (resume) when at least 9 GB GPU memory is free
cd ~/jsac_paper1/code
while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
  if [ "$f" -gt 9000 ]; then break; fi
  sleep 60
done
echo "start $(date) free $f"
python3 e1_is.py --s2 2.5 --grid $HOME/jsac_paper1/results/e1_grid_s2.5.json --chunks 150 --cpr 15 --B 10000 --nc 400 --seed 9201 --out $HOME/jsac_paper1/results/e1_is_s2.5 --resume > $HOME/jsac_paper1/results/e1_is_s2.5.log 2>&1
