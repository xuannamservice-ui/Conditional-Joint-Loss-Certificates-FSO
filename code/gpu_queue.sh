#!/bin/bash
# Launch queued GPU jobs (one command per line in $Q) whenever free GPU memory exceeds the threshold in $NEEDF (MiB),
# re-read every loop so it can be tuned without a restart.
Q=${1:-$HOME/jsac_paper1/results/e2/gpu_queue.txt}; NEEDF=${2:-$HOME/jsac_paper1/results/e2/gpu_queue_need.txt}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/jsac_paper1/code
while true; do
  line=$(head -n 1 "$Q" 2>/dev/null)
  if [ -z "$line" ]; then sleep 60; continue; fi
  NEED=$(cat "$NEEDF" 2>/dev/null || echo 4500)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
  if [ "$free" -gt "$NEED" ]; then
    sed -i '1d' "$Q"
    echo "$(date -u +%H:%M) launch (free $free MiB, need $NEED): $line"
    (cd ~/jsac_paper1/code && bash -c "$line") < /dev/null > /dev/null 2>&1 &
    # wait for the new job to reach its memory peak; short wait while memory is plentiful
    if [ "$free" -gt $((4 * NEED)) ]; then sleep 50; else sleep 180; fi
  else
    sleep 45
  fi
done
