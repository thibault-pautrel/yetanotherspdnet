#!/bin/bash
# One run on a worker node: run.sh DIR DATASET STUDY RESULT_FILE
source "$1/env.sh"
cd "$MBN_CODE"
echo "$4  $(hostname)  $(date -Is)"
if [ "$MBN_DEVICE" = cuda ] && ! python -c 'import torch; torch.ones(1, device="cuda") + 1'; then
    echo "no usable GPU"; sleep 600; exit 0  # the machine must not take all the runs of the queue
fi
python study.py one "$3" --dataset "$2" --out "$1" --path "$4"
echo "exit code $?  $(date -Is)"
# always 0: DAGMan removes the other runs at the first failure. A run without result file is done again.
exit 0
