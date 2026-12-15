#!/bin/bash
# PRE and POST scripts of the DAG, on the submit machine: dag_step.sh pre|post DIR STUDY ARGUMENTS...
# pre: writes the runs of the next stage (99, nothing to do: the node is skipped).
# post: 0 at the end of the study, 1 to do the next stage (DAGMan retries the node), 2 to stop because no run of the
# stage gave a result (see DIR/logs).
step=$1 dir=$2 study=$3; shift 3
source "$dir/env.sh"
cd "$MBN_CODE" || exit 1
if [ "$step" = post ]; then cp "$dir/runs.txt" "$dir/previous.txt"; fi
python study.py list "$study" --out "$dir" "$@" >> "$dir/stages.log" 2>&1 || exit 1
if [ "$step" = pre ]; then [ -s "$dir/runs.txt" ] || exit 99; exit 0; fi
[ -s "$dir/runs.txt" ] || exit 0
if cmp -s "$dir/runs.txt" "$dir/previous.txt"; then echo "no progress, see $dir/logs" >> "$dir/stages.log"; exit 2; fi
exit 1
