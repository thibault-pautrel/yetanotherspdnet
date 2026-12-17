#!/bin/bash
# Submit a study of a data set: one DAG does its stages one after the other, until the final runs.
#
#   bash condor/submit.sh STUDY DATASET [--gpu [TYPE]] [--flash] [--memory 6GB] [--retries 30] [--dry-run] [options of study.py]
#
#   bash condor/submit.sh main BNCI2014_001
#   bash condor/submit.sh main BNCI2014_001 --arms MEAN-AI SQRT-AI --scopes subject
#
# --gpu: on an a100 by default. The current PyTorch does not run on the oldest GPUs (K80, V100, P6000).
# --flash: the runs start at once, 1 hour and 2 GB at most.
# MBN_STEPS=50 shortens every run, for a trial (in another $MBN_RESULTS).
# Submitting again is safe once the previous DAG has ended: the runs already done are kept.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
study=$1 dataset=$2; shift 2
memory=6GB retries=30 dry= gpu= flash= gpu_type=a100 options=(--dataset "$dataset")
while [ $# -gt 0 ]; do
    case $1 in
        --gpu)     gpu=1; shift; if [ $# -gt 0 ] && [[ $1 != --* ]]; then gpu_type=$1; shift; fi ;;
        --flash)   flash=1 memory=2GB; shift ;;
        --memory)  memory=$2; shift 2 ;;
        --retries) retries=$2; shift 2 ;;
        --dry-run) dry=1; shift ;;
        *)         options+=("$1"); shift ;;
    esac
done
[ -f "$MBN_DATA/$dataset.npz" ] || { echo "no $MBN_DATA/$dataset.npz: python data.py --out $MBN_DATA" >&2; exit 1; }

dir="$MBN_RESULTS/condor/${study}_${dataset}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$dir/logs"
{   # the folders of this shell, for the jobs and the scripts of the DAG
    for v in MBN_VENV MBN_DATA MBN_RESULTS; do echo "export $v=${!v}"; done
    if [ -n "${MBN_STEPS:-}" ]; then echo "export MBN_STEPS=$MBN_STEPS"; fi
    echo "export MBN_DEVICE=$([ -n "$gpu" ] && echo cuda || echo cpu)"
    echo "source $MBN_CODE/condor/env.sh"
} > "$dir/env.sh"
{
    for v in "code = $MBN_CODE" "dir = $dir" "dataset = $dataset" "study = $study" "memory = $memory"; do echo "$v"; done
    cat "$MBN_CODE/condor/mi.sub"
    if [ -n "$gpu" ]; then printf 'request_gpus = 1\n+wantGpuType = "%s"\n' "$gpu_type"; fi
    if [ -n "$flash" ]; then echo "+isFlash = True"; fi
    echo "queue run from $dir/runs.txt"
} > "$dir/mi.sub"
cat > "$dir/study.dag" <<DAG
JOB study $dir/mi.sub
SCRIPT PRE study $MBN_CODE/condor/dag_step.sh pre $dir $study ${options[*]}
SCRIPT POST study $MBN_CODE/condor/dag_step.sh post $dir $study ${options[*]}
PRE_SKIP study 99
RETRY study $retries UNLESS-EXIT 2
DAG
python "$MBN_CODE/study.py" status "$study" "${options[@]}"
echo "$dir"
[ -n "$dry" ] || condor_submit_dag -batch-name "mbn_${study}_$dataset" "$dir/study.dag"
