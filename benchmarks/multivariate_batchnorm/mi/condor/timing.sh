#!/bin/bash
# Time of each batch norm (timing.py), all the arms in each job, thus on one machine:
#
#   bash condor/timing.sh [--gpu [TYPE]] [--flash] [--jobs 3] [options of timing.py]
#
# --gpu: the same job measures its CPU core and its GPU. --flash: starts at once, 1 hour at most.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
gpu= gpu_type=a100 flash= jobs=3 memory=6GB devices=cpu options=()
while [ $# -gt 0 ]; do
    case $1 in
        --gpu)   gpu=1 devices="cpu cuda"; shift; if [ $# -gt 0 ] && [[ $1 != --* ]]; then gpu_type=$1; shift; fi ;;
        --flash) flash=1 memory=2GB; shift ;;
        --jobs)  jobs=$2; shift 2 ;;
        *)       options+=("$1"); shift ;;
    esac
done
mkdir -p "$MBN_RESULTS/timing"
dir=$(mktemp -d "$MBN_RESULTS/timing/$(date +%Y%m%d_%H%M%S)_XXXX")  # two calls in the same second: two folders
cat > "$dir/run.sh" <<RUN
#!/bin/bash
export MBN_VENV=$MBN_VENV
source $MBN_CODE/condor/env.sh
cd $MBN_CODE && python timing.py --devices $devices ${options[*]} > $dir/timing_\$1.csv
RUN
chmod +x "$dir/run.sh"
{
    echo "executable = $dir/run.sh"
    echo 'arguments = $(Process)'
    echo "transfer_executable = false"
    echo "should_transfer_files = NO"
    echo "request_cpus = 1"
    echo "request_memory = $memory"
    if [ -n "$gpu" ]; then printf 'request_gpus = 1\n+wantGpuType = "%s"\n' "$gpu_type"; fi
    if [ -n "$flash" ]; then echo "+isFlash = True"; fi
    for stream in output error log; do echo "$stream = $dir/$stream.\$(Process).txt"; done
    echo "queue $jobs"
} > "$dir/timing.sub"
condor_submit "$dir/timing.sub"
echo "python timing.py --report $dir/timing_*.csv"
