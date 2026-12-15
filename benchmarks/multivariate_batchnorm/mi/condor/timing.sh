#!/bin/bash
# Time of each batch norm (timing.py), one job on one machine: bash condor/timing.sh [--gpu [TYPE]] [options of timing.py]
# With --gpu, the same job measures its CPU core and its GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
gpu= type=a100 devices=cpu
if [ "${1:-}" = --gpu ]; then
    gpu=1 devices="cpu cuda"; shift
    if [ $# -gt 0 ] && [[ $1 != --* ]]; then type=$1; shift; fi
fi
dir="$MBN_RESULTS/timing/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$dir"
cat > "$dir/run.sh" <<RUN
#!/bin/bash
export MBN_VENV=$MBN_VENV
source $MBN_CODE/condor/env.sh
cd $MBN_CODE && python timing.py --devices $devices $* > $dir/timing.csv
RUN
chmod +x "$dir/run.sh"
{
    echo "executable = $dir/run.sh"
    echo "transfer_executable = false"
    echo "should_transfer_files = NO"
    echo "request_cpus = 1"
    echo "request_memory = 6GB"
    if [ -n "$gpu" ]; then printf 'request_gpus = 1\n+wantGpuType = "%s"\n' "$type"; fi
    for stream in output error log; do echo "$stream = $dir/$stream.txt"; done
    echo "queue"
} > "$dir/timing.sub"
condor_submit "$dir/timing.sub"
echo "$dir/timing.csv"
