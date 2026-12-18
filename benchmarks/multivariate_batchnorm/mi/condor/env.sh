# Folders of the study, sourced by every script of condor/. They must be visible from the worker nodes.
BASE="${MBN_BASE:-/uds_data/listic/thibaultp}"
export MBN_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MBN_VENV="${MBN_VENV:-$BASE/mbn/venv}"
export MBN_DATA="${MBN_DATA:-$BASE/mbn/data}"
export MBN_RESULTS="${MBN_RESULTS:-$BASE/mbn/results}"
export MNE_DATA="${MNE_DATA:-$BASE/mne_data}"
export MOABB_DOWNLOAD_PROVIDER="${MOABB_DOWNLOAD_PROVIDER:-upstream}"
export MBN_DEVICE="${MBN_DEVICE:-cpu}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
# large tensors are given back to the system when freed: about 0.4 GB less on PhysionetMI, within the 2 GB of flash
export MALLOC_MMAP_THRESHOLD_=131072
if [ -f "$MBN_VENV/bin/activate" ]; then source "$MBN_VENV/bin/activate"; fi
