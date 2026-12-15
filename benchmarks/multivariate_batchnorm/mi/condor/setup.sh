#!/bin/bash
# Environment of the study, once, on the MUST user interface (it has network access).
# Python >= 3.11: $PYTHON, else the one of riemannian-fl-eeg, python3.12 or python3.11.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MAIN_COMMIT=046ad1eebba6c3d22a2ed3f2dd217a464021df0d   # yetanotherspdnet main, GBWBN
DATASETS_COMMIT=b700ad079614bc4852e957af33189660d28f1075   # spdnet-datasets, the version of M. Gallet
ORGANISATION=https://github.com/Yet-Another-Research-Organisation

if [ ! -x "$MBN_VENV/bin/python" ]; then
    for py in "${PYTHON:-}" "$BASE/riemannian-fl-eeg/.venv/bin/python" python3.12 python3.11 python3; do
        command -v "${py:-none}" >/dev/null && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))' && break
        py=
    done
    [ -n "$py" ] || { echo "no Python >= 3.11: set PYTHON" >&2; exit 1; }
    mkdir -p "$(dirname "$MBN_VENV")"
    "$py" -m venv "$MBN_VENV"
fi
source "$MBN_VENV/bin/activate"
export PIP_CACHE_DIR="$BASE/.cache/pip"
pip install -q --upgrade pip
pip install -q torch   # this wheel runs on CPU and on NVIDIA GPUs
pip install -q numpy scipy scikit-learn pytest "moabb==1.7.2"
pip install -q "spdnet-datasets[moabb] @ git+$ORGANISATION/spdnet-datasets@$DATASETS_COMMIT"
pip install -q --no-deps -e "$(git -C "$MBN_CODE" rev-parse --show-toplevel)"

# The main branch has the Wasserstein batch norm (GBWBN) but not the multivariate ones:
# it is installed next to the fork under the name yetanotherspdnet_main.
site=$(python -c 'import site; print(site.getsitepackages()[0])')
tmp=$(mktemp -d)
git clone -q "$ORGANISATION/yetanotherspdnet" "$tmp/main"
git -C "$tmp/main" checkout -q "$MAIN_COMMIT"
rm -rf "$site/yetanotherspdnet_main"
cp -r "$tmp/main/src/yetanotherspdnet" "$site/yetanotherspdnet_main"
grep -rl --include='*.py' yetanotherspdnet "$site/yetanotherspdnet_main" \
    | xargs sed -i 's/\byetanotherspdnet\b/yetanotherspdnet_main/g'
rm -rf "$tmp"

cd "$MBN_CODE" && python -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_mi.py
python -c "import torch; print('torch', torch.__version__, '- GPU on this machine:', torch.cuda.is_available())"
echo "Ready: $MBN_VENV"
