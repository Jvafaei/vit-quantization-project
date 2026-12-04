#!/usr/bin/env bash
# Run on Newton: bash setup_newton_env.sh --run
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --run && $1 != --install ) ]]; then
    echo 'Usage: bash setup_newton_env.sh [--run]' >&2
    exit 2
fi
PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VIT_ENV=${VIT_ENV:-$HOME/venvs/vit}
BASE_PYTHON=${BASE_PYTHON:-/apps/python/python-3.11.4-gcc-12.2.0/bin/python3}
if [[ ${1:-} != --install ]]; then
    export VIT_SETUP=1 VIT_ENV BASE_PYTHON
    export VIT_SETUP_ONLY=1
    [[ ${1:-} != --run ]] || VIT_SETUP_ONLY=0
    exec bash "$PROJECT_DIR/run_notebook_gpu.sh"
fi
# This internal stage is called only after the sbatch job starts.
: "${SLURM_JOB_ID:?Installation requires a Slurm allocation; run bash setup_newton_env.sh --run}"
echo "Installing on $(hostname), Slurm job $SLURM_JOB_ID"
if [[ ! -f "$VIT_ENV/pyvenv.cfg" ]]; then
    if [[ -e "$VIT_ENV" ]]; then
        echo "Refusing to overwrite a non-venv directory: $VIT_ENV" >&2
        exit 1
    fi
    [[ -x "$BASE_PYTHON" ]] || {
        echo "Python unavailable: $BASE_PYTHON. Set BASE_PYTHON to a server Python 3.10+ executable." >&2
        exit 1
    }
    "$BASE_PYTHON" -m venv "$VIT_ENV"
fi
PYTHON_BIN="$VIT_ENV/bin/python"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
"$PYTHON_BIN" -m pip install timm pillow scipy tqdm nbclient nbformat ipykernel ipywidgets psutil matplotlib
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" - <<'PY'
import sys
import torch, torchvision, timm, scipy, nbclient, nbformat, ipykernel
print('Python:', sys.executable)
print('PyTorch:', torch.__version__)
print('PyTorch CUDA runtime:', torch.version.cuda)
if torch.version.cuda is None:
    raise RuntimeError('The installed PyTorch build has no CUDA support.')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable on the allocated node.')
print('Environment ready. GPU:', torch.cuda.get_device_name(0))
PY
printf '\nActivate for future runs: source %q\n' "$VIT_ENV/bin/activate"
