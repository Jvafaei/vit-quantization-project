#!/usr/bin/env bash
# Run from Newton's login node; defaults to ~/venvs/vit without activation.
set -euo pipefail
export VIT_NO_SAVE=${VIT_NO_SAVE:-0}
export VIT_SYNTAX_CHECK=${VIT_SYNTAX_CHECK:-disable}
export VIT_NUM_WORKERS=${VIT_NUM_WORKERS:-auto}
# Newton has both 16 GB and 32 GB V100 nodes. Default to the 32 GB model so
# Slurm cannot place this run on an undersized GPU.
export GPU_GRES=${GPU_GRES:-gpu:tesla_v100-pcie-32gb:1}
PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

output_folder_name() {
    local metadata model_name weight_bits layer_epochs config_python
    config_python=${NOTEBOOK_PYTHON:-}
    if [[ ! -x $config_python ]]; then
        config_python=$(command -v python3) || {
            echo 'Python 3 is required to read quantization-configurations.' >&2
            return 1
        }
    fi
    metadata=$("$config_python" - "${SUBMISSION_CONFIGURATION_FILE:-$PROJECT_DIR/quantization-configurations}" "$PROJECT_DIR/vit_quantization/configuration_snapshot.py" <<'PY'
import runpy
import re
import sys

config_path = sys.argv[1]
parse_configuration = runpy.run_path(sys.argv[2])["parse_configuration"]
with open(config_path, encoding="utf-8") as stream:
    config = parse_configuration(stream.read())

model = config.get("model", {})
model_name = model.get("timm-model-name") or model.get("model-name") or "model"
weight_bits = config.get("global_quantization", {}).get("weight_bitwidth")
if weight_bits is None:
    widths = {
        value for key, value in config.get("quantization", {}).items()
        if key.endswith("-weight-bitwidth") and value is not None
    }
    weight_bits = next(iter(widths)) if len(widths) == 1 else "mixed"

clean = lambda value: re.sub(r"[^A-Za-z0-9_-]+", "-", str(value)).strip("-") or "unknown"
layerwise = config.get("layerwise", {})
layer_epochs = layerwise.get("layer_epochs", 5) if layerwise.get("enabled", True) else "none"
if isinstance(layer_epochs, list):
    layer_epochs = layer_epochs[0] if len(set(layer_epochs)) == 1 else "x".join(map(str, layer_epochs))
print("\t".join((clean(model_name), clean(weight_bits), clean(layer_epochs))))
PY
    ) || {
        echo "Could not read model and weight bit-width from quantization-configurations." >&2
        return 1
    }
    IFS=$'\t' read -r model_name weight_bits layer_epochs <<< "$metadata"
    if [[ ${VIT_GENERATE_LAYER_TARGETS:-0} == 1 ]]; then
        printf '%s-fp32-targets-%s' "$model_name" "$(date +%Y%m%d-%H%M%S)"
    elif [[ $layer_epochs != none ]]; then
        printf '%s-%sbit-%sepochs-%s' \
            "$model_name" "$weight_bits" "$layer_epochs" "$(date +%Y%m%d-%H%M%S)"
    else
        printf '%s-%sbit-%s' \
            "$model_name" "$weight_bits" "$(date +%Y%m%d-%H%M%S)"
    fi
}

verify_allocated_gpu() {
    local smi_output smi_status listing list_status visible_count expected_count
    expected_count=${GPU_COUNT:-1}
    if [[ ${GPU_GRES:-} =~ :([0-9]+)$ ]]; then
        expected_count=${BASH_REMATCH[1]}
    fi

    echo "Checking allocated GPU and NVIDIA driver on $(hostname) (expected GPUs: $expected_count)."
    echo "Slurm GPU allocation: ${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-not reported}}"
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "ERROR: nvidia-smi is not installed or not on PATH on $(hostname)." >&2
        return 1
    fi

    # Run the full diagnostic first so driver errors are recorded in the capture.
    if command -v timeout >/dev/null 2>&1; then
        if smi_output=$(timeout --kill-after=5s 15s nvidia-smi 2>&1); then
            smi_status=0
        else
            smi_status=$?
        fi
    elif smi_output=$(nvidia-smi 2>&1); then
        smi_status=0
    else
        smi_status=$?
    fi

    if (( smi_status != 0 )); then
        echo "ERROR: nvidia-smi failed on $(hostname) (exit code $smi_status); the NVIDIA driver/device is unavailable or unhealthy." >&2
        if [[ -n $smi_output ]]; then
            printf '%s\n' "$smi_output" >&2
        else
            echo 'nvidia-smi returned no diagnostic output.' >&2
        fi
        return 1
    fi

    echo "Full nvidia-smi output on $(hostname):"
    printf '%s\n' "$smi_output"

    if command -v timeout >/dev/null 2>&1; then
        if listing=$(timeout --kill-after=5s 15s nvidia-smi -L 2>&1); then
            list_status=0
        else
            list_status=$?
        fi
    elif listing=$(nvidia-smi -L 2>&1); then
        list_status=0
    else
        list_status=$?
    fi
    visible_count=$(grep -cE '^GPU [0-9]+:' <<< "$listing" || true)

    if (( list_status != 0 || visible_count < expected_count )); then
        echo "ERROR: Slurm allocated $expected_count GPU(s) for job ${SLURM_JOB_ID:-unknown} on $(hostname), but nvidia-smi exposes $visible_count." >&2
        if [[ -n $listing ]]; then
            printf '%s\n' "$listing" >&2
        else
            echo 'nvidia-smi -L returned no device list.' >&2
        fi
        return 1
    fi

    echo "GPU inventory check passed on $(hostname): $visible_count device(s) visible (expected at least $expected_count)."
    printf '%s\n' "$listing"
}
verify_cuda_runtime() {
    local cuda_info cuda_status cuda_attempt
    # A fresh process on each attempt avoids retaining a failed CUDA initialization.
    for (( cuda_attempt=1; cuda_attempt<=5; cuda_attempt++ )); do
        echo "Final CUDA readiness check $cuda_attempt/5 (up to 120 seconds per check)."
        if cuda_info=$(timeout --kill-after=10s 120s "$NOTEBOOK_PYTHON" -c '
import sys
import torch
assert torch.cuda.is_available(), "CUDA is not ready yet"
assert torch.cuda.device_count() > 0, "No CUDA devices are available yet"
minimum_bytes = 32_000_000_000
for index in range(torch.cuda.device_count()):
    gpu = torch.cuda.get_device_properties(index)
    if gpu.total_memory < minimum_bytes:
        print(f"GPU {index} ({gpu.name}) has {gpu.total_memory / 1e9:.2f} GB VRAM; at least 32 GB is required", flush=True)
        sys.exit(42)
    with torch.cuda.device(index):
        probe = torch.ones(1, device=f"cuda:{index}") + 1
        torch.cuda.synchronize(index)
        assert probe.item() == 2, "CUDA execution check failed"
    print(f"GPU {index}: {gpu.name}, {gpu.total_memory / 1e9:.2f} GB VRAM; CUDA execution ready", flush=True)
' 2>&1); then
            echo "PyTorch CUDA driver/runtime check passed: $cuda_info"
            return 0
        else
            cuda_status=$?
        fi
        printf '%s\n' "$cuda_info" >&2
        # Waiting cannot fix insufficient physical VRAM.
        if (( cuda_status == 42 )); then break; fi
        if (( cuda_attempt < 5 )); then
            echo 'CUDA is not ready; waiting 30 seconds before trying again on this allocation.'
            sleep 30
        fi
    done
    echo "ERROR: Final CUDA/32 GB minimum VRAM check failed for $NOTEBOOK_PYTHON on $(hostname)." >&2
    return 1
}

if [[ ${1:-} == --batch-run ]]; then
    : "${SLURM_JOB_ID:?This stage must run inside a Slurm batch job}"
    : "${RUN_DIR:?The batch job is missing its run directory}"
    : "${TERMINAL_CAPTURE_FILE:?The batch job is missing its terminal capture file}"
    NOTEBOOK_PYTHON=${NOTEBOOK_PYTHON:-${VIT_ENV:-$HOME/venvs/vit}/bin/python}
    echo "Batch job $SLURM_JOB_ID started on $(hostname), attempt ${RUN_ATTEMPT:-1}."
    if ! verify_allocated_gpu; then exit 1; fi
    exec bash "$PROJECT_DIR/run_notebook_gpu.sh" --execute
fi

if [[ ${1:-} == --execute ]]; then
    : "${SLURM_JOB_ID:?This stage must run inside a Slurm allocation}"
    cd -- "$PROJECT_DIR"
    export VIT_PROJECT_DIR="$PROJECT_DIR" VIT_OUTPUT_DIR="$RUN_DIR" PYTHONUNBUFFERED=1
    echo "Node: $(hostname); Slurm job: $SLURM_JOB_ID"
    if [[ ${VIT_SETUP:-0} == 1 ]]; then
        if [[ $VIT_NO_SAVE == 1 ]]; then
            bash "$PROJECT_DIR/setup_newton_env.sh" --install
        else
            bash "$PROJECT_DIR/setup_newton_env.sh" --install 2>&1 | tee "$RUN_DIR/setup.log"
        fi
        [[ ${VIT_SETUP_ONLY:-0} != 1 ]] || exit 0
        NOTEBOOK_PYTHON="${VIT_ENV:-$HOME/venvs/vit}/bin/python"
    fi
    if [[ -n ${VIT_CONFIGURATION_FILE:-} ]]; then
        "$NOTEBOOK_PYTHON" "$PROJECT_DIR/vit_quantization/configuration_snapshot.py" verify \
            "$VIT_CONFIGURATION_FILE" "$VIT_CONFIGURATION_SHA256" >/dev/null
        echo "Using submitted configuration: $VIT_CONFIGURATION_FILE; SHA-256=$VIT_CONFIGURATION_SHA256"
    fi
    if ! verify_cuda_runtime; then exit 1; fi
    echo "Python interpreter: $NOTEBOOK_PYTHON"
    if [[ ${VIT_GENERATE_LAYER_TARGETS:-0} == 1 ]]; then
        exec "$NOTEBOOK_PYTHON" "$PROJECT_DIR/generate_layer_targets.py" \
            --configuration "${VIT_CONFIGURATION_FILE:-$PROJECT_DIR/quantization-configurations}" --device cuda
    fi
    echo 'Simulation has started.'
    exec "$NOTEBOOK_PYTHON" "$PROJECT_DIR/execute_notebook.py" \
        "$PROJECT_DIR/colab_quantized_inference.ipynb"
fi

usage() {
    cat <<'HELP'
Usage: bash run_notebook_gpu.sh [options]
  --mem, --memory SIZE   Host RAM per node, e.g. 64G (default 32G)
  --gpus COUNT          GPUs on the one allocated node (default 1)
  --gpu-type TYPE       Request a specific GPU type (default tesla_v100-pcie-32gb)
  --gres SPEC           Full GPU request, e.g. gpu:TYPE:2; exclusive with above
  --cpus COUNT          CPU cores (default 6)
  --time DURATION       Slurm time limit, e.g. 08:00:00 (default 04:00:00)
  MAX_RUN_RETRIES=COUNT Retries after a failed attempt (default 10)
  --partition NAME      Slurm partition
  --account NAME        Slurm account
  --qos NAME            Slurm QoS
  --constraint VALUE    Node feature constraint
  --nodelist NODES      Eligible node list
  --job-name NAME       Slurm job name (default vit-notebook)
  --run-name NAME       Run and output-folder name (default: model-bitwidth-layer_epochs-time)
  --session NAME        Alias for --run-name
  --python PATH         Python executable (default ~/venvs/vit/bin/python)
  --syntax-check MODE   Run notebook syntax-check cell: enable|disable (default disable)
  --workers COUNT       Data-loader workers: auto or nonnegative integer (default auto)
  --dataset PATH        Extracted ImageNet root (default ../../imagnet)
  --generate-layer-targets  Delete selected model targets and capture full-precision data from scratch
  --no-save             Disable training artifacts; per-run terminal capture is always saved
  Jobs are submitted with sbatch and continue after you disconnect.
  Each new run asks for approval before submitting to Slurm.
  -h, --help            Show this help
Options accept --name value or --name=value and override environment defaults.
Run this launcher from a login node; it submits an independent batch job.
By default, the request is gpu:tesla_v100-pcie-32gb:1; override it only when a
different GPU type is intended. Slurm schedules requested resources by policy.
The notebook currently uses one GPU; requesting more does not enable multi-GPU execution.
CPU library thread settings are inherited unchanged; this script imposes no limits.
HELP
}
gpu_count=''
gpu_type=''
gres_option=0
while [[ $# -gt 0 ]]; do
    option=$1
    if [[ $option == --generate-layer-targets ]]; then export VIT_GENERATE_LAYER_TARGETS=1; shift; continue; fi
    if [[ $option == --no-save ]]; then export VIT_NO_SAVE=1; shift; continue; fi
    if [[ $option == -h || $option == --help ]]; then usage; exit 0; fi
    if [[ $option == --*=* ]]; then
        value=${option#*=}; option=${option%%=*}; shift
    else
        [[ $# -ge 2 && $2 != --* ]] || { echo "Missing value for $option" >&2; exit 2; }
        value=$2; shift 2
    fi
    [[ -n $value ]] || { echo "Empty value for $option" >&2; exit 2; }
    case "$option" in
        --mem|--memory) MEMORY=$value ;;
        --gpus) gpu_count=$value ;;
        --gpu-type) gpu_type=$value ;;
        --gres) GPU_GRES=$value; gres_option=1 ;;
        --cpus) CPUS=$value ;;
        --time) WALLTIME=$value ;;
        --partition) PARTITION=$value ;;
        --account) ACCOUNT=$value ;;
        --qos) QOS=$value ;;
        --constraint) CONSTRAINT=$value ;;
        --nodelist) NODELIST=$value ;;
        --job-name) JOB_NAME=$value ;;
        --run-name|--session) RUN_NAME=$value ;;
        --python) PYTHON_BIN=$value ;;
        --dataset) IMAGENET_ROOT=$value ;;
        --workers)
            [[ $value == auto || $value =~ ^[0-9]+$ ]] || {
                echo '--workers must be auto or a nonnegative integer' >&2; exit 2;
            }
            export VIT_NUM_WORKERS=$value ;;
        --syntax-check)
            [[ $value == enable || $value == disable ]] || {
                echo '--syntax-check must be enable or disable' >&2; exit 2;
            }
            export VIT_SYNTAX_CHECK=$value ;;
        *) echo "Unknown option: $option. Use --help." >&2; exit 2 ;;
    esac
done
[[ ${CPUS:-6} =~ ^[1-9][0-9]*$ ]] || { echo '--cpus must be a positive integer' >&2; exit 2; }
if [[ -n $gpu_count || -n $gpu_type ]]; then
    [[ $gres_option == 0 ]] || { echo 'Use --gres or --gpus/--gpu-type, not both.' >&2; exit 2; }
    gpu_count=${gpu_count:-1}
    gpu_type=${gpu_type:-auto}
    [[ $gpu_count =~ ^[1-9][0-9]*$ ]] || { echo '--gpus must be a positive integer' >&2; exit 2; }
    [[ -z $gpu_type || $gpu_type =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid GPU type' >&2; exit 2; }
    if [[ $gpu_type == auto ]]; then
        GPU_GRES="gpu:$gpu_count"
        GPU_COUNT=$gpu_count
    else
        GPU_GRES="gpu:$gpu_type:$gpu_count"
    fi
fi

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    echo 'Run this launcher from a login node; it submits jobs with sbatch.' >&2
    exit 2
fi
command -v sbatch >/dev/null || { echo 'sbatch is required on the login node.' >&2; exit 1; }

if [[ ${VIT_SETUP:-0} == 1 ]]; then
    NOTEBOOK_PYTHON="${VIT_ENV:-$HOME/venvs/vit}/bin/python"
else
    NOTEBOOK_PYTHON=$(command -v "${PYTHON_BIN:-${VIT_ENV:-$HOME/venvs/vit}/bin/python}") || {
        echo 'Project Python environment not found. Run bash setup_newton_env.sh --run.' >&2
        exit 1
    }
fi
export IMAGENET_ROOT=${IMAGENET_ROOT:-$(dirname -- "$(dirname -- "$PROJECT_DIR")")/imagnet}
if [[ ${GPU_GRES:-auto} == auto ]]; then
    GPU_GRES="gpu:${GPU_COUNT:-1}"
fi
# Read the live settings once. Naming and execution use these same captured bytes.
CONFIGURATION_PYTHON=$NOTEBOOK_PYTHON
if [[ ! -x $CONFIGURATION_PYTHON ]]; then
    CONFIGURATION_PYTHON=$(command -v python3)
fi
SUBMISSION_CONFIGURATION_DIR=$(mktemp -d)
SUBMISSION_CONFIGURATION_FILE="$SUBMISSION_CONFIGURATION_DIR/quantization-configurations"
trap 'rm -f -- "$SUBMISSION_CONFIGURATION_FILE"; rmdir -- "$SUBMISSION_CONFIGURATION_DIR"' EXIT
"$CONFIGURATION_PYTHON" "$PROJECT_DIR/vit_quantization/configuration_snapshot.py" freeze \
    "$PROJECT_DIR/quantization-configurations" "$SUBMISSION_CONFIGURATION_FILE" >/dev/null
RUN_NAME=${RUN_NAME:-${SESSION_NAME:-$(output_folder_name)}}
[[ $RUN_NAME =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run name'; exit 2; }
MAX_RUN_RETRIES=${MAX_RUN_RETRIES:-10}
[[ $MAX_RUN_RETRIES =~ ^[0-9]+$ ]] || {
    echo 'MAX_RUN_RETRIES must be a nonnegative integer.' >&2
    exit 2
}
export MAX_RUN_RETRIES
RUN_DIR="$PROJECT_DIR/outputs/newton/$RUN_NAME"
if [[ -e $RUN_DIR ]]; then
    echo "Run folder already exists: $RUN_DIR" >&2
    exit 1
fi
mkdir -p -- "$RUN_DIR/Job"
VIT_CONFIGURATION_FILE="$RUN_DIR/quantization-configurations"
VIT_CONFIGURATION_BASE_DIR="$PROJECT_DIR"
VIT_CONFIGURATION_SHA256=$("$CONFIGURATION_PYTHON" "$PROJECT_DIR/vit_quantization/configuration_snapshot.py" freeze \
    "$SUBMISSION_CONFIGURATION_FILE" "$VIT_CONFIGURATION_FILE")
chmod 444 "$VIT_CONFIGURATION_FILE"
export VIT_CONFIGURATION_FILE VIT_CONFIGURATION_SHA256 VIT_CONFIGURATION_BASE_DIR
TERMINAL_CAPTURE_FILE="$RUN_DIR/Terminal_log"
: > "$TERMINAL_CAPTURE_FILE"
export RUN_NAME RUN_DIR TERMINAL_CAPTURE_FILE NOTEBOOK_PYTHON IMAGENET_ROOT

if [[ ! -t 0 ]]; then
    echo 'Submission approval is required, but stdin is not an interactive terminal; nothing was submitted.' >&2
    exit 2
fi
printf 'Ready to submit batch run:\n  name: %s\n  output: %s\n  GPU: %s\n  CPUs: %s\n  memory: %s\n  time: %s\n  retries on new nodes: %s\n' \
    "$RUN_NAME" "$RUN_DIR" "$GPU_GRES" "${CPUS:-6}" "${MEMORY:-32G}" "${WALLTIME:-04:00:00}" "$MAX_RUN_RETRIES" \
    | tee -a "$TERMINAL_CAPTURE_FILE"
printf 'Configuration snapshot: %s\nConfiguration SHA-256: %s\n' \
    "$VIT_CONFIGURATION_FILE" "$VIT_CONFIGURATION_SHA256" | tee -a "$TERMINAL_CAPTURE_FILE"
read -r -p 'Submit this Slurm batch job now? [y/N] ' approval
case "$approval" in
    y|Y|yes|YES|Yes) ;;
    *) echo 'Submission cancelled; no Slurm job was created.' | tee -a "$TERMINAL_CAPTURE_FILE"; exit 0 ;;
esac

batch_script="$RUN_DIR/Job/batch_job.sh"
umask 077
{
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    for name in PROJECT_DIR VIT_CONFIGURATION_FILE VIT_CONFIGURATION_SHA256 VIT_CONFIGURATION_BASE_DIR PATH LD_LIBRARY_PATH PYTHONPATH CONDA_PREFIX VIRTUAL_ENV \
                IMAGENET_ROOT NOTEBOOK_PYTHON RUN_NAME RUN_DIR TERMINAL_CAPTURE_FILE \
                CPUS MEMORY WALLTIME GPU_GRES GPU_COUNT PARTITION ACCOUNT QOS CONSTRAINT \
                NODELIST JOB_NAME VIT_SETUP VIT_SETUP_ONLY VIT_ENV BASE_PYTHON \
                VIT_NO_SAVE VIT_SYNTAX_CHECK VIT_NUM_WORKERS PYTHON_BIN VIT_GENERATE_LAYER_TARGETS MAX_RUN_RETRIES \
                RETRY_SUBMIT_SCRIPT; do
        if [[ -v $name ]]; then printf 'export %s=%q\n' "$name" "${!name}"; fi
    done
    printf 'export RETRY_SUBMIT_SCRIPT=%q\n' "$RUN_DIR/Job/retry_submit.sh"
    cat <<'BATCH'
exec >> "$TERMINAL_CAPTURE_FILE" 2>&1
finish_batch_job() {
    status=$?
    trap - EXIT
    state=FAILED
    (( status == 0 )) && state=COMPLETED
    printf '\nJOB FINISHED: id=%s state=%s exit_code=%s time=%s\n' \
        "${SLURM_JOB_ID:-unknown}" "$state" "$status" "$(date --iso-8601=seconds)"
    max_retries=${MAX_RUN_RETRIES:-10}
    run_attempt=${RUN_ATTEMPT:-1}
    if (( status != 0 && run_attempt <= max_retries )); then
        failed_node=$(hostname -s)
        failed_nodes=${FAILED_NODES:-}
        if [[ ,$failed_nodes, != *,${failed_node},* ]]; then
            failed_nodes=${failed_nodes:+$failed_nodes,}$failed_node
        fi
        next_attempt=$((run_attempt + 1))
        if retry_job=$("$RETRY_SUBMIT_SCRIPT" "$next_attempt" "$failed_nodes" 2>&1); then
            retry_job=${retry_job%%;*}
            printf 'RETRY_SUBMITTED: job=%s attempt=%s excluded_nodes=%s time=%s\n' \
                "$retry_job" "$next_attempt" "$failed_nodes" "$(date --iso-8601=seconds)"
            printf '%s\n' "$retry_job" >> "$RUN_DIR/Job/job_ids"
        else
            printf 'RETRY_SUBMISSION_FAILED: next_attempt=%s excluded_nodes=%s message=%s time=%s\n' \
                "$next_attempt" "$failed_nodes" "$retry_job" "$(date --iso-8601=seconds)"
        fi
    elif (( status != 0 )); then
        printf 'RETRIES_EXHAUSTED: attempts=%s retries=%s\n' "$run_attempt" "$max_retries"
    fi
    exit "$status"
}
trap finish_batch_job EXIT
RUN_ATTEMPT=${1:-1}
FAILED_NODES=${2:-}
export RUN_ATTEMPT FAILED_NODES
echo "Configured automatic retries: ${MAX_RUN_RETRIES:-10}; attempt=$RUN_ATTEMPT; previously failed nodes=${FAILED_NODES:-none}"
echo "JOB STARTED: id=${SLURM_JOB_ID:-unknown} node=$(hostname) time=$(date --iso-8601=seconds)"
# Flush each converted progress line immediately into the capture file.
bash "$PROJECT_DIR/run_notebook_gpu.sh" --batch-run 2>&1 | stdbuf -oL -eL tr '\r' '\n'
BATCH
} > "$batch_script"
chmod 700 "$batch_script"

sbatch_args=(--parsable --export=ALL --chdir="$PROJECT_DIR"
    "--job-name=${JOB_NAME:-vit-notebook}" --nodes=1 --ntasks=1
    "--cpus-per-task=${CPUS:-6}" "--mem=${MEMORY:-32G}"
    "--time=${WALLTIME:-04:00:00}" "--gres=$GPU_GRES"
    --output=/dev/null --error=/dev/null)
[[ -z ${PARTITION:-} ]] || sbatch_args+=("--partition=$PARTITION")
[[ -z ${ACCOUNT:-} ]] || sbatch_args+=("--account=$ACCOUNT")
[[ -z ${QOS:-} ]] || sbatch_args+=("--qos=$QOS")
[[ -z ${CONSTRAINT:-} ]] || sbatch_args+=("--constraint=$CONSTRAINT")
[[ -z ${NODELIST:-} ]] || sbatch_args+=("--nodelist=$NODELIST")

retry_submit_script="$RUN_DIR/Job/retry_submit.sh"
{
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    printf 'exec sbatch --parsable'
    for argument in "${sbatch_args[@]:1}"; do printf ' %q' "$argument"; done
    printf ' --exclude="$2" %q "$1" "$2"\n' "$batch_script"
} > "$retry_submit_script"
chmod 700 "$retry_submit_script"

# Output paths are final before submission and shared by all retry attempts.
if submission=$(sbatch "${sbatch_args[@]}" "$batch_script" 2>&1); then
    JOB_ID=${submission%%;*}
    printf '%s\n' "$JOB_ID" > "$RUN_DIR/Job/job_ids"
    printf 'SUBMITTED: job=%s name=%s time=%s\n' "$JOB_ID" "$RUN_NAME" "$(date --iso-8601=seconds)" \
        | tee -a "$TERMINAL_CAPTURE_FILE"
    echo "Status log: $TERMINAL_CAPTURE_FILE"
    echo "Check queue: squeue -j $JOB_ID"
else
    status=$?
    printf 'SUBMISSION FAILED: exit_code=%s message=%s time=%s\n' \
        "$status" "$submission" "$(date --iso-8601=seconds)" | tee -a "$TERMINAL_CAPTURE_FILE" >&2
    exit "$status"
fi
