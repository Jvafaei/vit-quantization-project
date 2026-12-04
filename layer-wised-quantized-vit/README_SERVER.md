# Run the notebook on Newton

This isolated copy defaults to sequential layer-wise training. Read
[README_LAYERWISE.md](README_LAYERWISE.md) first to generate teacher targets
and set per-layer epochs. Set layerwise.enabled=false for the legacy workflow.


## Submit a GPU batch job with sbatch

For the first setup (or to repair an incomplete installation), run
bash setup_newton_env.sh --run from the project directory on a login node.

This submits an sbatch job. Environment installation and notebook execution
happen on the allocated compute node. Installation time counts toward the
requested wall time. To install and verify the environment without running the
notebook, omit --run.

For subsequent runs, activate ~/venvs/vit and run bash run_notebook_gpu.sh.

The launcher requests one GPU, six CPU cores, 32 GB RAM, and four hours by
default. It submits a batch job and returns the job ID; Slurm keeps the job
running if you close SSH. No tmux session or interactive allocation is used.
The notebook runs on the assigned compute node and exits when finished, which
releases the allocation.

Each run gets a folder named from the model, weight bit-width, and timestamp
under outputs/newton/. Job IDs are not part of folder names. Automatic retries keep this folder
and record their job IDs in job_ids. Its Terminal_log is the progress
record for that run. It contains the submission line, job ID and compute node
when the job starts, GPU/setup/notebook output including epoch and batch
progress, and the final exit status. Read that file to inspect progress:
outputs/newton/<run-name>/Terminal_log

The Job folder contains job_ids (initial ID followed by retry IDs) and the
batch_job.sh submitted to Slurm.
The capture log is always written, including with --no-save; that option
disables training artifacts such as plots and checkpoints. Use scancel JOB_ID
to stop a job. A run still waiting in Slurm has a SUBMITTED record but no
JOB STARTED line yet.

The launcher asks for approval before submission. To request different
resources, for example, run:
bash run_notebook_gpu.sh --mem 64G --gpus 1 --cpus 8 --time 08:00:00

Use bash run_notebook_gpu.sh --help for all options. Also supported:
--gpu-type, --gres, --partition, --account, --qos, --constraint, --nodelist,
--job-name, --run-name, --python, and --dataset. --session remains an alias
for --run-name. Both --mem 64G and --mem=64G work. CLI values override
environment defaults. --mem requests host RAM, not GPU memory. The notebook
currently uses one GPU; requesting more does not enable multi-GPU execution.

Launch from a login node rather than from inside an existing Slurm allocation.
Slurm handles queueing and resource placement. A failed GPU or CUDA check marks
the batch job failed; correct the cause before submitting another run.

Optional environment variables: PARTITION, ACCOUNT, QOS, CPUS, GPU_GRES
(default gpu:1), PYTHON_BIN, RUN_NAME, and IMAGENET_ROOT. Partition/account/QoS
are omitted unless supplied, allowing your Slurm defaults. See Newton's Slurm
instructions at https://arcc.ist.ucf.edu/docs/scheduler/scripts/.

Metrics and plots are saved under outputs/newton/<run-name>/ unless --no-save
is enabled. Notebook stdout and stderr are captured in the run-specific
Terminal_log. The source notebook is unchanged by execution. No browser
or Jupyter server is required.

## Manual browser session

Open `colab_quantized_inference.ipynb` with a Python kernel running on Newton.
The notebook no longer uses Google Drive or Colab. Your Windows `N:` drive is
only a view of the server files; a Windows Python kernel would use your PC's
hardware. Use Linux paths in the notebook, not `N:\...` paths.

1. Log in to Newton and enter this project's Linux directory. Use the compute
   allocation and GPU environment provided by Newton for evaluation.
2. Activate your server Python environment with compatible `torch` and
   `torchvision` installed. Install the notebook dependencies there:

   ```bash
   python -m pip install jupyterlab ipykernel timm pillow scipy tqdm
   ```

3. Set the paths in the notebook setup cell, or export these variables before
   starting Jupyter. Replace the example paths with real paths on Newton:

   ```bash
   export VIT_PROJECT_DIR="$PWD"
   export IMAGENET_ROOT="$(dirname "$PWD")/imagnet"
   python -m jupyterlab --no-browser --ip=127.0.0.1 --port=8888
   ```

4. From a separate terminal on your PC, tunnel to the host running Jupyter.
   If that host is directly reachable:

   ```powershell
   ssh -N -L 8888:127.0.0.1:8888 YOUR_ACCOUNT_ID@HOST_RUNNING_JUPYTER
   ```

   If the compute host requires Newton as a jump host:

   ```powershell
   ssh -N -J YOUR_ACCOUNT_ID@YOUR_CLUSTER_HOST -L 8888:127.0.0.1:8888 YOUR_ACCOUNT_ID@COMPUTE_HOST
   ```

   Substitute the actual allocated host. Open the localhost URL including the
   token printed by Jupyter, then open the notebook and run cells in order.
   The setup cell prints the kernel hostname, Python executable and device.

## Dataset

The dataset is already extracted at `N:\imagnet` (note the spelling).
The notebook uses `PROJECT_DIR.parent / 'imagnet'` on Newton, so it does not need
an absolute Linux home path. IMAGENET_ROOT can override this location.

For the detected Kaggle layout, `prepare_extracted_imagenet` reads
`LOC_val_solution.csv` and links images from `ILSVRC/Data/CLS-LOC/val` into
`imagnet/val/<synset>/`. It requires 50,000 unique image labels, 1,000 classes,
and every referenced image. Source images remain unchanged; nothing is downloaded
or copied. Run this preparation cell on Newton to create the symlinks.

An existing `imagnet/val` is reused. The next notebook cell validates image count,
class count and class order against timm metadata before evaluation. Incomplete
indexing is cleaned up and never published as the validation directory.

The original quantization options are preserved. CUDA is selected when available,
otherwise CPU. Set MAX_IMAGES in the setup cell for a shorter evaluation; the
default evaluates all 50,000 images. Results go to `outputs/newton` and a new run
replaces those result files. Pretrained model weights may download to the server
on the first run.

## Run without saving results

```bash
bash run_notebook_gpu.sh --no-save
# Also works for a new allocation with resource options:
bash run_notebook_gpu.sh --no-save --mem 64G --gpus 1
```

Live terminal output stays enabled, but no run directory, launch script, logs,
executed notebook, metrics JSON or quantization-config JSON are saved in outputs.
Existing results are untouched. Works for new allocations and repeated runs.
Omit --no-save on a subsequent run to resume saving. Temporary Jupyter runtime
files and normal dataset/model caches are still used outside the output folder.

## End-of-run resource summary

Each notebook invocation prints elapsed wall time and sampled peak CPU RAM across
the runner and its child processes (kernel, evaluation and data-loader workers).
Time includes notebook preparation and calibration, but excludes Slurm queueing,
package installation and idle time at the retained shell. RAM is summed RSS,
sampled every 0.2 seconds: brief peaks can be missed and shared pages can be
counted more than once. It is not an exact Slurm memory-accounting measurement.

The evaluation process also prints peak PyTorch GPU allocated and reserved memory
per visible device. Reserved memory includes allocator cache; the two values
should not be added. These counters exclude non-PyTorch CUDA allocations.
Statistics print with --no-save too, and ordinary Python errors still report
measurements. A forced kill or scheduler timeout can prevent the final summary.

## Optional syntax check

The notebook syntax-check cell is disabled by default. Enable it for a run with:

```bash
bash run_notebook_gpu.sh --syntax-check enable
```

Use `--syntax-check disable` to explicitly skip it. Both modes work with
`--no-save` and when reusing a GPU allocation. Direct notebook execution defaults
to disabled unless `VIT_SYNTAX_CHECK=enable` is set in the kernel environment.

## Data-loader CPU workers

Workers default to `auto`: the smaller of SLURM_CPUS_PER_TASK and CPU affinity,
minus one CPU reserved for the main process. A 12-CPU allocation normally uses
11 workers; one CPU uses zero workers (loading in the main process). The notebook
prints the resolved count at startup. CPU library thread settings remain unchanged.

Override per run, including inside an existing allocation:

```bash
bash run_notebook_gpu.sh --workers 8
bash run_notebook_gpu.sh --workers auto
```

The override is a worker-process count, not an allocation request. More workers
can improve loading throughput but also increase RAM and storage load; measure
performance to find the best count.

## QAT training in notebook cell 5

Cell 5 fine-tunes on `imagnet/ILSVRC/Data/CLS-LOC/train`, then tests on the
prepared `imagnet/val` validation split. Defaults are 30 epochs and learning rate
`1e-6`. It reuses cell 4's model, quantization flags, validation batch size, workers, device,
and image preprocessing. Training images are shuffled without augmentation.
Cell 4 runs in a subprocess, so cell 5 rebuilds the same pretrained model;
it calibrates using only training images and freezes observers before testing.
I-ViT LayerNorm, Softmax and GELU preserve quantized forward values while using
floating-point surrogate derivatives for training. This is simulated QAT.

The optimizer is AdamW with zero weight decay and gradient clipping at norm 1.
`USE_AMP` must be False. `MAX_TRAIN_IMAGES` and `MAX_VALIDATION_IMAGES` default
to None (full splits); cell 4's `MAX_IMAGES` does not limit this cell.
Training and validation print batch progress. Validation runs after every
training epoch and reports loss, top-1 and top-5 accuracy. Elapsed time and peak
PyTorch GPU allocated/reserved memory print at completion.

With saving enabled, `accuracy_plot.png` contains validation
accuracy by epoch, and `Training_statistics.txt` records run parameters and epoch
statistics. No `qat_metrics.json`, model or optimizer
checkpoint is saved. `--no-save` suppresses these outputs. The notebook kernel
retains `trained_model`, `trained_quant_config`, and `training_statistics` until it closes.

The Bash launcher runs cell 5 automatically after cell 4. Allocate sufficient
wall time for 30 full training epochs using the existing `--time` option.

## Input quantization inside the model

Inputs now pass through a registered `input_quantizer` module before patch
embedding. Training, validation and single-image inference call `model(images)`
with floating-point preprocessed images. There is no separate dataset scan or
external input quantization call.

Cell 4 includes `--input-bitwidth 12`, `--use-quantized-input-values enable`,
`--input-scaling-mode calibration`, `--input-scaling-factor 1.0`, and
`--input-scaling-granularity per_tensor`. Calibration uses a running maximum of
absolute input values during forward passes; the configured starting scale is
replaced on the first batch. Fixed mode uses the supplied positive scaling factor.
The signed scale is range / (2^(bits-1)-1), followed by round, clamp and dequantize;
training uses a straight-through gradient. The embedding bias receives the current
input scale on every forward pass. Scales and observer buffers remain in the live model.

Cell 5 freezes the input observer together with activation observers before the
final validation test. Standalone cell 4 evaluation, when enabled, observes inputs
online as it processes batches, so it no longer uses a dataset-wide precomputed
scale. Input settings appear in the CLI parameter table and in
`quantization_parameter_table.txt`, regenerated from the notebook configuration.
The table shows configured settings; learned scales are saved in the model state
and exported configuration. `--hide-parameter-table` still controls terminal output.

## Training batch size

Cell 5 defaults to `TRAIN_BATCH_SIZE = 32`. Each batch performs one backward
pass and one optimizer update. Gradient accumulation is not used. Validation
uses cell 4's batch size. Restart the kernel or start a fresh launcher run to
load changed training code.

During QAT, I-ViT integer approximation forwards run without autograd, and only
the floating-point surrogate branch builds a backward graph. Large diagnostic
intermediates in I-ViT Softmax, LayerNorm and GELU are not retained in this path.
Their forward numeric values and quantization scales are unchanged. Standalone
inference retains the original diagnostic behavior. The training helper itself
also defaults to a batch size of 32 if the notebook call omits this option. Restart the kernel and reload the notebook after updating code.

## GPU selection

By default, the launcher requests one `tesla_v100-pcie-32gb` GPU
(`--gres=gpu:tesla_v100-pcie-32gb:1`), excluding the cluster's 16 GB V100s.
`--gpus N` requests that many GPUs without selecting a type. The batch script
checks `nvidia-smi` and PyTorch CUDA after allocation. A failed check ends that
job and is recorded in that run's Terminal_log; the launcher does not
automatically resubmit it.

Use `--gpu-type TYPE` or `--gres SPEC` only when you want to constrain the
request to a specific GPU type/resource. `--gpu-type auto` is equivalent to
letting Slurm choose. Each launcher invocation submits a separate batch job.
Changing resources does not alter a job that is already running or queued.

## Training batch and epoch stop limits

Cell 5 exposes `TRAINING_EARLY_STOP_BATCH` and `TRAINING_EARLY_STOP_EPOCH`.
Both default to `None` (disabled). Positive integers cap batches per epoch
and total epochs, respectively. For example, batch limit 100 and epoch limit 2
run at most 100 batches in each of at most 2 epochs, without exceeding
`TRAIN_EPOCHS`. These are fixed run limits, not validation-loss-based early stopping.
The final batch still performs its optimizer update before stopping. Final validation still runs. Validation image limits
are independent. Restart the kernel or start a fresh launcher run to load changes.

## Validation accuracy plot

Each completed epoch updates `accuracy_plot.png` when output
saving is enabled. The setup script installs matplotlib; the last notebook cell
installs it into the current Python environment if missing.

## Executed notebook output

The launcher executes the source notebook without saving an executed `.ipynb`
copy, including on failure. Terminal output,
metrics and the training plot retain their usual saving behavior. Existing
executed notebooks from older runs are not deleted.

## Saved quantization parameter table

With output saving enabled, every QAT run writes `quantization_parameters.txt` in
its output folder before the first training batch. It contains only the quantization parameter table from cell 4, without
optimizer, learning rate, batch size, epoch, early-stop, dataset or worker details.
Scales in this table are configured values, not final learned scales. The file is
written even when terminal parameter-table printing is hidden. `--no-save`
suppresses it along with the other outputs. No model checkpoint is written.

## Training metrics table

QAT evaluates the held-out validation set after every epoch, including capped
runs. This adds one validation pass per epoch. Validation does not update
calibration observers. At completion, the terminal prints a table with Epoch,
Train Loss, Train Acc, Val Loss, Val Top-1 and Val Top-5. Losses use two decimal
places and accuracies use one decimal place and a percent sign.
With saving enabled, the table is written to `Training_statistics.txt` in the
run output folder, after a training-parameters section containing epochs,
batches, sample counts, batch sizes and learning rate. `--no-save` suppresses
the file but still prints the statistics. No `qat_metrics.json` file is written.

## Trainable quantization scales

Use `trainable` instead of `calibration` for an independently configurable
scaling mode, for example `--input-scaling-mode trainable`,
`--embedding-weight-scaling-mode trainable`, `--q-scaling-mode trainable`, or
`--first-layernorm-input-scaling-mode trainable`. Existing calibration behavior
and the notebook's selected modes remain unchanged. Input `fixed` mode is also
preserved.

Trainable step sizes are registered as `learned_scales.<scale_name>.value`
parameters before optimizer construction. Each activation scale initializes
from the maximum absolute value observed at that quantization site in the
first batch (maximum value for unsigned softmax), divided by the positive
integer limit. Weight scales initialize from the current weight tensor when
the first batch reaches the projection. The configured granularity is respected.
Subsequent batches do not recalibrate trainable scales. Calibration mode keeps
its existing running activation-range observation and fixed weight ranges.

For normalized value `z = value / scale`, the scale derivative is
`round(z) - z` strictly inside the integer limits, the lower integer limit at
or below that limit, and the upper limit at or above that limit. Contributions
are summed across values sharing a scale, without additional gradient
normalization. The existing identity straight-through gradient for master
values is preserved. QAT's optimizer updates the step sizes along with weights;
step sizes are projected positive after each update. Validation freezes
observers and performs no optimizer updates.

Bias, token and residual scales remain derived from their configured sources;
they do not acquire independent learnable parameters. Residual branches read
the current learned source scale. Diagnostic scaling-factor buffers remain
detached snapshots; `learned_scales` parameters are the optimizer-owned values.
Restart the notebook kernel or launch a fresh run to load the changed modules.

## Complete configuration for the last notebook cell

Edit `quantization-configurations` in the project root. This is a JSON file
with the exact filename shown, without an extension. Its `model` and
`quantization` sections contain explicit model and quantizer settings; each
scaling mode can independently be `trainable` or `calibration`. An individual
non-null mode takes precedence over `global_quantization.scaling_mode`.
Individual modes default to `null`, inheriting the global mode. If both are
`null`, the CLI default applies (calibration). The global mode defaults to
`trainable`.
`global_quantization.weight_bitwidth` sets all eight weight quantizers and the
model input bit width, without changing internal activation widths.
Individual weight widths and `input-bitwidth` default to `null` and
inherit this global value; explicit individual widths take precedence.
The global default is 8. If both values are `null`, the CLI default applies.
Blank lines separate the quantizer groups for easier editing. The `training`
section contains epochs, learning rate, batch size, stop limits and image limits.
The `data`, `runtime` and `display` sections configure paths, device, workers,
validation batch size, saving and terminal output. JSON `null` disables optional
limits and overrides.

The last cell reads this file on every execution.
`apply-quantization-wrappers` is derived internally from the configuration's
`activate-all-quantization` setting; only the latter is exposed in the file.
QAT requires it to be `enable`.

The last cell does not read cell 4's
`command` or the old training constants. The file preserves 20 epochs, learning
rate `5e-7`, batch size 128, and trainable independent scales. Cell 4 remains a
separate standalone validation configuration.

For runtime fields set to `auto`, the loader selects CUDA when available,
resolves workers from `VIT_NUM_WORKERS`/Slurm, and honors `IMAGENET_ROOT` and
`VIT_OUTPUT_DIR`. `VIT_NO_SAVE=1` always disables result saving. Explicit data
roots and output paths are relative to the configuration file; train and
validation paths are relative to the dataset root. Missing or unknown settings
are rejected rather than silently falling back to previous-cell values.

With result saving enabled, each completed validation epoch updates
`accuracy_plot.png` and `best_validation_accuracy.json` in the
configured output directory. The JSON records the best top-1 accuracy, its epoch,
and the top-5 accuracy at that epoch. Ties retain the earliest epoch.
`save_outputs=false` or `VIT_NO_SAVE=1` disables these file writes.

Each training run writes into a named subfolder of `runtime.output_directory`
(or the resolved auto directory):
`<model>_w<bits>_<scaling-mode>_<granularity-label>_<UTC-date-and-time>Z`.
Effective individual weight widths or scaling modes that differ are labeled
`mixed`. The timestamp includes microseconds to distinguish repeated runs.
`global_quantization.scaling-granuality-level` accepts exactly `coarse graine`
or `fine grain`. This is a naming label only, independent of the actual
quantizer scaling granularity settings.

First LayerNorm output accepts `per_tensor` and `per_row`. Second and final
LayerNorm outputs accept `per_tensor`, `per_column`, and `per_row`. `per_row` expects
[batch, tokens, channels] and keeps one scale per token position, shared across
the batch. Calibration observes maxima over batch and channels; trainable
scales initialize on the first batch and then learn. Batch size may vary,
but the token count must remain fixed.

`accuracy_plot.png` shows validation top-1 and cumulative training accuracy
at the end of each epoch (correct predictions divided by all training samples
processed that epoch). It marks the best validation accuracy and epoch.
The vertical axis automatically fits both curves.

`best_model_scaling_factors.txt` records all registered runtime quantization
scales from the epoch with the highest validation top-1 accuracy. It is updated
on improvements (ties keep the earliest epoch) when saving is enabled. Every
vector/tensor element is listed with its module path, wrapper, shape and index.
Learned scales come from live parameters; derived/calibrated/fixed scales come
from runtime buffers. It is a scale report, not a model checkpoint.

Publication accuracy plots use `accuracy_plot_data.json`, saved after each
completed epoch with original epoch, cumulative training top-1 and validation
top-1 values. `accuracy_plot.png` is 3.5 inches wide at 600 DPI, with blue dashed
training and red solid validation lines, one red best-validation point, and no
title. Y limits are 0.95 times the minimum and 1.05 times the maximum across
both curves. Replot saved data without retraining using:

```bash
python -m vit_quantization.training_plot RUN_DIR/accuracy_plot_data.json
```

Each completed epoch automatically generates `accuracy_plot.png`
(training and validation),
with markers for the best training and validation accuracies and data-dependent limits.
It uses `accuracy_plot_data.json`; the replot command regenerates this PNG file.

Attention-value requantization runs after head concatenation, immediately
before Wo projection, on [batch, tokens, channels]. `per_tensor` shares one
scale; `per_channel` uses one scale per concatenated channel; `per_head` uses
one scale per contiguous group of channels belonging to a head. The existing
attention-value configuration keys and Wo bias scale dependency remain in use.

The best-epoch scale report now contains a separate table for each tensor.
Each header identifies the operation, tensor shape, bit width, scaling mode,
granularity and derivation. Scale indices and all values follow in that table.
Activation shapes describe the last observed batch at the best epoch; metadata
that cannot be established is explicitly marked unavailable. The existing
`best_model_scaling_factors.txt` filename and earliest-best-epoch policy remain.

Scale-report tables follow logical forward order: model input, patch
projection, class and position embeddings, transformer blocks in numeric order,
final LayerNorm, and classifier. Within each block, LayerNorm input/function/
output precede attention or MLP, and weight/bias scales precede output scales.

Run files are written incrementally: quantization parameters and initial
training settings precede model loading; dataset/batch settings follow loader
setup. Statistics update every 100 training batches and at the last batch,
showing pending validation, then again as soon as validation completes.
Best-validation JSON, best-epoch scale tables and completed statistics are
persisted before plotting; text/JSON updates use temporary-file replacement.


Embedding projection output accepts `per_tensor` (default) and `per_column` via
`embedding-projection-output-scaling-granularity`. Per-column uses one scale per
output channel (192 for DeiT Tiny), shared across batch and patch positions.
CLS and positional embeddings inherit the same channel scales. Calibration and
trainable modes are supported; the channel count must stay fixed. The previous
per-row embedding output option has been removed.


Q/K activation requantization accepts `per_head` through q-scaling-granularity
and k-scaling-granularity. One scale is shared across the features of each head,
all tokens and batch items. DeiT Tiny uses three independent Q scales and three
independent K scales. V also supports per_head. Q/K/V always use independent settings and scales.
Existing configuration selections remain unchanged.

QKt score scaling supports per_tensor, per_head and per_row. Per_row
uses one scale per query-token row, reducing over batch, heads and key tokens;
it broadcasts as [1,1,query_tokens,1]. Softmax receives this explicit layout.
QKt per_channel has been removed; other quantizers retain their own options.

QKt also supports `per_row_per_head`: scales have shape [heads, query_tokens],
using maxima across batch and key tokens and broadcasting as [1,heads,query_tokens,1].
DeiT Tiny uses 3 x 197 = 591 scales per block. Calibration and trainable modes
are supported; softmax receives the same layout. Existing config selections stay unchanged.


FC1 output supports `mlp-fc1-output-scaling-granularity`: per_tensor
(default) or per_column. Per_column uses one scale per MLP hidden feature,
shared across batch and tokens (768 scales for DeiT Tiny). Calibration and
trainable modes work. I-ViT GELU consumes the feature-scale vector and its
internal output scale is s_in/128 per feature; the subsequent GELU output
quantizer remains independent. Existing JSON files default to per_tensor.

First LayerNorm input uses independent signed requantization. Settings are
`first-layernorm-input-bitwidth` (16 by default), `first-layernorm-input-requant`
(enable/disable), `first-layernorm-input-scaling-mode` (calibration/trainable), and
`first-layernorm-input-scaling-granularity` (per_tensor/per_row). Trainable scales
are initialized from the first input batch before optimization. Wo output uses
the same live scale values, granularity, and bitwidth as this requantizer.

The second LayerNorm input also uses independent signed requantization. Its
settings are `second-layernorm-input-bitwidth` (16), `second-layernorm-input-requant`
(enable/disable), `second-layernorm-input-scaling-mode` (calibration/trainable), and
`second-layernorm-input-scaling-granularity` (per_tensor/per_row). It observes the
first residual sum and initializes its own scales from the first batch. FC2 output
shares these live scales, granularity, and bitwidth for the second residual addition.
The first and second input scales are independent within every block.

GELU output requantization supports only `gelu-output-scaling-granularity`: `per_tensor`. One scale is shared across batch, tokens, and features. Trainable mode initializes this scale from the first batch.

New sbatch runs write all job output to a separate `Terminal_log` in
each run folder. Existing tmux-based runs keep their current behavior and
output locations.

Run output layout (new runs):

```text
<run-name>/
  Terminal_log
  accuracy_plot.png
  Results/
    quantization_parameters.txt
    Training_statistics.txt
    best_validation_accuracy.json
    best_model_scaling_factors.txt
    accuracy_plot_data.json
  Job/
    job_ids
    batch_job.sh
    retry_submit.sh
```

Logarithmic softmax output quantization is selected with
`"softmax-output-quantization-scheme": "logarithmic"` (`"uniform"` preserves
round-and-clamp behavior). Both original and I-ViT softmax feed real output
values, including any internal I-ViT scale, to an independent output scale.
For bitwidth b the logarithmic computation is:
`q = clamp(round(-log2(max(A/s, 0))), 0, 2**b-1)` and `A_hat = s*2**(-q)`.
Zero and unsigned negative inputs map to the maximum exponent code;
values above s saturate to s. The initial scale is the observed maximum.
Trainable scales initialize once and are optimized; calibration tracks the
observed running range. Internal arithmetic is float32 simulation: very small
reconstruction values can underflow for large exponent ranges.

Post-GELU requantization accepts `gelu-output-quantization-scheme`:
- `uniform`: previous signed round-and-clamp quantization (default).
- `signed-logarithmic`: applies the formula to abs(y), restores sign, and
  preserves exact zero. The scale initializes to max(abs(y)).
- `unsigned-logarithmic`: applies the same formula as softmax to y; negative
  values and zero map to s*2**(-(2**b-1)). The scale initializes to max(max(y),1e-8).
Both support the existing per-tensor calibration/trainable scale modes.
The exponent code uses the full b-bit magnitude range; signed GELU also
requires sign information. Reconstruction and multiplication remain float
operations. The scale gradient uses an STE in the interior and the reconstructed
magnitude in saturated regions. Uniform quantization is unaffected.

LayerNorm output shared scale and power-of-two channel multipliers
----------------------------------------------------------------
First, second, and final LayerNorm output requantizers each support:
`<prefix>-layernorm-output-quantization-scheme`: `uniform` (default) or
`shared-scale-power-of-two`, where prefix is `first`, `second`, or `output`.
`<prefix>-layernorm-output-exponent-bitwidth` sets n (default 4; supported 1..6
for float32 simulation). This is separate from activation bitwidth B.
The scheme uses one common positive s and D channel parameters theta.
Forward: k=clamp(round(theta),0,2**n-1), effective scale=s*2**k,
and reconstructed X=effective_scale*clamp(round(X/effective_scale),-Q,Q),
where Q=2**(B-1)-1. Its effective granularity is per_column regardless of
the uniform granularity setting; the base scale is per_tensor.
With scaling mode trainable, s and theta both receive STE gradients.
With calibration mode, both are assigned from running channel ranges.
First-batch initialization uses a_d=max(abs(X[...,d]))/Q,
s=min(a_d), and k_d=clamp(ceil(log2(a_d/s)),0,2**n-1).
Positive floors handle zero columns; optimizer projection keeps s positive
and theta within its unsigned range. Rounded exponents are used in every forward.
The existing piecewise activation scale gradient supplies common-scale gradients
and exponent gradients through ds_d/dk_d=s_d*ln(2), including saturation.
Scale reports include the common scale, float theta, unsigned exponents,
multipliers, and effective scales in forward computation order.
All configuration files expose the new settings but keep `uniform` selected.
This remains fake quantization with floating-point reconstructed activations,
not a native integer matmul implementation.

Projection biases after shared-scale-power-of-two LayerNorm outputs retain the
common base scale times weight scale. Their derived bitwidth reserves the full
allowed channel-shift headroom: B_bias=B_activation+B_weight+ceil(log2(D))+(2**n-1).
This applies to Q/K/V biases, FC1 biases, and the classifier bias when its source
LayerNorm uses the scheme. Uniform sources, Wo, and FC2 retain their prior ranges.
The full bound is reserved rather than the current maximum exponent, so learned
exponent increases cannot silently exhaust the bias range. Parameter and scale
reports include the expanded bitwidth and exponent headroom.

Per-batch LayerNorm monitoring (shared-scale-power-of-two outputs):
- `layernorm_common_scaling_factors.png` in the run root: one line for every
  transformer block's first and second LayerNorm common scale.
- `layernorm_channel_10_exponents.png` in the run root: the rounded/clamped
  exponent of channel 10 (zero-based index 9), one line per LayerNorm.
- `Results/layernorm_quantization_history.jsonl`: module mapping and exact
  recorded scalar values, flushed after every batch.
Both PNGs refresh atomically after each optimizer step and parameter projection.
Colors distinguish every block/LayerNorm; LN1 is solid and LN2 dashed. The
cumulative batch axis continues across epochs. Only CPU scalar history is
retained; plots do not retain GPU activations or autograd graphs. No monitoring
artifacts are generated when saving is disabled or no shared quantizers exist.
Rendering two PNGs per batch adds training overhead.

QAT assigns trainable shared-scale-power-of-two channel exponent parameters
(theta) an AdamW learning rate of 1000 times training.learning_rate.
LayerNorm output shared scales, weights, biases, and other quantizer scales use
the base rate. At base 5e-7, theta uses 5e-4 and LayerNorm shared scales use 5e-7.
The theta rate is recorded in Training_statistics.txt and the terminal log.

The shared-scale PNG uses one subplot per LayerNorm: one row per transformer
block with LN1 on the left and LN2 on the right. Each subplot has independent
linear Y limits covering its recorded minimum and maximum plus 10% padding
on each side, so small changes remain visible without changing the values.
Flat series receive a small nonzero axis range. Rebuild both monitoring PNGs
from saved values with:
`python -m vit_quantization.layernorm_progress <run>/Results/layernorm_quantization_history.jsonl`
The exponent PNG retains its existing overlaid-line layout.
