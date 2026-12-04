# Sequential layer-wise quantization-aware training

All new files and changes are confined to layer-wised-quantized-vit.
The original project and ImageNet dataset are unchanged.

## 1. Configure storage and epoch counts

The isolated quantization-configurations file now contains:

```json
"layerwise": {
  "enabled": true,
  "targets_root": "layerwise-teacher-targets",
  "layer_epochs": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  "head_epochs": 1,
  "generation_models": ["deit_tiny"],
  "generation_batch_size": 8,
  "shard_size": 128,
  "generation_max_images": null,
  "generation_seed": 0
}
```

Set targets_root to storage with enough space before full generation. Relative
paths are resolved against the configuration file. The default is layerwise-teacher-targets INSIDE the isolated source folder.
The original image dataset remains outside and is not copied.

- layer_epochs specifies epochs for blocks 1 through 12; a single positive
  integer can also apply to every block.
- head_epochs controls the classifier-only stage.
- Existing training.learning_rate and train_batch_size apply to each stage.
- The shared-scale exponent learning-rate multiplier remains 1000x.
- training.epochs is the legacy end-to-end setting; layer-wise mode uses the
  layer_epochs/head_epochs schedule instead.
- Existing early-stop batch/epoch settings cap each stage, for smoke runs.
- generation_max_images limits cache generation. A fixed random subset is
  selected, rather than the first sorted classes. Null uses all training images.
- max_train_images can further limit training to cached images.
- Set enabled to false to retain the original end-to-end training process.

Float32 storage for one image across all 12 blocks is approximately 1.82 MB
for Tiny, 3.63 MB for Small, and 7.26 MB for Base. For all six architectures
and 1,281,167 images this is about 32.6 TB, excluding headers/checkpoints.
Targets are full float32 activations; they are not quantized or reduced to
float16. Generation checks filesystem free space, but filesystem quotas may
need checking separately.

## 2. Generate the full-precision datasets

From Newton's login node:

```bash
cd ~/vit-quantization-project/layer-wised-quantized-vit
python generate_layer_targets.py --estimate-only
bash run_notebook_gpu.sh --generate-layer-targets
```

The launcher submits generation to Slurm, performs the existing CUDA checks,
and generates the configured models on the allocated GPU. The current default
is ONLY deit_tiny (~2.33 TB for the full training split).
All six remain supported: deit_tiny, deit_small, deit_base, vit_tiny, vit_small, vit_base.
Pretrained weights are loaded without quantization wrappers. Dropout is disabled,
TF32 is disabled, and inference uses float32. Downloads may be needed for weights
not already cached. Batch size 8 limits teacher inference memory.

To generate a selected model inside an existing GPU allocation:

```bash
python generate_layer_targets.py --models deit_tiny --device cuda
```

Use `--models all` explicitly to generate all six, or change generation_models
in the configuration.

A generation job can be restarted with the same settings: fully committed shards
are validated and skipped. Incomplete shards are regenerated. The manifest is
marked complete only after all block outputs for all selected images are saved.
Different weights, preprocessing, image index, or shard settings require another
cache directory; they cannot silently overwrite the original experiment.

Example dataset layout:

```text
<targets_root>/
  deit_tiny/train/
    manifest.json
    samples.jsonl
    layers/
      block_01/shard_000000.npy
      block_01/shard_000001.npy
      ...
      block_12/shard_000000.npy
  deit_small/train/...
  deit_base/train/...
  vit_tiny/train/...
  vit_small/train/...
  vit_base/train/...
```

Every shard stores up to shard_size separate image outputs, shaped
[images, tokens, channels], in that block's directory. samples.jsonl maps each
row to its original relative image path, label, file size, and modification
time. Targets are post-residual block outputs, BEFORE final LayerNorm.
Shards are memory-mapped; training does not load the entire dataset into RAM.

## 3. Train the selected quantized model

Select model-name in quantization-configurations, then run:

```bash
bash run_notebook_gpu.sh
```

The existing notebook's last cell automatically dispatches to the new procedure:

1. Load the same pretrained initialization and check its fingerprint against the
   cache. Reuse the teacher's deterministic preprocessing, without random crops.
2. Train embeddings/class token/position embeddings and block 1 with block-output
   MSE against saved full-precision block-1 outputs.
3. Freeze the embedding region and block 1, including their calibration observers.
4. Train block 2, then subsequent blocks, using only current-block gradients.
   Images always pass through the FROZEN QUANTIZED prefix. Saved preceding outputs
   are never substituted for that prefix. Later blocks are not executed.
5. Freeze all blocks and train ONLY the classification head with label-based
   cross-entropy. The final LayerNorm remains frozen; its quantization state
   initializes on first head use, then freezes too.
6. Validate the final configured quantized model, reporting top-1/top-5 accuracy,
   cross-entropy loss, and evaluated image count.

The target dataset returns each image and its matching cached output together;
DataLoader shuffles these pairs every epoch. Changed image files are rejected.
Inactive/future block parameters do not update. Completed-stage parameters AND
observers remain frozen. Each stage starts a fresh AdamW optimizer containing
only its active parameters.

Every batch is printed and flushed, for example:

```text
Model=deit_tiny | layer=block_03 | epoch=2/5 | batch=100/10010 | mse_loss=0.001234
```

## 4. Run artifacts

```text
outputs/newton/<run>/
  Terminal_log
  quantization-configurations
  Job/...
  Results/
    quantization_parameters.txt
    layerwise_batch_losses.csv
    layerwise_training_statistics.json
    Training_statistics.txt
    layerwise_latest.pt
    final_quantized_model.pt
    final_validation_metrics.json
    best_validation_accuracy.json
    best_model_scaling_factors.txt
    layernorm_quantization_history.jsonl
```

When shared-scale LayerNorm monitoring is enabled, its two PNGs remain in the
run root and update each batch. Future/uninitialized layers are blank/null until
first use, and monitoring history includes the current stage.

layerwise_latest.pt is overwritten after each COMPLETED stage. final_quantized_model.pt
is saved after final validation. Checkpoints contain learned weights/scales,
quantizer state, and progress, while excluding recomputable activation-code
buffers. load_quantized_checkpoint in layerwise_training.py loads the final
checkpoint into a freshly wrapped compatible model. These checkpoints currently
provide stage results; automatic training resumption is not implemented.

Final validation runs once after all training stages, so there are no invented
per-block classification accuracies or epoch-by-epoch validation curves.
A final validation result is also the best available validation result.

## Verification

The local tests cover exact teacher-target alignment, shuffled access,
interrupted generation/resumption, rejection of changed images, inactive block
execution, stage freezing, MSE training, classifier-only training, final
validation, checkpoint round trips, all-six-model command dispatch, and existing
quantization/plot behavior. Small synthetic fixtures validate correctness; they
are not ImageNet accuracy experiments.

Generation startup reports image counting, metadata indexing (every 10,000
images), teacher loading, fingerprint checks, index writing, storage checks,
and inference startup. `<targets_root>/deit_tiny/train/generation_status.json`
records the last reported phase. This file is a status snapshot, not proof
that a process is still alive. The first batch creates `.npy.partial` files;
`.npy` files become final after an entire shard has all 12 block outputs.
Jobs already running older code keep the previous logging behavior.

In this isolated trainer, shared-scale-power-of-two LayerNorm output scales
initialize with s=min_d(max(abs(X[...,d]))/Qmax), retaining the existing positive
floors. Exponents initialize using ceil(log2(a_d/s)) and unsigned clipping.
The common scale is not increased to accommodate a limited exponent range;
channels beyond that range may therefore clip.


## Embedding inputs and teacher logits

Target generation now also saves the exact input to the first Transformer block
(after positional/class-token additions and all other embedding preprocessing),
and the raw final classification logits before softmax. Both use float32:

```
<targets_root>/<model>/train/
  embedding_input/shard_000000.npy   # [images, tokens, channels]
  logits/shard_000000.npy            # [images, num_classes]
  auxiliary_manifest.json           # Independent resumable progress
  layers/block_01/...               # Existing block targets, unchanged
```

Run the same generation command again to backfill an existing block-only cache.
The generator checks the same teacher weights, image index, preprocessing and
shard size; completed block shards are validated and are not rewritten. Backfill
still requires a full teacher inference pass. Both auxiliary outputs resume from
committed shards after interruption. `manifest.json` completion refers to block
targets; `auxiliary_manifest.json` completion refers to the added outputs.
The size estimate includes all 12 block outputs, embedding input, and logits.
`LayerTargetDataset(..., layer='embedding_input')` or `layer='logits'` reads the
extra outputs with the same image alignment. The training objective/schedule is
unchanged; the added targets are available for subsequent training changes.


## Per-block MSE stopping and progress

`layerwise.layer_epochs` defaults to 5 epochs per block (the maximum), and
`layerwise.improvement_percentage` defaults to 5.0. Compare the image-weighted
mean training MSE at epoch end with the previous epoch. After the first epoch,
freeze and advance when relative improvement is below the threshold; a negative
improvement also stops the block. No checkpoint rollback is performed. Full-model classification validation runs once after each completed block stage
(early stopping or maximum epochs), and once after the head stage. The head uses
cross-entropy and its configured `head_epochs` (default 5), without MSE stopping.
Progress prints every 1000 batches and at the final batch, including cumulative
epoch-average loss; every batch remains in `layerwise_batch_losses.csv`.
`layerwise_mse.png` in the run root plots each block's batch MSE on independent
batch axes across its epochs. It refreshes at progress intervals and epoch ends.
Frozen parameter histories stop sampling and plotting at their last active batch.

Full-model validation is performed after each completed layer, not after every epoch. The validation history contains one entry per completed stage; the head-stage result is also used as the final validation result.


## Embedding-only reconstruction stage

Training now starts with an embedding-only stage against `embedding_input`
teacher targets. Set `layerwise.embedding_epochs` (default 5). The same cumulative
MSE improvement stopping rule applies. No Transformer block executes during this
stage. Input/patch/CLS/position embedding trainable parameters are optimized, then
frozen together with their observers before block 1 starts. Block 1 now trains
only its own parameters. Each stage is followed by full-model validation, and
`layerwise_mse.png` includes an embedding subplot. Existing block-only datasets
must first be backfilled using the target-generation command to supply completed
embedding targets; logits remain available but head training still uses labels.


For short test runs, `training.training_early_stop_batch` defaults to 1000 in
layer-wise mode. Each embedding, block and head epoch uses at most that many
batches (or all available batches when fewer). Set another positive integer to
change the cap, or null to use every batch. The cap resets each epoch; cumulative
MSE and stopping compare the batches actually processed in those epochs.


## Classification head: teacher-logit reconstruction

The head now trains with mean squared error against cached float32 teacher logits,
not label cross-entropy. Embeddings, all Transformer blocks and the final norm
remain frozen. Only head parameters and their trainable quantizers update. The
head uses `head_epochs` as its maximum and the same epoch-average MSE improvement
stopping rule as other stages. Its batch MSE appears in `layerwise_mse.png` and
the loss CSV. Class labels are used only for reporting training accuracy and
full-model validation (validation loss remains cross-entropy). Complete auxiliary
teacher targets, including `logits`, are required before training.


## End-to-end classification fine-tuning

After embedding/block/head MSE reconstruction and full-model validation, train all
originally learnable parameters together using ground-truth classes and
cross-entropy. `layerwise.finetune_epochs` defaults to 5, independently of the
reconstruction epoch counts. The per-epoch batch cap also applies here. A fresh
AdamW optimizer uses the configured base/scale/theta rates; learned scales and
exponents are retained. Calibration observers stay frozen. Full-model validation
runs again after this phase, and its result is the final reported accuracy.
The pre-finetuning baseline is saved in `pre_finetune_validation_metrics.json`
and `pre_finetune_model.pt`; `finetune_latest.pt` updates each fine-tuning epoch.
The final weights are saved in `final_quantized_model.pt`. Cross-entropy batches
are logged in the existing CSV as `stage=full_model`; they are not added to MSE
plots. Parameters originally fixed by the configuration remain fixed.

During end-to-end fine-tuning, full-model classification validation runs after every epoch. Each epoch records validation loss/top-1/top-5 in statistics and validation history, and updates best validation accuracy when improved. The final epoch result is reused as final validation, without an additional duplicate pass.


## Capture always starts from scratch

`bash run_notebook_gpu.sh --generate-layer-targets` now deletes the configured
models' existing `<targets_root>/<model>/train` directories and captures all block
outputs, embedding inputs and logits again. No fresh-capture flag is required or
accepted. Stop any jobs using these targets before launching generation. Other
model directories and original ImageNet images are untouched. New submitted jobs
always reset the cache; automatic retries within the same submitted run resume
after its initial reset, using a marker under the run's Job directory. Direct
`python generate_layer_targets.py` calls also start from scratch. `--estimate-only`
never deletes data. Earlier backfill/resume instructions in this document are
superseded by this behavior.

Training progress now prints and flushes every batch for embedding/block/head MSE stages and end-to-end cross-entropy fine-tuning. MSE figure refreshes remain every 1000 batches and at epoch end.

All training plots now refresh at the end of each reconstruction or fine-tuning epoch. Per-batch CSV/JSONL data and terminal progress remain recorded every batch; rendering is deferred to epoch end.

`layerwise_validation_accuracy.png` shows full-model top-1 accuracy and percentage-point change after each optimization stage, with an initial pre-training quantized baseline and fine-tuning epoch results. Raw values are saved in `Results/layerwise_validation_accuracy.json`; the figure refreshes after every validation. Initial evaluation calibrates a separate model copy using training images and does not alter the training model.

Current terminal training progress cadence: every 100 batches and the last batch of each epoch, for all reconstruction and fine-tuning stages. Raw per-batch histories and epoch-end plot refreshes are unchanged.

MSE and quantizer history subplots now use independent local iteration axes: zero to the number of recorded training batches for that layer, accumulating across epochs. Frozen periods do not extend a trace or its X-axis. The validation-accuracy figure retains its stage labels.


## Optional reconstruction-stage skips

`layerwise.skip_embedding_optimization` and
`layerwise.skip_output_layer_optimization` default to false. Set either to true
to omit only its separate layer-wise MSE optimization stage. Its quantization
scales still initialize from training inputs, and remain frozen during block
training. Full-model classification fine-tuning still unfreezes all originally
trainable embedding/head parameters, learned scales and exponents. If both
stages are skipped, a completed block-only teacher cache is sufficient; embedding
and logit target shards are not read. Skipped stages do not appear as optimized
points in the validation accuracy curve or acquire MSE samples.

Both skip_embedding_optimization and skip_output_layer_optimization now default to true. Separate embedding/head reconstruction stages run only when explicitly set to false. End-to-end classification fine-tuning still trains both components.

Validation is now silent while processing batches. The stage/epoch caller prints only the completed validation totals (loss, top-1 and top-5); training progress remains every 100 batches.


## Layer-wise optimization modes

Choose `layerwise.training_mode`:

- `layer_wise_train_freeze` (default): optimize the current stage, then freeze its
  parameters and observers before advancing.
- `layer_train_no_freeze`: optimize the current stage plus all previously trained
  stages through the current stage's MSE. Future Transformer blocks remain frozen
  and do not execute. Trained stages retain trainable parameters between stages.
  If embedding optimization is enabled, the embeddings remain trainable for later
  block/head MSE losses. If skipped, embeddings remain frozen throughout the
  layer-wise phase. A skipped head also remains frozen until end-to-end training.

Each stage still uses a freshly constructed AdamW optimizer with the configured
rates; optimizer moments are reset at stage boundaries in both modes. MSE stopping,
full-model validation after each stage, and the final end-to-end classification
phase apply to both. The end-to-end phase trains all originally trainable
parameters regardless of skip flags. Saved metrics record the selected mode.

Training now shuffles shard order each epoch and then shuffles sample order within each shard. This applies to embedding, block and head reconstruction and end-to-end fine-tuning. Each selected sample is visited once in a full epoch; partial shards and image limits are supported. Batch caps still stop after the configured number of batches. Validation remains sequential.

The training run loads and SHA-256 verifies samples.jsonl once into a shared TargetSampleIndex. Embedding/block/head/fine-tuning dataset views reuse the same records without repeated parsing or hashing. Each view retains independent target-shard maps and its own image limit. Image file size/mtime checks still occur when samples are read; auxiliary manifests remain checked for embedding/logit views.


Scale initialization now has independent multipliers for softmax, GELU, first,
second and final LayerNorm output quantizers. All default to 1.0. Keys are
`softmax-output-scaling-initialization-multiplier`,
`gelu-output-scaling-initialization-multiplier`,
`first-layernorm-output-scaling-initialization-multiplier`,
`second-layernorm-output-scaling-initialization-multiplier`, and
`output-layernorm-output-scaling-initialization-multiplier`.
Each multiplies the calculated first-batch scale; shared-scale LayerNorm multiplies
its common base and recomputes rounded channel exponents against that base.
Trainable scales are not reinitialized on later batches. Calibration mode resumes
its ordinary running-range procedure after the initial observation. Multipliers
must be finite positive numbers; these are independent of learning-rate factors.

Training and validation DataLoaders now use persistent_workers when num_workers > 0. Workers are reused between epochs/evaluations for the same dataset. Each reconstruction stage releases its loader before moving to a different target layer, and all loaders are released on exit. num_workers=0 keeps the ordinary single-process path.

Scale/theta monitoring now packs active values and initialization flags into one GPU-to-CPU snapshot per device per batch. Selection of live learned scales versus calibration buffers, and ties-to-even exponent rounding, happen on the CPU. Frozen and uninitialized entries retain their previous missing-value behavior. Raw history schemas and epoch-end plotting remain unchanged. Other training operations may still synchronize the GPU.

Batch CSV and scale/theta JSONL histories now buffer 100 records per write/flush. Headers flush immediately; epoch ends and normal/error cleanup flush pending records. Every observation is retained on normal completion; abrupt process termination can lose up to 99 pending records. Training values, terminal progress and plot cadence are unchanged.


Redundant checkpoint/plot work has been removed: `layerwise_latest.pt` is the
pre-fine-tuning model, so a duplicate `pre_finetune_model.pt` is no longer written.
`pre_finetune_validation_metrics.json` remains. During fine-tuning,
`finetune_latest.pt` updates after each epoch. At successful completion it is
atomically renamed to `final_quantized_model.pt`, retaining completion metadata
without reserializing the same tensors. Thus the latest temporary checkpoint is
available for interrupted runs; a completed run keeps the final filename only.
MSE plots refresh only during MSE reconstruction; fine-tuning still refreshes its
changing scale/theta histories and validation-accuracy figure every epoch.
