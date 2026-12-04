# Vision Transformer Quantization

Code for integer-only quantization and quantization-aware training (QAT) of
Vision Transformer (ViT) and DeiT models. The repository includes model
quantizers, training utilities, notebooks, and a Slurm GPU launcher.

## Quick start

On a Slurm GPU cluster, clone the repository and run commands from its root.
For the first environment setup, use:

```bash
bash setup_newton_env.sh --run
```

For later runs, inspect the launcher options and submit a training job:

```bash
bash run_notebook_gpu.sh --help
bash run_notebook_gpu.sh --mem 64G --gpus 1 --cpus 8 --time 08:00:00
```

The launcher submits a batch job and records its terminal output and training
artifacts under `outputs/newton/`. Provide an ImageNet dataset with
`--dataset /path/to/imagenet` or the `IMAGENET_ROOT` environment variable;
datasets and training outputs are not included in this repository.

## Code layout

- `vit_quantization/` contains quantization, configuration, and training code.
- `colab_quantized_inference.ipynb` is a notebook entry point for inference.
- `layer-wised-quantized-vit/` contains the separate layer-wise workflow. See
  its `README_LAYERWISE.md` for target generation and training instructions.

The Slurm launcher requires a cluster configured for GPU jobs and a working
CUDA/PyTorch environment. Use `bash run_notebook_gpu.sh --help` for resource
and dataset options.
