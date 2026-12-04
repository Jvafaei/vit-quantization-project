# Isolated layer-wise quantization sources

This is an independent copy of the training code in the parent project.
Make the upcoming layer-wise quantization changes here.

On Newton:
```bash
cd ~/vit-quantization-project/layer-wised-quantized-vit
bash run_notebook_gpu.sh
```

- Training reads this folder's notebook, Python package, and configuration.
- The default dataset remains ~/imagnet (../../imagnet relative to this folder).
- IMAGENET_ROOT, --dataset, or an explicit dataset_root can override that location.
- New run output goes under this folder's outputs/newton/.
- The existing ~/venvs/vit environment is reused.
- Tests are copied for local development; run them from this folder.
- Datasets, existing outputs, caches, and old generated artifacts were not copied.
- Dataset fallback paths account for the extra directory depth.
- Layer-wise dataset generation and sequential QAT are now implemented here.
- See README_LAYERWISE.md for storage, configuration, generation, and training.

The parent project's source files were not modified by creating this copy.
