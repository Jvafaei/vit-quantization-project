"""Capture full-precision targets from scratch for configured ViT/DeiT models."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration',type=Path,default=Path(__file__).with_name('quantization-configurations'))
    parser.add_argument('--models',nargs='+',default=None)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--estimate-only',action='store_true')
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--max-images',type=int)
    args=parser.parse_args()
    import torch
    from torchvision.datasets import ImageFolder
    from vit_quantization.layerwise_data import generate_model_targets
    from vit_quantization.model_loading import TIMM_MODEL_NAMES
    from vit_quantization.quantization_config import SUPPORTED_VIT_MODELS
    from vit_quantization.runtime_settings import resolve_data_workers
    from vit_quantization.configuration_snapshot import archive_configuration, read_run_configuration, parse_configuration
    source, configuration_bytes, configuration_base = read_run_configuration(args.configuration)
    config=parse_configuration(configuration_bytes)
    options=config['layerwise']
    requested=args.models or options.get('generation_models',['deit_tiny'])
    models=list(TIMM_MODEL_NAMES) if requested==['all'] else requested
    if not models or len(set(models))!=len(models) or any(name not in TIMM_MODEL_NAMES for name in models):
        parser.error('--models must be all or distinct supported model names')
    dataset=config['data']['dataset_root']
    if dataset=='auto':dataset=os.environ.get('IMAGENET_ROOT',str(configuration_base.parent.parent/'imagnet'))
    dataset=Path(dataset).expanduser()
    if not dataset.is_absolute():dataset=configuration_base/dataset
    train_dir=(dataset/config['data']['train_directory']).resolve()
    output=args.output_root or Path(options['targets_root']).expanduser()
    if not output.is_absolute():output=configuration_base/output
    limit=args.max_images if args.max_images is not None else options['generation_max_images']
    if limit is not None and limit<1:parser.error('--max-images must be positive')
    print(f'Counting training images in {train_dir}...',flush=True)
    image_dataset=ImageFolder(train_dir)
    count=len(image_dataset)
    count=min(count,limit) if limit is not None else count
    estimates={name:count*(13*197*SUPPORTED_VIT_MODELS[name]['embed_dim'] + config['model']['num-classes'])*4 for name in models}
    print(json.dumps(dict(images=count,dtype='float32',target_root=str(output.resolve()),
                         bytes_per_model=estimates,total_bytes=sum(estimates.values()),
                         total_TB=sum(estimates.values())/1e12),indent=2),flush=True)
    if args.estimate_only:return
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Submit with run_notebook_gpu.sh --generate-layer-targets on a GPU allocation.')
    # CPU execution must be explicitly requested; the default never starts full generation on a login CPU.
    workers=config['runtime']['num_workers']
    workers=resolve_data_workers() if workers=='auto' else workers
    if 'VIT_OUTPUT_DIR' in os.environ:
        run=Path(os.environ['VIT_OUTPUT_DIR']);run.mkdir(parents=True,exist_ok=True)
        archive_configuration(run/source.name,configuration_bytes)
    for model in models:
        generate_model_targets(model,train_dir,output,device=args.device,
            batch_size=options['generation_batch_size'],shard_size=options['shard_size'],
            num_workers=workers,max_images=limit,seed=options['generation_seed'],
            num_classes=config['model']['num-classes'],image_dataset=image_dataset,fresh=True,
            fresh_marker=(Path(os.environ['VIT_OUTPUT_DIR'])/'Job'/'capture_started'/model)
                if 'VIT_OUTPUT_DIR' in os.environ else None)
        if torch.cuda.is_available():torch.cuda.empty_cache()


if __name__=='__main__':main()
