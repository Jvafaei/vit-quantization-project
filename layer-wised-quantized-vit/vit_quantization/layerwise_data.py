"""Full-precision block targets stored in resumable, memory-mapped shards."""
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.datasets import ImageFolder
from timm.data import create_transform, resolve_model_data_config

from .model_loading import load_vit_model, TIMM_MODEL_NAMES


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def weight_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def layer_path(root, layer, shard, partial=False):
    suffix = '.npy.partial' if partial else '.npy'
    directory = Path(root)/layer if isinstance(layer, str) else Path(root)/'layers'/f'block_{layer+1:02d}'
    return directory / f'shard_{shard:06d}{suffix}'


class _ImageRecords(Dataset):
    def __init__(self, root, records, transform, start=0):
        self.root, self.records, self.transform, self.start = Path(root), records, transform, start

    def __len__(self):
        return len(self.records)-self.start

    def __getitem__(self, index):
        record = self.records[index+self.start]
        path = self.root / record[0]
        stat = path.stat()
        if [stat.st_size, stat.st_mtime_ns] != record[2:]:
            raise ValueError(f'Image changed since target indexing: {path}')
        with Image.open(path) as image:
            value = self.transform(image.convert('RGB'))
        return value, record[1]


class _ShardWriter:
    def __init__(self, root, manifest, manifest_name='manifest.json'):
        self.root, self.manifest, self.open = Path(root), manifest, {}
        self.manifest_name = manifest_name

    def write(self, layer, values, start):
        # A second target stream can resume earlier than already committed blocks.
        skip = max(0, self.manifest['completed_samples'] - start)
        if skip >= len(values):
            return
        values, start = values[skip:], start + skip
        values = values.detach().float().cpu().numpy()
        if list(values.shape[1:]) != self.manifest['output_shapes'][layer]:
            raise ValueError('Teacher block output shape changed')
        if not np.isfinite(values).all():
            raise ValueError('Non-finite teacher block output')
        size = self.manifest['shard_size']
        consumed = 0
        while consumed < len(values):
            position = start + consumed
            shard, offset = divmod(position, size)
            count = min(size, self.manifest['sample_count']-shard*size)
            key = (layer, shard)
            if key not in self.open:
                path = layer_path(self.root, layer, shard, partial=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.open[key] = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                    shape=(count, *self.manifest['output_shapes'][layer]))
            take = min(len(values)-consumed, count-offset)
            self.open[key][offset:offset+take] = values[consumed:consumed+take]
            consumed += take

    def commit(self, processed):
        size = self.manifest['shard_size']
        committed = self.manifest['completed_samples']
        while committed < processed:
            count = min(size, self.manifest['sample_count']-committed)
            if committed+count > processed:
                break
            shard = committed//size
            for layer in self.manifest.get('target_names', range(self.manifest['depth'])):
                array = self.open.pop((layer, shard))
                array.flush()
                array._mmap.close()
                layer_path(self.root, layer, shard, True).replace(layer_path(self.root, layer, shard))
            committed += count
            self.manifest['completed_samples'] = committed
            self.manifest['complete'] = committed == self.manifest['sample_count']
            atomic_json(self.root/self.manifest_name, self.manifest)

    def close(self):
        for array in self.open.values():
            array.flush()
            array._mmap.close()
        self.open.clear()


def _index_images(train_dir, limit=None, seed=0, *, dataset=None, progress=None):
    dataset = dataset if dataset is not None else ImageFolder(train_dir)
    indices = np.arange(len(dataset))
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError('generation_max_images must be positive or null')
        # A fixed random subset avoids selecting only the first sorted classes.
        indices = np.random.default_rng(seed).permutation(indices)[:limit]
    records = []
    digest = hashlib.sha256()
    if progress is not None:progress(0,len(indices))
    for ordinal,index in enumerate(indices,1):
        filename, label = dataset.samples[int(index)]
        path = Path(filename)
        stat = path.stat()
        record = [path.relative_to(train_dir).as_posix(), label, stat.st_size, stat.st_mtime_ns]
        records.append(record)
        digest.update((json.dumps(record, separators=(',', ':'))+'\n').encode())
        if progress is not None and (ordinal % 10000 == 0 or ordinal == len(indices)):
            progress(ordinal,len(indices))
    if not records:
        raise ValueError('No training images were found')
    return records, dataset.class_to_idx, digest.hexdigest()


def generate_model_targets(model_name, train_dir, output_root, *, device='cuda', batch_size=8,
                           shard_size=128, num_workers=0, max_images=None, seed=0,
                           num_classes=1000, teacher=None, transform_config=None, image_dataset=None, fresh=False, fresh_marker=None):
    """Production teacher is always pretrained and has no quantization wrappers.

    teacher/transform_config injection is for small local verification only.
    """
    if model_name not in TIMM_MODEL_NAMES:
        raise ValueError(f'Unsupported model: {model_name}')
    if type(batch_size) is not int or type(shard_size) is not int or batch_size < 1 or shard_size < 1:
        raise ValueError('Generation batch and shard sizes must be positive')
    train_dir = Path(train_dir).resolve()
    base = Path(output_root).resolve()
    root = base / model_name / 'train'
    if fresh_marker is not None and Path(fresh_marker).exists():
        fresh = False
    if fresh and root.exists():
        resolved = root.resolve()
        if root.is_symlink() or resolved != base/model_name/'train' or not resolved.is_relative_to(base):
            raise ValueError('Refusing fresh capture outside the selected model target directory')
        print(f'{model_name}: Fresh capture: removing existing targets in {resolved}',flush=True)
        shutil.rmtree(resolved)
    root.mkdir(parents=True, exist_ok=True)
    if fresh and fresh_marker is not None:
        marker=Path(fresh_marker)
        marker.parent.mkdir(parents=True,exist_ok=True)
        marker.write_text(str(root)+'\n')
    def status(phase, message, **details):
        atomic_json(root/'generation_status.json',dict(model=model_name,phase=phase,
            last_update_utc=datetime.now(timezone.utc).isoformat(),message=message,**details))
        print(f'{model_name}: {message}',flush=True)
    status('indexing','Enumerating training images and reading metadata; no output shards are written yet.')
    def indexed(done,total):
        status('indexing',f'Image metadata indexed: {done}/{total}',indexed_images=done,total_images=total)
    records, classes, index_hash = _index_images(train_dir, max_images, seed,
        dataset=image_dataset,progress=indexed)
    status('loading_teacher','Loading pretrained full-precision teacher weights (download may be needed).')
    supplied_teacher = teacher is not None
    teacher = teacher if supplied_teacher else load_vit_model(model_name, pretrained=True,
        num_classes=num_classes, device='cpu')
    if any(hasattr(module, 'quantization_scheme') for module in teacher.modules()):
        raise ValueError('Teacher must be entirely full precision, without quantization wrappers')
    teacher = teacher.float()
    status('fingerprinting','Checking the teacher weight fingerprint.')
    fingerprint = weight_fingerprint(teacher)
    preprocessing = json.loads(json.dumps(transform_config or resolve_model_data_config(teacher)))
    depth = len(teacher.blocks)
    input_size = preprocessing['input_size']
    patch = teacher.patch_embed.patch_size
    tokens = (input_size[-2]//patch[0])*(input_size[-1]//patch[1]) + teacher.num_prefix_tokens
    shapes = [[tokens, teacher.embed_dim] for _ in range(depth)]
    manifest = dict(format_version=1, model_name=model_name, timm_model_name=TIMM_MODEL_NAMES[model_name],
        pretrained=not supplied_teacher, teacher_weights_sha256=fingerprint,
        dataset_root=str(train_dir), sample_index_sha256=index_hash, class_to_idx=classes,
        preprocessing=preprocessing, sample_count=len(records), depth=depth,
        output_shapes=shapes, dtype='float32', shard_size=shard_size,
        completed_samples=0, complete=False, subset_seed=seed,
        output_definition='Transformer block output after residual additions, before final LayerNorm')
    path = root/'manifest.json'
    if path.exists():
        status('checking_cache','Checking previously completed target shards.')
        previous = json.loads(path.read_text())
        for key in manifest:
            if key not in ('completed_samples', 'complete', 'dataset_root') and previous.get(key) != manifest[key]:
                raise ValueError(f'Existing target dataset differs in {key}; use another target directory')
        manifest = previous
        for start in range(0, manifest['completed_samples'], shard_size):
            shard = start//shard_size
            for layer in range(depth):
                value = np.load(layer_path(root, layer, shard), mmap_mode='r')
                expected = (min(shard_size,len(records)-start),*shapes[layer])
                if value.shape != expected or value.dtype != np.float32:
                    raise ValueError('Completed target shard is corrupt')
                value._mmap.close()

    else:
        status('writing_index',f'Writing sample index for {len(records)} images.')
        temporary = root/'samples.jsonl.tmp'
        with temporary.open('w', encoding='utf-8') as stream:
            for record in records:
                stream.write(json.dumps(record,separators=(',',':'))+'\n')
        temporary.replace(root/'samples.jsonl')
        atomic_json(path,manifest)
    extra_path = root/'auxiliary_manifest.json'
    extra = dict(format_version=1, model_name=model_name, teacher_weights_sha256=fingerprint,
        sample_index_sha256=index_hash, preprocessing=preprocessing, sample_count=len(records),
        dtype='float32', shard_size=shard_size, depth=2,
        target_names=['embedding_input', 'logits'],
        output_shapes={'embedding_input':[tokens,teacher.embed_dim], 'logits':[num_classes]},
        definitions={'embedding_input':'Exact input to first Transformer block, after all embedding preprocessing',
                     'logits':'Full model raw classification output, before softmax'},
        completed_samples=0, complete=False)
    if extra_path.exists():
        previous = json.loads(extra_path.read_text())
        for key, value in extra.items():
            if key not in ('completed_samples','complete') and previous.get(key) != value:
                raise ValueError(f'Existing auxiliary target dataset differs in {key}; use another target directory')
        extra = previous
        for start in range(0,extra['completed_samples'],shard_size):
            for target in extra['target_names']:
                value = np.load(layer_path(root,target,start//shard_size),mmap_mode='r')
                expected = (min(shard_size,len(records)-start),*extra['output_shapes'][target])
                try:
                    if value.shape != expected or value.dtype != np.float32:
                        raise ValueError('Completed auxiliary target shard is corrupt')
                finally:
                    value._mmap.close()
    else:
        atomic_json(extra_path,extra)
    if manifest['complete'] and extra['complete']:
        status('complete','Complete block, embedding input and logits datasets already exist; skipping.',
               completed_images=len(records),total_images=len(records))
        return manifest
    remaining = len(records)-manifest['completed_samples']
    extra_remaining = len(records)-extra['completed_samples']
    expected_bytes = (remaining*sum(int(np.prod(shape)) for shape in shapes)
                      + extra_remaining*sum(int(np.prod(shape)) for shape in extra['output_shapes'].values()))*4
    status('checking_storage',f'Checking space: block targets pending for {remaining} images; embedding/logits pending for {extra_remaining} images (~{expected_bytes/1e12:.3f} TB).' )
    if shutil.disk_usage(root).free < expected_bytes:
        raise OSError(f'{model_name}: approximately {expected_bytes/1e12:.3f} TB additional target space required')
    print(f'{model_name}: {len(records)} images, {depth} layers; remaining target storage ~{expected_bytes/1e12:.3f} TB', flush=True)
    status('starting_inference',f'Moving teacher to {device} and preparing image batches.')
    teacher = teacher.float().to(device).eval()
    transform = create_transform(**preprocessing,is_training=False)
    position = min(manifest['completed_samples'], extra['completed_samples'])
    loader = DataLoader(_ImageRecords(train_dir,records,transform,position),
        batch_size=batch_size,shuffle=False,num_workers=num_workers,pin_memory=str(device).startswith('cuda'))
    writer = _ShardWriter(root,manifest)
    extra_writer = _ShardWriter(root,extra,'auxiliary_manifest.json')
    hooks = [block.register_forward_hook(lambda module,args,output,layer=layer:
        writer.write(layer,output,position)) for layer,block in enumerate(teacher.blocks)]
    hooks.append(teacher.blocks[0].register_forward_pre_hook(
        lambda module,args: extra_writer.write('embedding_input',args[0],position)))
    # Disable TF32 so the saved teacher computation is float32 rather than TF32.
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        status('generating','Starting full-precision inference; partial shards will appear under layers/.',
               completed_images=position,total_images=len(records))
        with torch.inference_mode():
            for images,_ in loader:
                logits = teacher(images.to(device,non_blocking=True))
                if not isinstance(logits, torch.Tensor):
                    raise ValueError('Teacher must return a single raw logits tensor')
                extra_writer.write('logits',logits,position)
                position += len(images)
                writer.commit(position)
                extra_writer.commit(position)
                print(f'Target generation | model={model_name} | images={position}/{len(records)}',flush=True)
    finally:
        for hook in hooks:hook.remove()
        writer.close()
        extra_writer.close()
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    status('complete','All full-precision block, embedding input and logits targets saved.',completed_images=len(records),total_images=len(records))
    return manifest


class ShardShuffleSampler(Sampler):
    """Shuffle shard order, then sample order within each shard, on every iteration."""
    def __init__(self, dataset, generator=None):
        self.dataset = dataset
        self.shard_size = dataset.manifest['shard_size']
        if type(self.shard_size) is not int or self.shard_size < 1:
            raise ValueError('shard_size must be a positive integer')
        self.generator = generator

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        # Use a local RNG so data order does not depend on interleaved model operations.
        generator = self.generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        count = len(self.dataset)
        shards = (count+self.shard_size-1)//self.shard_size
        for shard in torch.randperm(shards, generator=generator).tolist():
            start = shard*self.shard_size
            size = min(self.shard_size, count-start)
            for offset in torch.randperm(size, generator=generator).tolist():
                yield start+offset


class TargetSampleIndex:
    """One verified image/target index shared by all training stages in a run."""
    def __init__(self, target_root):
        self.root = Path(target_root).resolve()
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        if not self.manifest.get('complete'):
            raise ValueError('Teacher target dataset is incomplete; finish generation first')
        records = []
        digest = hashlib.sha256()
        with (self.root/'samples.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                digest.update(line.encode())
                records.append(json.loads(line))
        if digest.hexdigest() != self.manifest['sample_index_sha256'] or len(records) != self.manifest['sample_count']:
            raise ValueError('Target sample index does not match its manifest')
        self.records = tuple(records)


class LayerTargetDataset(Dataset):
    """Image and exact indexed target for one block; cache only two shard maps."""
    def __init__(self, target_root, train_dir, layer, *, max_images=None, load_targets=True, sample_index=None):
        self.root, self.train_dir, self.layer = Path(target_root), Path(train_dir), layer
        self.load_targets = load_targets
        self.sample_index = sample_index if sample_index is not None else TargetSampleIndex(self.root)
        if self.root.resolve() != self.sample_index.root:
            raise ValueError('Shared sample index belongs to another target directory')
        self.manifest = self.sample_index.manifest
        if isinstance(layer, str):
            auxiliary = json.loads((self.root/'auxiliary_manifest.json').read_text())
            if not auxiliary.get('complete') or layer not in auxiliary['target_names']:
                raise ValueError('Auxiliary target dataset is incomplete or target name is invalid')
            for key in ('teacher_weights_sha256','sample_index_sha256','sample_count','shard_size'):
                if auxiliary[key] != self.manifest[key]:
                    raise ValueError('Auxiliary targets do not match block target manifest')
        elif not 0 <= layer < self.manifest['depth']:
            raise ValueError('Invalid target block index')
        self.records = self.sample_index.records
        if max_images is not None and (type(max_images) is not int or max_images < 1):
            raise ValueError('max_train_images must be positive or null')
        self.sample_count = len(self.records) if max_images is None else min(max_images,len(self.records))
        self.transform = create_transform(**self.manifest['preprocessing'],is_training=False)
        self.cache = OrderedDict()

    def __len__(self):return self.sample_count

    def __getitem__(self,index):
        if index < 0 or index >= len(self):raise IndexError(index)
        record = self.records[index]
        image_path = self.train_dir/record[0]
        stat = image_path.stat()
        if [stat.st_size,stat.st_mtime_ns] != record[2:]:
            raise ValueError(f'Image changed since teacher generation: {image_path}')
        with Image.open(image_path) as image:
            image = self.transform(image.convert('RGB'))
        if not self.load_targets:
            return image,torch.tensor(0.),record[1]
        shard,offset = divmod(index,self.manifest['shard_size'])
        if shard not in self.cache:
            self.cache[shard] = np.load(layer_path(self.root,self.layer,shard),mmap_mode='r')
        self.cache.move_to_end(shard)
        while len(self.cache)>2:
            _,old = self.cache.popitem(last=False);old._mmap.close()
        target = torch.from_numpy(self.cache[shard][offset].copy())
        return image,target,record[1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state['cache'] = OrderedDict()
        return state

    def close(self):
        for value in self.cache.values():value._mmap.close()
        self.cache.clear()
