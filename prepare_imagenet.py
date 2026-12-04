"""Prepare server-local ImageNet validation data from an existing archive."""
from pathlib import Path
import csv
import os
import re
import tempfile
import zipfile


def prepare_extracted_imagenet(root):
    """Reuse class folders or index Kaggle CLS-LOC validation images with symlinks."""
    root = Path(root).expanduser().resolve()
    destination = root / 'val'
    if destination.is_dir():
        return destination
    source = root / 'ILSVRC' / 'Data' / 'CLS-LOC' / 'val'
    labels = root / 'LOC_val_solution.csv'
    if not source.is_dir() or not labels.is_file():
        raise FileNotFoundError(f'Expected {destination}, or {source} and {labels}')
    assignments = {}
    with labels.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            image_id = row['ImageId']
            tokens = row['PredictionString'].split()
            synsets = set(tokens[::5])
            if (not re.fullmatch(r'ILSVRC2012_val_\d{8}', image_id)
                    or not tokens or len(tokens) % 5 or len(synsets) != 1
                    or not re.fullmatch(r'n\d{8}', tokens[0])):
                raise ValueError(f'Invalid or ambiguous validation label: {image_id}')
            if image_id in assignments:
                raise ValueError(f'Duplicate validation label: {image_id}')
            assignments[image_id] = tokens[0]
    if len(assignments) != 50000 or len(set(assignments.values())) != 1000:
        raise ValueError('Expected labels for 50,000 images and 1,000 classes.')
    with tempfile.TemporaryDirectory(prefix='.imagenet-index-', dir=root) as temporary:
        prepared = Path(temporary) / 'val'
        prepared.mkdir()
        for image_id, synset in assignments.items():
            image = source / (image_id + '.JPEG')
            if not image.is_file():
                raise FileNotFoundError(image)
            class_dir = prepared / synset
            class_dir.mkdir(exist_ok=True)
            (class_dir / image.name).symlink_to(image)
        if destination.exists():
            raise FileExistsError(destination)
        prepared.rename(destination)
    print(f'Indexed {len(assignments):,} existing images at {destination}; source images unchanged.')
    return destination


def prepare_imagenet(root, archive_path='', devkit_path=''):
    root = Path(root).expanduser().resolve()
    destination = root / 'val'
    if destination.is_dir():
        print(f'Reusing {destination}; the next cell validates its contents.')
        return destination
    if not archive_path:
        raise ValueError('Set ARCHIVE_PATH to the existing ImageNet archive on Newton.')
    archive = Path(archive_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    root.mkdir(parents=True, exist_ok=True)
    # Stage on the same filesystem; failed extraction cannot leave a partial val.
    with tempfile.TemporaryDirectory(prefix='.imagenet-stage-', dir=root) as temporary:
        stage = Path(temporary)
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.infolist():
                    target = (stage / member.filename).resolve()
                    if not target.is_relative_to(stage.resolve()):
                        raise ValueError(f'Unsafe ZIP entry: {member.filename}')
                    if (member.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError(f'ZIP symlinks are unsupported: {member.filename}')
                zipped.extractall(stage)
            candidates = []
            for parent, dirs, _ in os.walk(stage):
                if sum(bool(re.fullmatch(r'n\d{8}', name)) for name in dirs) == 1000:
                    candidates.append(Path(parent))
            if len(candidates) != 1:
                raise ValueError('ZIP must contain exactly one validation folder with 1000 synset directories.')
            prepared = candidates[0]
        else:
            if not devkit_path:
                raise ValueError('Set DEVKIT_PATH to ILSVRC2012_devkit_t12.tar.gz for the official validation TAR.')
            devkit = Path(devkit_path).expanduser().resolve()
            if not devkit.is_file():
                raise FileNotFoundError(devkit)
            # Symlinks avoid copying multi-GB archives. torchvision checks official MD5s.
            (stage / 'ILSVRC2012_img_val.tar').symlink_to(archive)
            (stage / 'ILSVRC2012_devkit_t12.tar.gz').symlink_to(devkit)
            from torchvision.datasets import ImageNet
            ImageNet(str(stage), split='val')
            prepared = stage / 'val'
        from torchvision.datasets import ImageFolder
        dataset = ImageFolder(str(prepared))
        if len(dataset) != 50000 or len(dataset.classes) != 1000:
            raise ValueError('Expected exactly 50,000 validation images and 1,000 classes.')
        if not all(re.fullmatch(r'n\d{8}', name) for name in dataset.classes):
            raise ValueError('Class directory names must be ImageNet synset IDs.')
        if destination.exists():
            raise FileExistsError(destination)
        prepared.rename(destination)
    print(f'Prepared {destination}')
    return destination
