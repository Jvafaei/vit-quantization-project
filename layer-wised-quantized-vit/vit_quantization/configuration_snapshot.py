"""Preserve submitted configuration bytes and verify every execution against them."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile


def parse_configuration(data):
    """Parse JSON settings with full-line or inline // comments."""
    text = data.decode('utf-8-sig') if isinstance(data, bytes) else data.removeprefix('\ufeff')
    # Match complete JSON strings first, preserving URLs and escaped quotes.
    text = re.sub(r'"(?:\\.|[^"\\])*"|//[^\r\n]*',
                  lambda match: '' if match.group().startswith('//') else match.group(), text)
    return json.loads(text)


def configuration_digest(data):
    return hashlib.sha256(data).hexdigest()


def archive_configuration(destination, data):
    """Publish an exact snapshot once, or accept an existing identical snapshot."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError(f'Run configuration snapshot differs from requested settings: {destination}. Use a new run directory.')
        return
    lock = destination.with_name(destination.name + '.snapshot-lock')
    temporary = None
    try:
        lock_file = lock.open('x')
    except FileExistsError as error:
        raise ValueError(f'Configuration snapshot is being created: {destination}') from error
    try:
        lock_file.close()
        # Recheck after acquiring ownership in case another creator just finished.
        if destination.exists():
            if destination.read_bytes() != data:
                raise ValueError(f'Run configuration snapshot differs from requested settings: {destination}. Use a new run directory.')
            return
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.configuration-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def verify_configuration(path, expected_digest):
    data = Path(path).read_bytes()
    if configuration_digest(data) != expected_digest:
        raise ValueError(f'Configuration snapshot checksum mismatch: {path}. Submitted settings have been modified.')
    return data


def read_run_configuration(path):
    pinned = os.environ.get('VIT_CONFIGURATION_FILE')
    if pinned:
        expected = os.environ.get('VIT_CONFIGURATION_SHA256')
        base = os.environ.get('VIT_CONFIGURATION_BASE_DIR')
        if not expected or not base:
            raise ValueError('Pinned configuration requires VIT_CONFIGURATION_SHA256 and VIT_CONFIGURATION_BASE_DIR')
        path = Path(pinned).expanduser().resolve()
        data = verify_configuration(path, expected)
        base = Path(base).expanduser().resolve()
    else:
        path = Path(path).expanduser().resolve()
        data = path.read_bytes()
        base = path.parent
    return path, data, base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze','verify'))
    parser.add_argument('source', type=Path)
    parser.add_argument('destination_or_digest')
    args = parser.parse_args()
    if args.operation == 'freeze':
        data = args.source.read_bytes()
        parse_configuration(data)
        archive_configuration(Path(args.destination_or_digest), data)
    else:
        data = verify_configuration(args.source, args.destination_or_digest)
    print(configuration_digest(data))


if __name__ == '__main__':
    main()
