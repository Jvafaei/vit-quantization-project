"""Execute a notebook with live output, without writing an executed notebook."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from nbclient import NotebookClient


class LiveNotebookClient(NotebookClient):
    """Mirror kernel stdout/stderr while preserving normal notebook outputs."""

    def process_message(self, msg, cell, cell_index):
        result = super().process_message(msg, cell, cell_index)
        if msg['msg_type'] == 'stream':
            content = msg['content']
            stream = sys.stderr if content.get('name') == 'stderr' else sys.stdout
            stream.write(content.get('text', ''))
            stream.flush()
        return result


def execute():
    import torch
    import nbformat
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run through run_notebook_gpu.sh inside a GPU allocation.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the allocated GPU and PyTorch environment.')
    source = Path(sys.argv[1]).resolve()
    print('GPU:', torch.cuda.get_device_name(0), '| Python:', sys.executable, flush=True)
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    # A temporary kernel spec guarantees the activated interpreter, not a stale kernel.
    with tempfile.TemporaryDirectory(prefix='vit-kernel-') as temporary:
        kernel = Path(temporary) / 'kernels' / 'vit-run'
        kernel.mkdir(parents=True)
        (kernel / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'ViT run', 'language': 'python',
        }))
        os.environ['JUPYTER_PATH'] = temporary + os.pathsep + os.environ.get('JUPYTER_PATH', '')
        def started(cell_index, **kwargs):
            print(f'Executing cell {cell_index + 1}/{len(notebook.cells)}', flush=True)
        client = LiveNotebookClient(notebook, timeout=None, kernel_name='vit-run',
                                resources={'metadata': {'path': str(source.parent)}},
                                on_cell_start=started)
        client.execute()


def main():
    # Sample the runner, notebook kernel, evaluation process and data-loader workers.
    import psutil
    started = time.perf_counter()
    root = psutil.Process()
    stopped = threading.Event()
    peak_rss = 0
    partial = False

    def sample():
        nonlocal peak_rss, partial
        try:
            processes = [root, *root.children(recursive=True)]
        except psutil.Error:
            partial = True
            return
        total = 0
        for process in processes:
            try:
                total += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass  # Short-lived workers may exit during collection.
            except psutil.Error:
                partial = True
        peak_rss = max(peak_rss, total)

    def monitor():
        while not stopped.wait(0.2):
            sample()

    sample()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        execute()
    finally:
        stopped.set()
        thread.join()
        sample()
        elapsed = time.perf_counter() - started
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        print('\nRun resource summary', flush=True)
        print(f'Elapsed notebook time: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f} ({elapsed:.2f} seconds)', flush=True)
        print(f'Peak CPU RAM (sampled process-tree RSS): {peak_rss / 1024**3:.3f} GiB', flush=True)
        print('RAM sampled every 0.2 seconds; shared pages may be counted in multiple processes.', flush=True)
        if partial:
            print('Some processes could not be measured; RAM estimate is incomplete.', flush=True)


if __name__ == '__main__':
    main()
