"""Resolve data-loader concurrency from the allocated CPU budget."""
import os


def resolve_data_workers():
    setting = os.environ.get('VIT_NUM_WORKERS', 'auto')
    if setting != 'auto':
        if not setting.isascii() or not setting.isdigit():
            raise ValueError('VIT_NUM_WORKERS must be auto or a nonnegative integer')
        return int(setting)

    affinity = getattr(os, 'sched_getaffinity', None)
    available = len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)
    allocation = os.environ.get('SLURM_CPUS_PER_TASK')
    if allocation is not None:
        cpus = int(allocation)
        if cpus < 1:
            raise ValueError('SLURM_CPUS_PER_TASK must be positive')
        available = min(available, cpus)
    # Leave one CPU for the main process; on a one-CPU allocation load inline.
    return max(0, available - 1)
