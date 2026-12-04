"""Choose a GPU type from a Slurm resource snapshot; does not reserve resources."""
import argparse
import re
import subprocess
import sys

COMMAND_TIMEOUT_SECONDS = 5


def memory_mb(value):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([KMGT]?)', value.upper())
    if not match:
        raise ValueError('Unsupported memory size: ' + value)
    return float(match[1]) * {'K': 1/1024, '': 1, 'M': 1, 'G': 1024, 'T': 1024**2}[match[2]]


def priority(kind):
    name = kind.lower()
    if 'v100' in name and '32gb' in name:
        return 0
    if 'v100' in name:
        return 1
    if 'h100' in name:
        return 2
    return 3


def choose(records, eligible, count, cpus, memory):
    available, configured = [], []
    for line in records.splitlines():
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        node = fields.get('NodeName')
        if node not in eligible:
            continue
        types = re.findall(r'(?:^|,)gpu:([^:,()]+):(\d+)', fields.get('Gres', ''))
        allocations = dict(item.split('=', 1) for item in fields.get('AllocTRES', '').split(',') if '=' in item)
        state = fields.get('State', '')
        healthy = (state in ('IDLE', 'MIXED', 'ALLOCATED'))
        if 'AllocTRES' not in fields and state != 'IDLE':
            healthy = False  # Unknown allocation counts are not evidence of free GPUs.
        free_cpus = int(fields.get('CPUEfctv', fields.get('CPUTot', '0'))) - int(fields.get('CPUAlloc', '0'))
        total_mem = float(fields.get('RealMemory', '0'))
        free_mem = total_mem - float(fields.get('AllocMem', '0'))
        enough_mem = free_mem >= memory if memory else free_mem == total_mem
        for kind, total in types:
            if int(total) < count:
                continue
            # On single-type nodes, total allocated GPU count is sufficient.
            # On mixed-type nodes this fallback is conservative, never optimistic.
            used = int(allocations.get('gres/gpu:' + kind, allocations.get('gres/gpu', '0')))
            candidate = (priority(kind), kind, node)
            configured.append(candidate)
            if healthy and int(total) - used >= count and free_cpus >= cpus and enough_mem:
                available.append(candidate)
    if available:
        return min(available), True
    if configured:
        return min(configured), False
    raise ValueError('No matching GPU types found in the selected partition/nodes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partition', default='normal')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--cpus', type=int, default=6)
    parser.add_argument('--memory', default='32G')
    parser.add_argument('--nodelist')
    args = parser.parse_args()
    query = ['sinfo', '-N', '-h', '-p', args.partition, '-o', '%N %a']
    if args.nodelist:
        query += ['-n', args.nodelist]
    listing = subprocess.check_output(
        query, text=True, timeout=COMMAND_TIMEOUT_SECONDS
    )
    eligible = {line.split()[0] for line in listing.splitlines()
                if len(line.split()) == 2 and line.split()[1] == 'up'}
    records = subprocess.check_output(
        ['scontrol', '-o', 'show', 'nodes'],
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
    )
    (_, kind, node), free = choose(records, eligible, args.gpus, args.cpus, memory_mb(args.memory))
    if free:
        print('GPU selection: {} (free GPU/CPU/RAM snapshot on {}; partition {}).'.format(
            kind, node, args.partition), file=sys.stderr)
    else:
        print('No currently free matching node; queueing preferred type {} in {}.'.format(
            kind, args.partition), file=sys.stderr)
    print('Availability can change; Slurm applies time, account, QoS and constraint eligibility.', file=sys.stderr)
    print('gpu:{}:{}'.format(kind, args.gpus))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, subprocess.SubprocessError, OSError) as exc:
        print('GPU selection failed: {}. Use --gpu-type or --gres to override.'.format(exc), file=sys.stderr)
        sys.exit(2)
