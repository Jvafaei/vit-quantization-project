"""Load the notebook's complete QAT settings without importing training libraries."""
import argparse
import json
import os
from pathlib import Path

from .configuration_snapshot import archive_configuration, read_run_configuration, parse_configuration
from .cli import _build_parser
from .runtime_settings import resolve_data_workers


def _check_keys(section, values, expected):
    if not isinstance(values, dict):
        raise ValueError(f'{section} must be a JSON object')
    missing, unknown = expected - values.keys(), values.keys() - expected
    if missing or unknown:
        raise ValueError(f'{section}: missing settings {sorted(missing)}; unknown settings {sorted(unknown)}')


def _path(value, base):
    if not isinstance(value, str) or not value:
        raise ValueError('Configured paths must be nonempty strings')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def load_training_configuration(path, *, cuda_available=False):
    """Return CLI arguments and QAT keyword arguments from one explicit config."""
    path, configuration_bytes, configuration_base = read_run_configuration(path)
    config = parse_configuration(configuration_bytes)
    _check_keys('configuration', config, {'model', 'global_quantization', 'quantization', 'training', 'data', 'runtime', 'display'})
    _check_keys('global_quantization', config['global_quantization'], {'scaling_mode', 'weight_bitwidth', 'scaling-granuality-level'})
    granularity = config['global_quantization']['scaling-granuality-level']
    if granularity not in ('coarse graine', 'fine grain'):
        raise ValueError('scaling-granuality-level must be "coarse graine" or "fine grain"')
    global_mode = config['global_quantization']['scaling_mode']
    global_bits = config['global_quantization']['weight_bitwidth']
    if global_mode not in (None, 'calibration', 'trainable'):
        raise ValueError('global_quantization.scaling_mode must be null, "calibration", or "trainable"')
    if global_bits is not None and (type(global_bits) is not int or global_bits < 2):
        raise ValueError('global_quantization.weight_bitwidth must be null or an integer >= 2')
    parser = _build_parser()
    actions = {a.option_strings[0][2:]: a for a in parser._actions if a.dest != 'help'}
    quantization_keys = set()
    for action in parser._actions:
        if action.dest == 'output_config':
            break
        if action.dest not in ('help', 'model_name'):
            quantization_keys.add(action.option_strings[0][2:])
    config['quantization'].setdefault('embedding-bias-scaling-mode', 'detached')
    config['quantization'].setdefault('cls-token-scaling-mode', 'detached')
    config['quantization'].setdefault('pos-embed-scaling-mode', 'detached')
    config['quantization'].setdefault('embedding-projection-output-quantization-mode', 'independent')
    config['quantization'].setdefault('embedding-projection-output-exponent-bitwidth', 4)
    config['quantization'].setdefault('softmax-output-quantization-scheme', 'uniform')
    config['quantization'].setdefault('gelu-output-quantization-scheme', 'uniform')
    for prefix in ('first', 'second', 'output'):
        config['quantization'].setdefault(prefix + '-layernorm-output-quantization-scheme', 'uniform')
        config['quantization'].setdefault(prefix + '-layernorm-output-exponent-bitwidth', 4)
    if 'use-quantized-input-values' in config['quantization']:
        if 'input-quantization' in config['quantization']:
            raise ValueError('Specify input-quantization only once using the current or legacy name')
        config['quantization']['input-quantization'] = config['quantization'].pop('use-quantized-input-values')
    _check_keys('quantization', config['quantization'], quantization_keys)
    _check_keys('model', config['model'], {'model-name', 'timm-model-name', 'num-classes', 'pretrained',
                'initialize-scales-from-model', 'activate-all-quantization'})
    _check_keys('training', config['training'], {'epochs', 'learning_rate', 'theta_learning_rate_multiplier', 'scaling_factor_learning_rate_multiplier', 'train_batch_size',
                'training_early_stop_batch', 'training_early_stop_epoch', 'max_train_images', 'max_validation_images'})
    _check_keys('data', config['data'], {'dataset_root', 'train_directory', 'validation_directory'})
    _check_keys('runtime', config['runtime'], {'device', 'num_workers', 'validation_batch_size',
                'use_amp', 'output_directory', 'save_outputs'})
    _check_keys('display', config['display'], {'hide-parameter-table', 'no-color', 'disable-warning-print'})

    runtime, data = config['runtime'], config['data']
    dataset = data['dataset_root']
    if dataset == 'auto':
        dataset = os.environ.get('IMAGENET_ROOT', str(configuration_base.parent / 'imagnet'))
    dataset = _path(dataset, configuration_base)
    train_dir = _path(data['train_directory'], dataset)
    validation_dir = _path(data['validation_directory'], dataset)
    output = runtime['output_directory']
    if output == 'auto':
        output = os.environ.get('VIT_OUTPUT_DIR', str(configuration_base / 'outputs' / 'newton'))
    output = _path(output, configuration_base)
    # Archive the exact bytes parsed above, including formatting and line endings.
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / path.name
    archive_configuration(snapshot, configuration_bytes)
    save_outputs = runtime['save_outputs']
    if save_outputs != 'auto' and type(save_outputs) is not bool:
        raise ValueError('runtime.save_outputs must be true, false, or "auto"')
    save_outputs = save_outputs is not False and os.environ.get('VIT_NO_SAVE') != '1'
    workers = runtime['num_workers']
    if workers == 'auto':
        workers = resolve_data_workers()
    if type(workers) is not int or workers < 0:
        raise ValueError('runtime.num_workers must be "auto" or a nonnegative integer')
    device = runtime['device']
    if device == 'auto':
        device = 'cuda' if cuda_available else 'cpu'
    if not isinstance(device, str) or not device:
        raise ValueError('runtime.device must be a device string or "auto"')

    quantization = dict(config['quantization'])
    for key in quantization:
        if key.endswith('-scaling-mode') and quantization[key] is None:
            quantization[key] = global_mode if global_mode is not None else actions[key].default
        if (key.endswith('-weight-bitwidth') or key == 'input-bitwidth') and quantization[key] is None:
            quantization[key] = global_bits if global_bits is not None else actions[key].default
    options = dict(config['model'], **quantization, **config['display'])
    options['apply-quantization-wrappers'] = options['activate-all-quantization'] == 'enable'
    options.update({'device': device, 'eval-num-workers': workers,
                    'eval-batch-size': runtime['validation_batch_size'],
                    'use-amp': runtime['use_amp'], 'validation-dir': str(validation_dir)})
    argv = []
    for key, value in options.items():
        action = actions[key]
        if isinstance(action, argparse._StoreTrueAction):
            if type(value) is not bool:
                raise ValueError(f'{key} must be true or false')
            if value:
                argv.append(action.option_strings[0])
        elif value is None:
            if action.default is not None:
                raise ValueError(f'{key} cannot be null')
        else:
            # JSON arrays/objects support per-channel scales and function overrides.
            argv.extend([action.option_strings[0], json.dumps(value) if isinstance(value, (dict, list)) else str(value)])
    args = parser.parse_args(argv)
    for output_key, input_key in (
            ('wo-output-requant', 'first-layernorm-input-requant'),
            ('mlp-fc2-output-requant', 'second-layernorm-input-requant')):
        if quantization[output_key] == 'enable' and quantization[input_key] != 'enable':
            raise ValueError(f'{output_key}="enable" requires {input_key}="enable" because it shares that input scale')
    output = output / 'Results'
    if not args.apply_quantization_wrappers or args.activate_all_quantization != 'enable':
        raise ValueError('QAT requires activate-all-quantization="enable"')
    if args.use_amp:
        raise ValueError('QAT requires runtime.use_amp=false')
    training = dict(config['training'], train_dir=train_dir, validation_dir=validation_dir,
                    output_dir=output, save_outputs=save_outputs)
    return {'argv': argv, 'training': training, 'dataset_root': dataset}
