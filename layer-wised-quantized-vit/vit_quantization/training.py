"""QAT fine-tuning with the notebook's validation quantization configuration."""
import json
import math
import time
from itertools import islice
from pathlib import Path
from types import MethodType

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from timm.data import create_transform, resolve_model_data_config

from .cli import _build_parser, _args_to_config_kwargs, _disable_warning_prints
from .quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights
from .model_loading import (
    load_vit_model, apply_quantization_wrappers,
)
from .quant_modules import I_ViT_layernorm, I_ViT_softmax, I_ViT_gelu, SoftmaxOutputRequantizer, GeluOutputRequantWrapper
from .scale_learning import project_scales, LearnedScale


THETA_LEARNING_RATE_MULTIPLIER = 1000.0


def _resolve_theta_multiplier(value):
    if value is None:
        return THETA_LEARNING_RATE_MULTIPLIER
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('theta_learning_rate_multiplier must be finite and positive, or None')
    return float(value)


def _resolve_scaling_multiplier(value):
    if value is None:
        return 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('scaling_factor_learning_rate_multiplier must be finite and positive, or None')
    return float(value)


def _build_training_optimizer(model, learning_rate, theta_learning_rate_multiplier=None,
                              scaling_factor_learning_rate_multiplier=None):
    theta_learning_rate_multiplier = _resolve_theta_multiplier(theta_learning_rate_multiplier)
    scaling_factor_learning_rate_multiplier = _resolve_scaling_multiplier(scaling_factor_learning_rate_multiplier)
    theta = [module.channel_exponents for module in model.modules()
             if (getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two'
                 or getattr(module, 'quantization_mode', None) == 'dependent')
             and module.channel_exponents.requires_grad]
    shared = [module.learned_scales['shared_scaling_factor'].value
              for module in model.modules()
              if getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two'
              and 'shared_scaling_factor' in getattr(module, 'learned_scales', {})
              and module.learned_scales['shared_scaling_factor'].value.requires_grad]
    shared_ids = {id(parameter) for parameter in shared}
    scales = [module.value for module in model.modules() if isinstance(module, LearnedScale)
              and module.value.requires_grad and id(module.value) not in shared_ids]
    accelerated_ids = {id(parameter) for parameter in theta + shared + scales}
    regular = [parameter for parameter in model.parameters()
               if parameter.requires_grad and id(parameter) not in accelerated_ids]
    groups = []
    if regular:
        groups.append(dict(params=regular, lr=learning_rate, name='model'))
    if theta:
        groups.append(dict(params=theta, lr=learning_rate * theta_learning_rate_multiplier,
                           name='channel_exponents'))
    if shared:
        groups.append(dict(params=shared, lr=learning_rate * scaling_factor_learning_rate_multiplier,
                           name='layernorm_shared_scales'))
    if scales:
        groups.append(dict(params=scales, lr=learning_rate * scaling_factor_learning_rate_multiplier,
                           name='quantization_scales'))
    return torch.optim.AdamW(groups, lr=learning_rate, weight_decay=0.0)


class _Surrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, quantized, reference):
        return quantized

    @staticmethod
    def backward(ctx, gradient):
        return None, gradient


class _RestoreForward:
    def __init__(self, module, original):
        self.module, self.original = module, original

    def remove(self):
        self.module.forward = self.original


def install_training_surrogates(model):
    """Use no-grad integer forwards and only retain the surrogate backward graph."""
    handles = []
    for module in model.modules():
        if isinstance(module, (SoftmaxOutputRequantizer, GeluOutputRequantWrapper)):
            module.retain_intermediates = False
        if not isinstance(module, (I_ViT_layernorm, I_ViT_softmax, I_ViT_gelu)):
            continue
        module.retain_intermediates = False
        original = module.forward

        def forward(self, x, _original=original):
            with torch.no_grad():
                output = _original(x)
            if not self.training or not torch.is_grad_enabled():
                return output
            if isinstance(self, I_ViT_layernorm):
                reference = self.layernorm(x)
            elif isinstance(self, I_ViT_softmax):
                reference = torch.softmax(x, dim=-1)
            else:
                reference = torch.nn.functional.gelu(x)
            return _Surrogate.apply(output, reference)

        module.forward = MethodType(forward, module)
        handles.append(_RestoreForward(module, original))
    return handles


def freeze_observers(model):
    """Prevent held-out validation images from updating calibration ranges."""
    def inactive(self, *args):
        return False
    for module in model.modules():
        for name in ('_runtime_observer_active', '_observer_active',
                     '_softmax_output_observer_active'):
            if hasattr(module, name):
                setattr(module, name, MethodType(inactive, module))


def _limited(dataset, limit):
    if limit is None:
        return dataset
    if limit < 1:
        raise ValueError('Image limits must be positive or None.')
    return Subset(dataset, range(min(limit, len(dataset))))


def _validate_epoch(model, loader, criterion, device):
    # Restore observer methods so validation never disables later calibration.
    names = ('_runtime_observer_active', '_observer_active',
             '_softmax_output_observer_active')
    originals = [(module, name, name in module.__dict__, module.__dict__.get(name))
                 for module in model.modules() for name in names if hasattr(module, name)]
    was_training = model.training
    try:
        freeze_observers(model)
        model.eval()
        seen = top1 = top5 = 0
        loss_sum = 0.0
        with torch.no_grad():
            for step, (images, targets) in enumerate(loader, 1):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = model(images)
                loss_sum += criterion(logits, targets).item() * len(targets)
                matches = logits.topk(min(5, logits.shape[1]), dim=1).indices.eq(targets[:, None])
                seen += len(targets)
                top1 += matches[:, 0].sum().item()
                top5 += matches.any(1).sum().item()
        return dict(validation_images=seen, validation_loss=loss_sum / seen,
                    validation_top1_accuracy_percent=100 * top1 / seen,
                    validation_top5_accuracy_percent=100 * top5 / seen)
    finally:
        for module, name, had_override, original in originals:
            if had_override:
                setattr(module, name, original)
            else:
                delattr(module, name)
        model.train(was_training)


def format_training_statistics(history, parameters):
    headers = ('Epoch', 'Train Loss', 'Train Acc', 'Val Loss', 'Val Top-1', 'Val Top-5')
    def metric(row, key, precision, percent=False):
        value = row.get(key)
        return 'pending' if value is None else format(value, precision) + ('%' if percent else '')
    rows = [(str(row['epoch']), format(row['loss'], '.2f'),
             format(row['training_accuracy_percent'], '.1f') + '%',
             metric(row, 'validation_loss', '.2f'),
             metric(row, 'validation_top1_accuracy_percent', '.1f', True),
             metric(row, 'validation_top5_accuracy_percent', '.1f', True))
            for row in history]
    widths = [max([len(header)] + [len(row[i]) for row in rows])
              for i, header in enumerate(headers)]
    def line(row):
        return '| ' + ' | '.join(value.ljust(width) for value, width in zip(row, widths)) + ' |'
    parameter_lines = ['Training parameters'] + [
        '{}: {}'.format(name, value) for name, value in parameters.items()
    ]
    table_lines = [line(headers), line(tuple('-' * width for width in widths))]
    return '\n'.join(parameter_lines + [''] + table_lines + [line(row) for row in rows])


def save_training_statistics(path, history, parameters):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(format_training_statistics(history, parameters) + '\n', encoding='utf-8')
    temporary.replace(path)


def train_from_validation_options(argv, *, train_dir, validation_dir, output_dir,
                                  save_outputs=True, epochs=30, learning_rate=1e-6,
                                  theta_learning_rate_multiplier=None,
                                  scaling_factor_learning_rate_multiplier=None,
                                  max_train_images=None, max_validation_images=None,
                                  train_batch_size=32,
                                  training_early_stop_batch=None, training_early_stop_epoch=None,
                                  layerwise=None):
    """Train and evaluate on held-out validation_dir after each epoch."""
    theta_learning_rate_multiplier = _resolve_theta_multiplier(theta_learning_rate_multiplier)
    scaling_factor_learning_rate_multiplier = _resolve_scaling_multiplier(scaling_factor_learning_rate_multiplier)
    if layerwise and layerwise.get('enabled'):
        from .layerwise_training import train_layerwise
        return train_layerwise(argv, train_dir=train_dir, validation_dir=validation_dir,
            output_dir=output_dir, layerwise=layerwise, save_outputs=save_outputs,
            learning_rate=learning_rate, theta_learning_rate_multiplier=theta_learning_rate_multiplier,
            scaling_factor_learning_rate_multiplier=scaling_factor_learning_rate_multiplier,
            train_batch_size=train_batch_size,
            max_train_images=max_train_images, max_validation_images=max_validation_images,
            training_early_stop_batch=training_early_stop_batch,
            training_early_stop_epoch=training_early_stop_epoch)

    if epochs < 1 or learning_rate <= 0:
        raise ValueError('epochs and learning_rate must be positive.')
    for name, limit in [('training_early_stop_batch', training_early_stop_batch),
                        ('training_early_stop_epoch', training_early_stop_epoch)]:
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(name + ' must be a positive integer or None.')
    run_epochs = min(epochs, training_early_stop_epoch) if training_early_stop_epoch is not None else epochs
    args = _build_parser().parse_args(argv)
    train_batch_size = args.eval_batch_size if train_batch_size is None else train_batch_size
    if train_batch_size < 1:
        raise ValueError('Training batch size must be positive.')
    if not args.apply_quantization_wrappers or args.activate_all_quantization != 'enable':
        raise ValueError('QAT configuration must enable quantization wrappers and activate-all-quantization.')
    if args.use_amp:
        raise ValueError('QAT currently requires USE_AMP=False for integer approximations.')
    if args.disable_warning_print:
        _disable_warning_prints()
    if Path(train_dir).resolve() == Path(validation_dir).resolve():
        raise ValueError('Training and validation must use different directories.')
    output_dir = Path(output_dir)
    parameters = {'Epochs': run_epochs, 'Training batch size': train_batch_size,
                  'Validation batch size': args.eval_batch_size,
                  'Learning rate': format(learning_rate, '.6g'),
                  'Theta learning rate': format(learning_rate * theta_learning_rate_multiplier, '.6g'),
                  'Scaling factor learning rate': format(learning_rate * scaling_factor_learning_rate_multiplier, '.6g'),
                  'LayerNorm shared scale learning rate': format(learning_rate * scaling_factor_learning_rate_multiplier, '.6g')}
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        from .training_parameters import save_training_parameter_table
        save_training_parameter_table(output_dir / 'quantization_parameters.txt', argv)
        save_training_statistics(output_dir / 'Training_statistics.txt', [], parameters)
    started = time.perf_counter()
    device = torch.device(args.device)
    config = build_vit_config(**_args_to_config_kwargs(args))
    print('Loading QAT model with configured quantization settings...', flush=True)
    model = load_vit_model(args.model_name, pretrained=args.pretrained,
                           num_classes=args.num_classes, device=args.device,
                           timm_name=args.timm_model_name)
    if args.initialize_scales_from_model:
        config = initialize_vit_config_from_pretrained_weights(config, model)
    model = apply_quantization_wrappers(model, config).to(device)
    # Use the configured model preprocessing. Training order is shuffled, without augmentation.
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    training = ImageFolder(str(train_dir), transform=transform)
    validation = ImageFolder(str(validation_dir), transform=transform)
    if training.class_to_idx != validation.class_to_idx:
        raise ValueError('Train and validation class mappings must match.')
    if len(training.classes) != args.num_classes:
        raise ValueError('Dataset class count does not match model num_classes.')
    train_data = _limited(training, max_train_images)
    validation_data = _limited(validation, max_validation_images)
    options = dict(num_workers=args.eval_num_workers,
                   pin_memory=device.type == 'cuda')
    train_loader = DataLoader(train_data, batch_size=train_batch_size, shuffle=True,
                              persistent_workers=args.eval_num_workers > 0, **options)
    validation_loader = DataLoader(validation_data, batch_size=args.eval_batch_size,
                                   shuffle=False, **options)
    run_batches = (min(len(train_loader), training_early_stop_batch)
                   if training_early_stop_batch is not None else len(train_loader))
    handles = install_training_surrogates(model)
    optimizer = _build_training_optimizer(model, learning_rate, theta_learning_rate_multiplier, scaling_factor_learning_rate_multiplier)
    criterion = torch.nn.CrossEntropyLoss()
    history = []
    from .scale_report import BestScaleReport
    best_scale_report = BestScaleReport(model)
    from .layernorm_progress import LayerNormProgress
    layernorm_progress = LayerNormProgress(model, output_dir) if save_outputs else None
    parameters = {
        'Epochs': run_epochs,
        'Batches per epoch': run_batches,
        'Available training batches': len(train_loader),
        'Training samples per epoch': min(len(train_data), run_batches * train_batch_size),
        'Validation samples per epoch': len(validation_data),
        'Training batch size': train_batch_size,
        'Validation batch size': args.eval_batch_size,
        'Learning rate': format(learning_rate, '.6g'),
        'Theta learning rate': format(learning_rate * theta_learning_rate_multiplier, '.6g'),
        'Scaling factor learning rate': format(learning_rate * scaling_factor_learning_rate_multiplier, '.6g'),
                  'LayerNorm shared scale learning rate': format(learning_rate * scaling_factor_learning_rate_multiplier, '.6g'),
    }
    if save_outputs:
        save_training_statistics(output_dir / 'Training_statistics.txt', history, parameters)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    print('QAT: {} training images, {} validation images, {} epochs, lr={}'.format(
        len(train_data), len(validation_data), run_epochs, learning_rate), flush=True)
    if any(group.get('name') == 'channel_exponents' for group in optimizer.param_groups):
        print('Theta learning rate: {:.6g} ({:g}x base rate)'.format(
            learning_rate * theta_learning_rate_multiplier, theta_learning_rate_multiplier), flush=True)
    print('Scaling factor learning rate: {:.6g} ({:g}x base rate)'.format(
        learning_rate * scaling_factor_learning_rate_multiplier, scaling_factor_learning_rate_multiplier), flush=True)
    if shared_groups := [group for group in optimizer.param_groups if group.get('name') == 'layernorm_shared_scales']:
        print('LayerNorm shared scale learning rate: {:.6g}'.format(shared_groups[0]['lr']), flush=True)
    print('Training batch={} | validation batch={}'.format(
        train_batch_size, args.eval_batch_size), flush=True)
    print('Training limits: {} epochs; {} batches per epoch (available: {}).'.format(
        run_epochs, run_batches, len(train_loader)), flush=True)
    print('Training Has been started...', flush=True)
    try:
        for epoch in range(run_epochs):
            model.train()
            loss_sum = correct = seen = 0
            for step, (images, targets) in enumerate(islice(train_loader, run_batches), 1):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss.')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                project_scales(model)
                if layernorm_progress is not None:
                    layernorm_progress.update(epoch + 1, step)
                optimizer.zero_grad(set_to_none=True)
                seen += len(targets)
                batch_loss_value = loss.item()
                loss_sum += batch_loss_value * len(targets)
                batch_correct = (logits.detach().argmax(1) == targets).sum().item()
                correct += batch_correct
                if step == 1 or step % 100 == 0 or step == run_batches:
                    if save_outputs:
                        partial = dict(epoch=epoch + 1, loss=loss_sum / seen,
                                       training_accuracy_percent=100 * correct / seen)
                        save_training_statistics(output_dir / 'Training_statistics.txt',
                                                 history + [partial], parameters)
                if step % 100 == 0 or step == run_batches:
                    print('Train epoch {}/{} | batch {}/{} | loss={:.5f} | accuracy={:6.2f}%'.format(
                        epoch + 1, run_epochs, step, run_batches, loss_sum / seen,
                        100 * correct / seen), flush=True)
                del logits, loss, images, targets
            print(flush=True)
            if layernorm_progress is not None:layernorm_progress.flush()
            history.append(dict(epoch=epoch + 1, batches=run_batches, images=seen, loss=loss_sum / seen,
                                training_accuracy_percent=100 * correct / seen))
            validation_metrics = _validate_epoch(model, validation_loader, criterion, device)
            history[-1].update(validation_metrics)
            if save_outputs:
                from .training_plot import save_best_validation_accuracy
                save_best_validation_accuracy(history, output_dir)
                save_training_statistics(output_dir / 'Training_statistics.txt', history, parameters)
            best_scale_report.update(
                model, epoch + 1, validation_metrics['validation_top1_accuracy_percent'],
                output_dir if save_outputs else None)
            if save_outputs:
                from .training_plot import save_validation_progress
                save_validation_progress(history, output_dir)
            from .input_wrapper import export_input_quantization_config
            export_input_quantization_config(model, config)
    finally:
        if layernorm_progress is not None:
            layernorm_progress.close()
        best_scale_report.close()
        for handle in handles:
            handle.remove()
    freeze_observers(model)
    model.eval()
    metrics = dict(training=history, **validation_metrics,
                   elapsed_seconds=time.perf_counter() - started)
    best = max(history, key=lambda row: row['validation_top1_accuracy_percent'])
    metrics['best_validation_epoch'] = best['epoch']
    metrics['best_validation_top1_accuracy_percent'] = best['validation_top1_accuracy_percent']
    table = format_training_statistics(history, parameters)
    print('\n' + table, flush=True)
    if save_outputs:
        save_training_statistics(output_dir / 'Training_statistics.txt', history, parameters)
    if device.type == 'cuda':
        metrics['peak_cuda_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 1024**3
        metrics['peak_cuda_reserved_gib'] = torch.cuda.max_memory_reserved(device) / 1024**3
    print(json.dumps(metrics, indent=2), flush=True)
    return model, config, metrics
