"""Quantize flattened image patches before the embedding projection."""
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from .scale_learning import fake_quantize, register_scale, resolve_scale


class ModelInputQuantizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.enabled = config.get('quantization_enabled', True)
        self.bitwidth = int(config.get('input_bitwidth', 8))
        self.scaling_mode = config.get('scaling_mode', 'calibration')
        self.granularity = config.get('granularity', 'per_tensor')
        if self.granularity not in ('per_tensor', 'per_row'):
            raise ValueError('input granularity must be per_tensor or per_row')
        self.register_buffer('scaling_factor', torch.as_tensor(config.get('scaling_factor', 1.0), dtype=torch.float32).clone())
        if self.scaling_mode not in ('calibration', 'trainable', 'fixed'):
            raise ValueError('input scaling_mode must be calibration, trainable, or fixed')
        register_scale(self, 'scaling_factor', self.scaling_mode == 'trainable')
        self.register_buffer('runtime_observed_range', torch.tensor(0.0))
        self.register_buffer('runtime_calibration_steps', torch.tensor(0, dtype=torch.long))

    def _runtime_observer_active(self):
        return (self.scaling_mode == 'calibration' or
                (self.scaling_mode == 'trainable' and self.runtime_calibration_steps.item() == 0))

    def forward(self, x):
        if not self.enabled:
            return x
        if self.granularity == 'per_row':
            if x.ndim != 3:
                raise ValueError('per_row input quantization requires flattened patches shaped (B,N,F)')
            shape = (1, x.shape[1], 1)
            if self.scaling_factor.numel() == 1:
                self.scaling_factor = self.scaling_factor.expand(shape).clone()
            if self.scaling_factor.shape != shape:
                raise ValueError('per_row input quantization requires a stable number of patches')
            if self.runtime_observed_range.shape != shape:
                self.runtime_observed_range = self.runtime_observed_range.expand(shape).clone()
        qmax = 2 ** (self.bitwidth - 1) - 1
        if self._runtime_observer_active():
            with torch.no_grad():
                values = x.detach().float().abs()
                observed = (values.amax(dim=(0, 2), keepdim=True)
                            if self.granularity == 'per_row' else values.amax()).clamp_min(1e-8)
                self.runtime_observed_range.copy_(torch.maximum(self.runtime_observed_range, observed))
                self.scaling_factor.copy_(self.runtime_observed_range / qmax)
                self.runtime_calibration_steps.add_(1)
        scale = resolve_scale(self, 'scaling_factor', self.scaling_factor)
        with torch.no_grad():
            self.scaling_factor.copy_(scale.detach())
        return fake_quantize(x.float(), scale, -qmax - 1, qmax).to(x.dtype)


def _quantize_input(model, args, kwargs):
    quantizer = model.input_quantizer
    if args:
        args = (quantizer(args[0]),) + args[1:]
    elif 'x' in kwargs:
        kwargs = dict(kwargs, x=quantizer(kwargs['x']))
    else:
        raise ValueError('Expected the model input as the first argument or x= tensor.')
    if quantizer.enabled:
        projection = getattr(getattr(model, 'patch_embed', None), 'proj', None)
        projection = getattr(projection, 'projection_module', projection)
        if hasattr(projection, 'set_input_scaling_factor'):
            projection.set_input_scaling_factor(quantizer.scaling_factor)
    return args, kwargs


def _quantize_patches(projection, args, kwargs, *, quantizer):
    if not quantizer.enabled:
        return args, kwargs
    x = args[0] if args else kwargs['input']
    kernel = tuple(projection.weight.shape[-2:])
    # All supported ViT/DeiT patch projections use non-overlapping patches.
    if tuple(projection.stride) != kernel or any(projection.padding) or tuple(projection.dilation) != (1, 1):
        raise ValueError('Flattened patch input quantization requires non-overlapping patch projection')
    patches = F.unfold(x, kernel_size=kernel, stride=kernel).transpose(1, 2)
    patches = quantizer(patches)
    # Restore the layout expected by the existing convolutional projection.
    x = F.fold(patches.transpose(1, 2), output_size=x.shape[-2:], kernel_size=kernel, stride=kernel)
    if hasattr(projection, 'set_input_scaling_factor'):
        projection.set_input_scaling_factor(quantizer.scaling_factor)
    if args:
        return (x,) + args[1:], kwargs
    return args, dict(kwargs, input=x)


def apply_input_quantization(model, config):
    if hasattr(model, 'input_quantizer'):
        return model
    model.add_module('input_quantizer', ModelInputQuantizer(config.get('model_input', {})))
    projection = getattr(getattr(model, 'patch_embed', None), 'proj', None)
    if getattr(projection, 'quantization_mode', None) == 'dependent':
        projection.set_input_quantizer(model.input_quantizer)
    projection = getattr(projection, 'projection_module', projection)
    if hasattr(projection, 'set_input_quantizer'):
        projection.set_input_quantizer(model.input_quantizer)
    if projection is None:
        model.register_forward_pre_hook(_quantize_input, with_kwargs=True)
    else:
        projection.register_forward_pre_hook(
            partial(_quantize_patches, quantizer=model.input_quantizer), with_kwargs=True)

    return model


def export_input_quantization_config(model, config):
    """Snapshot device buffers only when exporting, avoiding per-batch CPU sync."""
    quantizer = getattr(model, 'input_quantizer', None)
    if isinstance(quantizer, ModelInputQuantizer) and quantizer.enabled:
        config['model_input']['scaling_factor'] = quantizer.scaling_factor.detach().cpu().tolist()
        config['model_input']['symmetric_real_range'] = (
            quantizer.scaling_factor.detach() * (2 ** (quantizer.bitwidth - 1) - 1)).cpu().tolist()
        from .model_loading import _sync_input_dependent_embedding_config
        _sync_input_dependent_embedding_config(config)
