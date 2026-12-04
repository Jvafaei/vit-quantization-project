import copy
import warnings
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Parameter
from types import MethodType

from .scale_learning import unsigned_exponent_ste, logarithmic_fake_quantize, fake_quantize, register_scale, resolve_scale, current_scale


def _linear_activation_scale(source):
    # Channel power-of-two factors can be aligned to the common accumulator base.
    if getattr(source, 'quantization_scheme', None) == 'shared-scale-power-of-two':
        return current_scale(source, 'shared_scaling_factor')
    return getattr(source, 'scaling_factor', None)


class ViTQuantWeightWrapper(Module):
    """
    Symmetric weight fake-quant wrapper for ViT/DeiT Linear and Conv2d layers.
    """

    def __init__(self, module=None, quant_config=None, bias_quant_config=None):
        super(ViTQuantWeightWrapper, self).__init__()
        self.module_type = None
        self.quant_config = None
        self.weight_bitwidth = 8
        self.weight_scaling_granularity = "per_tensor"
        self.weight_scaling_mode = "calibration"
        self.trainable_scaling_range = False
        self.weight_quantization_enabled = True
        self.bias_quant_config = None
        self.bias_quantization_enabled = True

        if module is not None:
            self.set_param(module, quant_config, bias_quant_config)

    def __repr__(self):
        return "{}(module_type={}, weight_bitwidth={}, weight_scaling_granularity={})".format(
            self.__class__.__name__,
            self.module_type,
            self.weight_bitwidth,
            self.weight_scaling_granularity,
        )

    def set_param(self, module, quant_config, bias_quant_config=None):
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            raise TypeError("ViTQuantWeightWrapper supports nn.Linear and nn.Conv2d only")

        self.module_type = "linear" if isinstance(module, nn.Linear) else "conv2d"
        self.quant_config = copy.deepcopy(quant_config or {})
        self.bias_quant_config = copy.deepcopy(bias_quant_config or {})
        self.bias_scaling_mode = self.bias_quant_config.get("scaling_mode", "detached")
        if self.bias_scaling_mode not in ('detached', 'trainable'):
            raise ValueError('bias scaling mode must be detached or trainable')
        self.weight_quantization_enabled = _config_enabled(self.quant_config)
        self.bias_quantization_enabled = _config_enabled(self.bias_quant_config)
        self.weight_bitwidth = int(
            self.quant_config.get(
                "weight_bitwidth",
                self.quant_config.get("embedding_weight_bitwidth", 8),
            )
        )
        self.weight_scaling_granularity = self.quant_config.get(
            "weight_scaling_granularity",
            self.quant_config.get("embedding_weight_scaling_granularity", "per_tensor"),
        )
        self.weight_scaling_mode = self.quant_config.get(
            "weight_scaling_mode",
            self.quant_config.get("embedding_weight_scaling_mode", "calibration"),
        )
        self.trainable_scaling_range = self.weight_scaling_mode == "trainable"

        self.weight = Parameter(module.weight.detach().clone())
        self.bias = Parameter(module.bias.detach().clone()) if module.bias is not None else None

        if isinstance(module, nn.Linear):
            self.in_features = module.in_features
            self.out_features = module.out_features
        else:
            self.stride = module.stride
            self.padding = module.padding
            self.dilation = module.dilation
            self.groups = module.groups

        scaling_range = self._read_or_measure_symmetric_range(self.weight)
        self.register_buffer("weight_symmetric_range", scaling_range)
        scaling_factor = self._scaling_factor_from_range(
            self.weight_symmetric_range
        ).detach().clone()
        self.register_buffer("weight_scaling_factor", scaling_factor)
        self.register_buffer("weight_integer", torch.zeros_like(self.weight))
        if self.bias is not None and self.bias_quantization_enabled:
            bias_scale = torch.as_tensor(
                self.bias_quant_config.get("scaling_factor", 1.0),
                dtype=self.bias.dtype,
                device=self.bias.device,
            )
            input_scale = torch.as_tensor(
                self.bias_quant_config.get("activation_scaling_factor", 1.0),
                dtype=self.bias.dtype,
                device=self.bias.device,
            )
            self.register_buffer("input_scaling_factor", input_scale.detach().clone())
            self.register_buffer("bias_scaling_factor", bias_scale)
            self.register_buffer("bias_integer", torch.zeros_like(self.bias))
        register_scale(self, "weight_scaling_factor", self.trainable_scaling_range)

    def set_input_quantizer(self, quantizer):
        object.__setattr__(self, '_input_quantizer', quantizer)

    def set_input_scaling_factor(self, scaling_factor):
        if self.bias is None or not self.bias_quantization_enabled:
            return
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=self.bias.dtype,
            device=self.bias.device,
        )
        if not hasattr(self, "input_scaling_factor"):
            self.register_buffer(
                "input_scaling_factor",
                scaling_factor.detach().clone(),
            )
            return
        if self.input_scaling_factor.shape != scaling_factor.shape:
            del self.input_scaling_factor
            self.register_buffer(
                "input_scaling_factor",
                scaling_factor.detach().clone(),
            )
        else:
            self.input_scaling_factor.copy_(scaling_factor.detach())

    def _read_or_measure_symmetric_range(self, weight):
        symmetric_real_range = self.quant_config.get("symmetric_real_range")
        if symmetric_real_range is not None:
            return torch.as_tensor(symmetric_real_range, dtype=weight.dtype, device=weight.device)

        scaling_factor = self.quant_config.get(
            "weight_scaling_factor",
            self.quant_config.get("embedding_weight_scaling_factor"),
        )
        scaling_mode = self.quant_config.get(
            "weight_scaling_mode",
            self.quant_config.get("embedding_weight_scaling_mode"),
        )
        if (
            scaling_factor is not None
            and scaling_mode is None
        ):
            scale = torch.as_tensor(scaling_factor, dtype=weight.dtype, device=weight.device)
            qmax = 2 ** (self.weight_bitwidth - 1) - 1
            return torch.clamp(scale.abs() * qmax, min=1e-8)

        with torch.no_grad():
            if self.weight_scaling_granularity == "per_tensor":
                return torch.clamp(weight.detach().abs().max(), min=1e-8).view(1)
            if self.weight_scaling_granularity == "per_row":
                if self.module_type == "linear":
                    return torch.clamp(weight.detach().abs().max(dim=1).values, min=1e-8)
                return torch.clamp(weight.detach().abs().amax(dim=(1, 2, 3)), min=1e-8)
        raise ValueError("unknown weight granularity: {}".format(
            self.weight_scaling_granularity
        ))

    def _scaling_factor_from_range(self, symmetric_range):
        qmax = 2 ** (self.weight_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _reshape_qparam(self, value):
        if self.weight_scaling_granularity == "per_tensor":
            return value.view(1)
        if self.module_type == "linear":
            return value.view(-1, 1)
        return value.view(-1, 1, 1, 1)

    def quantized_weight(self):
        if not self.weight_quantization_enabled:
            return self.weight
        scale = self._scaling_factor_from_range(self.weight_symmetric_range)
        if self.trainable_scaling_range and not self.learned_scales["weight_scaling_factor"].initialized.item():
            with torch.no_grad():
                dims = tuple(range(1, self.weight.ndim))
                real_range = (self.weight.detach().abs().amax().reshape_as(scale)
                              if self.weight_scaling_granularity == "per_tensor"
                              else self.weight.detach().abs().amax(dim=dims))
                scale = real_range.clamp_min(1e-8) / (2 ** (self.weight_bitwidth - 1) - 1)
        scale = resolve_scale(self, "weight_scaling_factor", scale)
        self.weight_scaling_factor.copy_(scale.detach().to(
            device=self.weight_scaling_factor.device,
            dtype=self.weight_scaling_factor.dtype,
        ))
        qmax = 2 ** (self.weight_bitwidth - 1) - 1
        qmin = -qmax - 1

        scale = torch.clamp(scale, min=1e-8)
        scale_view = self._reshape_qparam(scale)
        weight_integer = torch.round(self.weight / scale_view)
        weight_integer = torch.clamp(weight_integer, qmin, qmax)
        self.weight_integer.copy_(weight_integer.detach())

        dequant_weight = weight_integer * scale_view
        return fake_quantize(self.weight, scale_view, qmin, qmax)

    def _current_weight_scaling_factor(self):
        return current_scale(self, "weight_scaling_factor")

    def _sync_bias_scaling_factor(self):
        if self.bias is None or not self.bias_quantization_enabled:
            return
        if not hasattr(self, "bias_scaling_factor"):
            return
        activation_scale = getattr(self, "input_scaling_factor", None)
        source = getattr(self, '_input_quantizer', None)
        if self.bias_scaling_mode == 'trainable' and source is not None and source.enabled:
            activation_scale = current_scale(source)
        if activation_scale is None:
            activation_scale = torch.as_tensor(
                self.bias_quant_config.get("activation_scaling_factor", 1.0),
                dtype=self.bias.dtype,
                device=self.bias.device,
            )
        activation_scale = activation_scale.to(self.bias)
        weight_scale = self._current_weight_scaling_factor().to(self.bias)
        if self.bias_scaling_mode != 'trainable':
            activation_scale = activation_scale.detach()
            weight_scale = weight_scale.detach()
        if self.module_type == 'conv2d' and activation_scale.ndim == 3:
            target_scale = activation_scale * weight_scale.reshape(1, 1, -1)
            target_scale = target_scale.clamp_min(1e-8)
            self.bias_scaling_factor = target_scale.detach().clone()
            self.bias_scaling_granularity = ('per_row_per_column'
                if self.weight_scaling_granularity == 'per_row' else 'per_row')
            return target_scale
        if self.module_type == 'linear' and self.bias_quant_config.get('source_activation_scale_param', '').endswith(('.norm2.output_requant', '.mlp.act.requant')):
            row_scaled = self.bias_quant_config.get('activation_scaling_granularity', 'per_tensor') == 'per_row'
            column_scaled = self.weight_scaling_granularity == 'per_row'
            if row_scaled:
                target_scale = activation_scale.reshape(-1, 1) * weight_scale.reshape(1, -1)
                self.bias_scaling_granularity = 'per_row_per_column' if column_scaled else 'per_row'
            else:
                target_scale = activation_scale.reshape(1) * weight_scale
                self.bias_scaling_granularity = 'per_column' if column_scaled else 'per_tensor'
            target_scale = target_scale.clamp_min(1e-8)
            if self.bias_scaling_factor.shape != target_scale.shape:
                self.bias_scaling_factor = target_scale.detach().clone()
            else:
                self.bias_scaling_factor.copy_(target_scale.detach())
            return target_scale
        if self.module_type == 'conv2d':
            self.bias_scaling_granularity = ('per_column'
                if self.weight_scaling_granularity == 'per_row' else 'per_tensor')
        if activation_scale.numel() != 1:
            activation_scale = torch.clamp(
                activation_scale.abs().max(),
                min=1e-8,
            ).view(1)
        target_scale = torch.clamp(activation_scale, min=1e-8) * torch.clamp(
            weight_scale,
            min=1e-8,
        )
        if target_scale.numel() not in (1, self.bias.numel()):
            target_scale = torch.clamp(
                target_scale.abs().max(),
                min=1e-8,
            ).view(1)
        if self.bias_scaling_factor.shape != target_scale.shape:
            del self.bias_scaling_factor
            self.register_buffer(
                "bias_scaling_factor",
                target_scale.detach().clone(),
            )
        else:
            self.bias_scaling_factor.copy_(target_scale.detach())
        return target_scale

    def quantized_bias(self):
        if self.bias is None:
            return None
        if not self.bias_quantization_enabled:
            return self.bias
        if not hasattr(self, "bias_scaling_factor"):
            return self.bias
        live_scale = self._sync_bias_scaling_factor()
        source_scale = live_scale if self.bias_scaling_mode == 'trainable' else self.bias_scaling_factor
        scale = torch.clamp(
            source_scale.to(device=self.bias.device, dtype=self.bias.dtype),
            min=1e-8,
        )
        if scale.numel() == 1:
            scale = scale.repeat(self.bias.numel())
        bias_bitwidth = self.bias_quant_config.get(
            "bias_bitwidth",
            self.bias_quant_config.get("embedding_bias_bitwidth",
            self.weight_bitwidth,
            ),
        )
        qmax = 2 ** (int(bias_bitwidth) - 1) - 1
        qmin = -qmax - 1
        bias_integer = torch.round(self.bias / scale)
        bias_integer = torch.clamp(bias_integer, qmin, qmax)
        if self.bias_integer.shape != bias_integer.shape:
            self.bias_integer = bias_integer.detach().clone()
        else:
            self.bias_integer.copy_(bias_integer.detach())
        if self.bias_scaling_mode == 'trainable':
            return fake_quantize(self.bias.expand_as(bias_integer), scale, qmin, qmax)
        dequant_bias = bias_integer * scale
        return self.bias + (dequant_bias - self.bias).detach()

    def forward(self, x):
        weight = self.quantized_weight()
        bias = self.quantized_bias() if self.bias_quantization_enabled else self.bias
        if self.module_type == "linear":
            if bias is not None and bias.ndim > 1:
                return F.linear(x, weight, None) + bias
            return F.linear(x, weight, bias)
        if bias is not None and bias.ndim == 3:
            output = F.conv2d(x, weight, None, self.stride, self.padding, self.dilation, self.groups)
            return output + bias.transpose(1, 2).reshape(1, output.shape[1], *output.shape[-2:])
        return F.conv2d(x, weight, bias, self.stride, self.padding, self.dilation, self.groups)


class ProjectionOutputRequantWrapper(Module):
    """
    Symmetric signed requantization immediately after a projection module.
    """

    def __init__(self, projection_module, requant_config=None):
        super(ProjectionOutputRequantWrapper, self).__init__()
        self.projection_module = projection_module
        self.requant_config = copy.deepcopy(requant_config or {})
        self.enabled = _config_enabled(self.requant_config)
        self.output_bitwidth = int(
            self.requant_config.get("output_bitwidth", 8)
        )
        self.requantize_after_concat = False
        self.quantization_mode = self.requant_config.get('quantization_mode', 'independent')
        if self.quantization_mode not in ('independent', 'dependent'):
            raise ValueError('embedding output quantization mode must be independent or dependent')
        self.exponent_bitwidth = self.requant_config.get('exponent_bitwidth', 4)
        if type(self.exponent_bitwidth) is not int or not 1 <= self.exponent_bitwidth <= 6:
            raise ValueError('embedding output exponent bitwidth must be between 1 and 6')
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        supported = ('per_tensor', 'per_column') if self.quantization_mode == 'independent' else (
            'per_tensor', 'per_column', 'per_row', 'per_row_per_column')
        if self.granularity not in supported:
            raise ValueError("projection output granularity must be per_tensor or per_column")
        self.scaling_mode = self.requant_config.get("scaling_mode", "calibration")
        supported_modes = ('calibration', 'trainable') if self.quantization_mode == 'independent' else ('detached', 'trainable')
        if self.scaling_mode not in supported_modes:
            raise ValueError("unknown projection output scaling mode: {}".format(
                self.scaling_mode
            ))
        self.trainable = self.scaling_mode == "trainable"

        symmetric_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer("output_symmetric_range", symmetric_range)
        self.register_buffer(
            "scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer("output_integer", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(1, dtype=torch.float32))
        if self.quantization_mode == 'dependent':
            self.channel_exponents = Parameter(torch.zeros(1))
            self.register_buffer('dependent_initialized', torch.tensor(False))
            object.__setattr__(self, '_input_quantizer', None)
        else:
            register_scale(self, "scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        qmax = 2 ** (self.output_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _set_scale_buffer(self, name, value):
        current = getattr(self, name)
        if current.shape != value.shape:
            setattr(self, name, value.detach().clone())
        else:
            current.copy_(value.detach().to(current))

    def _scale_view(self, scale, x):
        if self.granularity == "per_tensor":
            return scale.reshape(1)
        if self.quantization_mode == 'dependent':
            if x.ndim == 3:
                return scale
            channels, height, width = x.shape[1:]
            return scale.expand(1, height * width, channels).transpose(1, 2).reshape(1, channels, height, width)
        if x.ndim == 4 and scale.numel() == x.shape[1]:
            return scale.reshape(1, -1, 1, 1)
        if x.ndim == 3 and scale.numel() == x.shape[2]:
            return scale.reshape(1, 1, -1)
        raise ValueError("per_column embedding output expects a fixed channel count")

    def _update_runtime_range(self, x):
        with torch.no_grad():
            if self.granularity == "per_tensor":
                batch_range = x.detach().abs().amax().clamp_min(1e-8).view(1)
            elif x.ndim == 4:
                batch_range = x.detach().abs().amax(dim=(0, 2, 3)).clamp_min(1e-8)
            elif x.ndim == 3:
                batch_range = x.detach().abs().amax(dim=(0, 1)).clamp_min(1e-8)
            else:
                raise ValueError("per_column embedding output expects BCHW or BNC")
            if self.runtime_calibration_steps.item() and self.runtime_observed_range.shape != batch_range.shape:
                raise ValueError("embedding output channel count must remain fixed")
            observed = torch.maximum(self.runtime_observed_range, batch_range)
            self._set_scale_buffer('runtime_observed_range', observed)
            self._set_scale_buffer('output_symmetric_range', observed)
            self._set_scale_buffer('scaling_factor', self._scaling_from_range(observed))
            self.runtime_calibration_steps.add_(1)

    def set_input_quantizer(self, quantizer):
        # Reference the existing root module without registering its parameters twice.
        object.__setattr__(self, '_input_quantizer', quantizer)

    def _dependent_base_scale(self, x):
        from .quantization_config import _embedding_bias_granularity
        if self._input_quantizer is None:
            raise RuntimeError('Dependent embedding output requires its model input quantizer connection')
        input_quantizer = self._input_quantizer
        input_scale = current_scale(input_quantizer) if input_quantizer.enabled else x.new_tensor(1.)
        row_scaled = input_quantizer.enabled and input_quantizer.granularity == 'per_row'
        weight_quantized = getattr(self.projection_module, 'weight_quantization_enabled', False)
        weight_scale = (self.projection_module._current_weight_scaling_factor()
                        if weight_quantized else x.new_tensor(1.))
        column_scaled = weight_quantized and self.projection_module.weight_scaling_granularity == 'per_row'
        self.granularity = _embedding_bias_granularity(
            'per_row' if row_scaled else 'per_tensor', 'per_row' if column_scaled else 'per_tensor')
        input_scale = input_scale.to(x).reshape(1, -1, 1)
        weight_scale = weight_scale.to(x).reshape(1, 1, -1)
        base = (input_scale * weight_scale).clamp_min(torch.finfo(x.dtype).tiny)
        return base if self.scaling_mode == 'trainable' else base.detach()

    def _dependent_scale(self, x):
        base = self._dependent_base_scale(x)
        if not bool(self.dependent_initialized.item()):
            with torch.no_grad():
                values = x.detach().abs()
                if x.ndim == 4:
                    values = values.flatten(2).transpose(1, 2)
                if self.granularity == 'per_tensor':
                    observed = values.amax().reshape(1, 1, 1)
                else:
                    dims = {'per_column': (0, 1), 'per_row': (0, 2), 'per_row_per_column': (0,)}[self.granularity]
                    observed = values.amax(dim=dims, keepdim=True)
                ideal = observed.clamp_min(torch.finfo(x.dtype).tiny) / (2 ** (self.output_bitwidth - 1) - 1)
                initial = torch.log2(ideal / base.detach()).ceil().clamp(0, 2 ** self.exponent_bitwidth - 1)
                # Preserve the Parameter object already registered with the optimizer.
                self.channel_exponents.data = initial.clone()
                self._set_scale_buffer('runtime_observed_range', observed)
                self.runtime_calibration_steps.add_(1)
                self.dependent_initialized.fill_(True)
        if self.channel_exponents.shape != base.shape:
            raise ValueError('Dependent embedding output requires stable patch and channel dimensions')
        exponent = unsigned_exponent_ste(self.channel_exponents, self.exponent_bitwidth)
        return base * torch.pow(2., exponent)

    def requantize_output(self, x):
        if not self.enabled:
            return x
        if self.quantization_mode == 'dependent':
            scale = self._dependent_scale(x)
        else:
            if self._runtime_observer_active():
                self._update_runtime_range(x)
            symmetric_range = self.output_symmetric_range.to(device=x.device, dtype=x.dtype)
            scale = torch.clamp(self._scaling_from_range(symmetric_range), min=1e-8)
            scale = resolve_scale(self, "scaling_factor", scale)
        self._set_scale_buffer('scaling_factor', scale)
        scale = self._scale_view(scale, x)
        qmax = 2 ** (self.output_bitwidth - 1) - 1
        qmin = -qmax - 1
        x_integer = torch.round(x / scale)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.output_integer = x_integer.detach()
        x_requant = x_integer * scale
        return fake_quantize(x, scale, qmin, qmax)

    def forward(self, x):
        output = self.projection_module(x)
        return output if self.requantize_after_concat else self.requantize_output(output)


class ClassificationHeadQuantWrapper(Module):
    """Connect the final LayerNorm activation scale to the classifier."""

    def __init__(self, classifier, norm_module):
        super(ClassificationHeadQuantWrapper, self).__init__()
        self.classifier = classifier
        object.__setattr__(self, "_norm_module_ref", weakref.ref(norm_module))

    def forward(self, x):
        norm_module = self._norm_module_ref()
        input_scaling_factor = _linear_activation_scale(norm_module)
        if (
                input_scaling_factor is not None
                and hasattr(self.classifier, "set_input_scaling_factor")):
            if getattr(norm_module, 'granularity', 'per_tensor') == 'per_row':
                # DeiT classifies token 0; other tokens do not enter this linear layer.
                input_scaling_factor = input_scaling_factor.reshape(-1)[:1]
            self.classifier.set_input_scaling_factor(input_scaling_factor)
        return self.classifier(x)


class ViTQuantQKVWeightWrapper(Module):
    """
    Symmetric fake-quant wrapper for packed timm ViT qkv Linear layers.

    timm stores Q, K, and V in one Linear layer named blocks.N.attn.qkv. The
    output dimension is stacked as [Q; K; V]. This wrapper quantizes each slice
    with its own logical config, then concatenates the quantized slices for the
    normal packed Linear forward.
    """

    def __init__(
            self,
            module,
            q_config,
            k_config,
            v_config,
            q_bias_config=None,
            k_bias_config=None,
            v_bias_config=None):
        super(ViTQuantQKVWeightWrapper, self).__init__()
        if not isinstance(module, nn.Linear):
            raise TypeError("ViTQuantQKVWeightWrapper supports nn.Linear only")
        if module.out_features % 3 != 0:
            raise ValueError("packed qkv Linear out_features must be divisible by 3")

        self.in_features = module.in_features
        self.out_features = module.out_features
        self.qkv_features = module.out_features // 3
        self.weight = Parameter(module.weight.detach().clone())
        self.bias = Parameter(module.bias.detach().clone()) if module.bias is not None else None

        self.q_config = copy.deepcopy(q_config or {})
        self.k_config = copy.deepcopy(k_config or {})
        self.v_config = copy.deepcopy(v_config or {})
        self.q_bias_config = copy.deepcopy(q_bias_config or {})
        self.k_bias_config = copy.deepcopy(k_bias_config or {})
        self.v_bias_config = copy.deepcopy(v_bias_config or {})
        self.q_config_prefix = "wq_weight"
        self.k_config_prefix = "wk_weight"
        self.v_config_prefix = "wv_weight"
        self.q_bitwidth = int(self.q_config.get("wq_weight_bitwidth", 8))
        self.k_bitwidth = int(self.k_config.get("wk_weight_bitwidth", 8))
        self.v_bitwidth = int(self.v_config.get("wv_weight_bitwidth", 8))
        self.q_granularity = self.q_config.get(
            "wq_weight_scaling_granularity", "per_tensor",
        )
        self.k_granularity = self.k_config.get(
            "wk_weight_scaling_granularity", "per_tensor",
        )
        self.v_granularity = self.v_config.get(
            "wv_weight_scaling_granularity", "per_tensor",
        )
        self.q_trainable = self.q_config.get(
            "wq_weight_scaling_mode", "calibration",
        ) == "trainable"
        self.k_trainable = self.k_config.get(
            "wk_weight_scaling_mode", "calibration",
        ) == "trainable"
        self.v_trainable = self.v_config.get(
            "wv_weight_scaling_mode", "calibration",
        ) == "trainable"
        self.q_enabled = _config_enabled(self.q_config)
        self.k_enabled = _config_enabled(self.k_config)
        self.v_enabled = _config_enabled(self.v_config)
        self.q_bias_enabled = q_bias_config is not None and _config_enabled(
            self.q_bias_config
        )
        self.k_bias_enabled = k_bias_config is not None and _config_enabled(
            self.k_bias_config
        )
        self.v_bias_enabled = v_bias_config is not None and _config_enabled(
            self.v_bias_config
        )

        q_weight, k_weight, v_weight = self._weight_chunks()
        self._init_quant_state("q", q_weight, self.q_config, self.q_trainable)
        self._init_quant_state("k", k_weight, self.k_config, self.k_trainable)
        self._init_quant_state("v", v_weight, self.v_config, self.v_trainable)
        if self.bias is not None:
            q_bias, k_bias, v_bias = self._bias_chunks()
            self._init_bias_quant_state("q", q_bias, self.q_bias_config)
            self._init_bias_quant_state("k", k_bias, self.k_bias_config)
            self._init_bias_quant_state("v", v_bias, self.v_bias_config)

    def set_input_scaling_factor(self, scaling_factor):
        if self.bias is None:
            return
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=self.bias.dtype,
            device=self.bias.device,
        )
        for prefix in ("q", "k", "v"):
            if not getattr(self, "{}_bias_enabled".format(prefix)):
                continue
            name = "{}_input_scaling_factor".format(prefix)
            if hasattr(self, name):
                current_value = getattr(self, name)
                if current_value.shape != scaling_factor.shape:
                    delattr(self, name)
                    self.register_buffer(name, scaling_factor.detach().clone())
                else:
                    current_value.copy_(scaling_factor.detach())
            else:
                self.register_buffer(name, scaling_factor.detach().clone())

    def _weight_chunks(self):
        return self.weight.chunk(3, dim=0)

    def _bias_chunks(self):
        if self.bias is None:
            return None, None, None
        return self.bias.chunk(3, dim=0)

    def _range_from_config_or_weight(self, weight, config, bitwidth, granularity):
        symmetric_real_range = config.get("symmetric_real_range")
        if symmetric_real_range is not None:
            return torch.as_tensor(
                symmetric_real_range,
                dtype=weight.dtype,
                device=weight.device,
            )
        config_prefix = None
        for candidate in ("wq_weight", "wk_weight", "wv_weight"):
            if "{}_scaling_factor".format(candidate) in config:
                config_prefix = candidate
                break
        scaling_factor = None
        scaling_mode = None
        if config_prefix is not None:
            scaling_factor = config.get("{}_scaling_factor".format(config_prefix))
            scaling_mode = config.get("{}_scaling_mode".format(config_prefix))
        if (
            scaling_factor is not None
            and scaling_mode is None
        ):
            scale = torch.as_tensor(
                scaling_factor,
                dtype=weight.dtype,
                device=weight.device,
            )
            qmax = 2 ** (bitwidth - 1) - 1
            return torch.clamp(scale.abs() * qmax, min=1e-8)
        with torch.no_grad():
            if granularity == "per_tensor":
                return torch.clamp(weight.detach().abs().max(), min=1e-8).view(1)
            if granularity == "per_row":
                return torch.clamp(weight.detach().abs().max(dim=1).values, min=1e-8)
        raise ValueError("unknown qkv weight granularity: {}".format(granularity))

    def _init_quant_state(self, prefix, weight, config, trainable):
        bitwidth = getattr(self, "{}_bitwidth".format(prefix))
        granularity = getattr(self, "{}_granularity".format(prefix))
        symmetric_range = self._range_from_config_or_weight(
            weight,
            config,
            bitwidth,
            granularity,
        )
        self.register_buffer(
            "{}_symmetric_range".format(prefix),
            symmetric_range.detach().clone(),
        )
        scaling_factor = self._scaling_factor_from_range(
            symmetric_range,
            bitwidth,
        )
        self.register_buffer(
            "{}_scaling_factor".format(prefix),
            scaling_factor.detach().clone(),
        )
        self.register_buffer(
            "{}_integer".format(prefix),
            torch.zeros_like(weight),
        )
        register_scale(self, "{}_scaling_factor".format(prefix), trainable)

    def _init_bias_quant_state(self, prefix, bias, config):
        if bias is None or not getattr(self, "{}_bias_enabled".format(prefix)):
            return
        scale = torch.as_tensor(
            config.get("scaling_factor", 1.0),
            dtype=bias.dtype,
            device=bias.device,
        )
        self.register_buffer(
            "{}_bias_scaling_factor".format(prefix),
            scale.detach().clone(),
        )
        self.register_buffer(
            "{}_bias_integer".format(prefix),
            torch.zeros_like(bias),
        )
        input_scale = torch.as_tensor(
            config.get("activation_scaling_factor", 1.0),
            dtype=bias.dtype,
            device=bias.device,
        )
        self.register_buffer(
            "{}_input_scaling_factor".format(prefix),
            input_scale.detach().clone(),
        )

    def _scaling_factor_from_range(self, symmetric_range, bitwidth):
        qmax = 2 ** (bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _scale_view(self, scale, granularity):
        if granularity == "per_tensor":
            return scale.view(1)
        if granularity == "per_row":
            return scale.view(-1, 1)
        raise ValueError("unknown qkv weight granularity: {}".format(granularity))

    def _quantized_chunk(self, prefix, weight):
        if not getattr(self, "{}_enabled".format(prefix)):
            return weight
        bitwidth = getattr(self, "{}_bitwidth".format(prefix))
        granularity = getattr(self, "{}_granularity".format(prefix))
        symmetric_range = getattr(self, "{}_symmetric_range".format(prefix))
        scaling_factor = getattr(self, "{}_scaling_factor".format(prefix))
        integer_buffer = getattr(self, "{}_integer".format(prefix))

        scale = self._scaling_factor_from_range(symmetric_range, bitwidth)
        if getattr(self, "{}_trainable".format(prefix)) and not self.learned_scales["{}_scaling_factor".format(prefix)].initialized.item():
            with torch.no_grad():
                real_range = (weight.detach().abs().amax().reshape_as(scale)
                              if granularity == "per_tensor"
                              else weight.detach().abs().amax(dim=1))
                scale = real_range.clamp_min(1e-8) / (2 ** (bitwidth - 1) - 1)
        scale = resolve_scale(self, "{}_scaling_factor".format(prefix), scale)
        scaling_factor.copy_(scale.detach().to(
            device=scaling_factor.device,
            dtype=scaling_factor.dtype,
        ))
        qmax = 2 ** (bitwidth - 1) - 1
        qmin = -qmax - 1
        scale_view = self._scale_view(torch.clamp(scale, min=1e-8), granularity)
        weight_integer = torch.round(weight / scale_view)
        weight_integer = torch.clamp(weight_integer, qmin, qmax)
        integer_buffer.copy_(weight_integer.detach())
        dequant_weight = weight_integer * scale_view
        return fake_quantize(weight, scale_view, qmin, qmax)

    def _quantized_bias_chunk(self, prefix, bias):
        if bias is None or not getattr(self, "{}_bias_enabled".format(prefix)):
            return bias
        config = getattr(self, "{}_bias_config".format(prefix))
        self._sync_bias_scaling_factor(prefix, bias)
        scale = getattr(self, "{}_bias_scaling_factor".format(prefix))
        integer_buffer = getattr(self, "{}_bias_integer".format(prefix))
        bitwidth = int(config.get("bias_bitwidth", getattr(
            self,
            "{}_bitwidth".format(prefix),
        )))
        scale = torch.clamp(
            scale.to(device=bias.device, dtype=bias.dtype),
            min=1e-8,
        )
        if scale.numel() == 1:
            scale_view = scale.view(1)
        else:
            scale_view = scale.view(-1)
        qmax = 2 ** (bitwidth - 1) - 1
        qmin = -qmax - 1
        bias_integer = torch.round(bias / scale_view)
        bias_integer = torch.clamp(bias_integer, qmin, qmax)
        integer_buffer.copy_(bias_integer.detach())
        dequant_bias = bias_integer * scale_view
        return bias + (dequant_bias - bias).detach()

    def _sync_bias_scaling_factor(self, prefix, bias):
        scale_name = "{}_bias_scaling_factor".format(prefix)
        if not hasattr(self, scale_name):
            return
        activation_scale = getattr(
            self,
            "{}_input_scaling_factor".format(prefix),
            None,
        )
        config = getattr(self, "{}_bias_config".format(prefix))
        if activation_scale is None:
            activation_scale = torch.as_tensor(
                config.get("activation_scaling_factor", 1.0),
                dtype=bias.dtype,
                device=bias.device,
            )
        activation_scale = activation_scale.detach().to(
            device=bias.device,
            dtype=bias.dtype,
        )
        if activation_scale.numel() != 1:
            activation_scale = torch.clamp(
                activation_scale.abs().max(),
                min=1e-8,
            ).view(1)
        symmetric_range = getattr(self, "{}_symmetric_range".format(prefix))
        bitwidth = getattr(self, "{}_bitwidth".format(prefix))
        weight_scale = current_scale(self, "{}_scaling_factor".format(prefix)).detach().to(
            device=bias.device, dtype=bias.dtype)
        target_scale = torch.clamp(activation_scale, min=1e-8) * torch.clamp(
            weight_scale,
            min=1e-8,
        )
        if target_scale.numel() not in (1, bias.numel()):
            target_scale = torch.clamp(
                target_scale.abs().max(),
                min=1e-8,
            ).view(1)
        scale_buffer = getattr(self, scale_name)
        if scale_buffer.shape != target_scale.shape:
            delattr(self, scale_name)
            self.register_buffer(scale_name, target_scale.detach().clone())
        else:
            scale_buffer.copy_(target_scale.detach())

    def quantized_weight(self):
        q_weight, k_weight, v_weight = self._weight_chunks()
        return torch.cat([
            self._quantized_chunk("q", q_weight),
            self._quantized_chunk("k", k_weight),
            self._quantized_chunk("v", v_weight),
        ], dim=0)

    def quantized_bias(self):
        if self.bias is None:
            return None
        q_bias, k_bias, v_bias = self._bias_chunks()
        return torch.cat([
            self._quantized_bias_chunk("q", q_bias),
            self._quantized_bias_chunk("k", k_bias),
            self._quantized_bias_chunk("v", v_bias),
        ], dim=0)

    def forward(self, x):
        return F.linear(x, self.quantized_weight(), self.quantized_bias())


class QKVRequantWrapper(Module):
    """
    Requantize packed Q, K, and V matrices after a qkv projection module.
    """

    def __init__(self, qkv_module, q_config, k_config, v_config,
                 source_requant_module=None, num_heads=None):
        super(QKVRequantWrapper, self).__init__()
        self.num_heads = num_heads or q_config.get("num_heads")
        self.qkv_module = qkv_module
        self.source_requant_module = source_requant_module
        self.q_config = copy.deepcopy(q_config or {})
        self.k_config = copy.deepcopy(k_config or {})
        self.v_config = copy.deepcopy(v_config or {})

        self.q_bitwidth = int(self.q_config.get("qkv_bitwidth", 8))
        self.k_bitwidth = int(self.k_config.get("qkv_bitwidth", 8))
        self.v_bitwidth = int(self.v_config.get("qkv_bitwidth", 8))
        self.q_granularity = self.q_config.get(
            "qkv_scaling_granularity", "per_tensor",
        )
        self.k_granularity = self.k_config.get(
            "qkv_scaling_granularity", "per_tensor",
        )
        self.v_granularity = self.v_config.get(
            "qkv_scaling_granularity", "per_tensor",
        )
        self.q_scaling_mode = self.q_config.get("qkv_scaling_mode", "calibration")
        self.k_scaling_mode = self.k_config.get("qkv_scaling_mode", "calibration")
        self.v_scaling_mode = self.v_config.get("qkv_scaling_mode", "calibration")
        self.q_enabled = _config_enabled(self.q_config)
        self.k_enabled = _config_enabled(self.k_config)
        self.v_enabled = _config_enabled(self.v_config)

        for scaling_mode in (self.q_scaling_mode, self.k_scaling_mode, self.v_scaling_mode):
            if scaling_mode not in ("calibration", "trainable"):
                raise ValueError("unknown qkv scaling mode: {}".format(
                    scaling_mode
                ))
        if self.q_granularity not in ("per_row_per_head", "per_head", "per_row_per_tensor", "per_tensor"):
            raise ValueError("unknown Q granularity: {}".format(self.q_granularity))
        if self.k_granularity not in ("per_row_per_head", "per_head", "per_tensor", "per_row_per_tensor"):
            raise ValueError("unknown K granularity: {}".format(self.k_granularity))
        for granularity in (self.v_granularity,):
            if granularity not in ("per_tensor", "per_column", "per_head"):
                raise ValueError("unknown qkv granularity: {}".format(
                    granularity
                ))

        self._init_requant_state("q", self.q_config, self.q_scaling_mode == "trainable")
        self._init_requant_state("k", self.k_config, self.k_scaling_mode == "trainable")
        self._init_requant_state("v", self.v_config, self.v_scaling_mode == "trainable")

    def _scaling_factor_from_range(self, symmetric_range, bitwidth):
        qmax = 2 ** (bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _init_requant_state(self, prefix, config, trainable):
        bitwidth = getattr(self, "{}_bitwidth".format(prefix))
        scaling_factor = config.get("qkv_scaling_factor", 1.0)
        scale = torch.as_tensor(scaling_factor, dtype=torch.float32)
        qmax = 2 ** (bitwidth - 1) - 1
        symmetric_range = torch.clamp(scale.abs() * qmax, min=1e-8)
        self.register_buffer(
            "{}_symmetric_range".format(prefix),
            symmetric_range.detach().clone(),
        )
        self.register_buffer(
            "{}_scaling_factor".format(prefix),
            self._scaling_factor_from_range(symmetric_range, bitwidth).detach().clone(),
        )
        self.register_buffer("{}_integer".format(prefix), torch.zeros(1))
        self.register_buffer(
            "{}_runtime_calibration_steps".format(prefix),
            torch.zeros(1, dtype=torch.long),
        )
        self.register_buffer(
            "{}_runtime_observed_range".format(prefix),
            torch.zeros_like(symmetric_range.detach(), dtype=torch.float32),
        )
        register_scale(self, "{}_scaling_factor".format(prefix), trainable)

    def _observer_active(self, prefix):
        scaling_mode = getattr(self, "{}_scaling_mode".format(prefix))
        steps = getattr(self, "{}_runtime_calibration_steps".format(prefix))
        if scaling_mode == "trainable":
            return int(steps.item()) == 0
        return True

    def _observed_range(self, x, granularity):
        if granularity == "per_tensor":
            return torch.clamp(x.detach().abs().max(), min=1e-8).view(1)
        channel_count = x.shape[-1]
        if granularity in ('per_row_per_head', 'per_row_per_tensor'):
            if x.dim() != 3:
                raise ValueError('row-wise Q/K scaling requires [batch, tokens, channels]')
            if granularity == 'per_row_per_tensor':
                return x.detach().abs().amax(dim=(0, 2)).clamp_min(1e-8)
            if not self.num_heads or channel_count % self.num_heads:
                raise ValueError('Q/K head count must divide the channel count')
            values = x.detach().abs().reshape(x.shape[0], x.shape[1], self.num_heads, channel_count // self.num_heads)
            return values.amax(dim=(0, 3)).transpose(0, 1).contiguous().clamp_min(1e-8)
        if granularity == 'per_head':
            if not self.num_heads or channel_count % self.num_heads:
                raise ValueError('per_head QKV requires valid num_heads')
            return x.detach().abs().reshape(-1, self.num_heads, channel_count // self.num_heads).amax(dim=(0, 2)).clamp_min(1e-8)
        return torch.clamp(
            x.detach().abs().reshape(-1, channel_count).max(dim=0).values,
            min=1e-8,
        )

    def _set_buffer(self, name, value):
        current_value = getattr(self, name)
        if current_value.shape != value.shape:
            delattr(self, name)
            self.register_buffer(name, value.detach().clone())
        else:
            current_value.copy_(value.detach().to(
                device=current_value.device,
                dtype=current_value.dtype,
            ))

    def _set_symmetric_range(self, prefix, target_range):
        name = "{}_symmetric_range".format(prefix)
        current_range = getattr(self, name)
        if isinstance(current_range, Parameter):
            if current_range.shape != target_range.shape:
                setattr(self, name, Parameter(target_range.detach().clone()))
            else:
                current_range.data.copy_(target_range)
        elif current_range.shape != target_range.shape:
            delattr(self, name)
            self.register_buffer(name, target_range.detach().clone())
        else:
            current_range.copy_(target_range)

    def _update_runtime_range(self, prefix, x):
        granularity = getattr(self, "{}_granularity".format(prefix))
        bitwidth = getattr(self, "{}_bitwidth".format(prefix))
        batch_range = self._observed_range(x, granularity)
        observed_name = "{}_runtime_observed_range".format(prefix)
        observed_range = torch.maximum(
            getattr(self, observed_name).to(device=x.device, dtype=x.dtype),
            batch_range,
        )
        self._set_buffer(observed_name, observed_range.to(dtype=torch.float32))
        target_range = observed_range.detach().to(
            device=getattr(self, "{}_symmetric_range".format(prefix)).device,
            dtype=getattr(self, "{}_symmetric_range".format(prefix)).dtype,
        )
        self._set_symmetric_range(prefix, target_range)
        self._set_buffer(
            "{}_scaling_factor".format(prefix),
            self._scaling_factor_from_range(target_range, bitwidth),
        )
        getattr(self, "{}_runtime_calibration_steps".format(prefix)).add_(1)

    def _scale_view(self, scale, granularity, x):
        if granularity == "per_tensor":
            return scale.view(1)
        if granularity == 'per_row_per_tensor':
            return scale.reshape(1, x.shape[1], 1)
        if granularity == 'per_row_per_head':
            return scale.reshape(self.num_heads, x.shape[1]).transpose(0, 1).repeat_interleave(x.shape[-1] // self.num_heads, dim=-1).unsqueeze(0)
        if granularity == 'per_head':
            if not self.num_heads or x.shape[-1] % self.num_heads or scale.numel() != self.num_heads:
                raise ValueError('per_head QKV scale count must match attention heads')
            scale = scale.repeat_interleave(x.shape[-1] // self.num_heads)
        return scale.view(*([1] * (x.dim() - 1)), -1)

    def requantize_chunk(self, prefix, x):
        if not getattr(self, "{}_enabled".format(prefix)):
            return x
        if self._observer_active(prefix):
            with torch.no_grad():
                self._update_runtime_range(prefix, x)

        bitwidth = getattr(self, "{}_bitwidth".format(prefix))
        granularity = getattr(self, "{}_granularity".format(prefix))
        symmetric_range = getattr(self, "{}_symmetric_range".format(prefix)).to(
            device=x.device,
            dtype=x.dtype,
        )
        scale = self._scaling_factor_from_range(symmetric_range, bitwidth)
        scale = resolve_scale(self, "{}_scaling_factor".format(prefix), scale)
        self._set_buffer("{}_scaling_factor".format(prefix), scale)
        qmax = 2 ** (bitwidth - 1) - 1
        qmin = -qmax - 1
        scale_view = self._scale_view(torch.clamp(scale, min=1e-8), granularity, x)
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        setattr(self, "{}_integer".format(prefix), x_integer.detach())
        x_requant = x_integer * scale_view
        return fake_quantize(x, scale_view, qmin, qmax)

    def _source_scaling_factor(self, x):
        if self.source_requant_module is None:
            return None
        if hasattr(self.source_requant_module, "scaling_factor"):
            return _linear_activation_scale(self.source_requant_module).to(
                device=x.device,
                dtype=x.dtype,
            )
        return None

    def forward(self, x):
        source_scale = self._source_scaling_factor(x)
        if source_scale is not None and hasattr(
                self.qkv_module,
                "set_input_scaling_factor"):
            self.qkv_module.set_input_scaling_factor(source_scale)
        qkv = self.qkv_module(x)
        q_matrix, k_matrix, v_matrix = qkv.chunk(3, dim=-1)
        return torch.cat([
            self.requantize_chunk("q", q_matrix),
            self.requantize_chunk("k", k_matrix),
            self.requantize_chunk("v", v_matrix),
        ], dim=-1)


class I_BERT_softmax(Module):
    """
    Candidate softmax implementation selected by config.
    """

    def forward(self, x):
        return x.softmax(dim=-1)


class I_ViT_softmax(Module):
    """
    I-ViT integer-style softmax approximation.
    """

    def __init__(self, output_bit=16, n=15):
        super(I_ViT_softmax, self).__init__()
        self.output_bit = int(output_bit)
        self.n = int(n)
        self.register_buffer("input_scaling_factor", torch.ones(1, dtype=torch.float32))
        self.register_buffer(
            "output_scaling_factor",
            torch.tensor(1.0 / float(2 ** (self.output_bit - 1)), dtype=torch.float32),
        )

    def set_input_scaling_factor(self, scaling_factor):
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=self.input_scaling_factor.dtype,
            device=self.input_scaling_factor.device,
        )
        if self.input_scaling_factor.shape != scaling_factor.shape:
            del self.input_scaling_factor
            self.register_buffer(
                "input_scaling_factor",
                torch.clamp(scaling_factor.detach().clone(), min=1e-8),
            )
        else:
            self.input_scaling_factor.copy_(torch.clamp(
                scaling_factor.detach(),
                min=1e-8,
            ))

    def _scale_view(self, x):
        scale = self.input_scaling_factor.to(device=x.device, dtype=x.dtype)
        scale = torch.clamp(scale, min=1e-8)
        if scale.numel() == 1:
            return scale.view(1)
        if scale.ndim == x.ndim and all(a in (1, b) for a, b in zip(scale.shape, x.shape)):
            return scale
        if x.dim() >= 4 and scale.numel() == x.shape[1]:
            return scale.view(1, -1, 1, 1)
        if scale.numel() == x.shape[-1]:
            return scale.view(*([1] * (x.dim() - 1)), -1)
        return scale.reshape(-1)[0].view(1)

    def forward(self, x):
        scale = self._scale_view(x)
        x_int = x / scale
        x_max = x_int.max(dim=-1, keepdim=True).values
        x_shift = x_int - x_max
        u = x_shift + torch.floor(x_shift / 2.0) - torch.floor(x_shift / 16.0)
        x0 = torch.floor(-1.0 / scale)
        u = torch.maximum(u, self.n * x0)
        q = torch.floor(u / x0)
        r = u - x0 * q
        base = r / 2.0 - x0
        exp_i = torch.clamp(
            torch.floor(base * torch.pow(2.0, self.n - q)),
            min=0.0,
        )
        exp_sum = torch.clamp(exp_i.sum(dim=-1, keepdim=True), min=1.0)
        factor = torch.clamp(
            torch.floor((2 ** 31 - 1) / exp_sum),
            min=1.0,
        )
        if torch.any(factor <= 1.0):
            warnings.warn(
                "I_ViT_softmax internal 31-bit normalization saturated; "
                "large QK^T/softmax bitwidths may reduce approximation accuracy.",
                RuntimeWarning,
                stacklevel=2,
            )
        softmax_int = torch.floor(
            exp_i * factor / float(2 ** (31 - self.output_bit + 1))
        )
        softmax_int = torch.clamp(
            softmax_int,
            min=0.0,
            max=float(2 ** (self.output_bit - 1) - 1),
        )
        s_out = torch.tensor(
            1.0 / float(2 ** (self.output_bit - 1)),
            device=x.device,
            dtype=x.dtype,
        )
        softmax_real = softmax_int * s_out

        if getattr(self, 'retain_intermediates', True):
            self.x_int = x_int.detach()
            self.x_shift = x_shift.detach()
            self.u = u.detach()
            self.x0 = x0.detach()
            self.q = q.detach()
            self.r = r.detach()
            self.exp_i = exp_i.detach()
            self.exp_sum = exp_sum.detach()
            self.factor = factor.detach()
            self.softmax_int = softmax_int.detach()
        return softmax_real


class I_ViT_softmax_unsigned(I_ViT_softmax):
    """
    I-ViT softmax approximation with unsigned output quantization.
    """

    def __init__(self, output_bit=16, n=15):
        super(I_ViT_softmax_unsigned, self).__init__(
            output_bit=output_bit,
            n=n,
        )
        unsigned_scale = torch.tensor(
            1.0 / float((2 ** self.output_bit) - 1),
            dtype=torch.float32,
        )
        self.output_scaling_factor.copy_(unsigned_scale)

    def forward(self, x):
        scale = self._scale_view(x)
        x_int = x / scale
        x_max = x_int.max(dim=-1, keepdim=True).values
        x_shift = x_int - x_max
        u = x_shift + torch.floor(x_shift / 2.0) - torch.floor(x_shift / 16.0)
        x0 = torch.floor(-1.0 / scale)
        u = torch.maximum(u, self.n * x0)
        q = torch.floor(u / x0)
        r = u - x0 * q
        base = r / 2.0 - x0
        exp_i = torch.clamp(
            torch.floor(base * torch.pow(2.0, self.n - q)),
            min=0.0,
        )
        exp_sum = torch.clamp(exp_i.sum(dim=-1, keepdim=True), min=1.0)
        factor = torch.clamp(
            torch.floor((2 ** 31 - 1) / exp_sum),
            min=1.0,
        )
        if torch.any(factor <= 1.0):
            warnings.warn(
                "I_ViT_softmax_unsigned internal 31-bit normalization saturated; "
                "large QK^T/softmax bitwidths may reduce approximation accuracy.",
                RuntimeWarning,
                stacklevel=2,
            )
        softmax_int = torch.floor(
            exp_i * factor / float(2 ** (31 - self.output_bit))
        )
        softmax_int = torch.clamp(
            softmax_int,
            min=0.0,
            max=float((2 ** self.output_bit) - 1),
        )
        s_out = torch.tensor(
            1.0 / float((2 ** self.output_bit) - 1),
            device=x.device,
            dtype=x.dtype,
        )
        softmax_real = softmax_int * s_out

        if getattr(self, 'retain_intermediates', True):
            self.x_int = x_int.detach()
            self.x_shift = x_shift.detach()
            self.u = u.detach()
            self.x0 = x0.detach()
            self.q = q.detach()
            self.r = r.detach()
            self.exp_i = exp_i.detach()
            self.exp_sum = exp_sum.detach()
            self.factor = factor.detach()
            self.softmax_int = softmax_int.detach()
        return softmax_real


class Model_2_softmax(Module):
    """
    Second candidate softmax implementation selected by config.
    """

    def forward(self, x):
        return x.softmax(dim=-1)


def _make_softmax_candidate(softmax_function, softmax_output_requant_config=None):
    if softmax_function == "original":
        return None
    if softmax_function == "I_ViT_softmax":
        config = copy.deepcopy(softmax_output_requant_config or {})
        return I_ViT_softmax(
            output_bit=16,  # Internal precision is independent of output requantization.
            n=config.get("softmax_approximation_n", 15),
        )
    if softmax_function == "I_ViT_softmax_unsigned":
        config = copy.deepcopy(softmax_output_requant_config or {})
        return I_ViT_softmax_unsigned(
            output_bit=16,  # Internal precision is independent of output requantization.
            n=config.get("softmax_approximation_n", 15),
        )
    if softmax_function == "I_BERT_softmax":
        return I_BERT_softmax()
    if softmax_function == "Model_2":
        return Model_2_softmax()
    raise ValueError("unknown softmax function: {}".format(softmax_function))


class QKtRequantizer(Module):
    """
    Optional signed symmetric requantization for QK^T attention scores.
    """

    def __init__(self, requant_config=None):
        super(QKtRequantizer, self).__init__()
        self.requant_config = copy.deepcopy(requant_config or {})
        self.enabled = _config_enabled(self.requant_config)
        self.qkt_bitwidth = int(self.requant_config.get("qkt_bitwidth", 8))
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        if self.granularity not in ("per_tensor", "per_head", "per_row_per_tensor", "per_row_per_head"):
            raise ValueError("unknown qkt granularity: {}".format(self.granularity))
        self.scaling_mode = self.requant_config.get("scaling_mode", "calibration")
        if self.scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown qkt scaling mode: {}".format(self.scaling_mode))
        self.trainable = self.scaling_mode == "trainable"

        symmetric_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer("qkt_symmetric_range", symmetric_range)

        self.register_buffer(
            "scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer("qkt_integer", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(1, dtype=torch.float32))
        register_scale(self, "scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        qmax = 2 ** (self.qkt_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _observed_range(self, x):
        if self.granularity == "per_tensor":
            return torch.clamp(x.detach().abs().max(), min=1e-8).view(1)
        if self.granularity == "per_head":
            return torch.clamp(
                x.detach().abs().amax(dim=(0, 2, 3)),
                min=1e-8,
            )
        if self.granularity == 'per_row_per_head':
            return x.detach().abs().amax(dim=(0, 3)).clamp_min(1e-8)
        return x.detach().abs().amax(dim=(0, 1, 3)).clamp_min(1e-8)

    def _set_buffer(self, name, value):
        current_value = getattr(self, name)
        if current_value.shape != value.shape:
            delattr(self, name)
            self.register_buffer(name, value.detach().clone())
        else:
            current_value.copy_(value.detach().to(
                device=current_value.device,
                dtype=current_value.dtype,
            ))

    def _set_symmetric_range(self, target_range):
        if isinstance(self.qkt_symmetric_range, Parameter):
            if self.qkt_symmetric_range.shape != target_range.shape:
                self.qkt_symmetric_range = Parameter(target_range.detach().clone())
            else:
                self.qkt_symmetric_range.data.copy_(target_range)
        elif self.qkt_symmetric_range.shape != target_range.shape:
            del self.qkt_symmetric_range
            self.register_buffer("qkt_symmetric_range", target_range.detach().clone())
        else:
            self.qkt_symmetric_range.copy_(target_range)

    def _scale_view(self, scale, x):
        if self.granularity == "per_tensor":
            return scale.view(1)
        if self.granularity == "per_head":
            return scale.view(1, -1, 1, 1)
        if self.granularity == 'per_row_per_head':
            if tuple(scale.shape) != tuple(x.shape[1:3]):
                raise ValueError('QKt per_row_per_head scale shape must match heads and query rows')
            return scale.view(1, x.shape[1], x.shape[2], 1)
        return scale.view(1, 1, -1, 1)

    def _update_runtime_range(self, x):
        with torch.no_grad():
            batch_range = self._observed_range(x)
            observed_range = torch.maximum(
                self.runtime_observed_range.to(device=x.device, dtype=x.dtype),
                batch_range,
            )
            self._set_buffer("runtime_observed_range", observed_range.to(dtype=torch.float32))
            target_range = observed_range.detach().to(
                device=self.qkt_symmetric_range.device,
                dtype=self.qkt_symmetric_range.dtype,
            )
            self._set_symmetric_range(target_range)
            self._set_buffer("scaling_factor", self._scaling_from_range(target_range))
            self.runtime_calibration_steps.add_(1)

    def forward(self, x):
        if not self.enabled:
            return x
        if self._runtime_observer_active():
            self._update_runtime_range(x)

        symmetric_range = self.qkt_symmetric_range.to(device=x.device, dtype=x.dtype)
        scale = self._scaling_from_range(symmetric_range)
        scale = resolve_scale(self, "scaling_factor", scale)
        self._set_buffer("scaling_factor", scale)
        qmax = 2 ** (self.qkt_bitwidth - 1) - 1
        qmin = -qmax - 1
        scale_view = self._scale_view(torch.clamp(scale, min=1e-8), x)
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.qkt_integer = x_integer.detach()
        x_requant = x_integer * scale_view
        return fake_quantize(x, scale_view, qmin, qmax)


class SoftmaxFunctionSelector(Module):
    """
    Select the configured softmax implementation.
    """

    def __init__(self, softmax_config=None, softmax_output_requant_config=None):
        super(SoftmaxFunctionSelector, self).__init__()
        self.softmax_config = copy.deepcopy(softmax_config or {})
        self.softmax_function = self.softmax_config.get("softmax_function", "original")
        self.softmax_candidate = _make_softmax_candidate(
            self.softmax_function,
            softmax_output_requant_config,
        )

    def set_input_scaling_factor(self, scaling_factor):
        if hasattr(self.softmax_candidate, "set_input_scaling_factor"):
            self.softmax_candidate.set_input_scaling_factor(scaling_factor)

    def apply_softmax(self, x):
        if self.softmax_candidate is None:
            return x.softmax(dim=-1)
        return self.softmax_candidate(x)

    def forward(self, x):
        return self.apply_softmax(x)


class SoftmaxOutputRequantizer(Module):
    """
    Unsigned asymmetric requantization for non-negative softmax probabilities.
    """

    def __init__(self, softmax_output_requant_config=None):
        super(SoftmaxOutputRequantizer, self).__init__()
        self.softmax_output_requant_config = copy.deepcopy(
            softmax_output_requant_config or {}
        )
        self.enabled = _config_enabled(self.softmax_output_requant_config)
        self.scaling_initialization_multiplier = float(self.softmax_output_requant_config.get('scaling_initialization_multiplier', 1.0))
        if not 0 < self.scaling_initialization_multiplier < float('inf'):
            raise ValueError('softmax scaling initialization multiplier must be finite and positive')
        self.quantization_scheme = self.softmax_output_requant_config.get('quantization_scheme', 'uniform')
        if self.quantization_scheme == 'asymmetric':
            self.quantization_scheme = 'uniform'
        if self.quantization_scheme not in ('uniform', 'logarithmic'):
            raise ValueError('unknown softmax output quantization scheme')
        self.softmax_output_bitwidth = int(
            self.softmax_output_requant_config.get("softmax_output_bitwidth", 8)
        )
        self.softmax_output_granularity = self.softmax_output_requant_config.get(
            "granularity", "per_tensor",
        )
        if self.softmax_output_granularity not in (
                "per_tensor", "per_head", "per_channel",
        ):
            raise ValueError("unknown softmax output granularity: {}".format(
                self.softmax_output_granularity
            ))
        self.softmax_output_scaling_mode = self.softmax_output_requant_config.get(
            "softmax_output_scaling_mode", "calibration",
        )
        if self.softmax_output_scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown softmax output scaling mode: {}".format(
                self.softmax_output_scaling_mode
            ))
        self.softmax_output_trainable = (
            self.softmax_output_scaling_mode == "trainable"
        )

        softmax_output_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer("softmax_output_range", softmax_output_range)

        self.register_buffer(
            "softmax_output_scaling_factor",
            self._softmax_output_scaling_from_range(
                softmax_output_range
            ).detach().clone(),
        )
        self.register_buffer(
            "softmax_output_integer",
            torch.zeros(1, dtype=torch.float32),
        )
        self.register_buffer(
            "softmax_output_runtime_calibration_steps",
            torch.zeros(1, dtype=torch.long),
        )
        self.register_buffer(
            "softmax_output_runtime_observed_range",
            torch.zeros(1, dtype=torch.float32),
        )
        register_scale(self, "softmax_output_scaling_factor", self.softmax_output_trainable)

    def _softmax_output_scaling_from_range(self, real_range):
        if self.quantization_scheme == 'logarithmic':
            return torch.clamp(real_range.abs(), min=1e-8)
        qmax = 2 ** self.softmax_output_bitwidth - 1
        return torch.clamp(real_range.abs(), min=1e-8) / qmax

    def _softmax_output_observer_active(self):
        if self.softmax_output_scaling_mode == "trainable":
            return int(self.softmax_output_runtime_calibration_steps.item()) == 0
        return True

    def _softmax_output_observed_range(self, x):
        if self.softmax_output_granularity == "per_tensor":
            return torch.clamp(x.detach().max(), min=1e-8).view(1)
        if self.softmax_output_granularity == "per_head":
            return torch.clamp(
                x.detach().amax(dim=(0, 2, 3)),
                min=1e-8,
            )
        channel_count = x.shape[-1]
        return torch.clamp(
            x.detach().reshape(-1, channel_count).max(dim=0).values,
            min=1e-8,
        )

    def _set_buffer(self, name, value):
        current_value = getattr(self, name)
        if current_value.shape != value.shape:
            delattr(self, name)
            self.register_buffer(name, value.detach().clone())
        else:
            current_value.copy_(value.detach().to(
                device=current_value.device,
                dtype=current_value.dtype,
            ))

    def _set_softmax_output_range(self, target_range):
        if isinstance(self.softmax_output_range, Parameter):
            if self.softmax_output_range.shape != target_range.shape:
                self.softmax_output_range = Parameter(target_range.detach().clone())
            else:
                self.softmax_output_range.data.copy_(target_range)
        elif self.softmax_output_range.shape != target_range.shape:
            del self.softmax_output_range
            self.register_buffer(
                "softmax_output_range",
                target_range.detach().clone(),
            )
        else:
            self.softmax_output_range.copy_(target_range)

    def _softmax_output_scale_view(self, scale, x):
        if self.softmax_output_granularity == "per_tensor":
            return scale.view(1)
        if self.softmax_output_granularity == "per_head":
            return scale.view(1, -1, 1, 1)
        return scale.view(*([1] * (x.dim() - 1)), -1)

    def _update_softmax_output_runtime_range(self, x):
        with torch.no_grad():
            batch_range = self._softmax_output_observed_range(x)
            observed_range = torch.maximum(
                self.softmax_output_runtime_observed_range.to(
                    device=x.device,
                    dtype=x.dtype,
                ),
                batch_range,
            )
            self._set_buffer(
                "softmax_output_runtime_observed_range",
                observed_range.to(dtype=torch.float32),
            )
            target_range = observed_range.detach().to(
                device=self.softmax_output_range.device,
                dtype=self.softmax_output_range.dtype,
            )
            self._set_softmax_output_range(target_range)
            self._set_buffer(
                "softmax_output_scaling_factor",
                self._softmax_output_scaling_from_range(target_range),
            )
            self.softmax_output_runtime_calibration_steps.add_(1)

    def forward(self, x):
        # x is the real softmax output, including I-ViT's internal output scale.
        # Observe that real range and learn/calibrate an independent output scale.
        if not self.enabled:
            return x
        if self._softmax_output_observer_active():
            self._update_softmax_output_runtime_range(x)

        real_range = self.softmax_output_range.to(device=x.device, dtype=x.dtype)
        scale = self._softmax_output_scaling_from_range(real_range)
        if int(self.softmax_output_runtime_calibration_steps.item()) == 1:
            scale = scale * self.scaling_initialization_multiplier
        scale = resolve_scale(self, "softmax_output_scaling_factor", scale)
        self._set_buffer("softmax_output_scaling_factor", scale)
        qmax = 2 ** self.softmax_output_bitwidth - 1
        scale_view = self._softmax_output_scale_view(
            torch.clamp(scale, min=1e-8),
            x,
        )
        if self.quantization_scheme == 'logarithmic':
            return self._logarithmic_forward(x, scale_view)
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, 0, qmax)
        self.softmax_output_integer = x_integer.detach()
        x_requant = x_integer * scale_view
        return fake_quantize(x, scale_view, 0, qmax)


    def _logarithmic_forward(self, x, scale):
        output = logarithmic_fake_quantize(x, scale, self.softmax_output_bitwidth)
        if getattr(self, 'retain_intermediates', True):
            with torch.no_grad():
                codes = output / scale
                self.softmax_output_integer = codes
                self.softmax_output_log2 = (-codes.log2()).round().clamp(0, 2 ** self.softmax_output_bitwidth - 1)
        else:
            self.softmax_output_integer = x.new_empty(0)
            if hasattr(self, 'softmax_output_log2'):
                del self.softmax_output_log2
        return output


class AttentionValueRequantizer(Module):
    """
    Signed symmetric requantization for attention value outputs after head concatenation, before the Wo projection.
    """

    def __init__(self, attention_value_requant_config=None, num_heads=None):
        super(AttentionValueRequantizer, self).__init__()
        self.num_heads = num_heads
        self.requant_config = copy.deepcopy(attention_value_requant_config or {})
        self.enabled = _config_enabled(self.requant_config)
        self.attention_value_bitwidth = int(
            self.requant_config.get("attention_value_bitwidth", 8)
        )
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        if self.granularity != "per_tensor":
            raise ValueError("unknown attention value granularity: {}".format(
                self.granularity
            ))
        self.scaling_mode = self.requant_config.get(
            "attention_value_scaling_mode", "calibration",
        )
        if self.scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown attention value scaling mode: {}".format(
                self.scaling_mode
            ))
        self.trainable = self.scaling_mode == "trainable"

        symmetric_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer(
            "attention_value_symmetric_range",
            symmetric_range,
        )

        self.register_buffer(
            "attention_value_scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer(
            "attention_value_integer",
            torch.zeros(1, dtype=torch.float32),
        )
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(1, dtype=torch.float32))
        register_scale(self, "attention_value_scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        qmax = 2 ** (self.attention_value_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _observed_range(self, x):
        return x.detach().abs().amax().clamp_min(1e-8).view(1)

    def _set_buffer(self, name, value):
        current_value = getattr(self, name)
        if current_value.shape != value.shape:
            delattr(self, name)
            self.register_buffer(name, value.detach().clone())
        else:
            current_value.copy_(value.detach().to(
                device=current_value.device,
                dtype=current_value.dtype,
            ))

    def _set_symmetric_range(self, target_range):
        if isinstance(self.attention_value_symmetric_range, Parameter):
            if self.attention_value_symmetric_range.shape != target_range.shape:
                self.attention_value_symmetric_range = Parameter(
                    target_range.detach().clone()
                )
            else:
                self.attention_value_symmetric_range.data.copy_(target_range)
        elif self.attention_value_symmetric_range.shape != target_range.shape:
            del self.attention_value_symmetric_range
            self.register_buffer(
                "attention_value_symmetric_range",
                target_range.detach().clone(),
            )
        else:
            self.attention_value_symmetric_range.copy_(target_range)

    def _scale_view(self, scale, x):
        return scale.view(1)

    def _update_runtime_range(self, x):
        with torch.no_grad():
            batch_range = self._observed_range(x)
            observed_range = torch.maximum(
                self.runtime_observed_range.to(device=x.device, dtype=x.dtype),
                batch_range,
            )
            self._set_buffer("runtime_observed_range", observed_range.to(dtype=torch.float32))
            target_range = observed_range.detach().to(
                device=self.attention_value_symmetric_range.device,
                dtype=self.attention_value_symmetric_range.dtype,
            )
            self._set_symmetric_range(target_range)
            self._set_buffer(
                "attention_value_scaling_factor",
                self._scaling_from_range(target_range),
            )
            self.runtime_calibration_steps.add_(1)

    def forward(self, x):
        if not self.enabled:
            return x
        if self._runtime_observer_active():
            self._update_runtime_range(x)

        symmetric_range = self.attention_value_symmetric_range.to(
            device=x.device,
            dtype=x.dtype,
        )
        scale = self._scaling_from_range(symmetric_range)
        scale = resolve_scale(self, "attention_value_scaling_factor", scale)
        self._set_buffer("attention_value_scaling_factor", scale)
        qmax = 2 ** (self.attention_value_bitwidth - 1) - 1
        qmin = -qmax - 1
        scale_view = self._scale_view(torch.clamp(scale, min=1e-8), x)
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.attention_value_integer = x_integer.detach()
        x_requant = x_integer * scale_view
        return fake_quantize(x, scale_view, qmin, qmax)


class AttentionQuantizationWrapper(Module):
    """
    Coordinate attention-local quantization around QK^T, softmax, and probs.
    """

    def __init__(self, attention, qkt_requant_config=None, softmax_config=None,
                 softmax_output_requant_config=None,
                 attention_value_requant_config=None):
        super(AttentionQuantizationWrapper, self).__init__()
        self.attention = attention
        self.qkt_requantizer = QKtRequantizer(qkt_requant_config)
        self.softmax_function = SoftmaxFunctionSelector(
            softmax_config,
            softmax_output_requant_config,
        )
        self.softmax_output_requantizer = SoftmaxOutputRequantizer(
            softmax_output_requant_config
        )
        self.attention_value_requantizer = AttentionValueRequantizer(
            attention_value_requant_config, num_heads=attention.num_heads
        )

    def _projection_weight_wrapper(self):
        projection = self.attention.proj
        if isinstance(projection, WoOutputRequantWrapper):
            projection = projection.projection_module
        return projection if isinstance(projection, ViTQuantWeightWrapper) else None

    def _sync_wo_bias_scaling_factor(self):
        projection = self._projection_weight_wrapper()
        if projection is None or projection.bias is None:
            return
        if not projection.bias_quantization_enabled:
            return
        if not hasattr(projection, "bias_scaling_factor"):
            return

        activation_scale = self.attention_value_requantizer.attention_value_scaling_factor
        activation_scale = activation_scale.detach().to(
            device=projection.bias.device,
            dtype=projection.bias.dtype,
        )
        if activation_scale.numel() != 1:
            # Wo sees heads merged back into one token vector. If attention-value
            # scales are not per-tensor, use one conservative input scale for the
            # projection bias product scale.
            activation_scale = torch.clamp(activation_scale.abs().max(), min=1e-8).view(1)
        if hasattr(projection, "set_input_scaling_factor"):
            projection.set_input_scaling_factor(activation_scale)

        weight_scale = projection._current_weight_scaling_factor()
        weight_scale = weight_scale.detach().to(
            device=projection.bias.device,
            dtype=projection.bias.dtype,
        )
        target_scale = torch.clamp(activation_scale, min=1e-8) * torch.clamp(
            weight_scale,
            min=1e-8,
        )
        if projection.bias_scaling_factor.shape != target_scale.shape:
            del projection.bias_scaling_factor
            projection.register_buffer(
                "bias_scaling_factor",
                target_scale.detach().clone(),
            )
        else:
            projection.bias_scaling_factor.copy_(target_scale.detach())

    def _apply_attention_mask(self, attn_matrix, attn_mask=None,
                              is_causal=False):
        if is_causal:
            token_count = attn_matrix.shape[-1]
            causal_mask = torch.ones(
                token_count,
                token_count,
                dtype=torch.bool,
                device=attn_matrix.device,
            ).triu(1)
            attn_matrix = attn_matrix.masked_fill(causal_mask, float("-inf"))

        if attn_mask is None:
            return attn_matrix

        attn_mask = attn_mask.to(device=attn_matrix.device)
        if attn_mask.dtype == torch.bool:
            return attn_matrix.masked_fill(attn_mask, float("-inf"))
        return attn_matrix + attn_mask.to(dtype=attn_matrix.dtype)

    def forward(self, x, attn_mask=None, is_causal=False):
        attn = self.attention
        if not all(hasattr(attn, name) for name in ("qkv", "num_heads", "proj")):
            raise AttributeError(
                "AttentionQuantizationWrapper expects a timm-style attention module"
            )

        batch_size, token_count, channels = x.shape
        qkv = attn.qkv(x).reshape(
            batch_size,
            token_count,
            3,
            attn.num_heads,
            channels // attn.num_heads,
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        q = q_norm(q) if q_norm is not None else q
        k = k_norm(k) if k_norm is not None else k

        q = q * attn.scale
        attn_matrix = q @ k.transpose(-2, -1)
        attn_matrix = self.qkt_requantizer(attn_matrix)
        attn_matrix = self._apply_attention_mask(
            attn_matrix,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )
        self.softmax_function.set_input_scaling_factor(
            self.qkt_requantizer._scale_view(self.qkt_requantizer.scaling_factor, attn_matrix)
        )
        attn_matrix = self.softmax_function(attn_matrix)
        attn_matrix = self.softmax_output_requantizer(attn_matrix)
        attn_matrix = attn.attn_drop(attn_matrix)
        x = attn_matrix @ v
        x = x.transpose(1, 2).reshape(batch_size, token_count, channels)
        x = self.attention_value_requantizer(x)
        self._sync_wo_bias_scaling_factor()
        x = attn.proj(x)
        x = attn.proj_drop(x)
        return x


AttentionQKtRequantWrapper = AttentionQuantizationWrapper


def _deferred_scaling_factor_value(value, default=1.0):
    if isinstance(value, str):
        return default
    return value


class ClassTokenQuantizer(Module):
    """Quantize concatenated tokens with shared or independently learned CLS scales."""

    def __init__(self, cls_config):
        super().__init__()
        self.cls_config = copy.deepcopy(cls_config or {})
        self.cls_token_bitwidth = int(self.cls_config.get('cls_token_bitwidth', 8))
        self.granularity = self.cls_config.get('granularity', 'per_tensor')
        self.scaling_mode = self.cls_config.get('scaling_mode', 'detached')
        self.scale_policy = self.cls_config.get('scale_policy', 'shared')
        channels = self.cls_config.get('embedding_dim', 1) if self.granularity == 'per_column' else 1
        scale = torch.as_tensor(_deferred_scaling_factor_value(self.cls_config.get('scaling_factor', 1.0)),
                                dtype=torch.float32).reshape(1, 1, -1)
        if scale.numel() == 1:
            scale = scale.expand(1, 1, channels).clone()
        self.register_buffer('cls_token_scaling_factor', scale)
        self.register_buffer('cls_token_integer', torch.zeros(1, 1, channels))
        register_scale(self, 'cls_token_scaling_factor', self.scale_policy == 'independent_patch_mean')

    def set_scaling_factor(self, scaling_factor):
        scale = torch.as_tensor(scaling_factor, dtype=self.cls_token_scaling_factor.dtype,
                                device=self.cls_token_scaling_factor.device)
        self.cls_token_scaling_factor = scale.detach().clone()

    def _cls_scale(self, patch_scale):
        if self.scale_policy == 'independent_patch_mean':
            initial = patch_scale.detach().mean(dim=1, keepdim=True)
            scale = resolve_scale(self, 'cls_token_scaling_factor', initial)
        else:
            scale = patch_scale
        self.set_scaling_factor(scale)
        return scale.clamp_min(torch.finfo(scale.dtype).tiny)

    def quantized_cls_token(self, cls_token):
        scale = current_scale(self, 'cls_token_scaling_factor')
        scale = scale.clamp_min(torch.finfo(scale.dtype).tiny)
        qmax = 2 ** (self.cls_token_bitwidth - 1) - 1
        self.cls_token_integer = (cls_token / scale).round().clamp(-qmax - 1, qmax).detach()
        return fake_quantize(cls_token, scale, -qmax - 1, qmax)

    def forward(self, tokens, projection, input_quantizer=None, prefix_tokens=1):
        patches = tokens[:, prefix_tokens:]
        output_enabled = isinstance(projection, ProjectionOutputRequantWrapper) and projection.enabled
        if output_enabled:
            self.cls_token_bitwidth = projection.output_bitwidth
        if output_enabled and projection.quantization_mode == 'independent':
            # Observe and quantize CLS and patches together, using one live scale.
            result = projection.requantize_output(tokens)
            scale = current_scale(projection).reshape(1, 1, -1)
            self.set_scaling_factor(scale)
            self.cls_token_bitwidth = projection.output_bitwidth
        else:
            if output_enabled:
                # Exponents retain their patch-row layout. CLS owns a separate scale
                # whenever averaging the patch rows is required.
                patch_scale = projection._dependent_scale(patches)
                projection._set_scale_buffer('scaling_factor', patch_scale)
            else:
                patch_scale = _embedding_accumulator_scale(projection, input_quantizer, patches)
                if self.cls_config.get('dependency_scaling_mode', 'detached') == 'detached':
                    patch_scale = patch_scale.detach()
            scale = self._cls_scale(patch_scale)
            qmax = 2 ** (self.cls_token_bitwidth - 1) - 1
            if output_enabled:
                combined_scale = torch.cat((scale.expand(1, prefix_tokens, patches.shape[-1]),
                                            patch_scale.expand(1, patches.shape[1], patches.shape[-1])), dim=1)
                result = fake_quantize(tokens, combined_scale, -qmax - 1, qmax)
                projection.output_integer = (tokens[:, prefix_tokens:] / patch_scale).round().clamp(-qmax - 1, qmax).detach()
            else:
                cls = fake_quantize(tokens[:, :prefix_tokens], scale, -qmax - 1, qmax)
                result = torch.cat((cls, patches), dim=1)
        qmax = 2 ** (self.cls_token_bitwidth - 1) - 1
        self.cls_token_integer = (tokens[:1, :1] / scale).round().clamp(-qmax - 1, qmax).detach()
        return result


def _embedding_accumulator_scale(projection, input_quantizer, values):
    """Read live operand scales in patch-row/output-channel coordinates."""
    if isinstance(projection, ProjectionOutputRequantWrapper):
        projection = projection.projection_module
    input_scale = (current_scale(input_quantizer) if input_quantizer is not None and input_quantizer.enabled
                   else values.new_tensor(1.))
    weight_scale = (projection._current_weight_scaling_factor()
                    if getattr(projection, 'weight_quantization_enabled', False) else values.new_tensor(1.))
    return (input_scale.to(values).reshape(1, -1, 1)
            * weight_scale.to(values).reshape(1, 1, -1)).clamp_min(torch.finfo(values.dtype).tiny)


class PositionEmbeddingQuantizer(Module):
    """
    Quantize position embeddings on the corresponding concatenated-token scales.
    """

    def __init__(self, pos_config):
        super(PositionEmbeddingQuantizer, self).__init__()
        self.pos_config = copy.deepcopy(pos_config or {})
        self.scaling_mode = self.pos_config.get('scaling_mode', 'detached')
        # Older snapshots always detached their copied source scales.
        if self.scaling_mode == 'from_embedding_projection_output_requant':
            self.scaling_mode = 'detached'
        if self.scaling_mode not in ('detached', 'trainable'):
            raise ValueError('position embedding scaling mode must be detached or trainable')
        self.pos_embed_bitwidth = int(self.pos_config.get("pos_embed_bitwidth", 8))
        scaling_factor = torch.as_tensor(
            _deferred_scaling_factor_value(
                self.pos_config.get("scaling_factor", 1.0)
            ),
            dtype=torch.float32,
        )
        self.register_buffer("pos_embed_scaling_factor", scaling_factor)
        self.register_buffer("pos_embed_integer", torch.zeros(1, dtype=torch.float32))

    def set_scaling_factor(self, scaling_factor):
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=self.pos_embed_scaling_factor.dtype,
            device=self.pos_embed_scaling_factor.device,
        )
        if self.pos_embed_scaling_factor.shape != scaling_factor.shape:
            del self.pos_embed_scaling_factor
            self.register_buffer(
                "pos_embed_scaling_factor",
                scaling_factor.detach().clone(),
            )
        else:
            self.pos_embed_scaling_factor.copy_(scaling_factor.detach())

    def _scale_view(self, pos_embed, scaling_factor=None):
        source_scale = self.pos_embed_scaling_factor if scaling_factor is None else scaling_factor
        if self.scaling_mode == 'detached':
            source_scale = source_scale.detach()
        scale = torch.clamp(
            source_scale.to(
                device=pos_embed.device,
                dtype=pos_embed.dtype,
            ),
            min=torch.finfo(pos_embed.dtype).tiny,
        )
        if scale.numel() == 1:
            return scale.view(1, 1, 1)
        if self.pos_config.get('granularity') == 'per_row_per_column':
            if scale.shape != (1, pos_embed.shape[1], pos_embed.shape[2]):
                raise ValueError('position scale shape must match token positions and channels')
            return scale
        if self.pos_config.get('granularity') == 'per_row':
            if scale.numel() != pos_embed.shape[1]:
                raise ValueError("position scale count must match token positions")
            return scale.view(1, -1, 1)
        return scale.view(1, 1, -1)

    def quantized_pos_embed(self, pos_embed, scaling_factor=None):
        scale = self._scale_view(pos_embed, scaling_factor)
        qmax = 2 ** (self.pos_embed_bitwidth - 1) - 1
        qmin = -qmax - 1
        pos_embed_integer = torch.round(pos_embed / scale)
        pos_embed_integer = torch.clamp(pos_embed_integer, qmin, qmax)
        self.pos_embed_integer = pos_embed_integer.detach()
        return fake_quantize(pos_embed, scale, qmin, qmax)

    def forward(self, pos_embed, scaling_factor):
        # Keep reporting/checkpoint buffers detached; pass the live graph locally.
        self.set_scaling_factor(scaling_factor)
        return self.quantized_pos_embed(pos_embed, scaling_factor)


class I_ViT_layernorm(Module):
    """
    I-ViT integer-style LayerNorm approximation.

    The module receives dequantized floating-point placeholders, reconstructs
    integer inputs with the LayerNorm input scale, applies the integer
    approximation, and returns the dequantized output value.
    """

    def __init__(self, layernorm):
        super(I_ViT_layernorm, self).__init__()
        self.layernorm = layernorm
        self.register_buffer("input_scaling_factor", torch.ones(1, dtype=torch.float32))

    def set_input_scaling_factor(self, scaling_factor):
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=self.input_scaling_factor.dtype,
            device=self.input_scaling_factor.device,
        )
        self.input_scaling_factor = scaling_factor.detach().clamp_min(1e-8).clone()

    def _affine_params(self, x):
        normalized_shape = getattr(self.layernorm, "normalized_shape", (x.shape[-1],))
        if getattr(self.layernorm, "elementwise_affine", True):
            gamma = self.layernorm.weight
            beta = self.layernorm.bias
        else:
            gamma = torch.ones(
                normalized_shape,
                dtype=x.dtype,
                device=x.device,
            )
            beta = torch.zeros(
                normalized_shape,
                dtype=x.dtype,
                device=x.device,
            )
        return gamma.to(device=x.device, dtype=x.dtype), beta.to(
            device=x.device,
            dtype=x.dtype,
        )

    def approximate(self, x_real, scaling_factor=None):
        scaling_factor = self.input_scaling_factor if scaling_factor is None else scaling_factor
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=x_real.dtype,
            device=x_real.device,
        )
        scaling_factor = torch.clamp(scaling_factor, min=1e-8)

        gamma, beta = self._affine_params(x_real)
        channels = x_real.shape[-1]
        sqrt_channels = torch.sqrt(torch.tensor(
            float(channels),
            dtype=x_real.dtype,
            device=x_real.device,
        ))

        x_int = torch.round(x_real / scaling_factor)
        if scaling_factor.numel() > 1 and scaling_factor.shape[-1] == channels:
            # Channel codes use different units: align before mean/variance.
            common_scale = scaling_factor.amin(dim=-1, keepdim=True)
            x_int = torch.round(x_int * (scaling_factor / common_scale))
        mean_int = torch.round(x_int.mean(dim=-1, keepdim=True))
        centered = x_int - mean_int
        var_sum = torch.sum(centered * centered, dim=-1, keepdim=True)
        std = torch.floor(torch.sqrt(torch.clamp(var_sum, min=1.0)))
        factor = torch.clamp(
            torch.floor((2 ** 31 - 1) / torch.clamp(std, min=1.0)),
            min=1.0,
        )
        if torch.any(factor <= 1.0):
            warnings.warn(
                "I_ViT_layernorm internal 31-bit normalization saturated; "
                "large layernorm input bitwidths may reduce approximation accuracy.",
                RuntimeWarning,
                stacklevel=2,
            )
        norm_int = torch.floor(centered * factor / 2.0)
        s_norm = sqrt_channels / float(2 ** 30)

        gamma_safe = torch.where(
            gamma.abs() > 1e-8,
            gamma,
            torch.where(gamma >= 0, torch.ones_like(gamma), -torch.ones_like(gamma))
            * 1e-8,
        )
        bias_int = torch.floor((beta / gamma_safe) / s_norm)
        out_int = norm_int + bias_int
        s_out = s_norm * gamma
        out_real = out_int * s_out

        if getattr(self, 'retain_intermediates', True):
            self.x_int = x_int.detach()
            self.mean_int = mean_int.detach()
            self.centered = centered.detach()
            self.var_sum = var_sum.detach()
            self.std = std.detach()
            self.factor = factor.detach()
            self.norm_int = norm_int.detach()
            self.bias_int = bias_int.detach()
            self.out_int = out_int.detach()
            self.s_norm = torch.as_tensor(s_norm).detach()
            self.s_out = s_out.detach()
        return out_real

    def forward(self, x):
        return self.approximate(x)


class I_BERT_layernorm(Module):
    """
    Candidate I-BERT LayerNorm approximation.

    This is intentionally still a placeholder; fill in the I-BERT-specific
    approximation separately from I-ViT.
    """

    def __init__(self, layernorm):
        super(I_BERT_layernorm, self).__init__()
        self.layernorm = layernorm

    def forward(self, x):
        return self.layernorm(x)


class Model_2(Module):
    """
    Second candidate LayerNorm implementation selected by config.
    """

    def __init__(self, layernorm):
        super(Model_2, self).__init__()
        self.layernorm = layernorm

    def forward(self, x):
        return self.layernorm(x)


def _make_layernorm_candidate(layernorm, layernorm_function):
    if layernorm_function == "original":
        return layernorm
    if layernorm_function == "I_ViT_layernorm":
        return I_ViT_layernorm(layernorm)
    if layernorm_function == "I_BERT_layernorm":
        return I_BERT_layernorm(layernorm)
    if layernorm_function == "Model_2":
        return Model_2(layernorm)
    raise ValueError("unknown layernorm function: {}".format(layernorm_function))


class I_BERT_gelu(Module):
    """
    Candidate GELU implementation selected by config.
    """

    def forward(self, x):
        return F.gelu(x)


class I_ViT_gelu(Module):
    """
    I-ViT ShiftGELU approximation.
    """

    def __init__(self, input_scale_source=None, k_out=8, n=23, m=31):
        super(I_ViT_gelu, self).__init__()
        self.input_scale_source = input_scale_source
        self.k_out = int(k_out)
        self.n = int(n)
        self.m = int(m)
        self.register_buffer("input_scaling_factor", torch.ones(1, dtype=torch.float32))
        self.register_buffer(
            "output_sigmoid_scaling_factor",
            torch.tensor(1.0 / float(2 ** (self.k_out - 1)), dtype=torch.float32),
        )

    def set_input_scaling_factor(self, scaling_factor):
        scaling_factor = torch.as_tensor(
            scaling_factor,
            dtype=self.input_scaling_factor.dtype,
            device=self.input_scaling_factor.device,
        )
        if scaling_factor.numel() != 1:
            scaling_factor = scaling_factor.reshape(-1)[0].view(1)
        self.input_scaling_factor.copy_(torch.clamp(scaling_factor, min=1e-8))

    def _derived_fc1_output_scale(self, x):
        source = self.input_scale_source
        if source is None:
            return None

        projection = getattr(source, "fc1_module", source)
        source_activation_module = getattr(source, "input_scale_source_module", None)
        if (
                source_activation_module is not None
                and hasattr(source_activation_module, "scaling_factor")
                and hasattr(projection, "set_input_scaling_factor")):
            projection.set_input_scaling_factor(source_activation_module.scaling_factor)

        activation_scale = getattr(projection, "input_scaling_factor", None)
        if activation_scale is None and source_activation_module is not None:
            activation_scale = getattr(source_activation_module, "scaling_factor", None)
        if activation_scale is None:
            bias_config = getattr(projection, "bias_quant_config", {})
            activation_scale = bias_config.get("activation_scaling_factor")
        if activation_scale is None:
            return None

        if hasattr(projection, "_current_weight_scaling_factor"):
            weight_scale = projection._current_weight_scaling_factor()
        else:
            weight_scale = getattr(projection, "weight_scaling_factor", None)
        if weight_scale is None:
            return None

        activation_scale = torch.as_tensor(
            activation_scale,
            dtype=x.dtype,
            device=x.device,
        ).detach()
        if activation_scale.numel() != 1:
            activation_scale = torch.clamp(
                activation_scale.abs().max(),
                min=1e-8,
            ).view(1)

        weight_scale = torch.as_tensor(
            weight_scale,
            dtype=x.dtype,
            device=x.device,
        ).detach()
        target_scale = torch.clamp(activation_scale, min=1e-8) * torch.clamp(
            weight_scale,
            min=1e-8,
        )
        target_scale = target_scale.reshape(-1)
        if target_scale.numel() in (1, x.shape[-1]):
            return target_scale
        return torch.clamp(target_scale.abs().max(), min=1e-8).view(1)

    def _input_scale(self, x):
        if (
                self.input_scale_source is not None
                and getattr(self.input_scale_source, "enabled", True)
                and hasattr(self.input_scale_source, "scaling_factor")):
            return torch.clamp(
                self.input_scale_source.scaling_factor.to(
                    device=x.device,
                    dtype=x.dtype,
                ).reshape(-1),
                min=1e-8,
            )
        derived_scale = self._derived_fc1_output_scale(x)
        if derived_scale is not None:
            return torch.clamp(derived_scale, min=1e-8)
        return torch.clamp(
            self.input_scaling_factor.to(device=x.device, dtype=x.dtype).reshape(-1),
            min=1e-8,
        )

    @staticmethod
    def _shift_right(value, amount):
        return torch.floor(value / float(2 ** int(amount)))

    @staticmethod
    def _shift_left(value, amount):
        return value * torch.pow(
            torch.tensor(2.0, dtype=value.dtype, device=value.device),
            amount,
        )

    def _shift_exp(self, value, scale):
        exp_p = value + self._shift_right(value, 1) - self._shift_right(value, 4)
        i_0 = torch.floor(1.0 / scale)
        exp_p = torch.maximum(exp_p, -self.n * i_0)
        q = torch.floor(exp_p / (-i_0))
        r = -(exp_p - q * (-i_0))
        i_b = self._shift_right(-r, 1) + i_0
        i_exp = self._shift_left(i_b, self.n - q)
        s_exp = scale / float(2 ** self.n)
        return i_exp, s_exp, q, r, i_b, i_0, exp_p

    def forward(self, x):
        s_in = self._input_scale(x)
        i_in = torch.round(x / s_in)

        i_p = (
            i_in
            + self._shift_right(i_in, 1)
            + self._shift_right(i_in, 3)
            + self._shift_right(i_in, 4)
        )
        i_max = i_p.max(dim=-1, keepdim=True).values
        i_delta = i_p - i_max

        i_exp, s_exp, q, r, i_b, i_0, i_exp_p = self._shift_exp(i_delta, s_in)
        i_exp_prime, s_exp_prime, q_prime, r_prime, i_b_prime, _, i_exp_prime_p = (
            self._shift_exp(-i_max, s_in)
        )

        i_den = torch.clamp(i_exp + i_exp_prime, min=1.0)
        factor = torch.clamp(
            torch.floor((2 ** self.m - 1) / i_den),
            min=1.0,
        )
        if torch.any(factor <= 1.0):
            warnings.warn(
                "I_ViT_gelu internal 31-bit normalization saturated; "
                "large GELU input bitwidths may reduce approximation accuracy.",
                RuntimeWarning,
                stacklevel=2,
            )
        i_div = torch.floor(
            i_exp * factor / float(2 ** (self.m - self.k_out + 1))
        )
        s_div = 1.0 / float(2 ** (self.k_out - 1))

        i_out = i_in * i_div
        s_out = s_in * s_div
        out_real = i_out * s_out

        if getattr(self, 'retain_intermediates', True):
            self.i_in = i_in.detach()
            self.i_p = i_p.detach()
            self.i_max = i_max.detach()
            self.i_delta = i_delta.detach()
            self.i_exp = i_exp.detach()
            self.i_exp_prime = i_exp_prime.detach()
            self.i_den = i_den.detach()
            self.factor = factor.detach()
            self.i_div = i_div.detach()
            self.i_out = i_out.detach()
            self.s_in = torch.as_tensor(s_in).detach()
            self.s_exp = torch.as_tensor(s_exp).detach()
            self.s_exp_prime = torch.as_tensor(s_exp_prime).detach()
            self.s_out = torch.as_tensor(s_out).detach()
            self.q = q.detach()
            self.r = r.detach()
            self.i_b = i_b.detach()
            self.i_0 = torch.as_tensor(i_0).detach()
            self.i_exp_p = i_exp_p.detach()
            self.q_prime = q_prime.detach()
            self.r_prime = r_prime.detach()
            self.i_b_prime = i_b_prime.detach()
            self.i_exp_prime_p = i_exp_prime_p.detach()
        return out_real


class Model_2_gelu(Module):
    """
    Second candidate GELU implementation selected by config.
    """

    def forward(self, x):
        return F.gelu(x)


def _make_gelu_candidate(original_gelu, gelu_function, input_scale_source=None):
    if gelu_function == "original":
        return original_gelu
    if gelu_function == "I_ViT_gelu":
        return I_ViT_gelu(input_scale_source=input_scale_source)
    if gelu_function == "I_BERT_gelu":
        return I_BERT_gelu()
    if gelu_function == "Model_2":
        return Model_2_gelu()
    raise ValueError("unknown gelu function: {}".format(gelu_function))


class LayerNormInputRequantWrapper(Module):
    """
    Symmetric signed requantization before a LayerNorm module.
    """

    def __init__(self, layernorm, requant_config=None):
        super(LayerNormInputRequantWrapper, self).__init__()
        self.layernorm = layernorm
        self.requant_config = copy.deepcopy(requant_config or {})
        self.enabled = _config_enabled(self.requant_config)
        self.layernorm_input_bitwidth = int(
            self.requant_config.get(
                "layernorm_input_bitwidth",
                self.requant_config.get("second_layernorm_input_bitwidth", 8),
            )
        )
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        if self.granularity not in ("per_tensor", "per_channel", "per_column", "per_row"):
            raise ValueError("LayerNorm input granularity must be per_tensor, per_column, or per_row")
        self.scaling_mode = self.requant_config.get("scaling_mode", "calibration")
        if self.scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown layernorm input scaling mode: {}".format(
                self.scaling_mode
            ))
        self.trainable = self.scaling_mode == "trainable"

        base_layernorm = getattr(layernorm, "layernorm", layernorm)
        normalized_shape = getattr(base_layernorm, "normalized_shape", ())
        channel_count = int(normalized_shape[-1]) if normalized_shape else 1
        range_shape = (channel_count,) if self.granularity in ("per_channel", "per_column") else (1,)
        symmetric_range = torch.ones(range_shape, dtype=torch.float32)
        self.register_buffer("layernorm_input_symmetric_range", symmetric_range)

        self.register_buffer(
            "scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer("layernorm_input_integer", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(range_shape, dtype=torch.float32))
        register_scale(self, "scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        qmax = 2 ** (self.layernorm_input_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _set_range_buffer(self, name, value):
        existing = getattr(self, name)
        if existing.shape != value.shape:
            setattr(self, name, value.detach().clone())
        else:
            existing.copy_(value.detach().to(existing))

    def _scale_view(self, scale, x):
        if self.granularity == 'per_tensor':
            return scale.view(1)
        if self.granularity == 'per_row':
            if x.ndim != 3 or scale.numel() != x.shape[1]:
                raise ValueError('per_row LayerNorm input expects a fixed token count in BNC')
            return scale.view(1, -1, 1)
        if scale.numel() != x.shape[-1]:
            raise ValueError('LayerNorm input feature count must remain fixed')
        return scale.view(*([1] * (x.ndim - 1)), -1)

    def _update_runtime_range(self, x):
        with torch.no_grad():
            absolute = x.detach().abs()
            if self.granularity == 'per_tensor':
                batch_range = absolute.amax().view(1)
            elif self.granularity == 'per_row':
                if x.ndim != 3:
                    raise ValueError('per_row LayerNorm input expects [batch, tokens, channels]')
                batch_range = absolute.amax(dim=(0, 2))
            else:
                batch_range = absolute.amax(dim=tuple(range(x.ndim - 1))) if x.ndim > 1 else absolute
            batch_range = batch_range.clamp_min(1e-8)
            if self.runtime_calibration_steps.item() and batch_range.shape != self.runtime_observed_range.shape:
                raise ValueError('LayerNorm scale dimensions must remain fixed')
            if self.runtime_observed_range.numel() not in (1, batch_range.numel()):
                raise ValueError('Unexpected LayerNorm scale dimensions')
            observed = torch.maximum(self.runtime_observed_range, batch_range)
            self._set_range_buffer('runtime_observed_range', observed)
            self._set_range_buffer('layernorm_input_symmetric_range', observed)
            self._set_range_buffer('scaling_factor', self._scaling_from_range(observed))
            self.runtime_calibration_steps.add_(1)

    def requantize_input(self, x):
        if not self.enabled:
            return x
        if self._runtime_observer_active():
            self._update_runtime_range(x)

        symmetric_range = self.layernorm_input_symmetric_range.to(
            device=x.device,
            dtype=x.dtype,
        )
        scale = self._scaling_from_range(symmetric_range)
        scale = resolve_scale(self, "scaling_factor", scale)
        self._set_range_buffer('scaling_factor', scale)
        qmax = 2 ** (self.layernorm_input_bitwidth - 1) - 1
        qmin = -qmax - 1
        scale = torch.clamp(scale, min=1e-8)
        scale_view = self._scale_view(scale, x)
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.layernorm_input_integer = x_integer.detach()
        return fake_quantize(x, scale_view, qmin, qmax)

    def apply_layernorm_to_requantized_input(self, x_requantized):
        if hasattr(self.layernorm, "set_input_scaling_factor"):
            self.layernorm.set_input_scaling_factor(self._scale_view(self.scaling_factor, x_requantized))
        return self.layernorm(x_requantized)

    def forward(self, x):
        return self.apply_layernorm_to_requantized_input(self.requantize_input(x))


class FirstLayerNormInputRequantWrapper(LayerNormInputRequantWrapper):
    """Independent signed input requantization, per tensor or token row."""
    def __init__(self, layernorm, requant_config=None):
        config = copy.deepcopy(requant_config or {})
        config.setdefault('layernorm_input_bitwidth', 16)
        if int(config['layernorm_input_bitwidth']) < 2:
            raise ValueError('First LayerNorm input bitwidth must be >= 2')
        if config.get('granularity', 'per_tensor') not in ('per_tensor', 'per_row'):
            raise ValueError('First LayerNorm input granularity must be per_tensor or per_row')
        super().__init__(layernorm, config)


class SecondLayerNormInputRequantWrapper(LayerNormInputRequantWrapper):
    """Independent signed requantization of the first residual sum."""
    def __init__(self, layernorm, requant_config=None):
        config = copy.deepcopy(requant_config or {})
        bits = int(config.get('second_layernorm_input_bitwidth', 16))
        if bits < 2:
            raise ValueError('Second LayerNorm input bitwidth must be >= 2')
        if config.get('granularity', 'per_tensor') not in ('per_tensor', 'per_row'):
            raise ValueError('Second LayerNorm input granularity must be per_tensor or per_row')
        config['layernorm_input_bitwidth'] = bits
        super().__init__(layernorm, config)


class WoOutputRequantWrapper(Module):
    """
    Requantize Wo output with the matching norm1 input requantization scale and bitwidth.
    """

    def __init__(self, projection_module, requant_config=None,
                 source_requant_module=None):
        super(WoOutputRequantWrapper, self).__init__()
        self.projection_module = projection_module
        self.requant_config = copy.deepcopy(requant_config or {})
        self.source_requant_module = source_requant_module
        self.enabled = _config_enabled(self.requant_config)
        self.wo_output_bitwidth = int(
            self.requant_config.get("wo_output_bitwidth", 8)
        )
        self.granularity = self.requant_config.get("granularity", "inherited")
        self._sync_source_settings()
        if self.granularity not in ("per_tensor", "per_row", "per_column", "per_channel", "inherited"):
            raise ValueError("Unsupported Wo output scale granularity")
        self.register_buffer("wo_output_integer", torch.zeros(1, dtype=torch.float32))

    def _sync_source_settings(self):
        source = self.source_requant_module
        if source is None:
            return
        self.wo_output_bitwidth = int(source.layernorm_input_bitwidth)
        self.granularity = source.granularity
        self.requant_config.update(
            wo_output_bitwidth=self.wo_output_bitwidth,
            granularity=self.granularity,
            scaling_mode='inherited',
        )

    def _source_scaling_factor(self, x):
        if self.source_requant_module is None:
            raise AttributeError("Residual output requantization requires a LayerNorm input scale")
        self._sync_source_settings()
        scale = current_scale(self.source_requant_module).to(device=x.device, dtype=x.dtype)
        return self.source_requant_module._scale_view(scale, x)

    def requantize_output(self, x):
        if not self.enabled:
            return x
        scale = torch.clamp(self._source_scaling_factor(x), min=1e-8)
        qmax = 2 ** (self.wo_output_bitwidth - 1) - 1
        qmin = -qmax - 1
        x_integer = torch.round(x / scale)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.wo_output_integer = x_integer.detach()
        x_requant = x_integer * scale
        return fake_quantize(x, scale, qmin, qmax)

    def forward(self, x):
        return self.requantize_output(self.projection_module(x))


class MlpFc2OutputRequantWrapper(Module):
    """
    Requantize MLP fc2 output with the matching norm2 input requantization scale.
    """

    def __init__(self, fc2_module, requant_config=None,
                 source_requant_module=None,
                 input_scale_source_module=None):
        super(MlpFc2OutputRequantWrapper, self).__init__()
        self.fc2_module = fc2_module
        self.requant_config = copy.deepcopy(requant_config or {})
        self.source_requant_module = source_requant_module
        self.input_scale_source_module = input_scale_source_module
        self.enabled = _config_enabled(self.requant_config)
        self.mlp_fc2_output_bitwidth = int(
            self.requant_config.get("mlp_fc2_output_bitwidth", 8)
        )
        self.granularity = self.requant_config.get("granularity", "inherited")
        self.scaling_mode = "inherited"
        self._sync_source_settings()
        if self.granularity not in ("per_tensor", "per_row", "per_column", "inherited"):
            raise ValueError("Unsupported MLP fc2 output granularity")
        self.register_buffer("mlp_fc2_output_integer", torch.zeros(1, dtype=torch.float32))

    def _sync_source_settings(self):
        source = self.source_requant_module
        if source is None:
            return
        self.mlp_fc2_output_bitwidth = int(source.layernorm_input_bitwidth)
        self.granularity = source.granularity
        self.requant_config.update(
            mlp_fc2_output_bitwidth=self.mlp_fc2_output_bitwidth,
            granularity=self.granularity,
            scaling_mode='inherited',
        )

    def _source_scaling_factor(self, x):
        if self.source_requant_module is None:
            raise AttributeError("Residual output requantization requires a LayerNorm input scale")
        self._sync_source_settings()
        scale = current_scale(self.source_requant_module).to(device=x.device, dtype=x.dtype)
        return self.source_requant_module._scale_view(scale, x)

    def requantize_output(self, x):
        if not self.enabled:
            return x
        scale = torch.clamp(self._source_scaling_factor(x), min=1e-8)
        qmax = 2 ** (self.mlp_fc2_output_bitwidth - 1) - 1
        qmin = -qmax - 1
        x_integer = torch.round(x / scale)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.mlp_fc2_output_integer = x_integer.detach()
        x_requant = x_integer * scale
        return fake_quantize(x, scale, qmin, qmax)

    def forward(self, x):
        if (
                self.input_scale_source_module is not None
                and hasattr(self.input_scale_source_module, "scaling_factor")
                and hasattr(self.fc2_module, "set_input_scaling_factor")):
            self.fc2_module.set_input_scaling_factor(
                self.input_scale_source_module.scaling_factor
            )
        return self.requantize_output(self.fc2_module(x))


class MlpFc1OutputRequantWrapper(Module):
    """
    Symmetric signed tensor/column requantization after the first MLP projection.
    """

    def __init__(self, fc1_module, requant_config=None,
                 input_scale_source_module=None):
        super(MlpFc1OutputRequantWrapper, self).__init__()
        self.fc1_module = fc1_module
        self.requant_config = copy.deepcopy(requant_config or {})
        self.input_scale_source_module = input_scale_source_module
        self.enabled = _config_enabled(self.requant_config)
        self.mlp_fc1_output_bitwidth = int(
            self.requant_config.get("mlp_fc1_output_bitwidth", 8)
        )
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        if self.granularity not in ("per_tensor", "per_column"):
            raise ValueError("FC1 output granularity must be per_tensor or per_column")
        self.scaling_mode = self.requant_config.get("scaling_mode", "calibration")
        if self.scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown mlp fc1 output scaling mode: {}".format(
                self.scaling_mode
            ))
        self.trainable = self.scaling_mode == "trainable"

        symmetric_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer("mlp_fc1_output_symmetric_range", symmetric_range)
        self.register_buffer(
            "scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer("mlp_fc1_output_integer", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(1, dtype=torch.float32))
        register_scale(self, "scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        qmax = 2 ** (self.mlp_fc1_output_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _set_scale_buffer(self, name, value):
        existing = getattr(self, name)
        if existing.shape != value.shape:
            setattr(self, name, value.detach().clone())
        else:
            existing.copy_(value.detach().to(existing))

    def _update_runtime_range(self, x):
        with torch.no_grad():
            if self.granularity == 'per_tensor':
                batch_range = x.detach().abs().amax().clamp_min(1e-8).view(1)
            else:
                batch_range = x.detach().abs().reshape(-1, x.shape[-1]).amax(dim=0).clamp_min(1e-8)
            if self.runtime_calibration_steps.item() and batch_range.shape != self.runtime_observed_range.shape:
                raise ValueError('FC1 output feature count must remain fixed')
            observed = torch.maximum(self.runtime_observed_range, batch_range)
            self._set_scale_buffer('runtime_observed_range', observed)
            self._set_scale_buffer('mlp_fc1_output_symmetric_range', observed)
            self._set_scale_buffer('scaling_factor', self._scaling_from_range(observed))
            self.runtime_calibration_steps.add_(1)

    def requantize_output(self, x):
        if not self.enabled:
            return x
        if self._runtime_observer_active():
            self._update_runtime_range(x)

        symmetric_range = self.mlp_fc1_output_symmetric_range.to(
            device=x.device,
            dtype=x.dtype,
        )
        scale = torch.clamp(self._scaling_from_range(symmetric_range), min=1e-8)
        scale = resolve_scale(self, "scaling_factor", scale)
        self._set_scale_buffer('scaling_factor', scale)
        if self.granularity == 'per_column' and scale.numel() != x.shape[-1]:
            raise ValueError('FC1 output feature count must remain fixed')
        qmax = 2 ** (self.mlp_fc1_output_bitwidth - 1) - 1
        qmin = -qmax - 1
        x_integer = torch.round(x / scale)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.mlp_fc1_output_integer = x_integer.detach()
        x_requant = x_integer * scale
        return fake_quantize(x, scale, qmin, qmax)

    def forward(self, x):
        if (
                self.input_scale_source_module is not None
                and hasattr(self.input_scale_source_module, "scaling_factor")
                and hasattr(self.fc1_module, "set_input_scaling_factor")):
            self.fc1_module.set_input_scaling_factor(
                _linear_activation_scale(self.input_scale_source_module)
            )
        return self.requantize_output(self.fc1_module(x))


class GeluOutputRequantWrapper(Module):
    """
    Symmetric signed per-tensor requantization after the GELU module.
    """

    def __init__(self, gelu_module, requant_config=None):
        super(GeluOutputRequantWrapper, self).__init__()
        self.gelu_module = gelu_module
        self.requant_config = copy.deepcopy(requant_config or {})
        self.enabled = _config_enabled(self.requant_config)
        self.quantization_scheme = self.requant_config.get('quantization_scheme', 'uniform')
        if self.quantization_scheme == 'symmetric':
            self.quantization_scheme = 'uniform'
        if self.quantization_scheme not in ('uniform', 'signed-logarithmic', 'unsigned-logarithmic'):
            raise ValueError('unknown GELU output quantization scheme')
        self.gelu_output_bitwidth = int(
            self.requant_config.get("gelu_output_bitwidth", 8)
        )
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        if self.granularity != "per_tensor":
            raise ValueError("GELU output granularity must be per_tensor")
        self.scaling_mode = self.requant_config.get("scaling_mode", "calibration")
        if self.scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown gelu output scaling mode: {}".format(
                self.scaling_mode
            ))
        self.trainable = self.scaling_mode == "trainable"
        self.scaling_initialization_multiplier = float(self.requant_config.get('scaling_initialization_multiplier', 1.0))
        if not 0 < self.scaling_initialization_multiplier < float('inf'):
            raise ValueError('GELU scaling initialization multiplier must be finite and positive')

        symmetric_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer("gelu_output_symmetric_range", symmetric_range)
        self.register_buffer(
            "scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer("gelu_output_integer", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(1, dtype=torch.float32))
        register_scale(self, "scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        real_range = torch.clamp(symmetric_range.abs(), min=1e-8)
        if self.quantization_scheme in ('signed-logarithmic', 'unsigned-logarithmic'):
            return real_range
        qmax = 2 ** (self.gelu_output_bitwidth - 1) - 1
        return real_range / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _set_scale_buffer(self, name, value):
        existing = getattr(self, name)
        if existing.shape != value.shape:
            setattr(self, name, value.detach().clone())
        else:
            existing.copy_(value.detach().to(existing))

    def _scale_view(self, scale, x):
        return scale.reshape(1)

    def _update_runtime_range(self, x):
        with torch.no_grad():
            observed_values = x.detach() if self.quantization_scheme == 'unsigned-logarithmic' else x.detach().abs()
            batch_range = observed_values.amax().clamp_min(1e-8).reshape(1)
            observed = torch.maximum(self.runtime_observed_range.to(x), batch_range)
            self._set_scale_buffer('runtime_observed_range', observed)
            self._set_scale_buffer('gelu_output_symmetric_range', observed)
            self._set_scale_buffer('scaling_factor', self._scaling_from_range(observed))
            self.runtime_calibration_steps.add_(1)

    def requantize_output(self, x):
        if not self.enabled:
            return x
        if self._runtime_observer_active():
            self._update_runtime_range(x)

        symmetric_range = self.gelu_output_symmetric_range.to(
            device=x.device,
            dtype=x.dtype,
        )
        scale = torch.clamp(self._scaling_from_range(symmetric_range), min=1e-8)
        if int(self.runtime_calibration_steps.item()) == 1:
            scale = scale * self.scaling_initialization_multiplier
        scale = resolve_scale(self, "scaling_factor", scale)
        self._set_scale_buffer("scaling_factor", scale)
        qmax = 2 ** (self.gelu_output_bitwidth - 1) - 1
        qmin = -qmax - 1
        scale_view = self._scale_view(scale, x)
        if self.quantization_scheme in ('unsigned-logarithmic', 'signed-logarithmic'):
            signed = self.quantization_scheme == 'signed-logarithmic'
            output = logarithmic_fake_quantize(x, scale_view, self.gelu_output_bitwidth, signed=signed)
            if getattr(self, 'retain_intermediates', True):
                with torch.no_grad():
                    codes = output / scale_view
                    self.gelu_output_integer = codes
                    self.gelu_output_log2 = (-codes.abs().log2()).round().clamp(0, 2 ** self.gelu_output_bitwidth - 1)
            else:
                self.gelu_output_integer = x.new_empty(0)
                if hasattr(self, 'gelu_output_log2'):
                    del self.gelu_output_log2
            return output
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.gelu_output_integer = x_integer.detach()
        x_requant = x_integer * scale_view
        return fake_quantize(x, scale_view, qmin, qmax)

    def forward(self, x):
        return self.requantize_output(self.gelu_module(x))


class LayerNormOutputRequantWrapper(Module):
    """
    Symmetric signed requantization after a configured LayerNorm module.
    """

    def __init__(self, layernorm, requant_config=None):
        super(LayerNormOutputRequantWrapper, self).__init__()
        self.layernorm = layernorm
        self.requant_config = copy.deepcopy(requant_config or {})
        self.layernorm_output_bitwidth = int(
            self.requant_config.get(
                "layernorm_output_bitwidth",
                self.requant_config.get("second_layernorm_output_bitwidth", 8),
            )
        )
        self.scaling_initialization_multiplier = float(self.requant_config.get('scaling_initialization_multiplier', 1.0))
        if not 0 < self.scaling_initialization_multiplier < float('inf'):
            raise ValueError('LayerNorm scaling initialization multiplier must be finite and positive')
        self.quantization_scheme = self.requant_config.get('quantization_scheme', 'uniform')
        if self.quantization_scheme == 'symmetric':
            self.quantization_scheme = 'uniform'
        if self.quantization_scheme not in ('uniform', 'shared-scale-power-of-two'):
            raise ValueError('unknown LayerNorm output quantization scheme')
        self.exponent_bitwidth = int(self.requant_config.get('exponent_bitwidth', 4))
        if not 1 <= self.exponent_bitwidth <= 6:
            raise ValueError('LayerNorm exponent bitwidth must be between 1 and 6 for float32 simulation')
        self.granularity = self.requant_config.get("granularity", "per_tensor")
        if self.quantization_scheme == 'shared-scale-power-of-two':
            self.granularity = 'per_column'

        if self.granularity not in ("per_tensor", "per_column", "per_row"):
            raise ValueError("unknown layernorm output granularity: {}".format(
                self.granularity
            ))
        self.scaling_mode = self.requant_config.get("scaling_mode", "calibration")
        if self.scaling_mode not in ("calibration", "trainable"):
            raise ValueError("unknown layernorm output scaling mode: {}".format(
                self.scaling_mode
            ))
        self.trainable = self.scaling_mode == "trainable"

        symmetric_range = torch.ones(1, dtype=torch.float32)
        self.register_buffer("layernorm_output_symmetric_range", symmetric_range)

        self.register_buffer(
            "scaling_factor",
            self._scaling_from_range(symmetric_range).detach().clone(),
        )
        self.register_buffer("layernorm_output_integer", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("runtime_calibration_steps", torch.zeros(1, dtype=torch.long))
        self.register_buffer("runtime_observed_range", torch.zeros(1, dtype=torch.float32))
        if self.quantization_scheme == 'shared-scale-power-of-two':
            self.register_buffer('shared_scaling_factor', torch.ones(1))
            self.register_buffer('shared_initialized', torch.tensor(False))
            self.channel_exponents = Parameter(torch.zeros(1), requires_grad=self.trainable)
            register_scale(self, 'shared_scaling_factor', self.trainable)
        else:
            register_scale(self, "scaling_factor", self.trainable)

    def _scaling_from_range(self, symmetric_range):
        qmax = 2 ** (self.layernorm_output_bitwidth - 1) - 1
        return torch.clamp(symmetric_range.abs(), min=1e-8) / qmax

    def _runtime_observer_active(self):
        if self.scaling_mode == "trainable":
            return int(self.runtime_calibration_steps.item()) == 0
        return True

    def _observed_range(self, x):
        if self.granularity == "per_tensor":
            return torch.clamp(x.detach().abs().max(), min=1e-8).view(1)
        if self.granularity == "per_row":
            if x.dim() != 3:
                raise ValueError("LayerNorm per_row expects [batch, tokens, channels]")
            # One persistent scale per token position, shared across the batch.
            return x.detach().abs().amax(dim=(0, 2)).clamp_min(1e-8)
        channel_count = x.shape[-1]
        return torch.clamp(
            x.detach().abs().reshape(-1, channel_count).max(dim=0).values,
            min=1e-8,
        )

    def _set_symmetric_range(self, target_range):
        if isinstance(self.layernorm_output_symmetric_range, Parameter):
            if self.layernorm_output_symmetric_range.shape != target_range.shape:
                self.layernorm_output_symmetric_range = Parameter(
                    target_range.detach().clone()
                )
            else:
                self.layernorm_output_symmetric_range.data.copy_(target_range)
        elif self.layernorm_output_symmetric_range.shape != target_range.shape:
            del self.layernorm_output_symmetric_range
            self.register_buffer(
                "layernorm_output_symmetric_range",
                target_range.detach().clone(),
            )
        else:
            self.layernorm_output_symmetric_range.copy_(target_range)

    def _set_scaling_factor(self, scale):
        if self.scaling_factor.shape != scale.shape:
            del self.scaling_factor
            self.register_buffer("scaling_factor", scale.detach().clone())
        else:
            self.scaling_factor.copy_(scale.detach().to(
                device=self.scaling_factor.device,
                dtype=self.scaling_factor.dtype,
            ))

    def _scale_view(self, scale, x):
        if self.granularity == "per_tensor":
            return scale.view(1)
        if self.granularity == "per_row":
            if x.dim() != 3 or scale.numel() != x.shape[1]:
                raise ValueError("LayerNorm per_row requires a fixed token count")
            return scale.view(1, -1, 1)
        return scale.view(*([1] * (x.dim() - 1)), -1)

    def _update_runtime_range(self, x):
        with torch.no_grad():
            batch_range = self._observed_range(x)
            if (self.granularity == "per_row"
                    and int(self.runtime_calibration_steps.item()) > 0
                    and self.runtime_observed_range.shape != batch_range.shape):
                raise ValueError("LayerNorm per_row requires a fixed token count")
            observed_range = torch.maximum(
                self.runtime_observed_range.to(device=x.device, dtype=x.dtype),
                batch_range,
            )
            if self.runtime_observed_range.shape != observed_range.shape:
                del self.runtime_observed_range
                self.register_buffer(
                    "runtime_observed_range",
                    observed_range.detach().clone().to(dtype=torch.float32),
                )
            else:
                self.runtime_observed_range.copy_(observed_range.detach().to(
                    device=self.runtime_observed_range.device,
                    dtype=self.runtime_observed_range.dtype,
                ))
            target_range = observed_range.detach().to(
                device=self.layernorm_output_symmetric_range.device,
                dtype=self.layernorm_output_symmetric_range.dtype,
            )
            self._set_symmetric_range(target_range)
            self._set_scaling_factor(self._scaling_from_range(target_range))
            self.runtime_calibration_steps.add_(1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.quantization_scheme == 'shared-scale-power-of-two':
            # Channel dimensions are discovered from the first activation batch.
            for name in ('channel_exponents', 'scaling_factor', 'runtime_observed_range',
                         'layernorm_output_symmetric_range', 'layernorm_output_integer'):
                value = state_dict.get(prefix + name)
                if value is not None and getattr(self, name).shape != value.shape:
                    existing = getattr(self, name)
                    if isinstance(existing, Parameter):
                        existing.data = torch.empty_like(value, device=existing.device)
                    else:
                        setattr(self, name, torch.empty_like(value, device=existing.device))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def effective_shared_scale(self):
        common = current_scale(self, 'shared_scaling_factor')
        exponents = unsigned_exponent_ste(self.channel_exponents, self.exponent_bitwidth)
        return common * torch.pow(2.0, exponents)

    def _requantize_shared_power(self, x):
        if bool(self.shared_initialized.item()) and self.channel_exponents.numel() != x.shape[-1]:
            raise ValueError('shared-scale-power-of-two requires a fixed channel count')
        if self._runtime_observer_active():
            self._update_runtime_range(x)
            with torch.no_grad():
                ideal = self._scaling_from_range(self.layernorm_output_symmetric_range)
                maximum = 2 ** self.exponent_bitwidth - 1
                common = ideal.min().reshape(1)
                if not bool(self.shared_initialized.item()):
                    common = common * self.scaling_initialization_multiplier
                exponent = torch.round(torch.log2(ideal / common)).clamp(0, maximum)
                self.shared_scaling_factor.copy_(common)
                if not bool(self.shared_initialized.item()):
                    # Preserve the parameter object already registered with the optimizer.
                    self.channel_exponents.data = exponent.clone()
                else:
                    self.channel_exponents.copy_(exponent)
                self.shared_initialized.fill_(True)
        common = resolve_scale(self, 'shared_scaling_factor', self.shared_scaling_factor)
        scale = common * torch.pow(2.0, unsigned_exponent_ste(self.channel_exponents, self.exponent_bitwidth))
        self._set_scaling_factor(scale)
        qmax = 2 ** (self.layernorm_output_bitwidth - 1) - 1
        scale_view = self._scale_view(scale, x)
        output = fake_quantize(x, scale_view, -qmax, qmax)
        with torch.no_grad():
            self.layernorm_output_integer = torch.round(x / scale_view).clamp(-qmax, qmax)
        return output

    def requantize_output(self, x):
        if self.quantization_scheme == 'shared-scale-power-of-two':
            return self._requantize_shared_power(x)
        if self._runtime_observer_active():
            self._update_runtime_range(x)

        symmetric_range = self.layernorm_output_symmetric_range.to(
            device=x.device,
            dtype=x.dtype,
        )
        scale = self._scaling_from_range(symmetric_range)
        if int(self.runtime_calibration_steps.item()) == 1:
            scale = scale * self.scaling_initialization_multiplier
        scale = resolve_scale(self, "scaling_factor", scale)
        self._set_scaling_factor(scale)
        qmax = 2 ** (self.layernorm_output_bitwidth - 1) - 1
        qmin = -qmax - 1
        scale_view = self._scale_view(torch.clamp(scale, min=1e-8), x)
        x_integer = torch.round(x / scale_view)
        x_integer = torch.clamp(x_integer, qmin, qmax)
        self.layernorm_output_integer = x_integer.detach()
        x_requant = x_integer * scale_view
        return fake_quantize(x, scale_view, qmin, qmax)

    def forward(self, x):
        return self.requantize_output(self.layernorm(x))


def _first_layernorm_from_requantized_input(norm_module, x_requantized):
    if isinstance(norm_module, LayerNormOutputRequantWrapper):
        inner = norm_module.layernorm
        if isinstance(inner, (LayerNormInputRequantWrapper,)):
            return norm_module.requantize_output(
                inner.apply_layernorm_to_requantized_input(x_requantized)
            )
        return norm_module.requantize_output(inner(x_requantized))
    if isinstance(norm_module, (LayerNormInputRequantWrapper,)):
        return norm_module.apply_layernorm_to_requantized_input(x_requantized)
    return norm_module(x_requantized)


def _apply_optional_module(module, x):
    return module(x) if module is not None else x


class FirstResidualQuantizedBlockWrapper(Module):
    """
    Use input-requantized tensors for transformer residual additions.
    """

    def __init__(self, block):
        super(FirstResidualQuantizedBlockWrapper, self).__init__()
        self.block = block
        self.norm1_input_requantizer = _find_layernorm_input_requant_wrapper(
            block.norm1
        )
        if self.norm1_input_requantizer is None:
            raise TypeError(
                "FirstResidualQuantizedBlockWrapper needs block.norm1 to "
                "contain LayerNormInputRequantWrapper"
            )
        self.norm2_input_requantizer = None
        if hasattr(block, "norm2"):
            self.norm2_input_requantizer = _find_layernorm_input_requant_wrapper(
                block.norm2
            )

    def forward(self, x):
        block = self.block
        residual = self.norm1_input_requantizer.requantize_input(x)
        norm1_out = _first_layernorm_from_requantized_input(
            block.norm1,
            residual,
        )
        attn_out = block.attn(norm1_out)
        attn_out = _apply_optional_module(getattr(block, "ls1", None), attn_out)
        drop_path1 = getattr(
            block,
            "drop_path1",
            getattr(block, "drop_path", None),
        )
        x = residual + _apply_optional_module(drop_path1, attn_out)

        norm2 = getattr(block, "norm2", None)
        mlp = getattr(block, "mlp", None)
        if norm2 is None or mlp is None:
            return x
        if self.norm2_input_requantizer is None:
            raise TypeError(
                "FirstResidualQuantizedBlockWrapper needs block.norm2 to "
                "contain LayerNormInputRequantWrapper for MLP residual quantization"
            )
        second_residual = self.norm2_input_requantizer.requantize_input(x)
        norm2_out = _first_layernorm_from_requantized_input(
            norm2,
            second_residual,
        )
        mlp_out = mlp(norm2_out)
        mlp_out = _apply_optional_module(getattr(block, "ls2", None), mlp_out)
        drop_path2 = getattr(
            block,
            "drop_path2",
            getattr(block, "drop_path", None),
        )
        x = second_residual + _apply_optional_module(drop_path2, mlp_out)
        return x


def _get_submodule(root, module_name):
    module = root
    for name in module_name.split("."):
        module = getattr(module, name)
    return module


def _set_submodule(root, module_name, new_module):
    names = module_name.split(".")
    parent = root
    for name in names[:-1]:
        parent = getattr(parent, name)
    setattr(parent, names[-1], new_module)


def _config_enabled(config):
    value = copy.deepcopy(config or {}).get("enable", "enable")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.lower()
        if normalized in ("enable", "yes", "true", "1"):
            return True
        if normalized in ("disable", "no", "false", "0"):
            return False
    raise ValueError("enable must be enable or disable")


def _scale_source_module_name(source_scale_param):
    if source_scale_param is None:
        return None
    for suffix in (
            ".output_requant", ".input_requant", ".requant"):
        if source_scale_param.endswith(suffix):
            return source_scale_param[:-len(suffix)]
    return source_scale_param


def _find_source_scale_module(model, source_scale_param):
    module_name = _scale_source_module_name(source_scale_param)
    if module_name is None:
        return None
    try:
        return _get_submodule(model, module_name)
    except AttributeError:
        return None


def _all_configs_disabled(*configs):
    return all(not _config_enabled(config) for config in configs)


def _find_layernorm_input_requant_wrapper(module):
    if isinstance(module, (LayerNormInputRequantWrapper,)):
        return module
    inner = getattr(module, "layernorm", None)
    if inner is not None:
        return _find_layernorm_input_requant_wrapper(inner)
    return None


def _is_logical_qkv_projection_weight(param_name):
    return (
        param_name.endswith(".attn.q.weight")
        or param_name.endswith(".attn.k.weight")
        or param_name.endswith(".attn.v.weight")
    )


def _apply_vit_qkv_weight_quantization(model, bit_config):
    for param_name in list(bit_config):
        if not param_name.endswith(".attn.q.weight"):
            continue
        prefix = param_name[:-len(".attn.q.weight")]
        q_config = bit_config.get("{}.attn.q.weight".format(prefix))
        k_config = bit_config.get("{}.attn.k.weight".format(prefix))
        v_config = bit_config.get("{}.attn.v.weight".format(prefix))
        q_bias_config = bit_config.get("{}.attn.q.bias".format(prefix))
        k_bias_config = bit_config.get("{}.attn.k.bias".format(prefix))
        v_bias_config = bit_config.get("{}.attn.v.bias".format(prefix))
        if q_config is None or k_config is None or v_config is None:
            raise KeyError("missing q, k, or v quantization config for {}".format(
                prefix
            ))
        if _all_configs_disabled(
                q_config,
                k_config,
                v_config,
                q_bias_config,
                k_bias_config,
                v_bias_config):
            continue
        module_name = "{}.attn.qkv".format(prefix)
        module = _get_submodule(model, module_name)
        wrapper = ViTQuantQKVWeightWrapper(
            module,
            q_config,
            k_config,
            v_config,
            q_bias_config,
            k_bias_config,
            v_bias_config,
        )
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_qkv_requantization(model, bit_config):
    """
    Wrap packed qkv modules so their Q, K, and V matrices are requantized.
    """
    for config_name in list(bit_config):
        if not config_name.endswith(".attn.q.requant"):
            continue
        prefix = config_name[:-len(".attn.q.requant")]
        q_config = bit_config.get("{}.attn.q.requant".format(prefix))
        k_config = bit_config.get("{}.attn.k.requant".format(prefix))
        v_config = bit_config.get("{}.attn.v.requant".format(prefix))
        if q_config is None or k_config is None or v_config is None:
            raise KeyError("missing q, k, or v requant config for {}".format(
                prefix
            ))
        q_bias_config = bit_config.get("{}.attn.q.bias".format(prefix), {})
        k_bias_config = bit_config.get("{}.attn.k.bias".format(prefix), {})
        v_bias_config = bit_config.get("{}.attn.v.bias".format(prefix), {})
        if _all_configs_disabled(
                q_config,
                k_config,
                v_config,
                q_bias_config,
                k_bias_config,
                v_bias_config):
            continue
        module_name = "{}.attn.qkv".format(prefix)
        module = _get_submodule(model, module_name)
        source_requant_module = _find_source_scale_module(
            model,
            q_bias_config.get("source_activation_scale_param"),
        )
        wrapper = QKVRequantWrapper(
            module,
            q_config,
            k_config,
            v_config,
            source_requant_module,
            num_heads=_get_submodule(model, prefix + '.attn').num_heads,
        )
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_qkt_requantization(model, bit_config):
    """
    Wrap attention modules so QK^T is requantized and softmax is selectable.
    """
    for config_name, requant_config in bit_config.items():
        if not config_name.endswith(".attn.qkt.requant"):
            continue
        module_name = config_name[:-len(".qkt.requant")]
        module = _get_submodule(model, module_name)
        softmax_config = bit_config.get("{}.softmax".format(module_name))
        softmax_output_requant_config = bit_config.get(
            "{}.softmax.output_requant".format(module_name)
        )
        attention_value_requant_config = bit_config.get(
            "{}.value.requant".format(module_name)
        )
        wo_bias_config = bit_config.get(
            "{}.proj.bias".format(module_name),
            {},
        )
        softmax_function = copy.deepcopy(softmax_config or {}).get(
            "softmax_function", "original",
        )
        if (
                not _config_enabled(requant_config)
                and not _config_enabled(softmax_output_requant_config)
                and not _config_enabled(attention_value_requant_config)
                and not _config_enabled(wo_bias_config)
                and softmax_function == "original"):
            continue
        wrapper = AttentionQuantizationWrapper(
            module,
            requant_config,
            softmax_config,
            softmax_output_requant_config,
            attention_value_requant_config,
        )
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_wo_output_requantization(model, bit_config):
    """
    Wrap Wo projection modules using the matching norm1 input-requant scale.
    """
    for config_name, requant_config in bit_config.items():
        if not config_name.endswith(".attn.proj.requant"):
            continue
        if not _config_enabled(requant_config):
            continue
        source_name = requant_config.get("source_scale_param")
        if source_name is None:
            raise KeyError("Wo output requant config is missing source_scale_param")
        source_module_name = source_name[:-len(".input_requant")]
        source_module = _get_submodule(model, source_module_name)
        source_requant_module = _find_layernorm_input_requant_wrapper(source_module)
        if source_requant_module is None:
            raise TypeError(
                "{} must be wrapped by LayerNormInputRequantWrapper before "
                "applying Wo output requantization".format(source_module_name)
            )
        module_name = config_name[:-len(".requant")]
        module = _get_submodule(model, module_name)
        wrapper = WoOutputRequantWrapper(
            module,
            requant_config,
            source_requant_module,
        )
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_mlp_fc1_output_requantization(model, bit_config):
    """
    Wrap first MLP projection modules so fc1 outputs are requantized.
    """
    for config_name, requant_config in bit_config.items():
        if not config_name.endswith(".mlp.fc1.requant"):
            continue
        module_name = config_name[:-len(".requant")]
        bias_config = bit_config.get("{}.bias".format(module_name), {})
        if _all_configs_disabled(requant_config, bias_config):
            continue
        module = _get_submodule(model, module_name)
        input_scale_source_module = _find_source_scale_module(
            model,
            bias_config.get("source_activation_scale_param"),
        )
        wrapper = MlpFc1OutputRequantWrapper(
            module,
            requant_config,
            input_scale_source_module,
        )
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_gelu_output_requantization(model, bit_config):
    """
    Wrap GELU modules so their outputs are requantized.
    """
    for config_name, requant_config in bit_config.items():
        if not config_name.endswith(".mlp.act.requant"):
            continue
        if not _config_enabled(requant_config):
            continue
        module_name = config_name[:-len(".requant")]
        module = _get_submodule(model, module_name)
        wrapper = GeluOutputRequantWrapper(module, requant_config)
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_mlp_fc2_output_requantization(model, bit_config):
    """
    Wrap second MLP projection modules using the matching norm2 input scale.
    """
    for config_name, requant_config in bit_config.items():
        if not config_name.endswith(".mlp.fc2.requant"):
            continue
        module_name = config_name[:-len(".requant")]
        bias_config = bit_config.get("{}.bias".format(module_name), {})
        if _all_configs_disabled(requant_config, bias_config):
            continue
        source_name = requant_config.get("source_scale_param")
        if source_name is None:
            raise KeyError("MLP fc2 output requant config is missing source_scale_param")
        source_module_name = source_name[:-len(".input_requant")]
        source_module = _get_submodule(model, source_module_name)
        source_requant_module = _find_layernorm_input_requant_wrapper(source_module)
        if source_requant_module is None:
            raise TypeError(
                "{} must be wrapped by LayerNormInputRequantWrapper before "
                "applying MLP fc2 output requantization".format(source_module_name)
            )
        module = _get_submodule(model, module_name)
        input_scale_source_module = _find_source_scale_module(
            model,
            bias_config.get("source_activation_scale_param"),
        )
        wrapper = MlpFc2OutputRequantWrapper(
            module,
            requant_config,
            source_requant_module,
            input_scale_source_module,
        )
        _set_submodule(model, module_name, wrapper)
    return model


def _embedding_projection_output_scaling_factor(model, trainable=False):
    if not hasattr(model, "patch_embed") or not hasattr(model.patch_embed, "proj"):
        return None
    embedding_proj = model.patch_embed.proj
    if not isinstance(embedding_proj, ProjectionOutputRequantWrapper):
        return None
    if not embedding_proj.enabled:
        return None
    if trainable:
        if embedding_proj.quantization_mode == 'independent':
            return current_scale(embedding_proj)
        base = embedding_proj._dependent_base_scale(embedding_proj.scaling_factor)
        exponent = unsigned_exponent_ste(embedding_proj.channel_exponents, embedding_proj.exponent_bitwidth)
        return base * torch.pow(2., exponent)
    return embedding_proj.scaling_factor


def _position_embedding_scale(model):
    quantizer = getattr(model, 'pos_embed_quantizer', None)
    trainable = quantizer is not None and quantizer.scaling_mode == 'trainable'
    scaling_factor = _embedding_projection_output_scaling_factor(model, trainable=trainable)
    if scaling_factor is None:
        projection = getattr(getattr(model, 'patch_embed', None), 'proj', None)
        if projection is None or quantizer is None:
            return None
        scaling_factor = _embedding_accumulator_scale(
            projection, getattr(model, 'input_quantizer', None), model.pos_embed)
        from .quantization_config import _embedding_bias_granularity
        granularity = _embedding_bias_granularity(
            'per_row' if scaling_factor.shape[1] > 1 else 'per_tensor',
            'per_row' if scaling_factor.shape[2] > 1 else 'per_tensor')
        quantizer.pos_config['granularity'] = granularity
        quantizer.pos_config['source_scale_param'] = 'concatenated_tokens'
        cls_quantizer = getattr(model, 'cls_token_quantizer', None)
        if cls_quantizer is not None:
            quantizer.pos_embed_bitwidth = cls_quantizer.cls_token_bitwidth
    else:
        granularity = model.patch_embed.proj.granularity
    cls_scale = scaling_factor
    position_scale = scaling_factor
    if granularity in ('per_row', 'per_row_per_column'):
        # Prefix positions use the scale actually assigned to CLS.
        cls_quantizer = getattr(model, 'cls_token_quantizer', None)
        cls_scale = (current_scale(cls_quantizer, 'cls_token_scaling_factor') if cls_quantizer is not None
                     else scaling_factor.amax(dim=1, keepdim=True))
        if not getattr(model, 'no_embed_class', False):
            prefixes = getattr(model, 'num_prefix_tokens', 1)
            position_scale = torch.cat((cls_scale.expand(1, prefixes, -1), scaling_factor), dim=1)
    return position_scale if trainable else position_scale.detach()


def _sync_token_scales_from_embedding_projection_output(model):
    scale = _position_embedding_scale(model)
    if scale is None:
        return False
    if hasattr(model, 'pos_embed_quantizer'):
        model.pos_embed_quantizer.set_scaling_factor(scale)
    return True


def _patch_vit_pos_embed(model):
    if not hasattr(model, "_pos_embed"):
        raise AttributeError("model does not expose a timm-style _pos_embed method")
    if not hasattr(model, "_original_pos_embed"):
        model._original_pos_embed = model._pos_embed
    model._pos_embed = MethodType(_quantized_pos_embed, model)


def _quantized_pos_embed(self, x):
    to_cat = []
    if getattr(self, 'cls_token', None) is not None:
        to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
    if getattr(self, 'reg_token', None) is not None:
        to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))
    prefix_tokens = sum(value.shape[1] for value in to_cat)
    if to_cat:
        x = torch.cat(to_cat + [x], dim=1)
    if hasattr(self, 'cls_token_quantizer'):
        x = self.cls_token_quantizer(x, self.patch_embed.proj,
                                    getattr(self, 'input_quantizer', None), prefix_tokens)
    position_scale = _position_embedding_scale(self)
    pos_embed = getattr(self, 'pos_embed', None)
    if pos_embed is not None and hasattr(self, 'pos_embed_quantizer') and position_scale is not None:
        pos_embed = self.pos_embed_quantizer(pos_embed, position_scale)
    if pos_embed is not None:
        if getattr(self, 'no_embed_class', False):
            x = torch.cat((x[:, :prefix_tokens], x[:, prefix_tokens:] + pos_embed), dim=1)
        else:
            x = x + pos_embed
    pos_drop = getattr(self, 'pos_drop', None)
    return pos_drop(x) if pos_drop is not None else x


def apply_vit_weight_quantization(model, bit_config):
    """
    Replace configured ViT/DeiT Linear and Conv2d modules with weight wrappers.
    """
    model = _apply_vit_qkv_weight_quantization(model, bit_config)
    for param_name, quant_config in bit_config.items():
        if not param_name.endswith(".weight"):
            continue
        if _is_logical_qkv_projection_weight(param_name):
            continue
        bias_quant_config = bit_config.get(param_name[:-len(".weight")] + ".bias")
        if not _config_enabled(quant_config) and not _config_enabled(bias_quant_config):
            continue
        module_name = param_name[:-len(".weight")]
        module = _get_submodule(model, module_name)
        wrapper = ViTQuantWeightWrapper(module, quant_config, bias_quant_config)
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_embedding_projection_output_requantization(model, bit_config):
    """
    Requantize projection output, deferring until CLS concatenation when enabled.
    """
    requant_config = bit_config.get("patch_embed.proj.output_requant")
    if requant_config is None or not _config_enabled(requant_config):
        return model
    module = _get_submodule(model, "patch_embed.proj")
    wrapper = ProjectionOutputRequantWrapper(module, requant_config)
    wrapper.requantize_after_concat = hasattr(model, "cls_token_quantizer")
    _set_submodule(model, "patch_embed.proj", wrapper)
    return model


def apply_vit_cls_token_quantization(model, bit_config):
    """
    Patch timm-style ViT _pos_embed to concatenate a quantized cls_token.
    """
    cls_config = bit_config.get("cls_token")
    if cls_config is None or not _config_enabled(cls_config):
        return model
    if not hasattr(model, "cls_token"):
        raise AttributeError("model does not have a cls_token parameter")
    projection = getattr(getattr(model, 'patch_embed', None), 'proj', None)
    if 'scale_policy' not in cls_config and 'patch_embed.proj.output_requant' in bit_config:
        # Resolve older saved quantization dictionaries before optimizer creation.
        from .quantization_config import _cls_token, _embedding_bias_granularity
        input_config = bit_config.get('model_input', {})
        weight_config = bit_config.get('patch_embed.proj.weight', {})
        source_granularity = _embedding_bias_granularity(
            input_config.get('granularity', 'per_tensor') if input_config.get('quantization_enabled', False) else 'per_tensor',
            weight_config.get('embedding_weight_scaling_granularity', 'per_tensor')
            if weight_config and _config_enabled(weight_config) else 'per_tensor')
        module = projection.projection_module if isinstance(projection, ProjectionOutputRequantWrapper) else projection
        features = module.weight[0].numel()
        cls_config = _cls_token(
            input_config.get('input_bitwidth', 8), weight_config.get('embedding_weight_bitwidth', 8),
            model.cls_token.shape[-1], bit_config['patch_embed.proj.output_requant'], features,
            source_granularity, scaling_mode=cls_config.get('dependency_scaling_mode', 'detached'))
    model.cls_token_quantizer = ClassTokenQuantizer(cls_config)
    if isinstance(projection, ProjectionOutputRequantWrapper):
        projection.requantize_after_concat = True
    _patch_vit_pos_embed(model)
    return model


def apply_vit_pos_embed_quantization(model, bit_config):
    """
    Patch timm-style ViT _pos_embed to add a quantized positional embedding.
    """
    pos_config = bit_config.get("pos_embed")
    if pos_config is None or not _config_enabled(pos_config):
        return model
    if not hasattr(model, "pos_embed"):
        raise AttributeError("model does not have a pos_embed parameter")

    model.pos_embed_quantizer = PositionEmbeddingQuantizer(pos_config)
    _patch_vit_pos_embed(model)
    return model


def apply_vit_layernorm_function_selection(model, bit_config):
    """
    Replace transformer and output LayerNorms with configured candidates.
    """
    for config_name, layernorm_config in bit_config.items():
        if not (
                config_name.endswith(".norm1")
                or config_name.endswith(".norm2")
                or config_name == "norm"):
            continue
        layernorm_function = layernorm_config.get("layernorm_function", "original")
        module = _get_submodule(model, config_name)
        candidate = _make_layernorm_candidate(module, layernorm_function)
        _set_submodule(model, config_name, candidate)
    return model


def apply_vit_gelu_function_selection(model, bit_config):
    """
    Replace MLP GELU modules with the candidate selected by the config.
    """
    for config_name, gelu_config in bit_config.items():
        if not config_name.endswith(".mlp.act"):
            continue
        gelu_function = gelu_config.get("gelu_function", "original")
        prefix = config_name[:-len(".mlp.act")]
        input_scale_source = _get_submodule(model, "{}.mlp.fc1".format(prefix))
        module = _get_submodule(model, config_name)
        candidate = _make_gelu_candidate(
            module,
            gelu_function,
            input_scale_source=input_scale_source,
        )
        _set_submodule(model, config_name, candidate)
    return model


def apply_vit_layernorm_input_requantization(model, bit_config):
    """
    Wrap LayerNorm modules so their inputs are requantized before LayerNorm.
    """
    for config_name, requant_config in bit_config.items():
        if not config_name.endswith(".input_requant"):
            continue
        if not _config_enabled(requant_config) and not config_name.endswith((".norm1.input_requant", ".norm2.input_requant")):
            continue
        module_name = config_name[:-len(".input_requant")]
        module = _get_submodule(model, module_name)
        wrapper_type = (FirstLayerNormInputRequantWrapper if config_name.endswith('.norm1.input_requant') else
                        SecondLayerNormInputRequantWrapper if config_name.endswith('.norm2.input_requant') else LayerNormInputRequantWrapper)
        wrapper = wrapper_type(module, requant_config)
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_layernorm_output_requantization(model, bit_config):
    """
    Wrap configured LayerNorm modules so their outputs are requantized.
    """
    for config_name, requant_config in bit_config.items():
        if not (
                config_name.endswith(".norm1.output_requant")
                or config_name.endswith(".norm2.output_requant")
                or config_name == "norm.output_requant"):
            continue
        if not _config_enabled(requant_config):
            continue
        if config_name.endswith('.norm2.output_requant') and requant_config.get('quantization_scheme') != 'shared-scale-power-of-two' and requant_config.get('granularity', 'per_tensor') not in ('per_tensor', 'per_row'):
            raise ValueError('Second LayerNorm output supports only per_tensor or per_row')
        if config_name.endswith('.norm1.output_requant') and requant_config.get('quantization_scheme') != 'shared-scale-power-of-two' and requant_config.get('granularity', 'per_tensor') not in ('per_tensor', 'per_row'):
            raise ValueError('First LayerNorm output supports only per_tensor or per_row')
        module_name = config_name[:-len(".output_requant")]
        module = _get_submodule(model, module_name)
        wrapper = LayerNormOutputRequantWrapper(module, requant_config)
        _set_submodule(model, module_name, wrapper)
    return model


def apply_vit_layernorm_quantization(model, bit_config):
    """
    Apply norm1 candidate selection plus input and output requantization.
    """
    model = apply_vit_layernorm_function_selection(model, bit_config)
    model = apply_vit_layernorm_input_requantization(model, bit_config)
    model = apply_vit_layernorm_output_requantization(model, bit_config)
    return model


def apply_vit_classification_head_quantization(model, bit_config):
    """Connect the final LayerNorm activation scale to the classifier."""
    if not hasattr(model, "head"):
        raise AttributeError("model does not have a classification head")
    classifier = model.head
    if isinstance(classifier, ClassificationHeadQuantWrapper):
        return model
    model.head = ClassificationHeadQuantWrapper(
        classifier,
        _get_submodule(model, "norm"),
    )
    return model


def apply_vit_first_residual_quantization(model, bit_config):
    """
    Wrap transformer blocks so residual adds use requantized x.

    Apply this after LayerNorm input requantization and output branch wrappers,
    because it replaces blocks.N as a whole.
    """
    for config_name in bit_config:
        if not config_name.endswith(".norm1.input_requant"):
            continue
        block_name = config_name[:-len(".norm1.input_requant")]
        norm1_input_config = bit_config.get("{}.norm1.input_requant".format(block_name))
        norm2_input_config = bit_config.get("{}.norm2.input_requant".format(block_name))
        block = _get_submodule(model, block_name)
        if isinstance(block, FirstResidualQuantizedBlockWrapper):
            continue
        if _all_configs_disabled(
                norm1_input_config,
                norm2_input_config):
            continue
        wrapper = FirstResidualQuantizedBlockWrapper(block)
        _set_submodule(model, block_name, wrapper)
    return model

