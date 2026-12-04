"""Learnable step sizes for round-and-clamp fake quantization."""
import torch
from torch import nn


class _QuantizeWithScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale, qmin, qmax):
        normalized = value / scale
        ctx.save_for_backward(normalized)
        ctx.scale_shape = scale.shape
        ctx.qmin, ctx.qmax = qmin, qmax
        return (normalized.round().clamp(qmin, qmax) * scale).to(value.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (normalized,) = ctx.saved_tensors
        # Boundaries belong to the saturated branches of the requested equation.
        derivative = torch.where(
            normalized <= ctx.qmin, ctx.qmin,
            torch.where(normalized >= ctx.qmax, ctx.qmax,
                        normalized.round() - normalized),
        )
        grad_scale = (grad_output * derivative).sum_to_size(ctx.scale_shape)
        # Preserve the existing identity STE for floating-point master values.
        return grad_output, grad_scale, None, None


def fake_quantize(value, scale, qmin, qmax):
    """Use the specified scale derivative and the existing value STE."""
    if not scale.requires_grad or not torch.is_grad_enabled():
        reconstructed = (value / scale).round().clamp(qmin, qmax) * scale
        return value + (reconstructed.to(value.dtype) - value).detach()
    return _QuantizeWithScaleGradient.apply(value, scale, qmin, qmax)


class LearnedScale(nn.Module):
    """Register before optimizer creation; initialize once on first tensor use."""
    def __init__(self, initial_scale):
        super().__init__()
        self.value = nn.Parameter(initial_scale.detach().clone())
        self.register_buffer('initialized', torch.tensor(False))

    def forward(self, initial_scale):
        if not bool(self.initialized.item()):
            with torch.no_grad():
                initial_scale = initial_scale.detach().to(self.value).clamp_min(1e-8)
                if self.value.shape != initial_scale.shape:
                    # Per-head/channel dimensions can be discovered on first use.
                    # Keep the Parameter object already held by the optimizer.
                    self.value.data = initial_scale.clone()
                else:
                    self.value.copy_(initial_scale)
                self.initialized.fill_(True)
        return self.effective_value()

    def effective_value(self):
        # Positive forward scale, identity derivative even after a large update.
        return self.value + (self.value.clamp_min(1e-8) - self.value).detach()


def register_scale(module, name, trainable):
    if trainable:
        if not hasattr(module, 'learned_scales'):
            module.learned_scales = nn.ModuleDict()
        module.learned_scales[name] = LearnedScale(getattr(module, name))


def resolve_scale(module, name, calibration_scale):
    """Calibration retains its existing path; trainable uses a direct step size."""
    scales = getattr(module, 'learned_scales', {})
    if name in scales:
        return scales[name](calibration_scale)
    return calibration_scale


def current_scale(module, name='scaling_factor'):
    """Read a learned scale live, rather than reconstructing its initial range."""
    if (name == 'scaling_factor'
            and getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two'
            and bool(module.shared_initialized.item())):
        return module.effective_shared_scale()
    scales = getattr(module, 'learned_scales', {})
    if name in scales and bool(scales[name].initialized.item()):
        return scales[name].effective_value()
    return getattr(module, name)


@torch.no_grad()
def project_scales(model):
    """Keep optimizer-owned step sizes positive after each optimizer update."""
    for module in model.modules():
        if isinstance(module, LearnedScale) and bool(module.initialized.item()):
            module.value.clamp_(min=1e-8)
        if (getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two'
                or getattr(module, 'quantization_mode', None) == 'dependent'):
            module.channel_exponents.clamp_(0, 2 ** module.exponent_bitwidth - 1)


class _LogarithmicQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale, bits, signed):
        normalized = value / scale
        qmax = 2 ** int(bits) - 1
        floor = 2.0 ** (-qmax)
        # Custom forward runs without autograd: reuse this work buffer safely.
        codes = normalized.clone()
        if signed:
            codes.abs_()
        # log2(0)=-inf maps to qmax; unsigned negatives also saturate there.
        codes.clamp_min_(0).log2_().neg_().round_().clamp_(0, qmax).neg_().exp2_()
        if signed:
            # Zero saturates to the positive minimum magnitude, not an extra zero level.
            sign = normalized.sign()
            sign.masked_fill_(sign == 0, 1)
            codes.mul_(sign)
        saved = []
        if ctx.needs_input_grad[1]:
            # Save only the scale derivative, rather than two full float tensors.
            magnitude = normalized.abs() if signed else normalized
            saturated = (magnitude <= floor) | (magnitude >= 1)
            normalized.masked_fill_(saturated, 0)
            derivative = codes - normalized
            saved.append(derivative)
        ctx.scale_gradient = ctx.needs_input_grad[1]
        ctx.save_for_backward(*saved)
        ctx.scale_shape = scale.shape
        return codes.mul_(scale)

    @staticmethod
    def backward(ctx, gradient):
        saved = iter(ctx.saved_tensors)
        scale_gradient = None
        if ctx.scale_gradient:
            derivative = next(saved)
            scale_gradient = (gradient * derivative).sum_to_size(ctx.scale_shape)
        # Identity STE for all activation values, including the saturated zero input.
        return gradient, scale_gradient, None, None


def logarithmic_fake_quantize(value, scale, bits, signed=False):
    return _LogarithmicQuantize.apply(value, scale, bits, signed)


class _UnsignedExponentSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, maximum):
        ctx.save_for_backward(theta)
        ctx.maximum = maximum
        return theta.round().clamp(0, maximum)

    @staticmethod
    def backward(ctx, gradient):
        (theta,) = ctx.saved_tensors
        return gradient * ((theta >= 0) & (theta <= ctx.maximum)), None


def unsigned_exponent_ste(theta, bits):
    return _UnsignedExponentSTE.apply(theta, 2 ** int(bits) - 1)
