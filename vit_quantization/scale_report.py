"""Complete runtime quantizer scale reports for the best validation epoch."""
from itertools import product
import re
from .scale_learning import current_scale


def _metadata(module, name):
    """Describe the tensor represented by a scale, not the scale tensor itself."""
    cls = type(module).__name__
    config = {}
    for attr in ('requant_config', 'config', 'quant_config', 'pos_config', 'cls_config'):
        candidate = getattr(module, attr, None)
        if isinstance(candidate, dict):
            config.update(candidate)
    learned = name in getattr(module, 'learned_scales', {})
    mode = getattr(module, 'scaling_mode', getattr(module, 'softmax_output_scaling_mode', getattr(module, 'attention_value_scaling_mode', config.get('scaling_mode', 'fixed'))))
    granularity = getattr(module, 'granularity', config.get('granularity', 'per_tensor'))
    bits = next((getattr(module, key) for key in (
        'bitwidth', 'layernorm_input_bitwidth', 'layernorm_output_bitwidth',
        'qkt_bitwidth', 'softmax_output_bitwidth', 'attention_value_bitwidth',
        'mlp_fc1_output_bitwidth', 'gelu_output_bitwidth', 'output_bitwidth',
        'cls_token_bitwidth', 'pos_embed_bitwidth') if hasattr(module, key)), None)
    shape = getattr(module, '_scale_report_output_shape', None)
    tensor = 'output activation'
    derivation = 'First observed range / integer maximum; then gradient optimization' if learned else 'Observed range / integer maximum'
    weight = getattr(module, 'weight', None)
    bias = getattr(module, 'bias', None)
    prefix = next((p for p in ('q', 'k', 'v') if name.startswith(p + '_')), None)
    packed = cls == 'ViTQuantQKVWeightWrapper'
    if name == 'weight_scaling_factor' or (packed and name == prefix + '_scaling_factor'):
        tensor = (prefix.upper() + ' weight') if packed else 'weight'
        shape = tuple(weight.shape)
        if packed:
            shape = (shape[0] // 3,) + shape[1:]
            cfg = getattr(module, prefix + '_config')
            mode = cfg.get('w' + prefix + '_weight_scaling_mode', 'calibration')
            granularity = getattr(module, prefix + '_granularity')
            bits = getattr(module, prefix + '_bitwidth')
        else:
            mode = module.weight_scaling_mode
            granularity = module.weight_scaling_granularity
            bits = module.weight_bitwidth
        derivation = 'Weight range / integer maximum' + ('; then gradient optimization' if learned else '')
    elif 'bias_scaling_factor' in name:
        tensor = (prefix.upper() + ' bias') if packed else 'bias'
        shape = tuple(bias.shape) if bias is not None else None
        cfg = getattr(module, prefix + '_bias_config', {}) if packed else (getattr(module, 'bias_quant_config', {}) or {})
        if packed and shape:
            shape = (shape[0] // 3,)
        mode = getattr(module, 'bias_scaling_mode', 'detached')
        granularity = getattr(module, 'bias_scaling_granularity', cfg.get('granularity', granularity))
        bits = cfg.get('bias_bitwidth', cfg.get('embedding_bias_bitwidth'))
        derivation = 'Previous activation scale x corresponding weight scale (outer product for token-row activation scales); bits = activation bits + weight bits + ceil(log2(accumulation count))'
        if getattr(module, 'bias_scaling_mode', None) == 'trainable':
            derivation += '; scale gradients pass to trainable input and weight scales'
        if cfg.get('activation_exponent_headroom'):
            derivation = ('Shared LayerNorm base scale x weight scale; bits = activation bits + weight bits '
                          '+ ceil(log2(accumulation count)) + maximum channel exponent '
                          f"({cfg['activation_exponent_headroom']})")
    elif 'input_scaling_factor' in name:
        tensor = 'input activation (shared scale reference)'
        shape = getattr(module, '_scale_report_input_shape', None)
        mode = 'derived/shared'
        bits = getattr(module, 'layernorm_input_bitwidth', None)
        derivation = 'Copied from preceding activation quantizer; no independent optimization'
    elif cls == 'QKVRequantWrapper' and prefix:
        tensor = prefix.upper() + ' activation'
        bits = getattr(module, prefix + '_bitwidth')
        mode = getattr(module, prefix + '_scaling_mode')
        granularity = getattr(module, prefix + '_granularity')
        if shape:
            shape = shape[:-1] + (shape[-1] // 3,)
    elif cls == 'ClassTokenQuantizer':
        tensor = 'class token'
        mode = module.scaling_mode
        source = config.get('source_scale_param', 'embedding projection output')
        if module.scale_policy == 'independent_patch_mean':
            derivation = ('Initialized once from the detached first-batch mean over patch rows of '
                          + source + '; independently optimized; no scale-dependency gradients to source scales or exponents')
        else:
            derivation = 'Live shared scale from ' + source + '; gradient policy: ' + mode
    elif cls == 'PositionEmbeddingQuantizer':
        tensor = 'position embeddings'
        mode = module.scaling_mode
        derivation = (('Concatenated-token scales: input scale x weight scale for patches; ' 
                       if config.get('source_scale_param') == 'concatenated_tokens' else 'Embedding projection output scale; ')
                      + 'prefix positions follow the assigned CLS scale; '
                      + ('scale gradients pass to trainable source parameters, respecting the source dependency mode'
                         if mode == 'trainable' else 'scale dependency detached'))
    elif cls in ('I_ViT_softmax', 'I_ViT_softmax_unsigned') and name == 'output_scaling_factor':
        bits = module.output_bit
        mode = 'fixed'
        derivation = '1 / (2^bits - 1)' if cls.endswith('unsigned') else '1 / 2^(bits - 1)'
    elif name == 'output_sigmoid_scaling_factor':
        tensor = 'internal sigmoid output'
        bits = module.k_out
        mode = 'fixed'
        derivation = '1 / 2^(k_out - 1)'
    if 'input' in tensor:
        integer_names = ('layernorm_input_integer',)
    elif 'weight' in tensor or 'bias' in tensor:
        integer_names = ()
    else:
        integer_names = ((prefix + '_integer',) if cls == 'QKVRequantWrapper' and prefix else
                         ('layernorm_output_integer', 'qkt_integer', 'softmax_output_integer',
                          'attention_value_integer', 'mlp_fc1_output_integer', 'gelu_output_integer',
                          'output_integer', 'cls_token_integer', 'pos_embed_integer'))
    for key in integer_names:
        value = getattr(module, key, None)
        if value is not None and value.numel() > 1:
            shape = tuple(value.shape)
            break
    source = getattr(module, 'source_requant_module', None)
    if source is not None and name == 'scaling_factor':
        mode = 'derived/shared'
        bits = getattr(source, 'layernorm_input_bitwidth', bits)
        granularity = getattr(source, 'granularity', granularity)
        derivation = 'Matching LayerNorm input quantizer scale (live shared residual scale)'
    if 'input_scaling_factor' in name and weight is not None:
        cfg = getattr(module, prefix + '_bias_config', {}) if packed else (getattr(module, 'bias_quant_config', {}) or {})
        bias_bits = cfg.get('bias_bitwidth', cfg.get('embedding_bias_bitwidth'))
        weight_bits = getattr(module, prefix + '_bitwidth', None) if packed else getattr(module, 'weight_bitwidth', None)
        accumulation_bits = cfg.get('accumulation_bitwidth', cfg.get('embedding_projection_accumulation_bitwidth'))
        if None not in (bias_bits, weight_bits, accumulation_bits):
            bits = bias_bits - weight_bits - accumulation_bits
    if cls == 'FirstLayerNormInputRequantWrapper':
        tensor = 'first LayerNorm input (requantized)'
        if module.layernorm_input_integer.numel() > 1:
            shape = tuple(module.layernorm_input_integer.shape)
    if cls == 'SecondLayerNormInputRequantWrapper':
        tensor = 'second LayerNorm input (requantized)'
        if module.layernorm_input_integer.numel() > 1:
            shape = tuple(module.layernorm_input_integer.shape)
    if getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two':
        if name == 'shared_scaling_factor':
            granularity = 'per_tensor'
            derivation = 'First-batch base scale; optimized' if learned else 'Calibrated common base scale'
        elif name == 'scaling_factor':
            mode = 'derived/shared'
            granularity = 'per_column'
            derivation = 's_d = shared_scaling_factor * 2**clamp(round(theta_d), 0, 2**n-1)'
    if getattr(module, 'quantization_mode', None) == 'dependent':
        derivation = ('Input quantizer scale x embedding weight scale x 2**unsigned exponent; '
                      + ('source-scale dependency passes gradients' if module.scaling_mode == 'trainable'
                         else 'source-scale dependency detached') + '; exponents trainable')
    if learned:
        mode = 'trainable' 
    return tensor, shape, bits, mode, granularity, derivation


def _forward_order(entry):
    """Logical forward order, independent of wrapper registration/nesting order."""
    path, module, name, _ = entry
    cls = type(module).__name__
    block = re.search(r'(?:^|\.)blocks\.(\d+)(?:\.|$)', path)
    if block:
        group, index = 3, int(block.group(1))
        if '.norm1' in path:
            stage = 0
        elif '.norm2' in path:
            stage = 20
        elif '.mlp.fc1' in path:
            stage = 23
        elif '.mlp.act' in path:
            stage = 25
        elif '.mlp.fc2' in path:
            stage = 27
        else:
            stage = {
                'ViTQuantQKVWeightWrapper': 3, 'QKVRequantWrapper': 4,
                'QKtRequantizer': 6, 'I_ViT_softmax': 7,
                'I_ViT_softmax_unsigned': 7, 'SoftmaxOutputRequantizer': 8,
                'AttentionValueRequantizer': 9, 'ViTQuantWeightWrapper': 10,
                'WoOutputRequantWrapper': 11,
            }.get(cls, 12)
    elif cls == 'ModelInputQuantizer' or path == 'input_quantizer':
        group, index, stage = 0, 0, 0
    elif path.startswith('patch_embed'):
        group, index, stage = 1, 0, 0
    elif cls in ('ClassTokenQuantizer', 'PositionEmbeddingQuantizer'):
        group, index, stage = 2, 0, 0 if cls == 'ClassTokenQuantizer' else 1
    elif path == 'norm' or path.startswith('norm.'):
        group, index, stage = 4, 0, 0
    elif path == 'head' or path.startswith('head.'):
        group, index, stage = 5, 0, 0
    else:
        group, index, stage = 6, 0, 0
    local = {
        'LayerNormInputRequantWrapper': 0, 'I_ViT_layernorm': 1,
        'LayerNormOutputRequantWrapper': 2,
        'ViTQuantWeightWrapper': 0, 'ProjectionOutputRequantWrapper': 1,
        'MlpFc1OutputRequantWrapper': 1, 'I_ViT_gelu': 0,
        'GeluOutputRequantWrapper': 1, 'MlpFc2OutputRequantWrapper': 1,
    }.get(cls, 0)
    # Packed QKV performs weight quantization, then bias quantization, then Q/K/V requantization.
    scale_stage = 0 if 'input_scaling_factor' in name else (2 if 'bias_scaling_factor' in name else 1)
    return group, index, stage, local, scale_stage, path, name


def format_scale_report(model, epoch, accuracy):
    lines = ['Quantization scales at the best validation epoch', f'Epoch: {epoch}',
             f'Validation top-1 accuracy (%): {accuracy:.10g}',
             'Tables follow forward computation order, with blocks in numeric order.',
             'Activation shapes describe the last observed batch at this epoch.',
             'Unknown metadata is marked unavailable; scale values are never truncated.', '']
    total = 0
    tables = 0
    entries = [(path, module, name, buffer)
               for path, module in model.named_modules()
               for name, buffer in module.named_buffers(recurse=False)
               if buffer is not None and 'scaling_factor' in name]
    for path, module, name, buffer in sorted(entries, key=_forward_order):
        value = current_scale(module, name).detach().cpu()
        tensor, shape, bits, mode, granularity, derivation = _metadata(module, name)
        lines += ['=' * 100, f'Tensor: {path or "<model>"} :: {tensor}',
                  f'Wrapper: {type(module).__name__} | Scale: {name}',
                  f'Tensor shape: {shape if shape is not None else "unavailable"}',
                  f'Bit width: {bits if bits is not None else "unavailable (shared/internal)"} | Scaling mode: {mode} | Granularity: {granularity}',
                  f'Scale derivation: {derivation}', f'Scale tensor shape: {tuple(value.shape)}',
                  '| Scale index          | Scaling factor       |',
                  '| -------------------- | -------------------- |']
        indices = product(*(range(size) for size in value.shape)) if value.ndim else [()]
        for index, number in zip(indices, value.reshape(-1).tolist()):
            lines.append(f'| {str(index):<20} | {number:<20.10g} |')
            total += 1
        if (name == 'scaling_factor'
                and getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two'):
            theta = module.channel_exponents.detach().cpu()
            exponents = theta.round().clamp(0, 2 ** module.exponent_bitwidth - 1)
            common = current_scale(module, 'shared_scaling_factor').detach().cpu().item()
            lines += [f'Scheme: shared-scale-power-of-two | Exponent bitwidth: {module.exponent_bitwidth}',
                      f'Common scale: {common:.10g}',
                      f'Exponent mode: {module.scaling_mode}',
                      '| Channel | Float theta | Unsigned exponent | Multiplier | Effective scale |',
                      '| ------- | ----------- | ----------------- | ---------- | --------------- |']
            for channel, (parameter, exponent, effective) in enumerate(zip(theta.tolist(), exponents.tolist(), value.tolist())):
                lines.append(f'| {channel} | {parameter:.10g} | {int(exponent)} | {2.0**exponent:.10g} | {effective:.10g} |')
        if name == 'scaling_factor' and getattr(module, 'quantization_mode', None) == 'dependent':
            theta = module.channel_exponents.detach().cpu()
            exponents = theta.round().clamp(0, 2 ** module.exponent_bitwidth - 1)
            lines += [f'Quantization mode: dependent | Unsigned exponent bitwidth: {module.exponent_bitwidth}',
                      '| Scale index | Float theta | Unsigned exponent |',
                      '| ----------- | ----------- | ----------------- |']
            indices = product(*(range(size) for size in theta.shape))
            for index, parameter, exponent in zip(indices, theta.reshape(-1).tolist(), exponents.reshape(-1).tolist()):
                lines.append(f'| {index} | {parameter:.10g} | {int(exponent)} |')
        tables += 1
        lines.append('')
    lines += [f'Total tensor tables: {tables}', f'Total scalar scaling-factor entries: {total}']
    return '\n'.join(lines) + '\n'


class BestScaleReport:
    def __init__(self, model=None):
        self.handles = []
        if model is not None:
            def record_shape(module, args, output):
                if args and hasattr(args[0], 'shape'):
                    module._scale_report_input_shape = tuple(args[0].shape)
                if hasattr(output, 'shape'):
                    module._scale_report_output_shape = tuple(output.shape)
            for module in model.modules():
                if any('scaling_factor' in name for name, _ in module.named_buffers(recurse=False)):
                    self.handles.append(module.register_forward_hook(record_shape))
        self.accuracy = float('-inf')
        self.text = None

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def update(self, model, epoch, accuracy, output_dir=None):
        if accuracy <= self.accuracy:
            return False
        self.text = format_scale_report(model, epoch, accuracy)
        self.accuracy = accuracy
        if output_dir is not None:
            from pathlib import Path
            root = Path(output_dir)
            root.mkdir(parents=True, exist_ok=True)
            temporary = root / 'best_model_scaling_factors.txt.tmp'
            temporary.write_text(self.text, encoding='utf-8')
            temporary.replace(root / 'best_model_scaling_factors.txt')
        return True
