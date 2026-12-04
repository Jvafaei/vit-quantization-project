"""Run a small, deterministic image-to-logits example using the actual project wrappers.
Run from the repository root: python guides/quantized_forward_example.py
This does not train, load checkpoints, or change quantization configuration files.
"""
import ast
import copy
import inspect
import json
import os
import sys
import warnings
from pathlib import Path
from types import MethodType

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import torch
from timm.models.vision_transformer import VisionTransformer
from vit_quantization.training_configuration import load_training_configuration
from vit_quantization.configuration_snapshot import parse_configuration
from vit_quantization.cli import _build_parser, _args_to_config_kwargs
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.quant_modules import I_ViT_layernorm, I_ViT_softmax, I_ViT_gelu


def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_example():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    os.environ.setdefault('IMAGENET_ROOT', str(REPO.parent / 'imagnet'))
    source_path = REPO / 'quantization-configurations'
    source = parse_configuration(source_path.read_text(encoding='utf-8'))
    settings = load_training_configuration(source_path, cuda_available=False)
    args = _build_parser().parse_args(settings['argv'])
    config = build_vit_config(**_args_to_config_kwargs(args))
    # Preserve the selected bitwidths, modes and granularities, but fit the toy shapes.
    config = {name: entry for name, entry in config.items()
              if not name.startswith('blocks.') or name.startswith('blocks.0.')}
    for name, entry in config.items():
        if name.endswith('.weight'):
            entry.pop('symmetric_real_range', None)
        if name.endswith('.bias'):
            count = 12 if name == 'patch_embed.proj.bias' else 4 if name.endswith('.fc2.bias') else 2
            extra = (count - 1).bit_length()
            weight_bits = 8
            for key, value in config.get(entry.get('source_weight_scale_param'), {}).items():
                if key.endswith('weight_bitwidth'):
                    weight_bits = int(value)
            if name == 'patch_embed.proj.bias':
                activation_bits = args.input_bitwidth
                weight_bits = args.embedding_weight_bitwidth
                entry['embedding_projection_accumulation_bitwidth'] = extra
                entry['embedding_bias_bitwidth'] = activation_bits + weight_bits + extra
            else:
                activation_bits = (args.layernorm_output_bitwidth if '.attn.' in name and '.proj.' not in name else
                                   args.attention_value_bitwidth if '.attn.proj.' in name else
                                   args.second_layernorm_output_bitwidth if '.fc1.' in name else
                                   args.gelu_output_bitwidth if '.fc2.' in name else args.output_layernorm_output_bitwidth)
                entry['accumulation_count'] = count
                entry['accumulation_bitwidth'] = extra
                entry['bias_bitwidth'] = activation_bits + weight_bits + extra
        if 'qkv_scaling_granularity' in entry:
            entry['num_heads'] = 1
            entry['qkv_scaling_factor'] = 1.0
    model = VisionTransformer(img_size=(2, 4), patch_size=2, in_chans=3,
        embed_dim=2, depth=1, num_heads=1, mlp_ratio=2, num_classes=2, qkv_bias=True)
    matrices = {
        'Wq': [[.5, 0.], [0., .25]],
        'Wk': [[.25, .125], [-.125, .25]],
        'Wv': [[.5, .25], [-.25, .5]],
        'Wo': [[.25, .125], [-.125, .25]],
        'W1': [[.5, .25], [-.25, .5], [.25, -.5], [-.5, -.25]],
        'W2': [[.25, -.125, .125, .25], [-.125, .25, .25, -.125]],
        'Wh': [[.5, -.25], [-.25, .5]],
    }
    with torch.no_grad():
        model.patch_embed.proj.weight.zero_()
        model.patch_embed.proj.weight[0, 0] = torch.tensor([[.5, 0.], [0., .25]])
        model.patch_embed.proj.weight[1, 0] = torch.tensor([[0., .25], [.5, 0.]])
        model.patch_embed.proj.bias.copy_(torch.tensor([.01, -.02]))
        model.cls_token.copy_(torch.tensor([[[.3, -.2]]]))
        model.pos_embed.copy_(torch.tensor([[[.02, -.01], [.01, .02], [-.02, .01]]]))
        block = model.blocks[0]
        block.attn.qkv.weight.copy_(torch.cat([torch.tensor(matrices[n]) for n in ['Wq', 'Wk', 'Wv']]))
        block.attn.qkv.bias.copy_(torch.tensor([.01, -.02, 0., 0., .01, .02]))
        block.attn.proj.weight.copy_(torch.tensor(matrices['Wo']))
        block.attn.proj.bias.copy_(torch.tensor([.01, 0.]))
        block.mlp.fc1.weight.copy_(torch.tensor(matrices['W1']))
        block.mlp.fc1.bias.copy_(torch.tensor([.01, -.02, .03, 0.]))
        block.mlp.fc2.weight.copy_(torch.tensor(matrices['W2']))
        block.mlp.fc2.bias.copy_(torch.tensor([.02, -.01]))
        model.head.weight.copy_(torch.tensor(matrices['Wh']))
        model.head.bias.copy_(torch.tensor([.01, -.02]))
    parameters = {name: plain(value) for name, value in model.named_parameters()}
    model = apply_quantization_wrappers(model, config).eval()
    events = []
    handles = []

    def state(module):
        data = {name: plain(value) for name, value in module.named_buffers(recurse=False)}
        if isinstance(module, (I_ViT_layernorm, I_ViT_softmax, I_ViT_gelu)):
            for name, value in module.__dict__.items():
                if isinstance(value, torch.Tensor):data[name] = plain(value)
        for name in ('granularity', 'scaling_mode', 'layernorm_input_bitwidth', 'wo_output_bitwidth',
                     'mlp_fc2_output_bitwidth', 'q_granularity', 'k_granularity', 'v_granularity'):
            if hasattr(module, name):data[name] = plain(getattr(module, name))
        return data

    for path, module in model.named_modules():
        if not path:continue
        def hook(mod, inputs, out, _path=path):
            if isinstance(out, torch.Tensor):
                events.append(dict(path=_path, operation='forward', wrapper=type(mod).__name__,
                    input=plain(inputs[0]) if inputs else None, output=plain(out), state=state(mod)))
        handles.append(module.register_forward_hook(hook))
        for method in ('clip_input', 'requantize_input', 'requantize_output', 'quantized_cls_token', 'quantized_pos_embed'):
            if not hasattr(module, method):continue
            original = getattr(module, method)
            def record(self, x, _original=original, _path=path, _method=method):
                out = _original(x)
                events.append(dict(path=_path, operation=_method, wrapper=type(self).__name__,
                    input=plain(x), output=plain(out), state=state(self)))
                return out
            setattr(module, method, MethodType(record, module))
    pixels = torch.zeros(1, 3, 2, 4)
    pixels[0, 0] = torch.tensor([[.1, .2, .3, .4], [.5, .6, .7, .8]])
    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        logits = model(pixels)
    for h in handles:h.remove()
    assert torch.isfinite(logits).all()
    # These checks establish that the trace includes the corrected token quantizers.
    assert tuple(model.cls_token_quantizer.cls_token_integer.shape) == (1, 1, 2)
    assert tuple(model.pos_embed_quantizer.pos_embed_integer.shape) == (1, 3, 2)
    assert model.head.classifier.input_scaling_factor.numel() == 1
    result = dict(description='Illustrative first-batch forward, not a real training sample or checkpoint',
        settings_source=str(source_path), source_configuration=source, effective_toy_configuration=config,
        dimensions=dict(batch=1, input_channels=3, height=2, width=4, patch=2, patches=2, tokens=3,
                        channels=2, heads=1, head_dimension=2, mlp_hidden=4, blocks=1, classes=2),
        input=plain(pixels), parameters=parameters, events=events, logits=plain(logits),
        predicted_class=int(logits.argmax(1).item()), warnings=[str(w.message) for w in caught])
    out_path = Path(__file__).with_name('quantized_forward_trace.json')
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('Trace:',out_path)
    print('Logits:',result['logits'],'predicted class:',result['predicted_class'])
    print('Warnings:',result['warnings'])
    return result

if __name__ == '__main__':run_example()
