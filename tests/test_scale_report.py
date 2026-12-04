import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from vit_quantization.scale_learning import register_scale
from vit_quantization.scale_report import BestScaleReport

class ScaleReportTests(unittest.TestCase):
    def test_live_scales_and_best_epoch_retention(self):
        model = nn.Module()
        model.register_buffer('scaling_factor', torch.tensor([1., 2.]))
        model.register_buffer('bias_scaling_factor', torch.tensor([.01, .02]))
        register_scale(model, 'scaling_factor', True)
        model.learned_scales['scaling_factor'](torch.tensor([.5, .5]))
        tracker = BestScaleReport()
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(tracker.update(model, 1, 70, directory))
            self.assertTrue(tracker.update(model, 2, 75, directory))
            path = Path(directory) / 'best_model_scaling_factors.txt'
            text = path.read_text()
            self.assertIn('Epoch: 2', text)
            self.assertIn('Total scalar scaling-factor entries: 4', text)
            self.assertEqual(sum('0.5 ' in line for line in text.splitlines()), 2)
            self.assertIn('bias_scaling_factor', text)
            self.assertFalse(tracker.update(model, 3, 72, directory))
            self.assertFalse(tracker.update(model, 4, 75, directory))
            self.assertEqual(path.read_text(), text)

    def test_weight_header_and_activation_shape(self):
        from vit_quantization.quant_modules import ViTQuantWeightWrapper, LayerNormOutputRequantWrapper
        from vit_quantization.scale_report import format_scale_report
        model = nn.Sequential(
            ViTQuantWeightWrapper(nn.Linear(4, 3), {'weight_bitwidth': 5,
                'weight_scaling_granularity': 'per_row', 'weight_scaling_mode': 'trainable'},
                {'enable': 'disable'}),
            LayerNormOutputRequantWrapper(nn.Identity(), {'layernorm_output_bitwidth': 7,
                'granularity': 'per_column', 'scaling_mode': 'trainable'}))
        tracker = BestScaleReport(model)
        model(torch.randn(2, 6, 4))
        text = format_scale_report(model, 1, 80)
        tracker.close()
        self.assertIn('Tensor shape: (3, 4)', text)
        self.assertIn('Bit width: 5 | Scaling mode: trainable | Granularity: per_row', text)
        self.assertIn('Tensor shape: (2, 6, 3)', text)
        self.assertIn('Bit width: 7 | Scaling mode: trainable | Granularity: per_column', text)
        self.assertIn('Scale derivation:', text)
        self.assertEqual(len(tracker.handles), 0)

    def test_report_uses_computation_order(self):
        from vit_quantization.scale_report import _forward_order
        def entry(path, cls, name='scaling_factor'):
            module = type(cls, (nn.Module,), {})()
            return path, module, name, torch.ones(1)
        expected = [
            entry('input_quantizer', 'ModelInputQuantizer'),
            entry('patch_embed.proj.projection_module', 'ViTQuantWeightWrapper', 'weight_scaling_factor'),
            entry('patch_embed.proj', 'ProjectionOutputRequantWrapper'),
            entry('cls_token_quantizer', 'ClassTokenQuantizer'),
            entry('pos_embed_quantizer', 'PositionEmbeddingQuantizer'),
            entry('blocks.0.block.norm1.layernorm', 'LayerNormInputRequantWrapper'),
            entry('blocks.0.block.norm1', 'LayerNormOutputRequantWrapper'),
            entry('blocks.0.block.attn.attention.qkv.qkv_module', 'ViTQuantQKVWeightWrapper', 'q_scaling_factor'),
            entry('blocks.0.block.attn.attention.qkv', 'QKVRequantWrapper', 'q_scaling_factor'),
            entry('blocks.0.block.attn.qkt_requantizer', 'QKtRequantizer'),
            entry('blocks.0.block.attn.softmax_function.softmax_candidate', 'I_ViT_softmax_unsigned'),
            entry('blocks.0.block.attn.softmax_output_requantizer', 'SoftmaxOutputRequantizer'),
            entry('blocks.0.block.attn.attention_value_requantizer', 'AttentionValueRequantizer'),
            entry('blocks.0.block.attn.attention.proj.projection_module', 'ViTQuantWeightWrapper', 'weight_scaling_factor'),
            entry('blocks.0.block.attn.attention.proj', 'WoOutputRequantWrapper'),
            entry('blocks.0.block.norm2.layernorm', 'LayerNormInputRequantWrapper'),
            entry('blocks.0.block.mlp.fc1.fc1_module', 'ViTQuantWeightWrapper', 'weight_scaling_factor'),
            entry('blocks.0.block.mlp.fc1', 'MlpFc1OutputRequantWrapper'),
            entry('blocks.0.block.mlp.act.gelu', 'I_ViT_gelu'),
            entry('blocks.0.block.mlp.act', 'GeluOutputRequantWrapper'),
            entry('blocks.0.block.mlp.fc2', 'MlpFc2OutputRequantWrapper'),
            entry('blocks.2.block.norm1', 'LayerNormOutputRequantWrapper'),
            entry('blocks.10.block.norm1', 'LayerNormOutputRequantWrapper'),
            entry('norm', 'LayerNormOutputRequantWrapper'),
            entry('head.classifier', 'ViTQuantWeightWrapper', 'weight_scaling_factor')]
        self.assertEqual(sorted(reversed(expected), key=_forward_order), expected)

    def test_token_granularity_inherits_activation_not_weight(self):
        from vit_quantization.quantization_config import build_vit_config
        from vit_quantization.quant_modules import ClassTokenQuantizer, PositionEmbeddingQuantizer
        from vit_quantization.scale_report import format_scale_report
        config = build_vit_config('deit_tiny',
            layernorm_default_function='I_ViT_layernorm',
            second_layernorm_default_function='I_ViT_layernorm',
            softmax_default_function='I_ViT_softmax_unsigned',
            gelu_default_function='I_ViT_gelu',
            embedding_weight_scaling_granularity='per_row')
        self.assertEqual(config['patch_embed.proj.weight']['embedding_weight_scaling_granularity'], 'per_row')
        model = nn.Module()
        for name, cls in [('cls_token', ClassTokenQuantizer), ('pos_embed', PositionEmbeddingQuantizer)]:
            self.assertEqual(config[name]['granularity'], config['patch_embed.proj.output_requant']['granularity'])
            model.add_module(name + '_quantizer', cls(config[name]))
        text = format_scale_report(model, 1, 70)
        self.assertEqual(text.count('Granularity: per_tensor'), 2)
        self.assertNotIn('Granularity: per_row', text)
