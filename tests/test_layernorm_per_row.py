"""Per-token LayerNorm output scales and first-batch learning."""
import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import LayerNormOutputRequantWrapper
from vit_quantization.scale_learning import current_scale
from vit_quantization.cli import _build_parser


class PerRowTests(unittest.TestCase):
    def make(self, mode):
        return LayerNormOutputRequantWrapper(nn.Identity(), {
            'granularity': 'per_row', 'scaling_mode': mode,
            'layernorm_output_bitwidth': 3})

    def test_calibration_broadcast_and_varying_batch_size(self):
        layer = self.make('calibration')
        x = torch.tensor([[[1., 3.], [6., 2.]], [[2., 1.], [3., 1.]]])
        y = layer(x)
        torch.testing.assert_close(current_scale(layer), torch.tensor([1., 2.]))
        scale = torch.tensor([1., 2.]).view(1, 2, 1)
        torch.testing.assert_close(y, (x / scale).round().clamp(-4, 3) * scale)
        layer(x[:1] * 2)
        torch.testing.assert_close(current_scale(layer), torch.tensor([2., 4.]))
        with self.assertRaisesRegex(ValueError, 'fixed token count'):
            layer(torch.ones(1, 3, 2))

    def test_trainable_gradient_and_no_reinitialization(self):
        layer = self.make('trainable')
        parameter = layer.learned_scales['scaling_factor'].value
        optimizer = torch.optim.SGD(layer.parameters(), lr=.01)
        x = torch.tensor([[[.2, 3.], [1., 6.]]], requires_grad=True)
        layer(x).sum().backward()
        torch.testing.assert_close(parameter, torch.tensor([1., 2.]))
        torch.testing.assert_close(parameter.grad, torch.tensor([2.8, 2.5]))
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        optimizer.step()
        learned = parameter.detach().clone()
        layer(x.detach().repeat(3, 1, 1) * 10)
        torch.testing.assert_close(parameter, learned)
        self.assertIs(parameter, layer.learned_scales['scaling_factor'].value)
        self.assertEqual(layer.runtime_calibration_steps.item(), 1)

    def test_parser_accepts_all_layernorm_outputs(self):
        parser = _build_parser()
        for prefix in ('first', 'second', 'output'):
            action = next(a for a in parser._actions if
                          '--' + prefix + '-layernorm-output-scaling-granularity' in a.option_strings)
            self.assertIn('per_row', action.choices)

    def test_per_column_scales_and_old_name_rejected(self):
        layer = LayerNormOutputRequantWrapper(nn.Identity(), {'granularity': 'per_column',
            'layernorm_output_bitwidth': 3, 'scaling_mode': 'trainable'})
        x = torch.tensor([[[1., 6.], [3., 2.]]], requires_grad=True)
        output = layer(x)
        torch.testing.assert_close(current_scale(layer), torch.tensor([1., 2.]))
        torch.testing.assert_close(output, (x/torch.tensor([1., 2.])).round().clamp(-4, 3)*torch.tensor([1., 2.]))
        output.sum().backward()
        self.assertIsNotNone(layer.learned_scales['scaling_factor'].value.grad)
        with self.assertRaises(ValueError):
            LayerNormOutputRequantWrapper(nn.Identity(), {'granularity': 'per_channel'})
        for action in _build_parser()._actions:
            if action.dest.endswith('layernorm_output_scaling_granularity'):
                if action.dest in ('layernorm_output_scaling_granularity', 'second_layernorm_output_scaling_granularity'):
                    self.assertNotIn('per_column', action.choices)
                else:
                    self.assertIn('per_column', action.choices)
                self.assertNotIn('per_channel', action.choices)

    def test_first_and_second_output_column_rejected_final_retained(self):
        from vit_quantization.quantization_config import build_vit_config
        settings=dict(layernorm_default_function='I_ViT_layernorm',
            second_layernorm_default_function='I_ViT_layernorm',
            softmax_default_function='I_ViT_softmax_unsigned',gelu_default_function='I_ViT_gelu')
        with self.assertRaisesRegex(ValueError,'First LayerNorm output'):
            build_vit_config('deit_tiny',layernorm_output_scaling_granularity='per_column',**settings)
        with self.assertRaisesRegex(ValueError, 'second layernorm output'):
            build_vit_config('deit_tiny', second_layernorm_output_scaling_granularity='per_column', **settings)
        config=build_vit_config('deit_tiny', output_layernorm_output_scaling_granularity='per_column', **settings)
        self.assertEqual(config['blocks.0.norm2.output_requant']['granularity'],'per_tensor')
        self.assertEqual(config['norm.output_requant']['granularity'],'per_column')
