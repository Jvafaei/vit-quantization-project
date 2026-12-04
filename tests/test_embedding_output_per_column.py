import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import ProjectionOutputRequantWrapper
from vit_quantization.cli import _build_parser, _args_to_config_kwargs
from vit_quantization.quantization_config import build_vit_config

class EmbeddingOutputPerColumnTests(unittest.TestCase):
    def test_calibration_channels_and_batch_changes(self):
        layer = ProjectionOutputRequantWrapper(nn.Identity(), {'granularity': 'per_column', 'output_bitwidth': 3})
        x = torch.tensor([[[[1., 2.], [3., 6.]], [[2., 1.], [1., 3.]]]])
        y = layer(x)
        scales = torch.tensor([2., 1.])
        torch.testing.assert_close(layer.scaling_factor, scales)
        view = scales.view(1, 2, 1, 1)
        torch.testing.assert_close(y, (x/view).round().clamp(-4, 3)*view)
        layer(x.repeat(2, 1, 1, 1)*2)
        torch.testing.assert_close(layer.scaling_factor, scales*2)

    def test_trainable_first_batch_only_and_optimizer_identity(self):
        layer = ProjectionOutputRequantWrapper(nn.Identity(), {'granularity': 'per_column', 'scaling_mode': 'trainable'})
        parameter = layer.learned_scales['scaling_factor'].value
        optimizer = torch.optim.AdamW(layer.parameters(), lr=.001)
        x = torch.randn(2, 3, 2, 2, requires_grad=True)
        layer(x).sum().backward()
        self.assertEqual(parameter.shape, (3,))
        self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        saved = parameter.detach().clone()
        layer(x.detach()*10)
        torch.testing.assert_close(parameter, saved)
        self.assertEqual(layer.runtime_calibration_steps.item(), 1)
        self.assertIs(parameter, layer.learned_scales['scaling_factor'].value)

    def test_cli_and_configuration(self):
        args = _build_parser().parse_args(['--model-name','deit_tiny','--first-layernorm-default-function','I_ViT_layernorm',
            '--second-layernorm-default-function','I_ViT_layernorm',
            '--softmax-default-function','I_ViT_softmax_unsigned','--gelu-default-function','I_ViT_gelu',
            '--embedding-projection-output-scaling-granularity','per_column'])
        config = build_vit_config(**_args_to_config_kwargs(args))
        self.assertEqual(config['patch_embed.proj.output_requant']['granularity'], 'per_column')
        self.assertEqual(config['pos_embed']['granularity'], 'per_column')
        self.assertEqual(config['cls_token']['granularity'], 'per_column')
