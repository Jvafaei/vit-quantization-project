import unittest

import torch
from torch import nn

from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _quantization_parameter_rows
from vit_quantization.input_wrapper import apply_input_quantization
from vit_quantization.quant_modules import ViTQuantWeightWrapper
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.training import _build_training_optimizer


class PatchModel(nn.Module):
    def __init__(self, input_granularity, weight_granularity, bias_mode):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = ViTQuantWeightWrapper(nn.Conv2d(2,3,2,stride=2),
            dict(weight_bitwidth=4,weight_scaling_mode='trainable',weight_scaling_granularity=weight_granularity),
            dict(bias_bitwidth=8,scaling_mode=bias_mode))
        apply_input_quantization(self,{'model_input':dict(
            input_bitwidth=4,granularity=input_granularity,scaling_mode='trainable')})

    def forward(self, image):
        return self.patch_embed.proj(image)


class EmbeddingBiasScalingModeTests(unittest.TestCase):
    def test_scale_dependency_gradients_for_all_granularities_and_modes(self):
        for input_granularity in ('per_tensor','per_row'):
            for weight_granularity in ('per_tensor','per_row'):
                for mode in ('detached','trainable'):
                    with self.subTest(input=input_granularity,weight=weight_granularity,mode=mode):
                        model=PatchModel(input_granularity,weight_granularity,mode)
                        model(torch.randn(2,2,4,4))
                        projection=model.patch_embed.proj
                        input_scale=model.input_quantizer.learned_scales['scaling_factor'].value
                        weight_scale=projection.learned_scales['weight_scaling_factor'].value
                        with torch.no_grad():
                            input_scale.fill_(.5)
                            weight_scale.fill_(.25)
                            projection.bias.fill_(.21)
                        projection.set_input_scaling_factor(input_scale.detach())
                        bias=projection.quantized_bias()
                        expected_shape=(1,4,3) if input_granularity=='per_row' else (3,)
                        self.assertEqual(bias.shape,expected_shape)
                        torch.testing.assert_close(bias,torch.full(expected_shape,.25))
                        bias.sum().backward()
                        positions=4 if input_granularity=='per_row' else 1
                        torch.testing.assert_close(projection.bias.grad,torch.full((3,),float(positions)))
                        if mode=='detached':
                            self.assertIsNone(input_scale.grad)
                            self.assertIsNone(weight_scale.grad)
                        else:
                            torch.testing.assert_close(input_scale.grad,
                                torch.full_like(input_scale,positions*3*.32*.25/input_scale.numel()))
                            torch.testing.assert_close(weight_scale.grad,
                                torch.full_like(weight_scale,positions*3*.32*.5/weight_scale.numel()))
                            optimizer=_build_training_optimizer(model,.001)
                            before=input_scale.detach().clone()
                            optimizer.step()
                            self.assertFalse(torch.equal(input_scale,before))
                            # Repeat a normal training step to catch retained graphs or mutated buffers.
                            optimizer.zero_grad(set_to_none=True)
                            model(torch.randn(1,2,4,4)).square().mean().backward()
                            self.assertTrue(torch.isfinite(input_scale.grad).all())
                            self.assertTrue(torch.isfinite(weight_scale.grad).all())
                            self.assertFalse(projection.bias_scaling_factor.requires_grad)

    def test_cli_configuration_table_and_validation(self):
        parser=_build_parser()
        base=['--model-name','deit_tiny','--first-layernorm-default-function','original',
              '--second-layernorm-default-function','original','--softmax-default-function','original',
              '--gelu-default-function','original']
        for mode in ('detached','trainable'):
            args=parser.parse_args(base+['--embedding-bias-scaling-mode',mode])
            config=build_vit_config(**_args_to_config_kwargs(args))
            self.assertEqual(config['patch_embed.proj.bias']['scaling_mode'],mode)
            row=next(row for row in _quantization_parameter_rows(args) if row[:2]==('embedding_bias','scaling_mode'))
            self.assertEqual(row[2],mode)
        default=build_vit_config(**_args_to_config_kwargs(parser.parse_args(base)))
        self.assertEqual(default['patch_embed.proj.bias']['scaling_mode'],'detached')
        for invalid in ('invalid','derived','calibration'):
            with self.assertRaises(ValueError):
                build_vit_config(**dict(_args_to_config_kwargs(parser.parse_args(base)),embedding_bias_scaling_mode=invalid))
            with self.assertRaises(ValueError):
                ViTQuantWeightWrapper(nn.Conv2d(2,3,2,stride=2),{},dict(scaling_mode=invalid))


if __name__=='__main__':
    unittest.main()
