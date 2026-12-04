import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import SoftmaxOutputRequantizer, GeluOutputRequantWrapper, LayerNormOutputRequantWrapper
from vit_quantization.scale_learning import current_scale

class InitializationMultiplierTests(unittest.TestCase):
    def test_softmax_and_gelu_first_batch_and_no_reinitialization(self):
        for scheme in ('uniform', 'logarithmic'):
            layer = SoftmaxOutputRequantizer(dict(enable='enable', quantization_scheme=scheme,
                granularity='per_head', softmax_output_scaling_mode='trainable', softmax_output_bitwidth=3))
            x = torch.tensor([[[[0.2, 0.8]], [[0.1, 0.4]]]])
            layer(x)
            expected = torch.tensor([0.8, 0.4])/(7 if scheme == 'uniform' else 1)
            torch.testing.assert_close(current_scale(layer, 'softmax_output_scaling_factor'), expected)
            layer(x*2)
            torch.testing.assert_close(current_scale(layer, 'softmax_output_scaling_factor'), expected)
        for scheme in ('uniform', 'signed-logarithmic', 'unsigned-logarithmic'):
            layer = GeluOutputRequantWrapper(nn.Identity(),dict(quantization_scheme=scheme,
                scaling_mode='trainable', gelu_output_bitwidth=3))
            layer(torch.tensor([-0.1, 2.]))
            expected = torch.tensor([2.0/(3 if scheme == 'uniform' else 1)])
            torch.testing.assert_close(current_scale(layer), expected)
            layer(torch.tensor([10.]))
            torch.testing.assert_close(current_scale(layer), expected)

    def test_layernorm_common_scale_and_recomputed_exponents(self):
        layer = LayerNormOutputRequantWrapper(nn.Identity(),dict(quantization_scheme='shared-scale-power-of-two',
            scaling_mode='trainable', layernorm_output_bitwidth=3, exponent_bitwidth=3))
        x = torch.tensor([[[0.3, 0.75, 3.]]])
        layer(x)
        torch.testing.assert_close(current_scale(layer, 'shared_scaling_factor'), torch.tensor([0.1]))
        torch.testing.assert_close(layer.channel_exponents, torch.tensor([0., 1., 3.]))
        layer(x*10)
        torch.testing.assert_close(current_scale(layer, 'shared_scaling_factor'), torch.tensor([0.1]))

    def test_gelu_multiplier_applies_only_to_initial_observation(self):
        layer = GeluOutputRequantWrapper(nn.Identity(),dict(quantization_scheme='signed-logarithmic', scaling_mode='calibration'))
        layer(torch.tensor([2.]))
        torch.testing.assert_close(current_scale(layer), torch.tensor([2.]))
        layer(torch.tensor([2.]))
        torch.testing.assert_close(current_scale(layer), torch.tensor([2.]))

    def test_gelu_configurable_initialization_multiplier(self):
        from vit_quantization.cli import _build_parser, _args_to_config_kwargs
        from vit_quantization.quantization_config import build_vit_config
        args=_build_parser().parse_args(['--model-name','deit_tiny','--gelu-output-scaling-initialization-multiplier','0.25',
            '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
            '--gelu-default-function','original','--softmax-default-function','original'])
        config=build_vit_config(**_args_to_config_kwargs(args))
        self.assertEqual(config['blocks.0.mlp.act.requant']['scaling_initialization_multiplier'],0.25)
        layer=GeluOutputRequantWrapper(nn.Identity(),dict(quantization_scheme='signed-logarithmic',
            scaling_mode='trainable',scaling_initialization_multiplier=0.25))
        layer(torch.tensor([2.]))
        torch.testing.assert_close(current_scale(layer),torch.tensor([0.5]))
        layer(torch.tensor([20.]))
        torch.testing.assert_close(current_scale(layer),torch.tensor([0.5]))
        for value in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                GeluOutputRequantWrapper(nn.Identity(),dict(scaling_initialization_multiplier=value))

    def test_softmax_and_layernorm_custom_multipliers(self):
        softmax=SoftmaxOutputRequantizer(dict(quantization_scheme='logarithmic',granularity='per_head',
            softmax_output_scaling_mode='trainable',scaling_initialization_multiplier=0.25))
        x=torch.tensor([[[[0.2,0.8]],[[0.1,0.4]]]])
        softmax(x)
        torch.testing.assert_close(current_scale(softmax,'softmax_output_scaling_factor'),torch.tensor([0.2,0.1]))
        softmax(x*2)
        torch.testing.assert_close(current_scale(softmax,'softmax_output_scaling_factor'),torch.tensor([0.2,0.1]))
        for scheme in ('uniform','shared-scale-power-of-two'):
            layer=LayerNormOutputRequantWrapper(nn.Identity(),dict(quantization_scheme=scheme,
                scaling_mode='trainable',layernorm_output_bitwidth=3,exponent_bitwidth=3,
                scaling_initialization_multiplier=4.0))
            layer(torch.tensor([[[0.3,0.75,3.]]]))
            name='shared_scaling_factor' if scheme=='shared-scale-power-of-two' else 'scaling_factor'
            expected=torch.tensor([0.4]) if scheme=='shared-scale-power-of-two' else torch.tensor([4.])
            torch.testing.assert_close(current_scale(layer,name),expected)
            if scheme=='shared-scale-power-of-two':
                torch.testing.assert_close(layer.channel_exponents,torch.tensor([0.,0.,1.]))
            layer(torch.tensor([[[3.,7.5,30.]]]))
            torch.testing.assert_close(current_scale(layer,name),expected)
        for invalid in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):SoftmaxOutputRequantizer(dict(scaling_initialization_multiplier=invalid))
            with self.assertRaises(ValueError):LayerNormOutputRequantWrapper(nn.Identity(),dict(scaling_initialization_multiplier=invalid))

    def test_all_initialization_multipliers_reach_generated_configuration(self):
        from vit_quantization.cli import _build_parser, _args_to_config_kwargs
        from vit_quantization.quantization_config import build_vit_config
        argv=['--model-name','deit_tiny','--first-layernorm-default-function','original',
              '--second-layernorm-default-function','original','--gelu-default-function','original',
              '--softmax-default-function','original']
        options=[('softmax-output',0.25,'blocks.0.attn.softmax.output_requant'),
                 ('first-layernorm-output',0.5,'blocks.0.norm1.output_requant'),
                 ('second-layernorm-output',2.,'blocks.0.norm2.output_requant'),
                 ('output-layernorm-output',4.,'norm.output_requant')]
        for prefix,value,key in options:
            argv += ['--'+prefix+'-scaling-initialization-multiplier',str(value)]
        config=build_vit_config(**_args_to_config_kwargs(_build_parser().parse_args(argv)))
        for prefix,value,key in options:self.assertEqual(config[key]['scaling_initialization_multiplier'],value)
        self.assertEqual(config['blocks.0.mlp.act.requant']['scaling_initialization_multiplier'],1.)
