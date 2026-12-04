import unittest
import torch
from vit_quantization.quant_modules import GeluOutputRequantWrapper, I_ViT_gelu
from vit_quantization.cli import _build_parser, _args_to_config_kwargs
from vit_quantization.quantization_config import build_vit_config


class LogarithmicGeluTests(unittest.TestCase):
    def layer(self, **overrides):
        config=dict(enable='enable',gelu_output_bitwidth=4,quantization_scheme='signed-logarithmic',scaling_mode='trainable')
        config.update(overrides)
        return GeluOutputRequantWrapper(torch.nn.Identity(),config)

    def test_signed_reconstruction_zero_floor_and_gradient(self):
        layer=self.layer()
        x=torch.tensor([-0.3,-0.0001,0.,0.0001,0.3,1.],requires_grad=True)
        output=layer(x)
        s=layer.scaling_factor
        expected=torch.where(x < 0, -1., 1.)*s*2**(-torch.round(-torch.log2(x.abs()/s)).clamp(0,15))
        torch.testing.assert_close(output,expected)
        torch.testing.assert_close(s,torch.tensor([1.]))
        torch.testing.assert_close(output[2],(s*2**-15).reshape(()))
        self.assertLess(output[0].item(),0)
        output.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()))

    def test_signed_zero_saturates_and_has_scale_gradient(self):
        from vit_quantization.scale_learning import logarithmic_fake_quantize
        for bits in (3,4):
            x=torch.tensor([-0.,0.,-1e-8,1e-8],requires_grad=True)
            scale=torch.tensor(0.5,requires_grad=True)
            floor=2.0**(-(2**bits-1))
            output=logarithmic_fake_quantize(x,scale,bits,signed=True)
            torch.testing.assert_close(output,torch.tensor([1.,1.,-1.,1.])*0.5*floor)
            output.sum().backward()
            torch.testing.assert_close(x.grad,torch.ones_like(x))
            torch.testing.assert_close(scale.grad,torch.tensor(2.*floor))

    def test_ivit_scale_included_in_new_scale(self):
        gelu=I_ViT_gelu();gelu.set_input_scaling_factor(0.25)
        x=torch.tensor([[-1.,0.,1.,2.]])
        raw=gelu(x)
        layer=GeluOutputRequantWrapper(gelu,dict(enable='enable',gelu_output_bitwidth=3,quantization_scheme='signed-logarithmic',scaling_mode='calibration'))
        y=layer(x)
        torch.testing.assert_close(layer.scaling_factor,raw.abs().max().reshape(1))
        self.assertTrue(torch.isfinite(y).all())
        self.assertLess(y[0,0].item(),0)

    def test_disabled_and_uniform_compatibility(self):
        x=torch.tensor([-0.3,0.,1.])
        layer=self.layer(enable='disable');self.assertIs(layer(x),x)
        for scheme in ('uniform','symmetric'):
            layer=self.layer(quantization_scheme=scheme)
            y=layer(x);s=layer.scaling_factor
            torch.testing.assert_close(y,torch.round(x/s).clamp(-8,7)*s)

    def test_unsigned_floor_scale_and_gradient(self):
        layer=self.layer(quantization_scheme='unsigned-logarithmic')
        x=torch.tensor([-0.3,0.,0.00000001,0.1,1.],requires_grad=True)
        y=layer(x);scale=layer.scaling_factor
        torch.testing.assert_close(scale,torch.tensor([1.]))
        expected=scale*2**(-torch.round(-torch.log2((x/scale).clamp_min(0))).clamp(0,15))
        torch.testing.assert_close(y,expected)
        torch.testing.assert_close(y[:3],(scale*2**-15).expand(3))
        self.assertTrue((y>0).all())
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()))

    def test_cli_config(self):
        args=_build_parser().parse_args(['--model-name','deit_tiny',
            '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
            '--softmax-default-function','original','--gelu-default-function','I_ViT_gelu',
            '--gelu-output-quantization-scheme','signed-logarithmic'])
        c=build_vit_config(**_args_to_config_kwargs(args))
        self.assertEqual(c['blocks.0.mlp.act.requant']['quantization_scheme'],'signed-logarithmic')
        self.assertTrue(c['blocks.0.mlp.act.requant']['signed'])
        args.gelu_output_quantization_scheme='unsigned-logarithmic'
        c=build_vit_config(**_args_to_config_kwargs(args))
        self.assertFalse(c['blocks.0.mlp.act.requant']['signed'])
