import unittest
import torch
from vit_quantization.quant_modules import SoftmaxOutputRequantizer
from vit_quantization.cli import _build_parser, _args_to_config_kwargs
from vit_quantization.quantization_config import build_vit_config


class LogarithmicSoftmaxTests(unittest.TestCase):
    def layer(self, **kwargs):
        config=dict(enable='enable', quantization_scheme='logarithmic',
                    softmax_output_bitwidth=4, softmax_output_scaling_mode='trainable')
        config.update(kwargs)
        return SoftmaxOutputRequantizer(config)

    def test_floor_round_reconstruction_and_separate_scale(self):
        layer=self.layer()
        scale=torch.tensor(0.25)
        codes=torch.tensor([0.,0.03,0.0625,0.1,0.5,1.,26.])
        output=layer._logarithmic_forward(codes*scale,scale)
        torch.testing.assert_close(output,torch.tensor([2**-15,0.03125,0.0625,0.125,0.5,1.,1.])*scale)
        self.assertTrue(torch.isfinite(output).all())

    def test_three_bits_and_disabled(self):
        layer=self.layer(softmax_output_bitwidth=3)
        torch.testing.assert_close(layer._logarithmic_forward(torch.zeros(2),torch.tensor(0.5)),torch.full((2,),0.5*2**-7))
        layer.enabled=False
        x=torch.tensor([0.,0.1]);self.assertIs(layer(x),x)

    def test_original_softmax_calibrates_scale_and_backpropagates(self):
        layer=self.layer()
        x=torch.tensor([0.,0.1,0.3,0.6],requires_grad=True)
        y=layer(x)
        scale=layer.softmax_output_scaling_factor
        expected=scale*2**(-torch.round(-torch.log2((x/scale).clamp_min(0))).clamp(0,15))
        torch.testing.assert_close(y,expected)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        grads=[p.grad for p in layer.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_ivit_real_values_determine_new_scale_and_receive_gradients(self):
        from vit_quantization.quant_modules import I_ViT_softmax_unsigned
        softmax=I_ViT_softmax_unsigned()
        softmax.set_input_scaling_factor(0.1)
        probabilities=softmax(torch.tensor([[-1.,0.,1.,2.]]))
        for mode in ('trainable','calibration'):
            layer=self.layer(softmax_output_scaling_mode=mode)
            x=probabilities.detach().requires_grad_()
            output=layer(x)
            new_scale=layer.softmax_output_scaling_factor
            torch.testing.assert_close(new_scale,probabilities.max().reshape(1))
            self.assertFalse(torch.allclose(new_scale,softmax.output_scaling_factor))
            expected=new_scale*2**(-torch.round(-torch.log2((x/new_scale).clamp_min(0))).clamp(0,15))
            torch.testing.assert_close(output,expected)
            output.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            if mode=='trainable':
                parameters=list(layer.parameters())
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
                before=new_scale.detach().clone()
                with torch.no_grad():
                    for p in parameters:
                        if p.grad is not None:p.add_(p.grad,alpha=-0.001)
                layer(x.detach())
                self.assertFalse(torch.equal(before,layer.softmax_output_scaling_factor))

    def test_per_head_real_range(self):
        x=torch.tensor([0.1,0.3]).view(1,2,1,1).expand(1,2,3,4)
        layer=self.layer(granularity='per_head')
        output=layer(x)
        scale=layer.softmax_output_scaling_factor.view(1,2,1,1)
        torch.testing.assert_close(scale.flatten(),torch.tensor([0.1,0.3]))
        torch.testing.assert_close(output,scale*2**(-torch.round(-torch.log2(x/scale)).clamp(0,15)))

    def test_cli_config_wiring(self):
        args=_build_parser().parse_args(['--model-name','deit_tiny',
            '--first-layernorm-default-function','original',
            '--second-layernorm-default-function','original',
            '--gelu-default-function','original','--softmax-default-function','original',
            '--softmax-output-quantization-scheme','logarithmic'])
        config=build_vit_config(**_args_to_config_kwargs(args))
        entries=[v for k,v in config.items() if 'softmax' in k and isinstance(v,dict)]
        self.assertTrue(any(v.get('quantization_scheme')=='logarithmic' for v in entries))
