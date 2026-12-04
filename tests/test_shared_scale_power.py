import math
import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import LayerNormOutputRequantWrapper
from vit_quantization.scale_learning import current_scale, project_scales, unsigned_exponent_ste
from vit_quantization.scale_report import format_scale_report
from vit_quantization.cli import _build_parser, _args_to_config_kwargs
from vit_quantization.quantization_config import build_vit_config


class SharedScalePowerTests(unittest.TestCase):
    def layer(self, mode='trainable', n=2, bits=3):
        return LayerNormOutputRequantWrapper(nn.Identity(),dict(
            quantization_scheme='shared-scale-power-of-two',exponent_bitwidth=n,
            layernorm_output_bitwidth=bits,scaling_mode=mode,granularity='per_tensor'))

    def test_first_batch_initialization_and_unsigned_exponents(self):
        layer=self.layer()
        theta=layer.channel_exponents
        common=layer.learned_scales['shared_scaling_factor'].value
        optimizer=torch.optim.SGD(layer.parameters(),lr=0.01)
        x=torch.tensor([[[0.3,1.2,2.4],[0.1,-0.5,0.4]]],requires_grad=True)
        y=layer(x)
        self.assertIs(theta,layer.channel_exponents)
        self.assertIs(common,layer.learned_scales['shared_scaling_factor'].value)
        torch.testing.assert_close(common,torch.tensor([0.1]))
        torch.testing.assert_close(theta,torch.tensor([0.,2.,3.]))
        scales=torch.tensor([0.1,0.4,0.8])
        torch.testing.assert_close(current_scale(layer),scales)
        torch.testing.assert_close(y,(x/scales).round().clamp(-3,3)*scales)
        y.sum().backward()
        self.assertIsNotNone(common.grad)
        self.assertIsNotNone(theta.grad)
        optimizer.step();project_scales(layer)
        learned=common.detach().clone(); learned_theta=theta.detach().clone()
        layer(x.detach()*10)
        torch.testing.assert_close(common,learned)
        torch.testing.assert_close(theta,learned_theta)
        self.assertEqual(layer.runtime_calibration_steps.item(),1)

    def test_shared_initialization_is_minimum_even_when_exponent_range_is_small(self):
        for mode in ('trainable','calibration'):
            layer=self.layer(mode,n=1,bits=3)
            x=torch.tensor([[[0.3,30.]]])
            y=layer(x)
            torch.testing.assert_close(current_scale(layer,'shared_scaling_factor'),torch.tensor([0.1]))
            torch.testing.assert_close(layer.channel_exponents,torch.tensor([0.,1.]))
            torch.testing.assert_close(current_scale(layer),torch.tensor([0.1,0.2]))
            torch.testing.assert_close(y,torch.tensor([[[0.3,0.6]]]))

    def test_initialization_rounds_noninteger_log2_ratios(self):
        for mode in ('trainable', 'calibration'):
            layer = self.layer(mode, n=3, bits=3)
            layer(torch.tensor([[[0.3, 0.75, 1.02]]]))
            torch.testing.assert_close(current_scale(layer, 'shared_scaling_factor'), torch.tensor([0.1]))
            # log2(2.5) rounds down to 1; log2(3.4) rounds up to 2.
            torch.testing.assert_close(layer.channel_exponents, torch.tensor([0., 1., 2.]))

    def test_exact_saturated_and_interior_surrogate_gradients(self):
        layer=self.layer()
        layer(torch.ones(1,1,2))
        common=layer.learned_scales['shared_scaling_factor'].value
        with torch.no_grad():
            common.fill_(0.1);layer.channel_exponents.copy_(torch.tensor([0.,1.]))
        x=torch.tensor([[[0.23,3.0]]],requires_grad=True)
        layer(x).sum().backward()
        torch.testing.assert_close(common.grad,torch.tensor([5.7]))
        torch.testing.assert_close(layer.channel_exponents.grad,torch.tensor([-0.03*math.log(2),0.6*math.log(2)]))
        torch.testing.assert_close(x.grad,torch.ones_like(x))

    def test_calibration_bounds_and_report(self):
        layer=self.layer('calibration',n=1)
        layer(torch.tensor([[[0.,0.1,100.]]]))
        self.assertFalse(layer.channel_exponents.requires_grad)
        k=layer.channel_exponents.round()
        self.assertTrue(((k>=0)&(k<=1)).all())
        before=current_scale(layer).clone();layer(torch.tensor([[[0.,0.2,200.]]]))
        self.assertTrue(torch.isfinite(current_scale(layer)).all())
        self.assertTrue((current_scale(layer)>0).all())
        text=format_scale_report(layer,1,50)
        self.assertIn('Float theta',text)
        self.assertIn('Exponent bitwidth: 1',text)
        self.assertIn('Common scale:',text)

    def test_exponent_ste_and_projection(self):
        theta=torch.tensor([-1.,0.,1.2,3.,4.],requires_grad=True)
        k=unsigned_exponent_ste(theta,2)
        torch.testing.assert_close(k,torch.tensor([0.,0.,1.,3.,3.]))
        k.sum().backward()
        torch.testing.assert_close(theta.grad,torch.tensor([0.,1.,1.,1.,0.]))

    def test_cli_and_all_layernorm_configuration(self):
        argv=['--model-name','deit_tiny','--first-layernorm-default-function','original',
              '--second-layernorm-default-function','original','--softmax-default-function','original',
              '--gelu-default-function','original']
        for prefix in ('first','second','output'):
            argv += ['--'+prefix+'-layernorm-output-quantization-scheme','shared-scale-power-of-two',
                     '--'+prefix+'-layernorm-output-exponent-bitwidth','3']
        config=build_vit_config(**_args_to_config_kwargs(_build_parser().parse_args(argv)))
        for key in ('blocks.0.norm1.output_requant','blocks.0.norm2.output_requant','norm.output_requant'):
            self.assertEqual(config[key]['granularity'],'per_column')
            self.assertEqual(config[key]['exponent_bitwidth'],3)
            self.assertEqual(config[key]['quantization_scheme'],'shared-scale-power-of-two')

    def test_checkpoint_round_trip(self):
        layer=self.layer()
        x=torch.randn(2,3,4)
        expected=layer(x)
        restored=self.layer()
        restored.load_state_dict(layer.state_dict())
        torch.testing.assert_close(restored(x),expected)
        torch.testing.assert_close(restored.channel_exponents,layer.channel_exponents)

    def test_full_model_training_integration(self):
        import timm
        from vit_quantization.model_loading import apply_quantization_wrappers
        from vit_quantization.training import install_training_surrogates
        torch.set_num_threads(2)
        settings=dict(layernorm_default_function='original',second_layernorm_default_function='original',
                      softmax_default_function='original',gelu_default_function='original')
        for prefix in ('layernorm','second_layernorm','output_layernorm'):
            settings[prefix+'_output_quantization_scheme']='shared-scale-power-of-two'
            settings[prefix+'_output_scaling_mode']='trainable'
        config=build_vit_config('deit_tiny',**settings)
        model=apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224',pretrained=False),config)
        handles=install_training_surrogates(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=5e-7)
        output=model(torch.randn(1,3,224,224))
        self.assertTrue(torch.isfinite(output).all())
        output.square().mean().backward()
        wrappers=[m for m in model.modules() if getattr(m,'quantization_scheme',None)=='shared-scale-power-of-two']
        self.assertEqual(len(wrappers),25)
        for module in wrappers:
            self.assertTrue(torch.isfinite(module.channel_exponents.grad).all())
            self.assertTrue(torch.isfinite(module.learned_scales['shared_scaling_factor'].value.grad).all())
        optimizer.step();project_scales(model)
        # FC1 and classifier bias scales use the common base, not a channel vector.
        self.assertEqual(model.head.classifier.input_scaling_factor.numel(),1)
        text=format_scale_report(model,1,0.)
        self.assertIn('Unsigned exponent',text)
        for handle in handles:handle.remove()

    def test_zero_columns_and_channel_count(self):
        layer=self.layer()
        self.assertTrue(torch.isfinite(layer(torch.zeros(2,3,4))).all())
        with self.assertRaises(ValueError):layer(torch.zeros(2,3,5))
