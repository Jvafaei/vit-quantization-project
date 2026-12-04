import io
import unittest
from contextlib import redirect_stdout

import torch
from torch import nn

from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _print_quantization_parameter_table
from vit_quantization.input_wrapper import ModelInputQuantizer
from vit_quantization.model_loading import load_vit_model, apply_quantization_wrappers
from vit_quantization.quant_modules import ProjectionOutputRequantWrapper, ViTQuantWeightWrapper
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.scale_learning import current_scale, project_scales
from vit_quantization.training import _build_training_optimizer


BASE = ['--model-name','deit_tiny','--input-quantization','enable',
        '--embedding-weight-quantization','enable',
        '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
        '--softmax-default-function','original','--gelu-default-function','original']


class DependentEmbeddingOutputTests(unittest.TestCase):
    def make_wrapper(self, input_granularity='per_tensor', weight_granularity='per_tensor', mode='trainable'):
        quantizer = ModelInputQuantizer(dict(input_bitwidth=4,granularity=input_granularity,scaling_mode='trainable'))
        quantizer(torch.arange(1.,25.).reshape(2,4,3))
        projection = ViTQuantWeightWrapper(nn.Conv2d(2,3,2,stride=2),
            dict(weight_bitwidth=4,weight_scaling_granularity=weight_granularity,weight_scaling_mode='trainable'),
            dict(enable='disable'))
        projection.quantized_weight()
        with torch.no_grad():
            quantizer.learned_scales['scaling_factor'].value.fill_(.5)
            projection.learned_scales['weight_scaling_factor'].value.fill_(.25)
        wrapper = ProjectionOutputRequantWrapper(projection,dict(
            quantization_mode='dependent',scaling_mode=mode,output_bitwidth=4,exponent_bitwidth=3))
        wrapper.set_input_quantizer(quantizer)
        return quantizer, wrapper

    def test_all_granularities_and_first_batch_initialization(self):
        expected = {
            ('per_tensor','per_tensor'): ('per_tensor',(1,1,1)),
            ('per_tensor','per_row'): ('per_column',(1,1,3)),
            ('per_row','per_tensor'): ('per_row',(1,4,1)),
            ('per_row','per_row'): ('per_row_per_column',(1,4,3)),
        }
        for (input_granularity,weight_granularity),(granularity,shape) in expected.items():
            with self.subTest(input=input_granularity,weight=weight_granularity):
                quantizer, wrapper = self.make_wrapper(input_granularity,weight_granularity)
                x = torch.linspace(-6.,7.,24).reshape(2,3,2,2)
                output = wrapper.requantize_output(x)
                self.assertEqual(wrapper.granularity,granularity)
                self.assertEqual(tuple(wrapper.channel_exponents.shape),shape)
                values = x.abs().flatten(2).transpose(1,2)
                dims = {'per_tensor':(0,1,2),'per_column':(0,1),'per_row':(0,2),'per_row_per_column':(0,)}[granularity]
                ideal = values.amax(dim=dims,keepdim=True)/7
                theta = torch.log2(ideal/.125).ceil().clamp(0,7)
                torch.testing.assert_close(wrapper.channel_exponents,theta)
                torch.testing.assert_close(wrapper.scaling_factor,.125*2**theta)
                scale_view = wrapper._scale_view(wrapper.scaling_factor,x)
                torch.testing.assert_close(output,(x/scale_view).round().clamp(-8,7)*scale_view)
                before = wrapper.channel_exponents.detach().clone()
                wrapper.requantize_output(x[:1]*2)
                torch.testing.assert_close(wrapper.channel_exponents,before)
                self.assertEqual(wrapper.runtime_calibration_steps.item(),1)
                with torch.no_grad():
                    quantizer.learned_scales['scaling_factor'].value.mul_(2)
                wrapper.requantize_output(x[:1])
                torch.testing.assert_close(wrapper.scaling_factor,.25*2**theta)

    def test_only_scale_dependency_is_detached(self):
        for mode in ('detached','trainable'):
            with self.subTest(mode=mode):
                quantizer, wrapper = self.make_wrapper(mode=mode)
                # Initialize without connecting the output to the ordinary projection path.
                wrapper.requantize_output(torch.full((2,3,2,2),.5))
                x = torch.full((2,3,2,2),.21,requires_grad=True)
                output = wrapper.requantize_output(x)
                output.sum().backward()
                gradient = (-.21/.125+round(.21/.125))
                if mode == 'trainable':
                    torch.testing.assert_close(quantizer.learned_scales['scaling_factor'].value.grad,
                                              torch.full_like(quantizer.scaling_factor,24*gradient*.25))
                    torch.testing.assert_close(wrapper.projection_module.learned_scales['weight_scaling_factor'].value.grad,
                                              torch.full_like(wrapper.projection_module.weight_scaling_factor,24*gradient*.5))
                else:
                    self.assertIsNone(quantizer.learned_scales['scaling_factor'].value.grad)
                    self.assertIsNone(wrapper.projection_module.learned_scales['weight_scaling_factor'].value.grad)
                torch.testing.assert_close(wrapper.channel_exponents.grad,
                    torch.full_like(wrapper.channel_exponents,24*gradient*.125*torch.log(torch.tensor(2.)).item()))
                torch.testing.assert_close(x.grad,torch.ones_like(x))
                # Ordinary embedding gradients remain active in detached mode.
                if mode == 'detached':
                    patches = quantizer(torch.full((2,4,3),.21))
                    projected = patches.sum(-1,keepdim=True).expand(-1,-1,3)
                    wrapper.requantize_output(projected).sum().backward()
                    self.assertIsNotNone(quantizer.learned_scales['scaling_factor'].value.grad)

    def test_unsigned_projection_and_optimizer_parameter_identity(self):
        quantizer, wrapper = self.make_wrapper('per_row','per_row','detached')
        model = nn.Module()
        model.add_module('input_quantizer',quantizer)
        model.add_module('projection',wrapper)
        parameter = wrapper.channel_exponents
        optimizer = _build_training_optimizer(model,.001,theta_learning_rate_multiplier=10)
        theta_group = next(group for group in optimizer.param_groups if group['name']=='channel_exponents')
        self.assertEqual(theta_group['lr'],.01)
        self.assertTrue(any(p is parameter for p in theta_group['params']))
        wrapper.requantize_output(torch.ones(2,3,2,2)).sum().backward()
        self.assertIs(parameter,wrapper.channel_exponents)
        optimizer.step()
        with torch.no_grad():
            parameter.reshape(-1)[0] = -1
            parameter.reshape(-1)[-1] = 9
        project_scales(model)
        self.assertEqual(parameter.min().item(),0)
        self.assertEqual(parameter.max().item(),7)
        wrapper.requantize_output(torch.ones(1,3,2,2))
        torch.testing.assert_close(torch.log2(wrapper.scaling_factor/.125),parameter.round())

    def test_cli_config_table_and_full_model(self):
        parser = _build_parser()
        for input_granularity,weight_granularity in (
            ('per_tensor','per_tensor'),('per_tensor','per_row'),('per_row','per_tensor'),('per_row','per_row')):
            argv = BASE + ['--embedding-projection-output-quantization-mode','dependent',
                '--embedding-projection-output-scaling-mode','detached',
                '--input-scaling-granularity',input_granularity,
                '--embedding-weight-scaling-granularity',weight_granularity,
                '--input-scaling-mode','trainable','--embedding-weight-scaling-mode','trainable']
            args = parser.parse_args(argv)
            config = build_vit_config(**_args_to_config_kwargs(args))
            expected_granularity = {
                ('per_tensor','per_tensor'):'per_tensor',('per_tensor','per_row'):'per_column',
                ('per_row','per_tensor'):'per_row',('per_row','per_row'):'per_row_per_column',
            }[(input_granularity,weight_granularity)]
            self.assertEqual(config['patch_embed.proj.output_requant']['granularity'],expected_granularity)
            output = io.StringIO()
            with redirect_stdout(output):
                _print_quantization_parameter_table(args,parser,set())
            self.assertIn('dependent',output.getvalue())
            model = apply_quantization_wrappers(load_vit_model('deit_tiny',pretrained=False,num_classes=3),config)
            model.eval()
            logits = model(torch.randn(2,3,224,224))
            self.assertEqual(logits.shape,(2,3))
            self.assertEqual(model.pos_embed_quantizer.pos_embed_integer.shape,(1,197,192))
            self.assertEqual(model.cls_token_quantizer.cls_token_integer.shape,(1,1,192))
            logits.sum().backward()
            self.assertTrue(torch.isfinite(model.patch_embed.proj.channel_exponents.grad).all())
            self.assertIsNotNone(model.input_quantizer.learned_scales['scaling_factor'].value.grad)
            self.assertIsNotNone(model.patch_embed.proj.projection_module.learned_scales['weight_scaling_factor'].value.grad)

    def test_independent_default_and_strict_dependent_modes(self):
        parser = _build_parser()
        independent = build_vit_config(**_args_to_config_kwargs(parser.parse_args(BASE)))
        self.assertEqual(independent['patch_embed.proj.output_requant']['quantization_mode'],'independent')
        config = build_vit_config(**_args_to_config_kwargs(parser.parse_args(BASE+[
            '--embedding-projection-output-quantization-mode','dependent',
            '--embedding-projection-output-scaling-mode','detached'])))
        self.assertEqual(config['patch_embed.proj.output_requant']['scaling_mode'],'detached')
        for legacy_mode in ('derived','calibration'):
            options = _args_to_config_kwargs(parser.parse_args(BASE))
            options.update(embedding_projection_output_quantization_mode='dependent',
                           embedding_projection_output_scaling_mode=legacy_mode)
            with self.assertRaises(ValueError):
                build_vit_config(**options)
            with self.assertRaises(ValueError):
                ProjectionOutputRequantWrapper(nn.Identity(),dict(
                    quantization_mode='dependent',scaling_mode=legacy_mode))
        for bits in (0,7):
            with self.assertRaises(ValueError):
                build_vit_config(**_args_to_config_kwargs(parser.parse_args(BASE+[
                    '--embedding-projection-output-exponent-bitwidth',str(bits)])))


if __name__ == '__main__':
    unittest.main()
