import unittest
import torch
from torch import nn
from vit_quantization.input_wrapper import ModelInputQuantizer, apply_input_quantization
from vit_quantization.training import freeze_observers


class InputWrapperTests(unittest.TestCase):
    def test_online_range_freezes_for_validation(self):
        model = apply_input_quantization(nn.Identity(), {'model_input': {'input_bitwidth': 3}})
        x = torch.tensor([1.1, -3.0], requires_grad=True)
        y = model(x)
        self.assertTrue(torch.equal(y.detach(), torch.tensor([1.0, -3.0])))
        y.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
        model(torch.tensor([6.0]))
        self.assertEqual(model.input_quantizer.scaling_factor.item(), 2.0)
        model(torch.tensor([2.0]))
        self.assertEqual(model.input_quantizer.scaling_factor.item(), 2.0)
        freeze_observers(model)
        self.assertEqual(model(torch.tensor([12.0])).item(), 6.0)
        self.assertEqual(model.input_quantizer.runtime_calibration_steps.item(), 3)
        self.assertIn('input_quantizer.scaling_factor', model.state_dict())

    def test_fixed_and_disabled(self):
        fixed = ModelInputQuantizer(dict(input_bitwidth=3, scaling_mode='fixed', scaling_factor=0.5))
        self.assertEqual(fixed(torch.tensor([10.0])).item(), 1.5)
        self.assertEqual(fixed.runtime_calibration_steps.item(), 0)
        disabled = ModelInputQuantizer(dict(quantization_enabled=False))
        x = torch.randn(3)
        self.assertIs(disabled(x), x)

    def test_per_row_calibration_and_batch_size_change(self):
        quantizer = ModelInputQuantizer(dict(input_bitwidth=3,granularity='per_row'))
        x = torch.arange(1.,25.).reshape(2,4,3)
        expected = x.abs().amax(dim=(0,2),keepdim=True)/3
        output = quantizer(x)
        torch.testing.assert_close(quantizer.scaling_factor,expected)
        torch.testing.assert_close(output,(x/expected).round().clamp(-4,3)*expected)
        freeze_observers(quantizer)
        frozen = quantizer.scaling_factor.clone()
        self.assertEqual(quantizer(x[:1]*10).shape,(1,4,3))
        torch.testing.assert_close(quantizer.scaling_factor,frozen)

    def test_per_row_trainable_first_batch_and_scale_gradients(self):
        quantizer = ModelInputQuantizer(dict(input_bitwidth=3,granularity='per_row',scaling_mode='trainable'))
        parameter = quantizer.learned_scales['scaling_factor'].value
        optimizer = torch.optim.AdamW(quantizer.parameters(),lr=.01,weight_decay=0)
        x = torch.arange(1.,25.).reshape(2,4,3).requires_grad_()
        output = quantizer(x)
        scale = parameter.detach().clone()
        normalized = x.detach()/scale
        derivative = torch.where(normalized<=-4,-4,torch.where(normalized>=3,3,normalized.round()-normalized))
        output.sum().backward()
        torch.testing.assert_close(parameter.grad,derivative.sum(dim=(0,2),keepdim=True))
        torch.testing.assert_close(x.grad,torch.ones_like(x))
        optimizer.step()
        learned = parameter.detach().clone()
        quantizer(x[:1]*2)
        self.assertIs(parameter,quantizer.learned_scales['scaling_factor'].value)
        torch.testing.assert_close(quantizer.scaling_factor,learned)
        self.assertEqual(quantizer.runtime_calibration_steps.item(),1)

    def test_per_row_fixed_and_export(self):
        from vit_quantization.input_wrapper import export_input_quantization_config
        settings = dict(input_bitwidth=3,granularity='per_row',scaling_mode='fixed',scaling_factor=.5)
        model = apply_input_quantization(nn.Identity(),{'model_input':settings})
        x = torch.randn(2,4,5)
        torch.testing.assert_close(model(x),(x/.5).round().clamp(-4,3)*.5)
        export_input_quantization_config(model,{'model_input':settings})
        restored = ModelInputQuantizer(settings)
        torch.testing.assert_close(restored(x[:1]),model(x[:1]))
        self.assertEqual(restored.scaling_factor.shape,(1,4,1))

    def test_per_row_config_table_and_embedding_integration(self):
        import copy
        import contextlib
        import io
        from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _print_quantization_parameter_table
        from vit_quantization.quantization_config import build_vit_config
        from vit_quantization.model_loading import load_vit_model, apply_quantization_wrappers
        from vit_quantization.input_wrapper import export_input_quantization_config
        argv = ['--model-name','deit_tiny','--input-scaling-granularity','per_row',
                '--input-scaling-mode','trainable','--use-quantized-input-values','enable',
                '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
                '--softmax-default-function','original','--gelu-default-function','original']
        parser = _build_parser()
        args = parser.parse_args(argv)
        config = build_vit_config(**_args_to_config_kwargs(args))
        self.assertEqual(config['model_input']['granularity'],'per_row')
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            _print_quantization_parameter_table(args,parser,set())
        self.assertIn('per_tensor, per_row',stream.getvalue())
        self.assertIn('scale shape=(1,N,1)',stream.getvalue())
        model = apply_quantization_wrappers(load_vit_model('deit_tiny',pretrained=False,num_classes=3),config)
        model.eval()
        observed_shapes = []
        hook = model.input_quantizer.register_forward_pre_hook(
            lambda module, inputs: observed_shapes.append(tuple(inputs[0].shape)))
        with torch.no_grad():
            output = model(torch.randn(1,3,224,224))
        hook.remove()
        self.assertEqual(observed_shapes,[(1,196,768)])
        self.assertEqual(output.shape,(1,3))
        export_input_quantization_config(model,config)
        scales = torch.tensor(config['model_input']['scaling_factor'])
        self.assertEqual(scales.shape,(1,196,1))
        self.assertEqual(config['patch_embed.proj.bias']['input_scaling_factor'],scales.max().item())
        rebuilt = apply_quantization_wrappers(load_vit_model('deit_tiny',pretrained=False,num_classes=3),copy.deepcopy(config))
        with torch.no_grad():
            self.assertEqual(rebuilt(torch.randn(2,3,224,224)).shape,(2,3))

    def test_patch_quantization_matches_matrix_product_and_bias_scales(self):
        from torch.nn import functional as F
        from vit_quantization.quant_modules import ViTQuantWeightWrapper
        class PatchModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = nn.Module()
                self.patch_embed.proj = ViTQuantWeightWrapper(
                    nn.Conv2d(2,3,kernel_size=2,stride=2),
                    dict(weight_bitwidth=3,weight_scaling_granularity='per_row'),
                    dict(bias_bitwidth=16))
            def forward(self,x):
                return self.patch_embed.proj(x)
        model = apply_input_quantization(PatchModel(),{'model_input':dict(
            input_bitwidth=3,granularity='per_row',scaling_mode='trainable')})
        image = torch.arange(1.,65.).reshape(2,2,4,4).requires_grad_()
        patches = F.unfold(image,kernel_size=2,stride=2).transpose(1,2)
        expected_scale = patches.detach().abs().amax(dim=(0,2),keepdim=True)/3
        output = model(image)
        projection = model.patch_embed.proj
        torch.testing.assert_close(model.input_quantizer.scaling_factor,expected_scale)
        quantized_patches = (patches/expected_scale).round().clamp(-4,3)*expected_scale
        weights = projection.quantized_weight().reshape(3,-1)
        bias_scale = expected_scale*projection.weight_scaling_factor.reshape(1,1,-1)
        torch.testing.assert_close(projection.bias_scaling_factor,bias_scale)
        bias = (projection.bias/bias_scale).round().clamp(-32768,32767)*bias_scale
        expected = (F.linear(quantized_patches,weights)+bias).transpose(1,2).reshape(2,3,2,2)
        torch.testing.assert_close(output,expected,rtol=1e-5,atol=1e-5)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(model.input_quantizer.learned_scales['scaling_factor'].value.grad).all())
        self.assertTrue(torch.isfinite(image.grad).all())

    def test_disabled_patch_quantizer_preserves_projection(self):
        import copy
        class PatchModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = nn.Module()
                self.patch_embed.proj = nn.Conv2d(3,5,2,stride=2)
            def forward(self,x):
                return self.patch_embed.proj(x)
        model = PatchModel()
        image = torch.randn(2,3,4,4)
        expected = model(image)
        apply_input_quantization(model,{'model_input':dict(quantization_enabled=False,granularity='per_row')})
        torch.testing.assert_close(model(image),expected,rtol=0,atol=0)
        self.assertEqual(model.input_quantizer.runtime_calibration_steps.item(),0)
        copied = copy.deepcopy(model)
        copied.input_quantizer.enabled = True
        copied(image)
        self.assertEqual(copied.input_quantizer.runtime_calibration_steps.item(),1)
        self.assertEqual(model.input_quantizer.runtime_calibration_steps.item(),0)


    def test_embedding_bias_granularity_for_all_input_weight_combinations(self):
        from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _quantization_parameter_rows
        from vit_quantization.quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights
        from vit_quantization.model_loading import load_vit_model
        from vit_quantization.quant_modules import ViTQuantWeightWrapper
        expected = {
            ('per_tensor','per_tensor'): ('per_tensor',1),
            ('per_tensor','per_row'): ('per_column',3),
            ('per_row','per_tensor'): ('per_row',4),
            ('per_row','per_row'): ('per_row_per_column',12),
        }
        parser = _build_parser()
        base = ['--model-name','deit_tiny','--input-quantization','enable',
                '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
                '--softmax-default-function','original','--gelu-default-function','original']
        for (input_granularity,weight_granularity),(label,count) in expected.items():
            with self.subTest(input=input_granularity,weight=weight_granularity):
                args = parser.parse_args(base+['--input-scaling-granularity',input_granularity,
                                             '--embedding-weight-scaling-granularity',weight_granularity])
                config = build_vit_config(**_args_to_config_kwargs(args))
                self.assertEqual(config['patch_embed.proj.bias']['granularity'],label)
                rows = _quantization_parameter_rows(args)
                self.assertEqual(next(row[2] for row in rows if row[:2]==('embedding_bias','granularity')),label)
                # Verify scale initialization still interprets weight dimensions independently.
                initialized = initialize_vit_config_from_pretrained_weights(config,load_vit_model('deit_tiny',pretrained=False))
                self.assertEqual(initialized['patch_embed.proj.bias']['granularity'],label)
                wrapper = ViTQuantWeightWrapper(nn.Conv2d(2,3,2,stride=2),
                    dict(weight_bitwidth=3,weight_scaling_granularity=weight_granularity),
                    dict(bias_bitwidth=16))
                scale = torch.ones(1,4,1)*.1 if input_granularity=='per_row' else torch.tensor(.1)
                wrapper.set_input_scaling_factor(scale)
                output = wrapper(torch.randn(2,2,4,4))
                self.assertEqual(output.shape,(2,3,2,2))
                self.assertEqual(wrapper.bias_scaling_granularity,label)
                self.assertEqual(wrapper.bias_scaling_factor.numel(),count)


if __name__ == '__main__':
    unittest.main()
