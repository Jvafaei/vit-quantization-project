import copy
import unittest

import torch
from torch import nn

from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _quantization_parameter_rows
from vit_quantization.input_wrapper import ModelInputQuantizer
from vit_quantization.model_loading import apply_quantization_wrappers, load_vit_model
from vit_quantization.quant_modules import ClassTokenQuantizer, ProjectionOutputRequantWrapper, ViTQuantWeightWrapper
from vit_quantization.quantization_config import _cls_token, build_vit_config
from vit_quantization.scale_learning import current_scale, project_scales
from vit_quantization.scale_report import format_scale_report
from vit_quantization.training import _build_training_optimizer


class ClassTokenScalePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_quantizers(self, input_granularity, weight_granularity, output_enabled, mode='trainable'):
        source = ModelInputQuantizer(dict(input_bitwidth=4, scaling_mode='trainable',
                                         granularity=input_granularity))
        source(torch.ones(1, 3, 4))
        projection = ViTQuantWeightWrapper(nn.Conv2d(1, 2, 2, stride=2),
            dict(weight_bitwidth=4, weight_scaling_mode='trainable',
                 weight_scaling_granularity=weight_granularity), dict(enable='disable'))
        projection.quantized_weight()
        with torch.no_grad():
            a = source.learned_scales['scaling_factor'].value
            a.copy_(torch.tensor([.1, .2, .3]).reshape(1, 3, 1) if input_granularity == 'per_row' else torch.full_like(a, .1))
            b = projection.learned_scales['weight_scaling_factor'].value
            b.copy_(torch.tensor([.2, .4]) if weight_granularity == 'per_row' else torch.full_like(b, .2))
        granularity = {('per_tensor', 'per_tensor'): 'per_tensor', ('per_tensor', 'per_row'): 'per_column',
                       ('per_row', 'per_tensor'): 'per_row', ('per_row', 'per_row'): 'per_row_per_column'}[(input_granularity, weight_granularity)]
        output_config = dict(enable='enable' if output_enabled else 'disable', output_bitwidth=4,
                             quantization_mode='dependent', scaling_mode=mode, granularity=granularity, exponent_bitwidth=3)
        config = _cls_token(4, 4, 2, output_config, 4, granularity, scaling_mode=mode)
        quantizer = ClassTokenQuantizer(config)
        if output_enabled:
            projection = ProjectionOutputRequantWrapper(projection, output_config)
            projection.set_input_quantizer(source)
        model = nn.Module()
        model.input_quantizer = source
        model.projection = projection
        model.cls_quantizer = quantizer
        return model

    def test_patch_mean_initialization_independent_gradients_and_repeated_batches(self):
        for enabled in (False, True):
            for weights in ('per_tensor', 'per_row'):
                for mode in ('trainable', 'detached'):
                    with self.subTest(output=enabled, weights=weights, mode=mode):
                        model = self.make_quantizers('per_row', weights, enabled, mode)
                        cls = model.cls_quantizer
                        parameter = cls.learned_scales['cls_token_scaling_factor'].value
                        optimizer = _build_training_optimizer(model, .001, scaling_factor_learning_rate_multiplier=2)
                        group = next(group for group in optimizer.param_groups if group['name'] == 'quantization_scales')
                        self.assertTrue(any(p is parameter for p in group['params']))
                        self.assertEqual(group['lr'], .002)
                        patch_values = torch.tensor([[[.4, .8], [1.2, .3], [.5, 2.1]]]).expand(2, -1, -1)
                        tokens = torch.cat((torch.full((2, 1, 2), .073), patch_values), dim=1).requires_grad_()
                        result = cls(tokens, model.projection, model.input_quantizer)
                        if enabled:
                            patch_scales = model.projection.scaling_factor
                            self.assertGreater(model.projection.channel_exponents.max().item(), 0)
                        else:
                            a = current_scale(model.input_quantizer).reshape(1, 3, 1)
                            b = current_scale(model.projection, 'weight_scaling_factor').reshape(1, 1, -1)
                            patch_scales = a * b
                            torch.testing.assert_close(result[:, 1:], tokens[:, 1:])
                        torch.testing.assert_close(parameter, patch_scales.detach().mean(1, keepdim=True))
                        self.assertIs(parameter, cls.learned_scales['cls_token_scaling_factor'].value)
                        result[:, :1].sum().backward()
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(parameter.grad.abs().sum().item(), 0)
                        for name, value in model.named_parameters():
                            if value is not parameter and value.grad is not None:
                                self.assertEqual(value.grad.abs().sum().item(), 0, name)
                        optimizer.step()
                        project_scales(model)
                        saved = parameter.detach().clone()
                        with torch.no_grad():
                            model.input_quantizer.learned_scales['scaling_factor'].value.mul_(2)
                        cls(tokens.detach(), model.projection, model.input_quantizer)
                        torch.testing.assert_close(parameter, saved)
                        report = format_scale_report(model, 1, 25.)
                        self.assertIn('independently optimized', report)
                        self.assertIn('Granularity: per_column' if weights == 'per_row' else 'Granularity: per_tensor', report)

    def test_shared_accumulator_scale_gradients_and_detachment(self):
        for weights in ('per_tensor', 'per_row'):
            for mode in ('trainable', 'detached'):
                with self.subTest(weights=weights, mode=mode):
                    model = self.make_quantizers('per_tensor', weights, False, mode)
                    tokens = torch.full((2, 4, 2), .073, requires_grad=True)
                    result = model.cls_quantizer(tokens, model.projection, model.input_quantizer)
                    result[:, :1].sum().backward()
                    a = current_scale(model.input_quantizer)
                    b = current_scale(model.projection, 'weight_scaling_factor')
                    source_a = model.input_quantizer.learned_scales['scaling_factor'].value
                    source_b = model.projection.learned_scales['weight_scaling_factor'].value
                    if mode == 'detached':
                        self.assertIsNone(source_a.grad)
                        self.assertIsNone(source_b.grad)
                    else:
                        scale = (a * b).reshape(1, 1, -1)
                        error = (.073 / scale).round() - .073 / scale
                        per_channel = error.expand(2, 1, 2).sum((0, 1))
                        torch.testing.assert_close(source_a.grad, (per_channel * b).sum().reshape_as(source_a))
                        expected_b = per_channel * a
                        if weights == 'per_tensor': expected_b = expected_b.sum()
                        torch.testing.assert_close(source_b.grad, expected_b.reshape_as(source_b))
                    torch.testing.assert_close(tokens.grad[:, :1], torch.ones_like(tokens[:, :1]))

    def test_shared_small_accumulator_scales_keep_the_source_grid(self):
        model = self.make_quantizers('per_tensor', 'per_tensor', False, 'trainable')
        with torch.no_grad():
            model.input_quantizer.learned_scales['scaling_factor'].value.fill_(1e-4)
            model.projection.learned_scales['weight_scaling_factor'].value.fill_(1e-5)
        tokens = torch.full((1, 4, 2), 3.4e-9)
        output = model.cls_quantizer(tokens, model.projection, model.input_quantizer)
        torch.testing.assert_close(model.cls_quantizer.cls_token_scaling_factor,
                                   torch.full((1, 1, 1), 1e-9), rtol=1e-5, atol=0)
        torch.testing.assert_close(output[:, :1], torch.full((1, 1, 2), 3e-9), rtol=1e-5, atol=0)

    def test_independent_output_observes_cls_before_quantization(self):
        for granularity in ('per_tensor', 'per_column'):
            with self.subTest(granularity=granularity):
                projection = ProjectionOutputRequantWrapper(nn.Identity(), dict(
                    output_bitwidth=4, granularity=granularity, scaling_mode='trainable'))
                quantizer = ClassTokenQuantizer(dict(cls_token_bitwidth=3, granularity=granularity))
                tokens = torch.tensor([[[2., -3.], [.1, .2], [.3, .4]]], requires_grad=True)
                output = quantizer(tokens, projection)
                expected = (tokens.detach().abs().amax().reshape(1) if granularity == 'per_tensor'
                            else tokens.detach().abs().amax((0, 1))) / 7
                torch.testing.assert_close(current_scale(projection), expected)
                self.assertEqual(quantizer.cls_token_bitwidth, 4)
                torch.testing.assert_close(output, (tokens / expected.reshape(1, 1, -1)).round().clamp(-8, 7) * expected.reshape(1, 1, -1))
                output[:, :1].sum().backward()
                self.assertIsNotNone(projection.learned_scales['scaling_factor'].value.grad)
                saved = current_scale(projection).detach().clone()
                quantizer(tokens.detach() * 10, projection)
                torch.testing.assert_close(current_scale(projection), saved)

    def test_config_table_bitwidth_and_normal_model_entry(self):
        parser = _build_parser()
        for enabled, mode, input_granularity, weight_granularity in (
                (True, 'independent', 'per_row', 'per_row'),
                (True, 'dependent', 'per_row', 'per_row'),
                (False, 'independent', 'per_row', 'per_tensor'),
                (False, 'independent', 'per_tensor', 'per_row')):
            with self.subTest(output=enabled, mode=mode, input=input_granularity, weights=weight_granularity):
                args = parser.parse_args(['--model-name', 'deit_tiny', '--input-quantization', 'enable',
                    '--input-bitwidth', '8', '--embedding-weight-bitwidth', '4',
                    '--input-scaling-granularity', input_granularity,
                    '--embedding-weight-scaling-granularity', weight_granularity,
                    '--embedding-projection-output-requant', 'enable' if enabled else 'disable',
                    '--embedding-projection-output-quantization-mode', mode,
                    '--embedding-projection-output-bitwidth', '4',
                    '--embedding-projection-output-scaling-mode', 'trainable',
                    '--cls-token-scaling-mode', 'trainable',
                    '--first-layernorm-default-function', 'original', '--second-layernorm-default-function', 'original',
                    '--softmax-default-function', 'original', '--gelu-default-function', 'original'])
                config = build_vit_config(**_args_to_config_kwargs(args))
                self.assertEqual(config['cls_token']['cls_token_bitwidth'], 4 if enabled else 23)
                rows = {(row[0], row[1]): row[2] for row in _quantization_parameter_rows(args)}
                self.assertEqual(rows['cls_token', 'cls_token_bitwidth'], 4 if enabled else 23)
                self.assertEqual(rows['cls_token', 'scale_policy'], config['cls_token']['scale_policy'])
                if enabled and mode == 'dependent':
                    config['cls_token'].pop('scale_policy')
                model = apply_quantization_wrappers(load_vit_model('deit_tiny', num_classes=3), config)
                images = torch.randn(1, 3, 224, 224)
                logits = model(images)
                self.assertEqual(logits.shape, (1, 3))
                logits.square().sum().backward()
                self.assertTrue(torch.isfinite(model.cls_token.grad).all())
                if enabled:
                    self.assertTrue(model.patch_embed.proj.requantize_after_concat)
                else:
                    self.assertTrue(model.cls_token_quantizer.cls_token_integer.numel() > 1)
                if enabled and mode == 'dependent':
                    model.eval()
                    with torch.no_grad():
                        reference = model(images)
                    saved = copy.deepcopy(model.state_dict())
                    restored = apply_quantization_wrappers(load_vit_model('deit_tiny', num_classes=3), config)
                    restored.eval()
                    with torch.no_grad():
                        restored(images)
                    restored.load_state_dict(saved)
                    with torch.no_grad():
                        torch.testing.assert_close(restored(images), reference, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
