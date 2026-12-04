import copy
import unittest

import torch
from torch import nn

from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _quantization_parameter_rows
from vit_quantization.input_wrapper import ModelInputQuantizer
from vit_quantization.model_loading import apply_quantization_wrappers, load_vit_model
from vit_quantization.quant_modules import (
    PositionEmbeddingQuantizer, ProjectionOutputRequantWrapper, ViTQuantWeightWrapper,
    apply_vit_cls_token_quantization, apply_vit_pos_embed_quantization, _position_embedding_scale,
)
from vit_quantization.quantization_config import _cls_token, build_vit_config
from vit_quantization.scale_learning import project_scales
from vit_quantization.scale_report import format_scale_report
from vit_quantization.training import _build_training_optimizer


class PositionalScaleGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_model(self, output_mode, granularity, position_mode, source_mode='trainable', output_enabled=True):
        row_scaled = granularity in ('per_row', 'per_row_per_column')
        column_scaled = granularity in ('per_column', 'per_row_per_column')
        source = ModelInputQuantizer(dict(input_bitwidth=4, scaling_mode='trainable',
                                         granularity='per_row' if row_scaled else 'per_tensor'))
        source(torch.ones(1, 3, 4))
        projection = ViTQuantWeightWrapper(nn.Conv2d(1, 2, 2, stride=2),
            dict(weight_bitwidth=4, weight_scaling_mode='trainable',
                 weight_scaling_granularity='per_row' if column_scaled else 'per_tensor'), dict(enable='disable'))
        projection.quantized_weight()
        with torch.no_grad():
            source.learned_scales['scaling_factor'].value.fill_(.1)
            projection.learned_scales['weight_scaling_factor'].value.fill_(.2)
        output_config = dict(enable='enable' if output_enabled else 'disable', output_bitwidth=4, quantization_mode=output_mode,
                             granularity=granularity, scaling_mode=source_mode, exponent_bitwidth=3)
        wrapper = ProjectionOutputRequantWrapper(projection, output_config)
        wrapper.set_input_quantizer(source)
        model = nn.Module()
        model.input_quantizer = source
        model.patch_embed = nn.Module()
        model.patch_embed.proj = wrapper
        model.cls_token = nn.Parameter(torch.full((1, 1, 2), .073))
        model.pos_embed = nn.Parameter(torch.full((1, 4, 2), .053))
        model._pos_embed = lambda x: x
        config = dict(cls_token=_cls_token(4, 4, 2, output_config, 4, granularity),
                      pos_embed=dict(pos_embed_bitwidth=4, granularity=granularity, scaling_mode=position_mode))
        apply_vit_cls_token_quantization(model, config)
        apply_vit_pos_embed_quantization(model, config)
        model._pos_embed(torch.full((2, 3, 2), .073))
        return model

    def test_exact_shared_scale_gradients_for_all_granularities_and_modes(self):
        for output_mode in ('independent', 'dependent'):
            granularities = ('per_tensor', 'per_column') if output_mode == 'independent' else (
                'per_tensor', 'per_column', 'per_row', 'per_row_per_column')
            source_modes = ('trainable', 'detached') if output_mode == 'dependent' else ('trainable',)
            for granularity in granularities:
                for source_mode in source_modes:
                    for position_mode in ('trainable', 'detached'):
                        with self.subTest(output=output_mode, granularity=granularity,
                                          source=source_mode, position=position_mode):
                            model = self.make_model(output_mode, granularity, position_mode, source_mode)
                            parameters = [(name, parameter) for name, parameter in model.named_parameters()
                                          if name not in ('pos_embed', 'cls_token')]
                            scale = _position_embedding_scale(model)
                            expected_scale = scale.detach().expand_as(model.pos_embed)
                            normalized = model.pos_embed.detach() / expected_scale
                            derivative = torch.where(normalized <= -8, -8,
                                torch.where(normalized >= 7, 7, normalized.round() - normalized))
                            if position_mode == 'trainable':
                                expected = torch.autograd.grad((scale * derivative).sum(),
                                    [parameter for _, parameter in parameters], retain_graph=True, allow_unused=True)
                            else:
                                expected = [None] * len(parameters)
                            result = model.pos_embed_quantizer(model.pos_embed, scale)
                            result.sum().backward()
                            for (name, parameter), gradient in zip(parameters, expected):
                                if gradient is None:
                                    self.assertIsNone(parameter.grad, name)
                                else:
                                    torch.testing.assert_close(parameter.grad, gradient, msg=name)
                            torch.testing.assert_close(model.pos_embed.grad, torch.ones_like(model.pos_embed))
                            projection = model.patch_embed.proj
                            if position_mode == 'trainable':
                                if output_mode == 'independent':
                                    target = projection.learned_scales['scaling_factor'].value
                                else:
                                    target = projection.channel_exponents
                                self.assertGreater(target.grad.abs().sum().item(), 0)
                                if output_mode == 'dependent' and source_mode == 'trainable':
                                    self.assertGreater(model.input_quantizer.learned_scales['scaling_factor'].value.grad.abs().sum().item(), 0)
                                if granularity in ('per_row', 'per_row_per_column'):
                                    self.assertGreater(model.cls_token_quantizer.learned_scales['cls_token_scaling_factor'].value.grad.abs().sum().item(), 0)
                            self.assertFalse(model.pos_embed_quantizer.pos_embed_scaling_factor.requires_grad)
                            self.assertFalse(any('learned_scales' in key for key in model.pos_embed_quantizer.state_dict()))
                            # Detached snapshots also allow the evaluation model to be copied.
                            copy.deepcopy(model)

    def test_disabled_output_uses_concatenated_scales_and_gradient_policy(self):
        for granularity in ('per_tensor', 'per_column', 'per_row', 'per_row_per_column'):
            for mode in ('trainable', 'detached'):
                with self.subTest(granularity=granularity, position=mode):
                    model = self.make_model('dependent', granularity, mode, output_enabled=False)
                    cls = model.cls_token_quantizer
                    if cls.scale_policy == 'independent_patch_mean':
                        with torch.no_grad():
                            cls.learned_scales['cls_token_scaling_factor'].value.mul_(1.5)
                    a = model.input_quantizer.learned_scales['scaling_factor'].value.reshape(1, -1, 1)
                    b = model.patch_embed.proj.projection_module.learned_scales['weight_scaling_factor'].value.reshape(1, 1, -1)
                    patch_scale = a * b
                    if granularity in ('per_row', 'per_row_per_column'):
                        prefix_scale = cls.learned_scales['cls_token_scaling_factor'].value
                        expected = torch.cat((prefix_scale, patch_scale), dim=1)
                    else:
                        expected = patch_scale
                    scale = _position_embedding_scale(model)
                    torch.testing.assert_close(scale, expected.detach())
                    quantizer = model.pos_embed_quantizer
                    self.assertEqual(quantizer.pos_config['granularity'], granularity)
                    self.assertEqual(quantizer.pos_embed_bitwidth, 11)
                    result = quantizer(model.pos_embed, scale)
                    qmax = 2 ** 10 - 1
                    reference = (model.pos_embed / expected.detach()).round().clamp(-qmax-1, qmax) * expected.detach()
                    torch.testing.assert_close(result, reference)
                    result.sum().backward()
                    for parameter in (model.input_quantizer.learned_scales['scaling_factor'].value,
                                      model.patch_embed.proj.projection_module.learned_scales['weight_scaling_factor'].value):
                        if mode == 'trainable':
                            self.assertGreater(parameter.grad.abs().sum().item(), 0)
                        else:
                            self.assertIsNone(parameter.grad)
                    self.assertIsNone(model.patch_embed.proj.channel_exponents.grad)
                    if cls.scale_policy == 'independent_patch_mean':
                        parameter = cls.learned_scales['cls_token_scaling_factor'].value
                        if mode == 'trainable':
                            self.assertGreater(parameter.grad.abs().sum().item(), 0)
                        else:
                            self.assertIsNone(parameter.grad)
                    self.assertIn('Concatenated-token scales: input scale x weight scale for patches',
                                  format_scale_report(model, 1, 25.))

    def test_disabled_output_full_model_and_configured_width(self):
        parser = _build_parser()
        for input_granularity in ('per_tensor', 'per_row'):
            for weight_granularity in ('per_tensor', 'per_row'):
                with self.subTest(input=input_granularity, weights=weight_granularity):
                    args = parser.parse_args(['--model-name', 'deit_tiny', '--input-quantization', 'enable',
                        '--input-bitwidth', '8', '--embedding-weight-bitwidth', '8',
                        '--input-scaling-mode', 'trainable', '--embedding-weight-scaling-mode', 'trainable',
                        '--input-scaling-granularity', input_granularity,
                        '--embedding-weight-scaling-granularity', weight_granularity,
                        '--embedding-projection-output-requant', 'disable',
                        '--embedding-projection-output-bitwidth', '4', '--pos-embed-scaling-mode', 'trainable',
                        '--first-layernorm-default-function', 'original', '--second-layernorm-default-function', 'original',
                        '--softmax-default-function', 'original', '--gelu-default-function', 'original'])
                    config = build_vit_config(**_args_to_config_kwargs(args))
                    self.assertEqual(config['pos_embed']['pos_embed_bitwidth'], 27)
                    self.assertEqual(config['pos_embed']['source_scale_param'], 'concatenated_tokens')
                    rows = {(row[0], row[1]): row[2] for row in _quantization_parameter_rows(args)}
                    self.assertEqual(rows['pos_embed', 'pos_embed_bitwidth'], 27)
                    self.assertEqual(rows['pos_embed', 'granularity'], config['pos_embed']['granularity'])
                    self.assertEqual(rows['pos_embed', 'source_scale_param'], 'concatenated_tokens')
                    model = apply_quantization_wrappers(load_vit_model('deit_tiny', num_classes=3), config)
                    model(torch.randn(1, 3, 224, 224)).square().sum().backward()
                    quantizer = model.pos_embed_quantizer
                    self.assertEqual(quantizer.pos_embed_integer.shape, model.pos_embed.shape)
                    self.assertEqual(quantizer.pos_embed_bitwidth, 27)
                    self.assertTrue(torch.isfinite(model.pos_embed.grad).all())
                    scale = _position_embedding_scale(model).detach()
                    torch.testing.assert_close(quantizer.pos_embed_scaling_factor, scale)
                    if input_granularity == 'per_row':
                        torch.testing.assert_close(scale[:, :1], model.cls_token_quantizer.cls_token_scaling_factor)
                    copy.deepcopy(model)

    def test_repeated_optimizer_steps_use_fresh_live_scales(self):
        model = self.make_model('dependent', 'per_row_per_column', 'trainable')
        optimizer = _build_training_optimizer(model, .0001, theta_learning_rate_multiplier=1)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            model._pos_embed(torch.full((2, 3, 2), .073)).sum().backward()
            optimizer.step()
            project_scales(model)
            self.assertTrue(torch.isfinite(model.pos_embed_quantizer.pos_embed_scaling_factor).all())
        copy.deepcopy(model)

    def test_calibrated_sources_and_small_shared_scales(self):
        model = self.make_model('independent', 'per_tensor', 'trainable', 'calibration')
        scale = _position_embedding_scale(model)
        self.assertFalse(scale.requires_grad)
        model.pos_embed_quantizer(model.pos_embed, scale).sum().backward()
        torch.testing.assert_close(model.pos_embed.grad, torch.ones_like(model.pos_embed))
        quantizer = PositionEmbeddingQuantizer(dict(pos_embed_bitwidth=4, scaling_mode='trainable'))
        source = nn.Parameter(torch.tensor([1e-9]))
        output = quantizer(torch.full((1, 1, 2), 3.4e-9), source)
        torch.testing.assert_close(output, torch.full((1, 1, 2), 3e-9), rtol=1e-5, atol=0)
        output.sum().backward()
        torch.testing.assert_close(source.grad, torch.tensor([-.8]), rtol=1e-5, atol=0)

    def test_cli_report_and_full_model_entry(self):
        parser = _build_parser()
        for output_mode in ('independent', 'dependent'):
            with self.subTest(output=output_mode):
                args = parser.parse_args(['--model-name', 'deit_tiny', '--pos-embed-scaling-mode', 'trainable',
                    '--embedding-projection-output-scaling-mode', 'trainable',
                    '--embedding-projection-output-quantization-mode', output_mode,
                    '--input-quantization', 'enable', '--input-scaling-mode', 'trainable',
                    '--embedding-weight-scaling-mode', 'trainable', '--input-scaling-granularity', 'per_row',
                    '--embedding-weight-scaling-granularity', 'per_row',
                    '--first-layernorm-default-function', 'original', '--second-layernorm-default-function', 'original',
                    '--softmax-default-function', 'original', '--gelu-default-function', 'original'])
                config = build_vit_config(**_args_to_config_kwargs(args))
                self.assertEqual(config['pos_embed']['scaling_mode'], 'trainable')
                rows = {(row[0], row[1]): row[2] for row in _quantization_parameter_rows(args)}
                self.assertEqual(rows['pos_embed', 'scaling_mode'], 'trainable')
                model = apply_quantization_wrappers(load_vit_model('deit_tiny', num_classes=3), config)
                model(torch.randn(1, 3, 224, 224)).square().sum().backward()
                self.assertTrue(torch.isfinite(model.pos_embed.grad).all())
                report = format_scale_report(model, 1, 25.)
                self.assertIn('scale gradients pass to trainable source parameters', report)
                copy.deepcopy(model)


if __name__ == '__main__':
    unittest.main()
