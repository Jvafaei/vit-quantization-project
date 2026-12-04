"""Run with: python -m unittest discover -s tests -v."""
import contextlib
import importlib.util
import io
import itertools
import unittest

from vit_quantization.cli import _build_parser, _args_to_config_kwargs, main
from vit_quantization.quantization_config import build_vit_config


BASE_ARGS = [
    '--model-name', 'deit_tiny',
    '--first-layernorm-default-function', 'original',
    '--second-layernorm-default-function', 'original',
    '--softmax-default-function', 'original',
    '--gelu-default-function', 'original',
]
CONTROLS = {
    'embedding-bias': 'patch_embed.proj.bias',
    'cls-token': 'cls_token',
    'pos-embed': 'pos_embed',
}
HAS_TORCH = importlib.util.find_spec('torch') is not None


class CliControlTests(unittest.TestCase):
    def test_defaults_keep_all_three_enabled(self):
        args = _build_parser().parse_args(BASE_ARGS)
        config = build_vit_config(**_args_to_config_kwargs(args))
        for target in CONTROLS.values():
            self.assertEqual(config[target]['enable'], 'enable')

    def test_all_eight_combinations_are_independent(self):
        parser = _build_parser()
        baseline = build_vit_config(**_args_to_config_kwargs(parser.parse_args(BASE_ARGS)))
        for modes in itertools.product(('enable', 'disable'), repeat=3):
            with self.subTest(modes=modes):
                argv = BASE_ARGS + [item for name, mode in zip(CONTROLS, modes)
                                    for item in ('--' + name + '-quantization', mode)]
                config = build_vit_config(**_args_to_config_kwargs(parser.parse_args(argv)))
                for target, mode in zip(CONTROLS.values(), modes):
                    self.assertEqual(config[target]['enable'], 'enable' if mode == 'enable' else 'disable')
                    config[target]['enable'] = 'enable'
                self.assertEqual(config, baseline)

    def test_invalid_values_are_rejected(self):
        for name in CONTROLS:
            with self.subTest(name=name):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    _build_parser().parse_args(BASE_ARGS + ['--' + name + '-quantization', 'off'])
                kwargs = _args_to_config_kwargs(_build_parser().parse_args(BASE_ARGS))
                kwargs[name.replace('-', '_') + '_quantization'] = 'off'
                with self.assertRaisesRegex(ValueError, 'enable or disable'):
                    build_vit_config(**kwargs)

    def test_cli_prints_controls_and_global_disable_needs_no_torch(self):
        argv = BASE_ARGS + ['--apply-quantization-wrappers', '--activate-all-quantization',
                            'disable', '--no-color']
        for name in CONTROLS:
            argv += ['--' + name + '-quantization', 'disable']
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            config, model = main(argv)
        self.assertIsNone(model)
        for name, target in CONTROLS.items():
            row = next(line for line in output.getvalue().splitlines()
                       if name.replace('-', '_') + '_quantization' in line)
            self.assertIn('disable', row)
            self.assertIn('argument', row)
            self.assertEqual(config[target]['enable'], 'disable')


@unittest.skipUnless(HAS_TORCH, 'PyTorch is required for tensor-level wrapper checks')
class WrapperControlTests(unittest.TestCase):
    def test_disabled_bias_bypasses_quantizer_but_weight_is_quantized(self):
        import torch
        from vit_quantization.quant_modules import ViTQuantWeightWrapper

        layer = torch.nn.Conv2d(1, 1, 1)
        with torch.no_grad():
            layer.weight.fill_(0.26)
            layer.bias.fill_(0.27)
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                wrapped = ViTQuantWeightWrapper(
                    layer, {'embedding_weight_bitwidth': 8, 'embedding_weight_scaling_factor': 0.1},
                    {'enable': 'enable' if enabled else 'disable', 'scaling_factor': 0.1,
                     'embedding_bias_bitwidth': 8})
                self.assertEqual(hasattr(wrapped, 'bias_integer'), enabled)
                if not enabled:
                    self.assertIs(wrapped.quantized_bias(), wrapped.bias)

                    def forbidden():
                        raise AssertionError('Disabled bias quantizer was called')

                    wrapped.quantized_bias = forbidden
                result = wrapped(torch.ones(1, 1, 1, 1))
                torch.testing.assert_close(result, torch.full_like(result, 0.6 if enabled else 0.57))
                torch.testing.assert_close(wrapped.weight_integer, torch.full_like(layer.weight, 3))

    def test_all_token_combinations_use_the_correct_values(self):
        import torch
        from vit_quantization.quant_modules import (
            apply_vit_cls_token_quantization, apply_vit_pos_embed_quantization,
        )

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cls_token = torch.nn.Parameter(torch.tensor([[[0.26, 0.34]]]))
                self.pos_embed = torch.nn.Parameter(torch.full((1, 3, 2), 0.17))

            def _pos_embed(self, x):
                return torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed

        x = torch.tensor([[[0.07, 0.19], [0.21, 0.33]]])
        for cls_on, pos_on in itertools.product((False, True), repeat=2):
            with self.subTest(cls_on=cls_on, pos_on=pos_on):
                model = Model()
                # Token quantizers inherit the live embedding output scale.
                from vit_quantization.quant_modules import ProjectionOutputRequantWrapper
                model.patch_embed = torch.nn.Module()
                model.patch_embed.proj = ProjectionOutputRequantWrapper(torch.nn.Identity())
                model.patch_embed.proj.scaling_factor.fill_(0.1)
                config = {
                    'cls_token': {'enable': 'enable' if cls_on else 'disable', 'scaling_factor': 0.1,
                                  'cls_token_bitwidth': 8},
                    'pos_embed': {'enable': 'enable' if pos_on else 'disable', 'scaling_factor': 0.1,
                                  'pos_embed_bitwidth': 8},
                }
                apply_vit_cls_token_quantization(model, config)
                apply_vit_pos_embed_quantization(model, config)
                self.assertEqual(hasattr(model, 'cls_token_quantizer'), cls_on)
                self.assertEqual(hasattr(model, 'pos_embed_quantizer'), pos_on)
                self.assertEqual(hasattr(model, '_original_pos_embed'), cls_on or pos_on)
                tokens = torch.cat([model.cls_token, x], dim=1)
                scale = tokens.detach().abs().max() / 127 if cls_on else 0.1
                if cls_on:
                    tokens = (tokens / scale).round().clamp(-128, 127) * scale
                pos = torch.round(model.pos_embed / scale) * scale if pos_on else model.pos_embed
                expected = tokens + pos
                torch.testing.assert_close(model._pos_embed(x), expected)

    def test_legacy_configs_without_enable_still_install_token_quantizers(self):
        import torch
        from vit_quantization.quant_modules import (
            apply_vit_cls_token_quantization, apply_vit_pos_embed_quantization,
        )
        model = torch.nn.Module()
        model.cls_token = torch.nn.Parameter(torch.zeros(1, 1, 2))
        model.pos_embed = torch.nn.Parameter(torch.zeros(1, 2, 2))
        model._pos_embed = lambda x: x
        apply_vit_cls_token_quantization(model, {'cls_token': {}})
        apply_vit_pos_embed_quantization(model, {'pos_embed': {}})
        self.assertTrue(hasattr(model, 'cls_token_quantizer'))
        self.assertTrue(hasattr(model, 'pos_embed_quantizer'))


if __name__ == '__main__':
    unittest.main()
