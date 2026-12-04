"""Scale derivatives, first-batch initialization, and optimizer integration."""
import copy
import unittest

import torch
from torch import nn

from vit_quantization.scale_learning import fake_quantize, current_scale, project_scales
from vit_quantization.input_wrapper import ModelInputQuantizer
from vit_quantization.quant_modules import (
    ViTQuantWeightWrapper, ViTQuantQKVWeightWrapper, QKVRequantWrapper,
    ProjectionOutputRequantWrapper, QKtRequantizer, SoftmaxOutputRequantizer,
    AttentionValueRequantizer, LayerNormInputRequantWrapper,
    LayerNormOutputRequantWrapper, MlpFc1OutputRequantWrapper,
    GeluOutputRequantWrapper, WoOutputRequantWrapper, MlpFc2OutputRequantWrapper,
)


class ScaleGradientTests(unittest.TestCase):
    def test_signed_piecewise_gradient_including_boundaries(self):
        # One independent scale per value exposes every branch separately.
        x = torch.tensor([-5., -4., -3.8, -.5, .5, 2.7, 3., 4.], requires_grad=True)
        s = torch.ones(8, requires_grad=True)
        upstream = torch.arange(1., 9.)
        y = fake_quantize(x, s, -4, 3)
        torch.testing.assert_close(y, x.detach().round().clamp(-4, 3))
        (y * upstream).sum().backward()
        expected = torch.tensor([-4., -4., -.2, .5, -.5, .3, 3., 3.])
        torch.testing.assert_close(s.grad, expected * upstream)
        torch.testing.assert_close(x.grad, upstream)

    def test_unsigned_and_broadcast_gradient_reduction(self):
        x = torch.tensor([[-1., .2, 3.], [0., 1.8, 4.]])
        s = torch.ones(1, 3, requires_grad=True)
        fake_quantize(x, s, 0, 3).sum().backward()
        torch.testing.assert_close(s.grad, torch.tensor([[0., 0., 6.]]), atol=1e-6, rtol=0)

    def test_input_first_batch_and_optimizer_updates(self):
        layer = ModelInputQuantizer({'input_bitwidth': 3, 'scaling_mode': 'trainable',
                                     'scaling_factor': 999.})
        parameter = layer.learned_scales['scaling_factor'].value
        optimizer = torch.optim.SGD(layer.parameters(), lr=.01)
        layer(torch.tensor([-.7, .2, 3.])).sum().backward()
        torch.testing.assert_close(parameter, torch.tensor(1.))
        torch.testing.assert_close(parameter.grad, torch.tensor(2.5))
        optimizer.step()
        learned = parameter.detach().clone()
        layer(torch.tensor([30.]))
        torch.testing.assert_close(parameter, learned)
        self.assertEqual(layer.runtime_calibration_steps.item(), 1)
        self.assertIs(parameter, layer.learned_scales['scaling_factor'].value)

    def test_calibration_and_fixed_input_are_not_parameters(self):
        for mode in ('calibration', 'fixed'):
            layer = ModelInputQuantizer({'input_bitwidth': 3, 'scaling_mode': mode,
                                         'scaling_factor': .5})
            self.assertEqual(list(layer.parameters()), [])
            layer(torch.tensor([3.])); layer(torch.tensor([6.]))
            self.assertEqual(layer.scaling_factor.item(), 2. if mode == 'calibration' else .5)

    def test_scalar_checkpoint_does_not_reinitialize_and_scales_stay_positive(self):
        layer = ModelInputQuantizer({'scaling_mode': 'trainable'})
        layer(torch.tensor([1.]))
        with torch.no_grad():
            layer.learned_scales['scaling_factor'].value.fill_(.25)
        restored = ModelInputQuantizer({'scaling_mode': 'trainable'})
        restored.load_state_dict(copy.deepcopy(layer.state_dict()))
        restored(torch.tensor([100.]))
        self.assertEqual(current_scale(restored).item(), .25)
        with torch.no_grad():
            restored.learned_scales['scaling_factor'].value.fill_(-1.)
        project_scales(restored)
        self.assertGreater(current_scale(restored).item(), 0.)

    def test_all_activation_quantizers_initialize_once_and_learn(self):
        config = {'scaling_mode': 'trainable', 'layernorm_input_bitwidth': 3,
                  'layernorm_output_bitwidth': 3, 'output_bitwidth': 3,
                  'qkt_bitwidth': 3, 'mlp_fc1_output_bitwidth': 3, 'gelu_output_bitwidth': 3,
                  'attention_value_bitwidth': 3, 'attention_value_scaling_mode': 'trainable',
                  'softmax_output_bitwidth': 2, 'softmax_output_scaling_mode': 'trainable'}
        layers = [
            (ProjectionOutputRequantWrapper(nn.Identity(), config), 'scaling_factor'),
            (QKtRequantizer(config), 'scaling_factor'),
            (SoftmaxOutputRequantizer(config), 'softmax_output_scaling_factor'),
            (AttentionValueRequantizer(config), 'attention_value_scaling_factor'),
            (LayerNormInputRequantWrapper(nn.Identity(), config), 'scaling_factor'),
            (LayerNormOutputRequantWrapper(nn.Identity(), config), 'scaling_factor'),
            (MlpFc1OutputRequantWrapper(nn.Identity(), config), 'scaling_factor'),
            (GeluOutputRequantWrapper(nn.Identity(), config), 'scaling_factor'),
        ]
        for layer, name in layers:
            with self.subTest(layer=type(layer).__name__):
                optimizer = torch.optim.AdamW(layer.parameters(), lr=.01, weight_decay=0.)
                parameter = layer.learned_scales[name].value
                x = torch.tensor([[.2, .7, 3.]], requires_grad=True)
                layer(x).sum().backward()
                torch.testing.assert_close(parameter, torch.ones_like(parameter))
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0.)
                optimizer.step()
                learned = parameter.detach().clone()
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    layer(x * 10).sum().backward()
                    torch.testing.assert_close(parameter, learned)
                    self.assertTrue(all(b.grad_fn is None for b in layer.buffers()))

    def test_per_head_parameter_keeps_optimizer_identity(self):
        layer = QKtRequantizer({'scaling_mode': 'trainable', 'qkt_bitwidth': 3,
                               'granularity': 'per_head'})
        parameter = layer.learned_scales['scaling_factor'].value
        optimizer = torch.optim.AdamW(layer.parameters(), lr=.01)
        x = torch.tensor([[[[.2, 3.]], [[.7, 6.]]]])
        layer(x).sum().backward()
        self.assertIs(parameter, optimizer.param_groups[0]['params'][0])
        torch.testing.assert_close(parameter, torch.tensor([1., 2.]))
        self.assertEqual(parameter.grad.shape, (2,))
        optimizer.step()

    def test_weights_and_packed_qkv_scales_learn(self):
        config = {'weight_bitwidth': 3, 'weight_scaling_mode': 'trainable',
                  'weight_scaling_granularity': 'per_row'}
        qconfig = {'wq_weight_bitwidth': 3, 'wq_weight_scaling_mode': 'trainable',
                   'wq_weight_scaling_granularity': 'per_row'}
        kconfig = {key.replace('wq', 'wk'): value for key, value in qconfig.items()}
        vconfig = {key.replace('wq', 'wv'): value for key, value in qconfig.items()}
        layers = [ViTQuantWeightWrapper(nn.Linear(3, 2, bias=False), config),
                  ViTQuantQKVWeightWrapper(nn.Linear(3, 6, bias=False), qconfig, kconfig, vconfig)]
        for layer in layers:
            with self.subTest(layer=type(layer).__name__):
                with torch.no_grad():
                    layer.weight.copy_(torch.tensor([.2, .7, 3.]).repeat(layer.weight.shape[0], 1))
                optimizer = torch.optim.SGD(layer.parameters(), lr=.001)
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    layer(torch.ones(1, 3)).sum().backward()
                    for scale in layer.learned_scales.values():
                        self.assertTrue(torch.isfinite(scale.value.grad).all())
                        self.assertGreater(scale.value.grad.abs().sum().item(), 0.)
                    optimizer.step()
                    self.assertTrue(all(b.grad_fn is None for b in layer.buffers()))

    def test_qkv_activation_scales_and_shared_residual_scales(self):
        config = {'qkv_scaling_mode': 'trainable', 'qkv_bitwidth': 3}
        layer = QKVRequantWrapper(nn.Identity(), config, config, config)
        layer(torch.tensor([[.2, .7, 3.] * 3])).sum().backward()
        for scale in layer.learned_scales.values():
            torch.testing.assert_close(scale.value, torch.ones_like(scale.value))
            self.assertIsNotNone(scale.value.grad)
        source = LayerNormInputRequantWrapper(nn.Identity(), {
            'layernorm_input_bitwidth': 3, 'scaling_mode': 'trainable'})
        source(torch.tensor([[3.]]))
        with torch.no_grad():
            source.learned_scales['scaling_factor'].value.fill_(.25)
        for wrapper in (WoOutputRequantWrapper, MlpFc2OutputRequantWrapper):
            branch = wrapper(nn.Identity(), source_requant_module=source)
            torch.testing.assert_close(branch(torch.tensor([[.4]])), torch.tensor([[.5]]))

    def test_deit_forward_backward_with_all_trainable_modes(self):
        import timm
        from vit_quantization.cli import _build_parser, _args_to_config_kwargs
        from vit_quantization.quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights
        from vit_quantization.model_loading import apply_quantization_wrappers
        from vit_quantization.training import install_training_surrogates, freeze_observers
        parser = _build_parser()
        argv = ['--model-name', 'deit_tiny',
                '--mlp-fc1-weight-scaling-granularity', 'per_tensor',
                '--mlp-fc2-weight-scaling-granularity', 'per_tensor',
                '--first-layernorm-default-function', 'I_ViT_layernorm',
                '--second-layernorm-default-function', 'I_ViT_layernorm',
                '--output-layernorm-default-function', 'I_ViT_layernorm',
                '--softmax-default-function', 'I_ViT_softmax_unsigned',
                '--gelu-default-function', 'I_ViT_gelu']
        for action in parser._actions:
            if 'scaling_mode' in action.dest and action.choices and 'trainable' in action.choices:
                argv += [action.option_strings[0], 'trainable']
        args = parser.parse_args(argv)
        config = build_vit_config(**_args_to_config_kwargs(args))
        model = timm.create_model('deit_tiny_patch16_224', pretrained=False, img_size=32, num_classes=1000)
        config = initialize_vit_config_from_pretrained_weights(config, model)
        model = apply_quantization_wrappers(model, config)
        handles = install_training_surrogates(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.)
        try:
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                logits = model(torch.randn(2, 3, 32, 32))
                nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
                learned = [m for m in model.modules() if hasattr(m, 'learned_scales')]
                self.assertGreater(len(learned), 100)
                for module in learned:
                    for scale in module.learned_scales.values():
                        self.assertTrue(scale.initialized.item())
                        self.assertIsNotNone(scale.value.grad, type(module).__name__)
                        self.assertTrue(torch.isfinite(scale.value.grad).all(), type(module).__name__)
                optimizer.step()
                project_scales(model)
                self.assertTrue(all(b.grad_fn is None for b in model.buffers()))
            snapshots = {n: b.clone() for n, b in model.named_buffers()
                         if n.endswith('runtime_calibration_steps')}
            freeze_observers(model)
            model.eval()
            with torch.no_grad():
                self.assertTrue(torch.isfinite(model(torch.randn(2, 3, 32, 32) * 10)).all())
            for name, buffer in model.named_buffers():
                if name in snapshots:
                    torch.testing.assert_close(buffer, snapshots[name])
        finally:
            for handle in handles:
                handle.remove()


if __name__ == '__main__':
    unittest.main()
