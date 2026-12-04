import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import GeluOutputRequantWrapper, ViTQuantWeightWrapper
from vit_quantization.quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class GeluPerRowTests(unittest.TestCase):
    def test_ranges_broadcast_and_training(self):
        x = torch.tensor([[[1., -3., 2.], [6., 2., 4.]], [[2., 1., 1.], [3., 1., 2.]]])
        for mode in ('calibration', 'trainable'):
            for gran in ('per_tensor',):
                with self.subTest(mode=mode, gran=gran):
                    layer = GeluOutputRequantWrapper(nn.Identity(),
                        {'granularity': gran, 'scaling_mode': mode, 'gelu_output_bitwidth': 3})
                    parameter = layer.learned_scales['scaling_factor'].value if mode == 'trainable' else None
                    optimizer = torch.optim.SGD(layer.parameters(), lr=.01) if parameter is not None else None
                    value = x.clone().requires_grad_()
                    y = layer(value)
                    scale = torch.tensor([6.])/3 if gran == 'per_tensor' else torch.tensor([3., 6.])/3
                    torch.testing.assert_close(layer.scaling_factor, scale)
                    view = scale if gran == 'per_tensor' else scale.reshape(1, 2, 1)
                    torch.testing.assert_close(y, (x/view).round().clamp(-4, 3)*view)
                    y.sum().backward()
                    if parameter is not None:
                        self.assertIs(parameter, layer.learned_scales['scaling_factor'].value)
                        self.assertEqual(parameter.grad.shape, scale.shape)
                        self.assertTrue(parameter.grad.isfinite().all())
                        optimizer.step()
                        saved = parameter.detach().clone()
                        layer(x[:1]*10)
                        torch.testing.assert_close(layer.scaling_factor, saved)
                    else:
                        layer(x[:1]*2)
                        torch.testing.assert_close(layer.scaling_factor, scale*2)

    def test_full_model_and_fc2_bias_scale_alignment(self):
        torch.set_num_threads(2)
        config = build_vit_config('deit_tiny',
            layernorm_default_function='I_ViT_layernorm', second_layernorm_default_function='I_ViT_layernorm',
            softmax_default_function='I_ViT_softmax_unsigned', gelu_default_function='I_ViT_gelu',
            gelu_output_scaling_granularity='per_tensor', gelu_output_scaling_mode='trainable',
            mlp_fc2_weight_scaling_granularity='per_row')
        model = timm.create_model('deit_tiny_patch16_224', pretrained=False)
        initialize_vit_config_from_pretrained_weights(config, model)
        model = apply_quantization_wrappers(model, config)
        handles = install_training_surrogates(model)
        y = model(torch.randn(1, 3, 224, 224))
        self.assertTrue(y.isfinite().all())
        y.sum().backward()
        gelus = [m for m in model.modules() if isinstance(m, GeluOutputRequantWrapper)]
        self.assertEqual(len(gelus), 12)
        for m in gelus:
            self.assertEqual(tuple(m.scaling_factor.shape), (1,))
            self.assertTrue(m.learned_scales['scaling_factor'].value.grad.isfinite().all())
        fc2s = [m for m in model.modules() if isinstance(m, ViTQuantWeightWrapper)
                and m.bias_quant_config.get('source_activation_scale_param', '').endswith('.mlp.act.requant')]
        self.assertEqual(len(fc2s), 12)
        for fc2 in fc2s:
            self.assertEqual(tuple(fc2.bias_scaling_factor.shape), (192,))
            expected = fc2.input_scaling_factor.reshape(1) * fc2.weight_scaling_factor
            torch.testing.assert_close(fc2.bias_scaling_factor, expected)
            self.assertTrue(fc2.bias.grad.isfinite().all())
        for h in handles:
            h.remove()

    def test_per_row_rejected(self):
        from vit_quantization.cli import _build_parser
        with self.assertRaisesRegex(ValueError, 'GELU output granularity'):
            GeluOutputRequantWrapper(nn.Identity(), {'granularity': 'per_row'})
        action = next(a for a in _build_parser()._actions if a.dest == 'gelu_output_scaling_granularity')
        self.assertEqual(tuple(action.choices), ('per_tensor',))
