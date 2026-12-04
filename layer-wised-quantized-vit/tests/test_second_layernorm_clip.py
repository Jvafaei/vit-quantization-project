import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import (FirstLayerNormInputRequantWrapper,
    SecondLayerNormInputRequantWrapper, MlpFc2OutputRequantWrapper)
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class SecondLayerNormRequantizationTests(unittest.TestCase):
    def test_observation_initialization_and_live_fc2_sharing(self):
        x = torch.tensor([[[1., -3., 2.], [6., 2., 4.]], [[2., 1., 1.], [3., 1., 2.]]])
        for gran, maximum in [('per_tensor', [6.]), ('per_row', [3., 6.])]:
            for mode in ('calibration', 'trainable'):
                with self.subTest(granularity=gran, mode=mode):
                    source = SecondLayerNormInputRequantWrapper(nn.Identity(),
                        {'granularity': gran, 'scaling_mode': mode, 'second_layernorm_input_bitwidth': 16})
                    param = source.learned_scales['scaling_factor'].value if mode == 'trainable' else None
                    optimizer = torch.optim.SGD(source.parameters(), lr=1e-6) if param is not None else None
                    value = x.clone().requires_grad_()
                    out = source(value)
                    scale = torch.tensor(maximum)/32767
                    view = scale.reshape(1, -1, 1) if gran == 'per_row' else scale
                    torch.testing.assert_close(source.scaling_factor, scale)
                    torch.testing.assert_close(out, (x/view).round().clamp(-32768, 32767)*view)
                    out.sum().backward()
                    if optimizer is not None:
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(param.grad.isfinite().all())
                        optimizer.step()
                        saved = param.detach().clone().clamp_min(1e-8)
                        source(x[:1]*10)
                        torch.testing.assert_close(source.scaling_factor, saved)
                        self.assertIs(param, source.learned_scales['scaling_factor'].value)
                    else:
                        source(x[:1]*2)
                        torch.testing.assert_close(source.scaling_factor, scale*2)
                    fc2 = MlpFc2OutputRequantWrapper(nn.Identity(),
                        {'mlp_fc2_output_bitwidth': 8}, source_requant_module=source)
                    actual = fc2(x)
                    live = source.learned_scales['scaling_factor'].effective_value() if mode == 'trainable' else source.scaling_factor
                    live_view = source._scale_view(live, x)
                    torch.testing.assert_close(actual, (x/live_view).round().clamp(-32768, 32767)*live_view)
                    self.assertEqual(fc2.granularity, gran)
                    self.assertEqual(fc2.mlp_fc2_output_bitwidth, 16)
                    self.assertEqual(fc2.requant_config['granularity'], gran)

    def test_allowed_granularities(self):
        self.assertEqual(SecondLayerNormInputRequantWrapper(nn.Identity()).layernorm_input_bitwidth, 16)
        for gran in ('per_column', 'per_channel', 'per_head'):
            with self.assertRaisesRegex(ValueError, 'Second LayerNorm input granularity'):
                SecondLayerNormInputRequantWrapper(nn.Identity(), {'granularity': gran})

    def test_full_model_independent_scales_and_fc2_alignment(self):
        torch.set_num_threads(2)
        for gran, count in [('per_tensor', 1), ('per_row', 197)]:
            with self.subTest(granularity=gran):
                config = build_vit_config('deit_tiny', layernorm_default_function='I_ViT_layernorm',
                    second_layernorm_default_function='I_ViT_layernorm', softmax_default_function='I_ViT_softmax_unsigned',
                    gelu_default_function='I_ViT_gelu', layernorm_input_scaling_mode='trainable',
                    second_layernorm_input_scaling_mode='trainable', second_layernorm_input_scaling_granularity=gran)
                model = apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224', pretrained=False), config)
                handles = install_training_surrogates(model)
                y = model(torch.randn(1, 3, 224, 224))
                self.assertTrue(y.isfinite().all())
                y.sum().backward()
                seconds = [m for m in model.modules() if isinstance(m, SecondLayerNormInputRequantWrapper)]
                self.assertEqual(len(seconds), 12)
                firsts = [m for m in model.modules() if isinstance(m, FirstLayerNormInputRequantWrapper)]
                for first, second in zip(firsts, seconds):
                    self.assertEqual(second.scaling_factor.numel(), count)
                    self.assertEqual(second.layernorm_input_bitwidth, 16)
                    self.assertFalse(hasattr(second, '_source_ref'))
                    self.assertIsNot(first.learned_scales['scaling_factor'].value, second.learned_scales['scaling_factor'].value)
                    self.assertTrue(second.learned_scales['scaling_factor'].value.grad.isfinite().all())
                for m in model.modules():
                    if isinstance(m, MlpFc2OutputRequantWrapper):
                        self.assertIsInstance(m.source_requant_module, SecondLayerNormInputRequantWrapper)
                        self.assertEqual(m.granularity, gran)
                        self.assertEqual(m.mlp_fc2_output_bitwidth, 16)
                        view = m._source_scaling_factor(torch.zeros(1, 197, 192))
                        expected = m.source_requant_module.scaling_factor.reshape(1, 197, 1) if gran == 'per_row' else m.source_requant_module.scaling_factor
                        torch.testing.assert_close(view, expected)
                for h in handles:h.remove()
