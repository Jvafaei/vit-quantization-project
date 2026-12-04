import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import (FirstLayerNormInputRequantWrapper,
    SecondLayerNormInputRequantWrapper, WoOutputRequantWrapper)
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class FirstLayerNormRequantizationTests(unittest.TestCase):
    def test_ranges_granularities_first_batch_and_gradients(self):
        x = torch.tensor([[[1., 3., 2.], [6., 2., 4.]], [[2., 1., 1.], [3., 1., 2.]]])
        for gran, maximum in [('per_tensor', [6.]), ('per_row', [3., 6.])]:
            for mode in ('calibration', 'trainable'):
                with self.subTest(granularity=gran, mode=mode):
                    layer = FirstLayerNormInputRequantWrapper(nn.Identity(),
                        {'granularity': gran, 'scaling_mode': mode, 'layernorm_input_bitwidth': 16})
                    param = layer.learned_scales['scaling_factor'].value if mode == 'trainable' else None
                    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-5) if param is not None else None
                    value = x.clone().requires_grad_()
                    y = layer(value)
                    scale = torch.tensor(maximum) / 32767
                    view = scale.reshape(1, -1, 1) if gran == 'per_row' else scale
                    torch.testing.assert_close(layer.scaling_factor, scale)
                    torch.testing.assert_close(y, (x / view).round().clamp(-32768, 32767) * view)
                    y.sum().backward()
                    if optimizer is not None:
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(param.grad.isfinite().all())
                        optimizer.step()
                        saved = param.detach().clone()
                        layer(x[:1] * 10)
                        torch.testing.assert_close(layer.scaling_factor, saved.clamp_min(1e-8))
                        self.assertIs(param, layer.learned_scales['scaling_factor'].value)
                    else:
                        layer(x[:1] * 2)
                        torch.testing.assert_close(layer.scaling_factor, scale * 2)

    def test_only_tensor_and_row_supported(self):
        for gran in ('per_column', 'per_channel', 'per_head'):
            with self.assertRaisesRegex(ValueError, 'First LayerNorm input granularity'):
                FirstLayerNormInputRequantWrapper(nn.Identity(), {'granularity': gran})
        self.assertEqual(FirstLayerNormInputRequantWrapper(nn.Identity()).layernorm_input_bitwidth, 16)

    def test_full_model_live_scale_sharing(self):
        torch.set_num_threads(2)
        for gran, count in [('per_tensor', 1), ('per_row', 197)]:
            with self.subTest(granularity=gran):
                config = build_vit_config('deit_tiny', layernorm_default_function='I_ViT_layernorm',
                    second_layernorm_default_function='I_ViT_layernorm', softmax_default_function='I_ViT_softmax_unsigned',
                    gelu_default_function='I_ViT_gelu', layernorm_input_scaling_granularity=gran,
                    layernorm_input_scaling_mode='trainable', embedding_projection_output_scaling_granularity='per_column')
                model = apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224', pretrained=False), config)
                handles = install_training_surrogates(model)
                out = model(torch.randn(1, 3, 224, 224))
                self.assertTrue(out.isfinite().all())
                out.sum().backward()
                firsts = [m for m in model.modules() if isinstance(m, FirstLayerNormInputRequantWrapper)]
                self.assertEqual(len(firsts), 12)
                for first in firsts:
                    self.assertEqual(first.scaling_factor.numel(), count)
                    self.assertEqual(first.layernorm_input_bitwidth, 16)
                    self.assertFalse(hasattr(first, '_source_ref'))
                    self.assertTrue(first.learned_scales['scaling_factor'].value.grad.isfinite().all())
                for module in model.modules():
                    if isinstance(module, WoOutputRequantWrapper):
                        source = module.source_requant_module
                        self.assertIsInstance(source, FirstLayerNormInputRequantWrapper)
                        view = module._source_scaling_factor(torch.zeros(1, 197, 192))
                        expected = source.scaling_factor.reshape(1, 197, 1) if gran == 'per_row' else source.scaling_factor
                        torch.testing.assert_close(view, expected)
                        self.assertEqual(module.granularity, gran)
                        self.assertEqual(module.wo_output_bitwidth, 16)
                    if isinstance(module, SecondLayerNormInputRequantWrapper):
                        self.assertFalse(hasattr(module, '_source_ref'))
                        self.assertEqual(module.layernorm_input_bitwidth, 16)
                for h in handles:h.remove()
