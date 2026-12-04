import unittest
import torch
from timm.models.vision_transformer import Attention
from vit_quantization.quant_modules import AttentionQuantizationWrapper, AttentionValueRequantizer

class AttentionAfterConcatTests(unittest.TestCase):
    def test_forward_quantizer_receives_concatenated_tensor(self):
        for granularity, count in [('per_tensor', 1)]:
            with self.subTest(granularity=granularity):
                layer = AttentionQuantizationWrapper(Attention(12, num_heads=3),
                    qkt_requant_config={'enable': 'disable'},
                    softmax_output_requant_config={'enable': 'disable'},
                    attention_value_requant_config={'granularity': granularity,
                        'attention_value_scaling_mode': 'trainable'})
                shapes = []
                handle = layer.attention_value_requantizer.register_forward_pre_hook(
                    lambda module, args: shapes.append(tuple(args[0].shape)))
                x = torch.randn(2, 5, 12, requires_grad=True)
                output = layer(x)
                output.sum().backward()
                handle.remove()
                self.assertEqual(shapes, [(2, 5, 12)])
                scale = layer.attention_value_requantizer.learned_scales['attention_value_scaling_factor'].value
                self.assertEqual(scale.numel(), count)
                self.assertIsNotNone(scale.grad)
                self.assertTrue(torch.isfinite(scale.grad).all())
                self.assertEqual(output.shape, x.shape)

    def test_per_tensor_values(self):
        x = torch.tensor([[[1., 2., 3., 4., 5., 6.]]])
        layer = AttentionValueRequantizer({'granularity': 'per_tensor', 'attention_value_bitwidth': 3})
        output = layer(x)
        torch.testing.assert_close(layer.attention_value_scaling_factor, torch.tensor([2.]))
        torch.testing.assert_close(output, (x / 2).round().clamp(-4, 3) * 2)

    def test_per_head_rejected(self):
        with self.assertRaisesRegex(ValueError, 'attention value granularity'):
            AttentionValueRequantizer({'granularity': 'per_head'})

class RemovedChannelTests(unittest.TestCase):
    def test_per_channel_rejected(self):
        from vit_quantization.quant_modules import AttentionValueRequantizer
        from vit_quantization.cli import _build_parser
        with self.assertRaisesRegex(ValueError, 'attention value granularity'):
            AttentionValueRequantizer({'granularity': 'per_channel'})
        action = next(a for a in _build_parser()._actions if a.dest == 'attention_value_scaling_granularity')
        self.assertEqual(tuple(action.choices), ('per_tensor',))
