import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import QKVRequantWrapper
from vit_quantization.cli import _build_parser

class KGranularityTests(unittest.TestCase):
    def test_scales_and_gradients(self):
        x = torch.arange(1., 49.).reshape(2, 3, 8)
        maxima = {'per_row_per_head': x.reshape(2, 3, 2, 4).amax(dim=(0, 3)).T.contiguous(),
                  'per_row_per_tensor': x.amax(dim=(0, 2)),
                  'per_head': x.reshape(2, 3, 2, 4).amax(dim=(0, 1, 3)),
                  'per_tensor': x.max().reshape(1)}
        for mode in ('calibration', 'trainable'):
            for gran, maximum in maxima.items():
                with self.subTest(mode=mode, gran=gran):
                    layer = QKVRequantWrapper(nn.Identity(), {},
                        {'qkv_scaling_granularity': gran, 'qkv_scaling_mode': mode, 'qkv_bitwidth': 4},
                        {}, num_heads=2)
                    value = x.clone().requires_grad_()
                    out = layer.requantize_chunk('k', value)
                    torch.testing.assert_close(layer.k_scaling_factor, maximum / 7)
                    scale = layer._scale_view(maximum / 7, gran, value)
                    torch.testing.assert_close(out, (value / scale).round().clamp(-8, 7) * scale)
                    out.sum().backward()
                    if mode == 'trainable':
                        param = layer.learned_scales['k_scaling_factor'].value
                        self.assertEqual(param.grad.shape, maximum.shape)
                        self.assertTrue(param.grad.isfinite().all())
                        layer.requantize_chunk('k', x * 10)
                        torch.testing.assert_close(layer.k_scaling_factor, maximum / 7)

    def test_cli_options(self):
        action = next(a for a in _build_parser()._actions if a.dest == 'k_scaling_granularity')
        self.assertEqual(tuple(action.choices), ('per_row_per_head', 'per_head', 'per_tensor', 'per_row_per_tensor'))
        self.assertEqual(action.default, 'per_tensor')
