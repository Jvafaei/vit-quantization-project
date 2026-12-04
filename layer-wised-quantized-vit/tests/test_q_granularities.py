import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import QKVRequantWrapper

class QGranularityTests(unittest.TestCase):
    def test_ranges_broadcast_and_learning(self):
        q = torch.arange(1., 49.).reshape(2, 3, 8)
        heads = q.reshape(2, 3, 2, 4)
        expected = {
            'per_row_per_head': heads.amax(dim=(0, 3)).T.contiguous(),
            'per_head': heads.amax(dim=(0, 1, 3)),
            'per_row_per_tensor': q.amax(dim=(0, 2)),
            'per_tensor': q.max().reshape(1),
        }
        for mode in ('calibration', 'trainable'):
            for gran, maximum in expected.items():
                with self.subTest(mode=mode, gran=gran):
                    layer = QKVRequantWrapper(nn.Identity(),
                        {'qkv_scaling_granularity': gran, 'qkv_scaling_mode': mode, 'qkv_bitwidth': 4},
                        {}, {}, num_heads=2)
                    x = q.clone().requires_grad_()
                    out = layer.requantize_chunk('q', x)
                    torch.testing.assert_close(layer.q_scaling_factor, maximum / 7)
                    scale = layer._scale_view(maximum / 7, gran, x)
                    torch.testing.assert_close(out, (x / scale).round().clamp(-8, 7) * scale)
                    out.sum().backward()
                    if mode == 'trainable':
                        parameter = layer.learned_scales['q_scaling_factor'].value
                        self.assertEqual(parameter.grad.shape, maximum.shape)
                        self.assertTrue(parameter.grad.isfinite().all())
                        layer.requantize_chunk('q', q * 10)
                        torch.testing.assert_close(layer.q_scaling_factor, maximum / 7)
