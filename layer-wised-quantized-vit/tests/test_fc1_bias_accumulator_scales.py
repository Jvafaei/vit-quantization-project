import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import ViTQuantWeightWrapper

class Fc1BiasAccumulatorScaleTests(unittest.TestCase):
    def test_all_four_combinations_and_bias_gradients(self):
        for activation_gran in ('per_tensor', 'per_row'):
            for weight_gran in ('per_tensor', 'per_row'):
                with self.subTest(activation=activation_gran, weight=weight_gran):
                    linear = nn.Linear(2, 3)
                    with torch.no_grad():
                        linear.weight.copy_(torch.tensor([[1., 2.], [3., 6.], [4., 8.]]))
                        linear.bias.copy_(torch.tensor([.4, .7, 1.1]))
                    layer = ViTQuantWeightWrapper(linear,
                        {'weight_bitwidth': 3, 'weight_scaling_granularity': weight_gran},
                        {'bias_bitwidth': 8, 'source_activation_scale_param': 'blocks.0.norm2.output_requant',
                         'activation_scaling_granularity': activation_gran})
                    activation_scale = torch.tensor([.1, .3]) if activation_gran == 'per_row' else torch.tensor([.1])
                    layer.set_input_scaling_factor(activation_scale)
                    x = torch.ones(2, 2, 2, requires_grad=True)
                    out = layer(x)
                    ws = layer.weight_scaling_factor
                    expected_scale = activation_scale[:, None] * ws.reshape(1, -1) if activation_gran == 'per_row' else activation_scale * ws
                    torch.testing.assert_close(layer.bias_scaling_factor, expected_scale)
                    bias = (linear.bias.detach() / expected_scale).round().clamp(-128, 127) * expected_scale
                    expected = torch.nn.functional.linear(x, layer.quantized_weight(), None) + bias
                    torch.testing.assert_close(out, expected)
                    out.sum().backward()
                    torch.testing.assert_close(layer.bias.grad, torch.full((3,), 4.))
                    self.assertTrue(x.grad.isfinite().all())
