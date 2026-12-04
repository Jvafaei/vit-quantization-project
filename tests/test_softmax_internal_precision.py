"""Internal softmax precision must not follow the optional requantizer."""
import unittest
import torch
from vit_quantization.quant_modules import SoftmaxFunctionSelector, SoftmaxOutputRequantizer


class SoftmaxInternalPrecisionTests(unittest.TestCase):
    def test_internal_precision_is_fixed_and_outputs_ignore_external_bits(self):
        x = torch.linspace(-3, 0, 197).reshape(1, 1, 1, 197)
        for name in ('I_ViT_softmax', 'I_ViT_softmax_unsigned'):
            outputs = []
            for bits in (5, 8, 16):
                config = {'softmax_output_bitwidth': bits, 'enable': 'disable'}
                selector = SoftmaxFunctionSelector({'softmax_function': name}, config)
                self.assertEqual(selector.softmax_candidate.output_bit, 16)
                selector.set_input_scaling_factor(0.1)
                outputs.append(selector(x))
                self.assertTrue(torch.isfinite(outputs[-1]).all())
                self.assertGreater(torch.count_nonzero(outputs[-1]).item(), 0)
            for output in outputs[1:]:
                torch.testing.assert_close(output, outputs[0], rtol=0, atol=0)

    def test_optional_requantizer_retains_configured_precision(self):
        for bits in (5, 8):
            layer = SoftmaxOutputRequantizer({'softmax_output_bitwidth': bits,
                                            'enable': 'enable'})
            self.assertEqual(layer.softmax_output_bitwidth, bits)
            layer(torch.tensor([0.0, 0.1, 0.5, 1.0]))
            self.assertGreaterEqual(layer.softmax_output_integer.min().item(), 0)
            self.assertLessEqual(layer.softmax_output_integer.max().item(), 2**bits - 1)


if __name__ == '__main__':
    unittest.main()
