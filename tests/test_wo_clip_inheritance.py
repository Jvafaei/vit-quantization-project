import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import FirstLayerNormInputRequantWrapper, WoOutputRequantWrapper
from vit_quantization.quantization_config import build_vit_config

class WoRequantInheritanceTests(unittest.TestCase):
    def test_live_requant_scale_and_metadata(self):
        for gran in ('per_tensor', 'per_row'):
            source = FirstLayerNormInputRequantWrapper(nn.Identity(),
                {'layernorm_input_bitwidth': 16, 'granularity': gran, 'scaling_mode': 'trainable'})
            x = torch.tensor([[[1., -3., .6], [6., -2., .6]]], requires_grad=True)
            source(x)
            wo = WoOutputRequantWrapper(nn.Identity(), {'wo_output_bitwidth': 8}, source)
            out = wo(x)
            view = source._scale_view(source.scaling_factor, x)
            torch.testing.assert_close(out, (x / view).round().clamp(-32768, 32767) * view)
            with torch.no_grad():source.learned_scales['scaling_factor'].value.mul_(2)
            out = wo(x)
            view = source._scale_view(source.learned_scales['scaling_factor'].value, x)
            torch.testing.assert_close(out, (x / view).round().clamp(-32768, 32767) * view)
            self.assertEqual(wo.wo_output_bitwidth, 16)
            self.assertEqual(wo.granularity, gran)
            out.sum().backward()
            self.assertTrue(x.grad.isfinite().all())

    def test_config_uses_first_requant_bits_and_granularity(self):
        config = build_vit_config('deit_tiny', layernorm_input_bitwidth=16,
            layernorm_input_scaling_granularity='per_row', layernorm_default_function='I_ViT_layernorm',
            second_layernorm_default_function='I_ViT_layernorm', softmax_default_function='I_ViT_softmax_unsigned',
            gelu_default_function='I_ViT_gelu')
        entry = config['blocks.0.attn.proj.requant']
        self.assertEqual(entry['wo_output_bitwidth'], 16)
        self.assertEqual(entry['granularity'], 'per_row')
        self.assertEqual(entry['scaling_factor'], 'from_first_layernorm_input_requant')
