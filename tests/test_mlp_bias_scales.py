import unittest
import torch
import timm
from vit_quantization.quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights

class MlpBiasScaleTests(unittest.TestCase):
    def test_per_row_bias_dimensions_sources_and_bitwidths(self):
        config = build_vit_config('deit_tiny',
            layernorm_default_function='I_ViT_layernorm',
            second_layernorm_default_function='I_ViT_layernorm',
            softmax_default_function='I_ViT_softmax_unsigned', gelu_default_function='I_ViT_gelu',
            embedding_weight_scaling_granularity='per_row',
            mlp_fc1_weight_scaling_granularity='per_row',
            mlp_fc2_weight_scaling_granularity='per_row',
            second_layernorm_output_bitwidth=7, gelu_output_bitwidth=6,
            mlp_fc1_weight_bitwidth=5, mlp_fc2_weight_bitwidth=4)
        model = timm.create_model('deit_tiny_patch16_224', pretrained=False)
        initialize_vit_config_from_pretrained_weights(config, model)
        for block in range(12):
            for fc, count, bits, source in [('fc1', 768, 20, 'norm2.output_requant'),
                                             ('fc2', 192, 20, 'mlp.act.requant')]:
                entry = config[f'blocks.{block}.mlp.{fc}.bias']
                weights = config[f'blocks.{block}.mlp.{fc}.weight']
                self.assertEqual(len(entry['scaling_factor']), count)
                self.assertEqual(entry['bias_bitwidth'], bits)
                self.assertEqual(entry['source_activation_scale_param'], f'blocks.{block}.{source}')
                torch.testing.assert_close(torch.tensor(entry['scaling_factor']),
                    torch.tensor(weights['weight_scaling_factor']) * entry['activation_scaling_factor'])
