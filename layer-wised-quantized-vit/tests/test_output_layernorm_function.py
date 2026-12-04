import unittest

import torch

from vit_quantization.quant_modules import (
    I_ViT_layernorm,
    LayerNormInputRequantWrapper,
    LayerNormOutputRequantWrapper,
    ClassificationHeadQuantWrapper,
    ViTQuantWeightWrapper,
    apply_vit_classification_head_quantization,
    apply_vit_layernorm_function_selection,
    apply_vit_layernorm_output_requantization,
    apply_vit_weight_quantization,
)
from vit_quantization.quantization_config import build_vit_config


class OutputLayerNormFunctionTests(unittest.TestCase):
    def test_config_selects_output_layernorm_function(self):
        config = build_vit_config(
            "deit_tiny",
            layernorm_default_function="original",
            second_layernorm_default_function="original",
            softmax_default_function="original",
            gelu_default_function="original",
            output_layernorm_function="I_ViT_layernorm",
            output_layernorm_input_bitwidth=16,
        )
        self.assertEqual(
            config["norm"]["layernorm_function"], "I_ViT_layernorm"
        )
        self.assertEqual(
            config["norm.input_requant"]["layernorm_input_bitwidth"], 16
        )
        self.assertEqual(config["norm.input_requant"]["granularity"], "per_tensor")
        self.assertIn("head.weight", config)
        self.assertIn("head.bias", config)
        self.assertNotIn("head.output_requant", config)

    def test_output_layernorm_uses_selected_function(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(4)

        model = Model()
        apply_vit_layernorm_function_selection(
            model,
            {"norm": {"layernorm_function": "I_ViT_layernorm"}},
        )
        self.assertIsInstance(model.norm, I_ViT_layernorm)

    def test_layernorm_input_wrapper_supports_per_channel_scaling(self):
        wrapper = LayerNormInputRequantWrapper(
            torch.nn.LayerNorm(4),
            {
                "enable": "enable",
                "layernorm_input_bitwidth": 8,
                "granularity": "per_channel",
                "scaling_mode": "calibration",
            },
        )
        output = wrapper(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        self.assertEqual(tuple(output.shape), (1, 4))
        self.assertEqual(tuple(wrapper.scaling_factor.shape), (4,))

    def test_classifier_quantizes_weights_and_bias_without_logits_requant(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(4)
                self.head = torch.nn.Linear(4, 3)

            def forward(self, x):
                return self.head(self.norm(x))

        model = Model()
        output_requant = {
            "enable": "enable",
            "layernorm_output_bitwidth": 16,
            "granularity": "per_tensor",
            "scaling_mode": "calibration",
        }
        bit_config = {
            "norm.output_requant": output_requant,
            "head.weight": {
                "enable": "enable",
                "weight_bitwidth": 8,
                "weight_scaling_granularity": "per_row",
                "weight_scaling_mode": "calibration",
            },
            "head.bias": {
                "enable": "enable",
                "bias_bitwidth": 16,
                "granularity": "per_row",
                "scaling_factor": [0.01, 0.01, 0.01],
            },
        }
        model = apply_vit_layernorm_output_requantization(model, bit_config)
        model = apply_vit_weight_quantization(model, bit_config)
        model = apply_vit_classification_head_quantization(model, bit_config)
        self.assertIsInstance(model.norm, LayerNormOutputRequantWrapper)
        self.assertIsInstance(model.head, ClassificationHeadQuantWrapper)
        self.assertIsInstance(model.head.classifier, ViTQuantWeightWrapper)
        self.assertFalse(hasattr(model.head, "output_requantizer"))
        output = model(torch.randn(2, 4))
        self.assertEqual(tuple(output.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
