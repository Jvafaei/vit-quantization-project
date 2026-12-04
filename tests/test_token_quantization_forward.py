import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import _sync_token_scales_from_embedding_projection_output
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class TokenQuantizationForwardTests(unittest.TestCase):
    def test_missing_projection_reports_unavailable(self):
        self.assertIs(_sync_token_scales_from_embedding_projection_output(nn.Module()), False)

    def test_full_forward_executes_both_token_quantizers(self):
        torch.set_num_threads(2)
        for gran in ('per_tensor', 'per_column'):
            with self.subTest(granularity=gran):
                config = build_vit_config('deit_tiny',
                    layernorm_default_function='I_ViT_layernorm', second_layernorm_default_function='I_ViT_layernorm',
                    softmax_default_function='I_ViT_softmax_unsigned', gelu_default_function='I_ViT_gelu',
                    embedding_projection_output_scaling_granularity=gran)
                config['patch_embed.proj.output_requant']['output_bitwidth'] = 3
                config['cls_token']['cls_token_bitwidth'] = 3
                config['pos_embed']['pos_embed_bitwidth'] = 4
                model = timm.create_model('deit_tiny_patch16_224', pretrained=False)
                with torch.no_grad():
                    model.cls_token.fill_(5.)
                    model.pos_embed.fill_(-5.)
                model = apply_quantization_wrappers(model, config)
                handles = install_training_surrogates(model)
                out = model(torch.randn(1, 3, 224, 224))
                self.assertTrue(out.isfinite().all())
                self.assertIs(_sync_token_scales_from_embedding_projection_output(model), True)
                for quantizer, parameter, scale_name, integer_name, lower, upper in [
                    (model.cls_token_quantizer, model.cls_token, 'cls_token_scaling_factor', 'cls_token_integer', -4, 3),
                    (model.pos_embed_quantizer, model.pos_embed, 'pos_embed_scaling_factor', 'pos_embed_integer', -8, 7)]:
                    scale = getattr(quantizer, scale_name)
                    integer = getattr(quantizer, integer_name)
                    torch.testing.assert_close(scale.reshape(-1), model.patch_embed.proj.scaling_factor.reshape(-1))
                    self.assertEqual(tuple(integer.shape), tuple(parameter.shape))
                    expected = (parameter.detach() / scale.reshape(1, 1, -1)).round().clamp(lower, upper)
                    torch.testing.assert_close(integer, expected)
                self.assertTrue((model.cls_token_quantizer.cls_token_integer == 3).all())
                out.sum().backward()
                self.assertIsNotNone(model.cls_token.grad)
                self.assertIsNotNone(model.pos_embed.grad)
                self.assertTrue(model.cls_token.grad.isfinite().all())
                self.assertTrue(model.pos_embed.grad.isfinite().all())
                for h in handles:
                    h.remove()
