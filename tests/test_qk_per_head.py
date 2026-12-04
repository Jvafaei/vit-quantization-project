import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import QKVRequantWrapper
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class QkPerHeadTests(unittest.TestCase):
    def test_distinct_q_k_head_scales_and_gradients(self):
        for mode in ['calibration', 'trainable']:
            config = {'qkv_scaling_granularity': 'per_head', 'qkv_scaling_mode': mode,
                      'qkv_bitwidth': 3}
            layer = QKVRequantWrapper(nn.Identity(), dict(config, qkv_scaling_granularity="per_head"), dict(config, qkv_scaling_granularity="per_head"),
                {'qkv_scaling_granularity': 'per_tensor'}, num_heads=2)
            x = torch.tensor([[[1., 2., 3., 6., 2., 4., 12., 6., 1., 1., 1., 1.]]], requires_grad=True)
            out = layer(x)
            torch.testing.assert_close(layer.q_scaling_factor, torch.tensor([2/3, 2.]))
            torch.testing.assert_close(layer.k_scaling_factor, torch.tensor([4/3, 4.]))
            for offset, scale in [(0, torch.tensor([2/3, 2/3, 2., 2.])),
                                  (4, torch.tensor([4/3, 4/3, 4., 4.]))]:
                value=x[..., offset:offset+4]
                torch.testing.assert_close(out[..., offset:offset+4], (value/scale).round().clamp(-4,3)*scale)
            out.sum().backward()
            if mode == 'trainable':
                for prefix in ['q', 'k']:
                    parameter=layer.learned_scales[prefix+'_scaling_factor'].value
                    self.assertEqual(parameter.grad.shape, (2,))
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                initial=layer.q_scaling_factor.clone()
                layer(x.detach()*10)
                torch.testing.assert_close(layer.q_scaling_factor, initial)

    def test_full_model_independent_settings(self):
        for mode in ['independent']:
            config=build_vit_config('deit_tiny', layernorm_default_function='I_ViT_layernorm',
                second_layernorm_default_function='I_ViT_layernorm',
                softmax_default_function='I_ViT_softmax_unsigned',gelu_default_function='I_ViT_gelu',
                q_scaling_granularity='per_head', k_scaling_granularity='per_head',
                q_scaling_mode='trainable', k_scaling_mode='trainable')
            model=apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224',pretrained=False),config)
            handles=install_training_surrogates(model)
            y=model(torch.randn(1,3,224,224))
            self.assertTrue(torch.isfinite(y).all())
            y.sum().backward()
            for module in model.modules():
                if isinstance(module,QKVRequantWrapper):
                    self.assertEqual(module.q_scaling_factor.numel(),3)
                    self.assertEqual(module.k_scaling_factor.numel(),3)
            for handle in handles:handle.remove()

    def test_q_k_v_settings_are_always_independent(self):
        config=build_vit_config('deit_tiny',layernorm_default_function='I_ViT_layernorm',
            second_layernorm_default_function='I_ViT_layernorm',
            softmax_default_function='I_ViT_softmax_unsigned',gelu_default_function='I_ViT_gelu',
            q_bitwidth=3,k_bitwidth=4,v_bitwidth=5,q_scaling_granularity='per_head',
            k_scaling_granularity='per_tensor',v_scaling_granularity='per_column')
        for name,bits,gran in [('q',3,'per_head'),('k',4,'per_tensor'),('v',5,'per_column')]:
            entry=config[f'blocks.0.attn.{name}.requant']
            self.assertEqual(entry['qkv_bitwidth'],bits)
            self.assertEqual(entry['qkv_scaling_granularity'],gran)
        from vit_quantization.cli import _build_parser
        self.assertFalse(any('--qkv-requantization-mode' in a.option_strings for a in _build_parser()._actions))
