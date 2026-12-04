import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import LayerNormInputRequantWrapper, I_ViT_layernorm
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class FirstLayerNormGranularityTests(unittest.TestCase):
    def test_scales_broadcast_and_learning(self):
        x = torch.tensor([[[1., 3., 2.], [6., 2., 4.]],
                          [[2., 1., 1.], [3., 1., 2.]]])
        for gran, ranges in [('per_tensor', [6.]), ('per_column', [6., 3., 4.]), ('per_row', [3., 6.])]:
            for mode in ['calibration', 'trainable']:
                with self.subTest(granularity=gran, mode=mode):
                    layer = LayerNormInputRequantWrapper(nn.Identity(),
                        {'granularity': gran, 'scaling_mode': mode, 'layernorm_input_bitwidth': 3})
                    parameter = layer.learned_scales['scaling_factor'].value if mode == 'trainable' else None
                    optimizer = torch.optim.SGD(layer.parameters(), lr=.001) if parameter is not None else None
                    value = x.clone().requires_grad_()
                    output = layer(value)
                    scale = torch.tensor(ranges)/3
                    torch.testing.assert_close(layer.scaling_factor, scale)
                    view = scale.view(1, -1, 1) if gran == 'per_row' else scale
                    torch.testing.assert_close(output, (x/view).round().clamp(-4, 3)*view)
                    output.sum().backward()
                    if optimizer:
                        self.assertIsNotNone(parameter.grad)
                        optimizer.step()
                        saved = parameter.detach().clone()
                        layer(x[:1]*10)
                        torch.testing.assert_close(parameter, saved)
                        self.assertIs(parameter, layer.learned_scales['scaling_factor'].value)
                    else:
                        layer(x[:1]*2)
                        torch.testing.assert_close(layer.scaling_factor, scale*2)

    def test_ivit_channel_alignment(self):
        layer = I_ViT_layernorm(nn.LayerNorm(2))
        layer.set_input_scaling_factor(torch.tensor([[[.1, .2]]]))
        layer(torch.tensor([[[.2, .4]]]))
        torch.testing.assert_close(layer.x_int, torch.tensor([[[2., 4.]]]))

    def test_full_model_forward_backward_all_granularities(self):
        for gran in ['per_tensor', 'per_column']:
            with self.subTest(granularity=gran):
                c = build_vit_config('deit_tiny', layernorm_default_function='I_ViT_layernorm',
                    second_layernorm_default_function='I_ViT_layernorm',
                    softmax_default_function='I_ViT_softmax_unsigned', gelu_default_function='I_ViT_gelu',
                    embedding_projection_output_scaling_granularity=gran, embedding_projection_output_scaling_mode='trainable')
                m = apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224', pretrained=False), c)
                handles = install_training_surrogates(m)
                output = m(torch.randn(1, 3, 224, 224))
                self.assertTrue(torch.isfinite(output).all())
                output.sum().backward()
                for handle in handles: handle.remove()
