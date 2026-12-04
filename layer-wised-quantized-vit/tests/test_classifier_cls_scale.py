import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import ClassificationHeadQuantWrapper, ViTQuantWeightWrapper
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class ClassifierClsScaleTests(unittest.TestCase):
    def test_cls_scale_used_instead_of_larger_patch_scale(self):
        for gran in ('per_tensor', 'per_row'):
            for weight_gran in ('per_tensor', 'per_row'):
                with self.subTest(granularity=gran, weight_granularity=weight_gran):
                    norm = nn.Module()
                    norm.granularity = gran
                    norm.register_buffer('scaling_factor', torch.tensor([.1, .9, .3]) if gran == 'per_row' else torch.tensor([.1]))
                    linear = nn.Linear(2, 2)
                    with torch.no_grad():
                        linear.weight.copy_(torch.tensor([[1., 1.], [2., 2.]]))
                        linear.bias.copy_(torch.tensor([.2, .4]))
                    classifier = ViTQuantWeightWrapper(linear,
                        {'weight_bitwidth': 3, 'weight_scaling_granularity': weight_gran},
                        {'bias_bitwidth': 8, 'source_activation_scale_param': 'norm.output_requant'})
                    head = ClassificationHeadQuantWrapper(classifier, norm)
                    x = torch.ones(2, 2, requires_grad=True)
                    out = head(x)
                    expected_scale = classifier.weight_scaling_factor * .1
                    torch.testing.assert_close(classifier.input_scaling_factor, torch.tensor([.1]))
                    torch.testing.assert_close(classifier.bias_scaling_factor, expected_scale)
                    bias = (linear.bias.detach() / expected_scale).round().clamp(-128, 127) * expected_scale
                    expected = torch.nn.functional.linear(x, classifier.quantized_weight(), bias)
                    torch.testing.assert_close(out, expected)
                    out.sum().backward()
                    torch.testing.assert_close(classifier.bias.grad, torch.tensor([2., 2.]))
                    self.assertTrue(x.grad.isfinite().all())
                    if gran == 'per_row':
                        norm.scaling_factor = torch.tensor([.2, 1., .4])
                        head(x.detach())
                        torch.testing.assert_close(classifier.bias_scaling_factor, classifier.weight_scaling_factor * .2)

    def test_full_deit_forward_backward(self):
        torch.set_num_threads(2)
        config = build_vit_config('deit_tiny',
            layernorm_default_function='I_ViT_layernorm', second_layernorm_default_function='I_ViT_layernorm',
            softmax_default_function='I_ViT_softmax_unsigned', gelu_default_function='I_ViT_gelu',
            output_layernorm_output_scaling_granularity='per_row', output_fc_weight_scaling_granularity='per_row')
        model = apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224', pretrained=False), config)
        handles = install_training_surrogates(model)
        y = model(torch.randn(1, 3, 224, 224))
        self.assertTrue(y.isfinite().all())
        classifier = model.head.classifier
        scale = model.norm.scaling_factor.reshape(-1)[:1]
        self.assertEqual(model.norm.scaling_factor.numel(), 197)
        self.assertEqual(classifier.input_scaling_factor.numel(), 1)
        torch.testing.assert_close(classifier.input_scaling_factor, scale)
        torch.testing.assert_close(classifier.bias_scaling_factor, scale * classifier.weight_scaling_factor)
        y.sum().backward()
        self.assertTrue(classifier.bias.grad.isfinite().all())
        for h in handles:
            h.remove()
