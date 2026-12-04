import unittest
import torch
import timm
from torch import nn
from vit_quantization.quant_modules import MlpFc1OutputRequantWrapper, I_ViT_gelu
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.training import install_training_surrogates

class Fc1OutputPerColumnTests(unittest.TestCase):
    def test_channel_scales_initialization_and_learning(self):
        x=torch.tensor([[[1.,6.,2.],[3.,2.,8.]]]) * .01
        for mode in ['calibration','trainable']:
            layer=MlpFc1OutputRequantWrapper(nn.Identity(),{'granularity':'per_column',
                'scaling_mode':mode,'mlp_fc1_output_bitwidth':3})
            parameter=layer.learned_scales['scaling_factor'].value if mode=='trainable' else None
            optimizer=torch.optim.SGD(layer.parameters(),lr=.001) if parameter is not None else None
            value=x.clone().requires_grad_()
            result=layer(value)
            scales=torch.tensor([1.,2.,8/3]) * .01
            torch.testing.assert_close(layer.scaling_factor,scales)
            torch.testing.assert_close(result,(x/scales).round().clamp(-4,3)*scales)
            result.sum().backward()
            if optimizer:
                self.assertEqual(parameter.grad.shape,(3,))
                optimizer.step()
                saved=parameter.detach().clone()
                layer(x.repeat(2,1,1)*10)
                torch.testing.assert_close(parameter,saved)
            else:
                layer(x.repeat(2,1,1)*2)
                torch.testing.assert_close(layer.scaling_factor,scales*2)
            gelu=I_ViT_gelu(input_scale_source=layer)
            output=gelu(layer(x))
            torch.testing.assert_close(gelu.s_in,layer.scaling_factor)
            torch.testing.assert_close(gelu.s_out,layer.scaling_factor/128)
            self.assertTrue(torch.isfinite(output).all())

    def test_full_model_forward_backward(self):
        config=build_vit_config('deit_tiny',layernorm_default_function='I_ViT_layernorm',
            second_layernorm_default_function='I_ViT_layernorm',softmax_default_function='I_ViT_softmax_unsigned',
            gelu_default_function='I_ViT_gelu',mlp_fc1_output_scaling_granularity='per_column',
            mlp_fc1_output_scaling_mode='trainable')
        model=apply_quantization_wrappers(timm.create_model('deit_tiny_patch16_224',pretrained=False),config)
        handles=install_training_surrogates(model)
        output=model(torch.randn(1,3,224,224))
        self.assertTrue(torch.isfinite(output).all())
        output.sum().backward()
        for module in model.modules():
            if isinstance(module,MlpFc1OutputRequantWrapper):
                p=module.learned_scales['scaling_factor'].value
                self.assertEqual(p.shape,(768,))
                self.assertIsNotNone(p.grad)
        for h in handles:h.remove()
