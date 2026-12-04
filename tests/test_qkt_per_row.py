import unittest
import torch
from torch import nn
from vit_quantization.quant_modules import QKtRequantizer, I_ViT_softmax_unsigned, AttentionQuantizationWrapper
from timm.models.vision_transformer import Attention
from vit_quantization.cli import _build_parser

class QktPerRowTests(unittest.TestCase):
    def test_row_ranges_and_gradients(self):
        x=torch.tensor([[[[1.,2.,3.],[4.,5.,6.]],[[2.,4.,6.],[8.,10.,12.]]]])
        for mode in ['calibration','trainable']:
            layer=QKtRequantizer({'granularity':'per_row_per_tensor','scaling_mode':mode,'qkt_bitwidth':3})
            value=x.clone().requires_grad_()
            output=layer(value)
            scale=torch.tensor([2.,4.])
            torch.testing.assert_close(layer.scaling_factor,scale)
            view=scale.view(1,1,2,1)
            torch.testing.assert_close(output,(x/view).round().clamp(-4,3)*view)
            output.sum().backward()
            if mode=='trainable':
                self.assertEqual(layer.learned_scales['scaling_factor'].value.grad.shape,(2,))
            softmax=I_ViT_softmax_unsigned()
            softmax.set_input_scaling_factor(layer._scale_view(scale,x))
            torch.testing.assert_close(softmax._scale_view(x),view)
            result=softmax(output)
            self.assertTrue(torch.isfinite(result).all())

    def test_attention_passes_row_scale_to_softmax(self):
        layer=AttentionQuantizationWrapper(Attention(12,num_heads=3),
            qkt_requant_config={'granularity':'per_row_per_tensor','scaling_mode':'trainable'},
            softmax_config={'softmax_function':'I_ViT_softmax_unsigned'})
        output=layer(torch.randn(2,5,12))
        self.assertEqual(output.shape,(2,5,12))
        candidate=layer.softmax_function.softmax_candidate
        self.assertEqual(candidate.input_scaling_factor.shape,(1,1,5,1))
        torch.testing.assert_close(candidate.input_scaling_factor.flatten(),layer.qkt_requantizer.scaling_factor)

    def test_options(self):
        action=next(a for a in _build_parser()._actions if a.dest=='qkt_scaling_granularity')
        self.assertEqual(tuple(action.choices),('per_tensor','per_head','per_row_per_tensor','per_row_per_head'))
        with self.assertRaises(ValueError):QKtRequantizer({'granularity':'per_channel'})

    def test_per_row_per_head_values_learning_and_softmax(self):
        x=torch.tensor([[[[1.,2.,3.],[4.,5.,6.]],[[2.,4.,6.],[8.,10.,12.]]]])
        for mode in ['calibration','trainable']:
            layer=QKtRequantizer({'granularity':'per_row_per_head','scaling_mode':mode,'qkt_bitwidth':3})
            value=x.clone().requires_grad_()
            parameter=layer.learned_scales['scaling_factor'].value if mode=='trainable' else None
            optimizer=torch.optim.SGD(layer.parameters(),lr=.001) if parameter is not None else None
            output=layer(value)
            scales=torch.tensor([[1.,2.],[2.,4.]])
            torch.testing.assert_close(layer.scaling_factor,scales)
            view=scales.view(1,2,2,1)
            torch.testing.assert_close(output,(x/view).round().clamp(-4,3)*view)
            softmax=I_ViT_softmax_unsigned()
            softmax.set_input_scaling_factor(layer._scale_view(scales,x))
            torch.testing.assert_close(softmax._scale_view(x),view)
            self.assertTrue(torch.isfinite(softmax(output)).all())
            output.sum().backward()
            if optimizer:
                self.assertIs(parameter,layer.learned_scales['scaling_factor'].value)
                self.assertEqual(parameter.grad.shape,(2,2))
                optimizer.step()
                saved=parameter.detach().clone()
                layer(x.detach().repeat(2,1,1,1)*10)
                torch.testing.assert_close(parameter,saved)
            else:
                layer(x.repeat(2,1,1,1)*2)
                torch.testing.assert_close(layer.scaling_factor,scales*2)
