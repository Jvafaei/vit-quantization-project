import unittest
from unittest.mock import patch
import torch
from torch import nn
from vit_quantization.quant_modules import LayerNormOutputRequantWrapper, SoftmaxOutputRequantizer, GeluOutputRequantWrapper
from vit_quantization.scale_learning import current_scale
from vit_quantization.monitor_snapshot import capture_quantizer_values, _PackedSnapshot


class MonitorSnapshotTests(unittest.TestCase):
    def fixtures(self):
        norm=LayerNormOutputRequantWrapper(nn.Identity(),dict(quantization_scheme='shared-scale-power-of-two',
            scaling_mode='trainable',layernorm_output_bitwidth=4,exponent_bitwidth=4))
        norm(torch.arange(1.,13.).reshape(1,1,12))
        softmax=SoftmaxOutputRequantizer(dict(granularity='per_head',softmax_output_scaling_mode='trainable'))
        softmax(torch.rand(1,3,4,4))
        gelu=GeluOutputRequantWrapper(nn.Identity(),dict(scaling_mode='trainable'))
        gelu(torch.randn(1,4,12))
        modules=[(0,1,'blocks.0.norm1',norm)]
        activations=[('softmax',0,'blocks.0.softmax',softmax),('gelu',0,'blocks.0.gelu',gelu)]
        return norm,softmax,gelu,modules,activations

    def test_matches_live_scale_reads_with_one_transfer_and_no_item_calls(self):
        norm,softmax,gelu,modules,activations=self.fixtures()
        for theta in (2.5,3.5,0.,-1.,18.):
            with torch.no_grad():
                norm.channel_exponents[9].fill_(theta)
                norm.learned_scales['shared_scaling_factor'].value.mul_(1.01)
                softmax.learned_scales['softmax_output_scaling_factor'].value.mul_(1.01)
                gelu.learned_scales['scaling_factor'].value.mul_(1.01)
            expected_scale=current_scale(norm,'shared_scaling_factor').detach().item()
            expected_exponent=int(norm.channel_exponents[9].detach().round().clamp(0,15).item())
            expected_softmax=current_scale(softmax,'softmax_output_scaling_factor').detach().flatten().tolist()
            expected_gelu=current_scale(gelu).detach().flatten().tolist()
            with patch.object(_PackedSnapshot,'_transfer',wraps=_PackedSnapshot._transfer) as transfer, \
                 patch.object(torch.Tensor,'item',side_effect=AssertionError('individual scalar read')):
                values,exponents,thetas,activation_scales,sizes=capture_quantizer_values(modules,activations,9,False,None)
            self.assertEqual(transfer.call_count,1)
            self.assertEqual(values,[expected_scale])
            self.assertEqual(exponents,[expected_exponent])
            self.assertEqual(thetas,[theta])
            self.assertEqual(activation_scales,{'blocks.0.softmax':expected_softmax,'blocks.0.gelu':expected_gelu})
            self.assertEqual(sizes,{'blocks.0.softmax':3,'blocks.0.gelu':1})
        self.assertIsNone(norm.channel_exponents.grad)

    def test_uninitialized_frozen_and_buffer_fallback(self):
        norm,softmax,gelu,modules,activations=self.fixtures()
        with torch.no_grad():
            norm.shared_initialized.fill_(False)
            softmax.softmax_output_runtime_calibration_steps.zero_()
            gelu.learned_scales['scaling_factor'].initialized.fill_(False)
            gelu.scaling_factor.fill_(0.125)
        result=capture_quantizer_values(modules,activations,9,True,None)
        self.assertEqual(result[0],[None])
        self.assertEqual(result[1],[None])
        self.assertIsNone(result[3]['blocks.0.softmax'])
        self.assertEqual(result[3]['blocks.0.gelu'],[0.125])
        with self.assertRaisesRegex(RuntimeError,'has not initialized'):
            capture_quantizer_values(modules,activations,9,False,None)
        for module in (norm,softmax,gelu):
            for parameter in module.parameters():parameter.requires_grad_(False)
        with patch.object(_PackedSnapshot,'_transfer',wraps=_PackedSnapshot._transfer) as transfer:
            result=capture_quantizer_values(modules,activations,9,False,'block_02')
        self.assertEqual(transfer.call_count,0)
        self.assertEqual(result[0],[None])
        self.assertTrue(all(value is None for value in result[3].values()))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_one_transfer_matches_cpu(self):
        norm,softmax,gelu,modules,activations=self.fixtures()
        cpu=capture_quantizer_values(modules,activations,9,False,None)
        for module in (norm,softmax,gelu):module.cuda()
        with patch.object(_PackedSnapshot,'_transfer',wraps=_PackedSnapshot._transfer) as transfer:
            gpu=capture_quantizer_values(modules,activations,9,False,None)
        self.assertEqual(transfer.call_count,1)
        self.assertEqual(cpu,gpu)
