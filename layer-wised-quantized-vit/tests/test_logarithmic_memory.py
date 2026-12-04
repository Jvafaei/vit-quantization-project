import unittest
import torch
from vit_quantization.scale_learning import logarithmic_fake_quantize
from vit_quantization.quant_modules import SoftmaxOutputRequantizer, GeluOutputRequantWrapper
from vit_quantization.training import install_training_surrogates


class LogarithmicMemoryTests(unittest.TestCase):
    def test_forward_and_surrogate_gradients_match_bounded_negative_log(self):
        for signed in (False, True):
            x=torch.tensor([-2.,-0.0001,0.,0.0001,0.00625,0.03,0.3,1.],requires_grad=True)
            scale=torch.tensor([0.1],requires_grad=True)
            weight=torch.arange(1.,9.)
            normalized=x.detach()/scale.detach()
            magnitude=normalized.abs() if signed else normalized
            codes=2**(-torch.round(-torch.log2(magnitude.clamp_min(0))).clamp(0,15))
            derivative=torch.where((magnitude<=2**-15)|(magnitude>=1),codes,codes-magnitude)
            if signed:
                codes=codes*x.detach().sign()
                derivative=derivative*x.detach().sign()
            y=logarithmic_fake_quantize(x,scale,4,signed=signed)
            torch.testing.assert_close(y,codes*scale.detach(),rtol=0,atol=0)
            (y*weight).sum().backward()
            torch.testing.assert_close(scale.grad,(weight*derivative).sum().reshape(1))
            expected=weight*(x.detach()!=0) if signed else weight
            torch.testing.assert_close(x.grad,expected)

    def test_bitwidth_bounds_zero_and_above_scale(self):
        for bits in (3,4):
            qmax=2**bits-1
            x=torch.tensor([-1.,0.,2.0**(-qmax-3),0.25,1.,2.])
            y=logarithmic_fake_quantize(x,torch.tensor(1.),bits)
            torch.testing.assert_close(y,torch.tensor([2.**-qmax,2.**-qmax,2.**-qmax,0.25,1.,1.]),rtol=0,atol=0)

    def test_only_one_float_activation_saved_for_scale_backward(self):
        saved=[]
        x=torch.randn(2,3,5,5,requires_grad=True)
        scale=torch.tensor([0.1],requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t,lambda t:t):
            logarithmic_fake_quantize(x,scale,4).sum().backward()
        self.assertEqual(len(saved),1)
        self.assertEqual(saved[0].numel(),x.numel())

    def test_training_disables_full_diagnostics_and_reports_keep_shapes(self):
        # Wrapper hooks can record shapes without retaining activation tensors.
        softmax=SoftmaxOutputRequantizer(dict(enable='enable',quantization_scheme='logarithmic',softmax_output_bitwidth=4))
        gelu=GeluOutputRequantWrapper(torch.nn.Identity(),dict(enable='enable',quantization_scheme='signed-logarithmic'))
        model=torch.nn.Sequential(softmax,gelu)
        handles=install_training_surrogates(model)
        model(torch.rand(2,3,4,requires_grad=True)).sum().backward()
        self.assertFalse(softmax.retain_intermediates)
        self.assertFalse(gelu.retain_intermediates)
        self.assertEqual(softmax.softmax_output_integer.numel(),0)
        self.assertEqual(gelu.gelu_output_integer.numel(),0)
        self.assertFalse(hasattr(softmax,'softmax_output_log2'))
        self.assertFalse(hasattr(gelu,'gelu_output_log2'))
        for handle in handles:handle.remove()
