import unittest
import torch
from torch import nn
from vit_quantization.training import _build_training_optimizer
from vit_quantization.quant_modules import LayerNormOutputRequantWrapper


class ThetaLearningRateTests(unittest.TestCase):
    def test_theta_gets_1000x_and_common_scale_uses_base_rate_and_optimizer_keeps_first_batch_parameters(self):
        model=nn.Sequential(nn.Linear(3,3),LayerNormOutputRequantWrapper(nn.Identity(),dict(
            quantization_scheme='shared-scale-power-of-two',scaling_mode='trainable')))
        layer=model[1]
        optimizer=_build_training_optimizer(model,5e-7)
        groups={group['name']:group for group in optimizer.param_groups}
        self.assertAlmostEqual(groups['model']['lr'],5e-7)
        self.assertAlmostEqual(groups['channel_exponents']['lr'],5e-4)
        self.assertEqual([id(p) for p in groups['channel_exponents']['params']],[id(layer.channel_exponents)])
        common=layer.learned_scales['shared_scaling_factor'].value
        self.assertIn(id(common),[id(p) for p in groups['layernorm_shared_scales']['params']])
        self.assertEqual(groups['layernorm_shared_scales']['lr'],5e-7)
        ids=[id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in model.parameters() if p.requires_grad})
        layer(torch.ones(1,2,3))
        for group in optimizer.param_groups:
            for p in group['params']:p.grad=torch.ones_like(p)
        old_theta=layer.channel_exponents.detach().clone()
        old_common=common.detach().clone()
        optimizer.step()
        torch.testing.assert_close(old_theta-layer.channel_exponents,torch.full_like(old_theta,5e-4),atol=1e-7,rtol=0)
        torch.testing.assert_close(old_common-common,torch.full_like(old_common,5e-7),atol=1e-8,rtol=0)

    def test_uniform_model_uses_base_rate_only(self):
        optimizer=_build_training_optimizer(nn.Linear(2,2),5e-7)
        self.assertEqual(len(optimizer.param_groups),1)
        self.assertEqual(optimizer.param_groups[0]['lr'],5e-7)

    def test_configurable_multiplier_and_null_default(self):
        model = nn.Sequential(LayerNormOutputRequantWrapper(nn.Identity(), dict(
            quantization_scheme='shared-scale-power-of-two', scaling_mode='trainable')))
        for multiplier, expected in ((2.0, 1e-6), (1.0, 5e-7), (None, 5e-4)):
            optimizer = _build_training_optimizer(model, 5e-7, multiplier)
            groups = {group['name']: group for group in optimizer.param_groups}
            self.assertAlmostEqual(groups['channel_exponents']['lr'], expected)
            self.assertEqual(groups['layernorm_shared_scales']['lr'], 5e-7)
        for invalid in (0, -1, float('nan'), float('inf'), True, '1000'):
            with self.assertRaises(ValueError):
                _build_training_optimizer(model, 5e-7, invalid)

    def test_scaling_factor_multiplier_is_independent_and_null_defaults_to_one(self):
        from vit_quantization.quant_modules import SoftmaxOutputRequantizer, GeluOutputRequantWrapper
        from vit_quantization.scale_learning import LearnedScale
        model = nn.Sequential(nn.Linear(3,3), LayerNormOutputRequantWrapper(nn.Identity(),dict(
            quantization_scheme='shared-scale-power-of-two',scaling_mode='trainable')),
            GeluOutputRequantWrapper(nn.Identity(),dict(scaling_mode='trainable')),
            SoftmaxOutputRequantizer(dict(softmax_output_scaling_mode='trainable')))
        for multiplier, expected in ((20.,1e-5),(None,5e-7)):
            optimizer = _build_training_optimizer(model,5e-7,2.,multiplier)
            groups = {group['name']: group for group in optimizer.param_groups}
            self.assertAlmostEqual(groups['quantization_scales']['lr'],expected)
            self.assertAlmostEqual(groups['layernorm_shared_scales']['lr'],expected)
            self.assertAlmostEqual(groups['channel_exponents']['lr'],1e-6)
            self.assertEqual(groups['model']['lr'],5e-7)
            scale_ids = {id(module.value) for module in model.modules() if isinstance(module,LearnedScale)}
            grouped_ids = {id(p) for name in ('quantization_scales','layernorm_shared_scales') for p in groups[name]['params']}
            self.assertEqual(scale_ids,grouped_ids)
            all_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
            self.assertEqual(len(all_ids),len(set(all_ids)))
            self.assertEqual(set(all_ids),{id(p) for p in model.parameters() if p.requires_grad})
        for invalid in (0,-1,float('nan'),float('inf'),True,'10'):
            with self.assertRaises(ValueError):
                _build_training_optimizer(model,5e-7,scaling_factor_learning_rate_multiplier=invalid)
