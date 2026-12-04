import unittest
import torch
from torch import nn
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.quant_modules import ViTQuantWeightWrapper, ViTQuantQKVWeightWrapper
from vit_quantization.cli import _build_parser, _args_to_config_kwargs, _quantization_parameter_rows


class SharedScaleBiasRangeTests(unittest.TestCase):
    def config(self, **kwargs):
        return build_vit_config('deit_tiny',layernorm_default_function='original',
            second_layernorm_default_function='original',softmax_default_function='original',
            gelu_default_function='original',layernorm_output_bitwidth=4,
            second_layernorm_output_bitwidth=4,wq_weight_bitwidth=4,wk_weight_bitwidth=4,
            wv_weight_bitwidth=4,mlp_fc1_weight_bitwidth=4,output_fc_weight_bitwidth=4,**kwargs)

    def test_only_dependent_bias_ranges_expand(self):
        base=self.config()
        config=self.config(layernorm_output_quantization_scheme='shared-scale-power-of-two',
            second_layernorm_output_quantization_scheme='shared-scale-power-of-two',
            output_layernorm_output_quantization_scheme='shared-scale-power-of-two')
        for name in ['blocks.0.attn.q.bias','blocks.0.attn.k.bias','blocks.0.attn.v.bias','blocks.0.mlp.fc1.bias','head.bias']:
            self.assertEqual(config[name]['bias_bitwidth'],base[name]['bias_bitwidth']+15)
            self.assertEqual(config[name]['activation_exponent_headroom'],15)
        for name in ['blocks.0.attn.proj.bias','blocks.0.mlp.fc2.bias']:
            self.assertEqual(config[name]['bias_bitwidth'],base[name]['bias_bitwidth'])

    def test_fc1_and_qkv_bias_clipping_regression(self):
        for shared in (False,True):
            config=self.config(layernorm_output_quantization_scheme='shared-scale-power-of-two' if shared else 'uniform',
                second_layernorm_output_quantization_scheme='shared-scale-power-of-two' if shared else 'uniform')
            linear=nn.Linear(192,768)
            with torch.no_grad():linear.bias.fill_(1.)
            wrapper=ViTQuantWeightWrapper(linear,config['blocks.0.mlp.fc1.weight'],config['blocks.0.mlp.fc1.bias'])
            wrapper.set_input_scaling_factor(torch.tensor(1e-6))
            reconstructed=wrapper.quantized_bias()
            if shared:torch.testing.assert_close(reconstructed,linear.bias,atol=1e-6,rtol=0)
            else:self.assertLess(reconstructed.max().item(),0.1)
            qkv=nn.Linear(192,576)
            with torch.no_grad():qkv.bias.fill_(1.)
            wrapper=ViTQuantQKVWeightWrapper(qkv,*[config['blocks.0.attn.'+p+'.weight'] for p in ('q','k','v')],
                *[config['blocks.0.attn.'+p+'.bias'] for p in ('q','k','v')])
            wrapper.set_input_scaling_factor(torch.tensor(1e-6))
            reconstructed=wrapper.quantized_bias()
            if shared:torch.testing.assert_close(reconstructed,qkv.bias,atol=1e-6,rtol=0)
            else:self.assertLess(reconstructed.max().item(),0.1)

    def test_parameter_report_matches_model_config(self):
        argv=['--model-name','deit_tiny','--first-layernorm-default-function','original',
              '--second-layernorm-default-function','original','--softmax-default-function','original',
              '--gelu-default-function','original']
        for prefix in ('first','second','output'):
            argv += ['--'+prefix+'-layernorm-output-quantization-scheme','shared-scale-power-of-two',
                     '--'+prefix+'-layernorm-output-exponent-bitwidth','3']
        args=_build_parser().parse_args(argv)
        config=build_vit_config(**_args_to_config_kwargs(args))
        rows=_quantization_parameter_rows(args)
        for target,key in [('wq_bias','blocks.0.attn.q.bias'),('wk_bias','blocks.0.attn.k.bias'),
                           ('wv_bias','blocks.0.attn.v.bias'),('mlp_fc1_bias','blocks.0.mlp.fc1.bias'),('output_fc_bias','head.bias')]:
            value=next(r[2] for r in rows if r[0]==target and r[1]=='bias_bitwidth')
            self.assertEqual(value,config[key]['bias_bitwidth'])
