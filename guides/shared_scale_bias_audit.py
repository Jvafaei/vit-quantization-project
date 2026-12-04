"""Local regression audit using cached DeiT-Tiny weights, not dataset accuracy."""
import json
import tempfile
from pathlib import Path
import sys
import torch
import timm
from vit_quantization.training_configuration import load_training_configuration
from vit_quantization.cli import _build_parser, _args_to_config_kwargs
from vit_quantization.quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights
from vit_quantization.model_loading import apply_quantization_wrappers
from vit_quantization.quant_modules import ViTQuantQKVWeightWrapper, ViTQuantWeightWrapper
from vit_quantization.training import install_training_surrogates


def audit(configuration, weights):
    torch.set_num_threads(2)
    torch.manual_seed(1)
    source=json.loads(Path(configuration).read_text())
    source['model']['model-name']='deit_tiny'
    source['runtime']['num_workers']=0
    state=torch.load(weights,map_location='cpu',weights_only=True)
    state=state.get('model',state)
    x=torch.randn(2,3,224,224)
    results=[]
    with tempfile.TemporaryDirectory() as temporary:
        for corrected in (False, True):
            source['runtime']['output_directory']=temporary
            p=Path(temporary)/'config';p.write_text(json.dumps(source))
            args=_build_parser().parse_args(load_training_configuration(p)['argv'])
            config=build_vit_config(**_args_to_config_kwargs(args))
            if not corrected:
                for entry in config.values():
                    if isinstance(entry,dict) and 'base_bias_bitwidth' in entry:
                        entry['bias_bitwidth']=entry['base_bias_bitwidth']
            model=timm.create_model('deit_tiny_patch16_224',pretrained=False)
            model.load_state_dict(state)
            config=initialize_vit_config_from_pretrained_weights(config,model)
            model=apply_quantization_wrappers(model,config)
            install_training_surrogates(model)
            with torch.no_grad():model(x)
            clipped=total=0
            for name,module in model.named_modules():
                if isinstance(module,ViTQuantQKVWeightWrapper) and module.bias is not None:
                    for prefix,bias in zip(('q','k','v'),module.bias.chunk(3)):
                        cfg=getattr(module,prefix+'_bias_config')
                        scale=getattr(module,prefix+'_bias_scaling_factor')
                        limit=2**(cfg['bias_bitwidth']-1)-1
                        clipped+=int((bias.abs()>limit*scale).sum())
                        total+=bias.numel()
                elif isinstance(module,ViTQuantWeightWrapper) and '.mlp.fc1' in name and module.bias is not None:
                    limit=2**(module.bias_quant_config['bias_bitwidth']-1)-1
                    clipped+=int((module.bias.abs()>limit*module.bias_scaling_factor).sum())
                    total+=module.bias.numel()
            results.append(dict(corrected=corrected,clipped=clipped,total=total))
    return results


if __name__=='__main__':
    results=audit(sys.argv[1],sys.argv[2])
    Path(__file__).with_suffix('.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
