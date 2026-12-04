import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from timm.models.vision_transformer import VisionTransformer

from vit_quantization.layerwise_data import (generate_model_targets,LayerTargetDataset,layer_path)
from vit_quantization import layerwise_training as training
from vit_quantization.quantization_config import build_vit_config
from vit_quantization.layernorm_progress import LayerNormProgress


PREPROCESS=dict(input_size=[3,16,16],interpolation='bilinear',mean=[.5]*3,std=[.5]*3,crop_pct=1.,crop_mode='center')


class LayerwiseWorkflowTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name)
        for split in ('train','val'):
            for label,color in [('a',(160,20,70)),('b',(20,180,60))]:
                path=self.root/split/label;path.mkdir(parents=True)
                for index in range(2):
                    Image.new('RGB',(16,16),tuple(min(255,v+index*10) for v in color)).save(path/f'{index}.png')
        self.teacher=VisionTransformer(img_size=16,patch_size=8,embed_dim=12,depth=2,
                                       num_heads=3,mlp_ratio=2,num_classes=2)

    def generate(self,teacher=None):
        return generate_model_targets('deit_tiny',self.root/'train',self.root/'targets',device='cpu',
            batch_size=2,shard_size=2,num_classes=2,teacher=teacher or copy.deepcopy(self.teacher),
            transform_config=PREPROCESS)

    def test_targets_exact_and_aligned_under_shuffle(self):
        manifest=self.generate()
        self.assertTrue(manifest['complete'])
        self.assertEqual(manifest['output_shapes'],[[5,12],[5,12]])
        for layer in range(2):
            dataset=LayerTargetDataset(self.root/'targets/deit_tiny/train',self.root/'train',layer)
            model=copy.deepcopy(self.teacher).eval()
            for images,targets,labels in DataLoader(dataset,batch_size=2,shuffle=True):
                with torch.no_grad():actual=training.forward_through_block(model,images,layer)
                torch.testing.assert_close(actual,targets,rtol=1e-5,atol=1e-6)
            dataset.close()
        before=layer_path(self.root/'targets/deit_tiny/train',0,0).stat().st_mtime_ns
        self.generate()
        self.assertEqual(before,layer_path(self.root/'targets/deit_tiny/train',0,0).stat().st_mtime_ns)

    def test_embedding_input_and_logits_exact_and_legacy_backfill(self):
        self.generate()
        root = self.root/'targets/deit_tiny/train'
        extra = json.loads((root/'auxiliary_manifest.json').read_text())
        self.assertTrue(extra['complete'])
        self.assertEqual(extra['output_shapes'], {'embedding_input':[5,12], 'logits':[2]})
        model = copy.deepcopy(self.teacher).eval()
        captured = []
        hook = model.blocks[0].register_forward_pre_hook(lambda module,args: captured.append(args[0].detach().clone()))
        try:
            for target_name in ('embedding_input','logits'):
                dataset = LayerTargetDataset(root,self.root/'train',target_name)
                try:
                    for images, targets, labels in DataLoader(dataset,batch_size=2,shuffle=True):
                        with torch.no_grad(): logits = model(images)
                        actual = captured[-1] if target_name == 'embedding_input' else logits
                        torch.testing.assert_close(actual,targets,rtol=1e-5,atol=1e-6)
                finally:
                    dataset.close()
        finally:
            hook.remove()
        blocks = {path: (path.read_bytes(),path.stat().st_mtime_ns) for path in (root/'layers').rglob('*.npy')}
        # Simulate a legacy block-only cache without touching its original block shards.
        (root/'auxiliary_manifest.json').unlink()
        for target_name in ('embedding_input','logits'):
            for path in (root/target_name).glob('*.npy'): path.unlink()
        self.generate()
        for path,(content,mtime) in blocks.items():
            self.assertEqual(path.read_bytes(),content)
            self.assertEqual(path.stat().st_mtime_ns,mtime)
        self.assertTrue(json.loads((root/'auxiliary_manifest.json').read_text())['complete'])

    def test_shard_shuffle_keeps_images_and_targets_aligned(self):
        from vit_quantization.layerwise_data import ShardShuffleSampler
        self.generate()
        dataset=LayerTargetDataset(self.root/'targets/deit_tiny/train',self.root/'train',0)
        teacher=copy.deepcopy(self.teacher).eval()
        loader=DataLoader(dataset,batch_size=3,sampler=ShardShuffleSampler(dataset),
                          num_workers=1,persistent_workers=True)
        first_workers=None
        try:
            for epoch in range(2):
                for images,targets,labels in loader:
                    with torch.no_grad():actual=training.forward_through_block(teacher,images,0)
                    torch.testing.assert_close(actual,targets,rtol=1e-5,atol=1e-6)
                workers=[worker.pid for worker in loader._iterator._workers]
                if first_workers is None:first_workers=workers
                else:self.assertEqual(workers,first_workers)
        finally:
            loader=None
            dataset.close()

    def test_shared_index_loaded_once_for_all_target_views(self):
        from vit_quantization.layerwise_data import TargetSampleIndex
        self.generate()
        root=self.root/'targets/deit_tiny/train'
        shared=TargetSampleIndex(root)
        original_open=Path.open
        reads=[]
        def tracked_open(path,*args,**kwargs):
            if path.name=='samples.jsonl':reads.append(path)
            return original_open(path,*args,**kwargs)
        datasets=[]
        try:
            with patch.object(Path,'open',tracked_open):
                for layer in ('embedding_input',0,1,'logits'):
                    dataset=LayerTargetDataset(root,self.root/'train',layer,max_images=3,sample_index=shared)
                    datasets.append(dataset)
                    self.assertIs(dataset.records,shared.records)
                    self.assertEqual(len(dataset),3)
                    image,target,label=dataset[2]
                    self.assertTrue(torch.isfinite(target).all())
                    with self.assertRaises(IndexError):dataset[3]
                datasets[0].close()
                self.assertTrue(torch.isfinite(datasets[-1][0][1]).all())
            self.assertEqual(reads,[])
            with self.assertRaisesRegex(ValueError,'another target directory'):
                LayerTargetDataset(self.root/'other',self.root/'train',0,sample_index=shared)
        finally:
            for dataset in datasets:dataset.close()

    def test_shared_index_rejects_corrupt_sample_index(self):
        from vit_quantization.layerwise_data import TargetSampleIndex
        self.generate()
        root=self.root/'targets/deit_tiny/train'
        path=root/'samples.jsonl'
        rows=path.read_text().splitlines()
        import json
        record=json.loads(rows[0]);record[1]=999
        rows[0]=json.dumps(record)
        path.write_text('\n'.join(rows)+'\n')
        with self.assertRaisesRegex(ValueError,'sample index does not match'):
            TargetSampleIndex(root)

    def test_interrupted_generation_resumes_committed_shards(self):
        model=copy.deepcopy(self.teacher)
        calls=[0]
        def fail(module,args,output):
            calls[0]+=1
            if calls[0]==2:raise RuntimeError('simulated interruption')
        hook=model.blocks[-1].register_forward_hook(fail)
        with self.assertRaisesRegex(RuntimeError,'simulated'):self.generate(model)
        hook.remove()
        root=self.root/'targets/deit_tiny/train'
        manifest=json.loads((root/'manifest.json').read_text())
        self.assertEqual(manifest['completed_samples'],2)
        self.assertFalse(manifest['complete'])
        previous=layer_path(root,0,0).read_bytes()
        self.generate()
        self.assertEqual(previous,layer_path(root,0,0).read_bytes())
        self.assertTrue(json.loads((root/'manifest.json').read_text())['complete'])
        self.assertTrue(json.loads((root/'auxiliary_manifest.json').read_text())['complete'])

    def test_fresh_capture_replaces_only_selected_models_targets(self):
        self.generate()
        root=self.root/'targets'
        selected=root/'deit_tiny/train'
        (selected/'obsolete.txt').write_text('old')
        other=root/'deit_small/train'
        other.mkdir(parents=True)
        (other/'keep.txt').write_text('keep')
        changed=copy.deepcopy(self.teacher)
        with torch.no_grad():changed.head.bias.add_(0.1)
        result=generate_model_targets('deit_tiny',self.root/'train',root,device='cpu',batch_size=2,
            shard_size=2,num_classes=2,teacher=changed,transform_config=PREPROCESS,fresh=True)
        self.assertTrue(result['complete'])
        self.assertFalse((selected/'obsolete.txt').exists())
        self.assertEqual((other/'keep.txt').read_text(),'keep')
        self.assertTrue(json.loads((selected/'auxiliary_manifest.json').read_text())['complete'])

    def test_changed_teacher_is_rejected(self):
        self.generate()
        changed=copy.deepcopy(self.teacher)
        with torch.no_grad():changed.blocks[0].norm1.weight.add_(0.01)
        with self.assertRaisesRegex(ValueError,'teacher_weights_sha256'):self.generate(changed)

    def test_random_subset_and_partial_final_shard(self):
        manifest=generate_model_targets('deit_tiny',self.root/'train',self.root/'targets',device='cpu',
            batch_size=3,shard_size=2,max_images=3,seed=7,num_classes=2,
            teacher=copy.deepcopy(self.teacher),transform_config=PREPROCESS)
        self.assertEqual(manifest['sample_count'],3)
        self.assertEqual(manifest['completed_samples'],3)
        dataset=LayerTargetDataset(self.root/'targets/deit_tiny/train',self.root/'train',1)
        for index in range(3):
            image,target,_=dataset[index]
            with torch.no_grad():actual=training.forward_through_block(self.teacher.eval(),image.unsqueeze(0),1)[0]
            torch.testing.assert_close(actual,target,rtol=1e-5,atol=1e-6)
        dataset.close()

    def test_changed_images_are_rejected(self):
        self.generate()
        dataset=LayerTargetDataset(self.root/'targets/deit_tiny/train',self.root/'train',0)
        with (self.root/'train/a/0.png').open('ab') as stream:stream.write(b'changed')
        with self.assertRaisesRegex(ValueError,'Image changed'):dataset[0]
        dataset.close()

    def test_generation_cli_dispatches_all_six_models(self):
        import generate_layer_targets
        from vit_quantization.model_loading import TIMM_MODEL_NAMES
        config=dict(layerwise=dict(targets_root=str(self.root/'targets'),generation_max_images=2,
                    generation_batch_size=2,shard_size=2,generation_seed=0),
                    data=dict(dataset_root=str(self.root),train_directory='train'),
                    model={'num-classes':2},runtime=dict(num_workers=0))
        path=self.root/'config';path.write_text(json.dumps(config))
        calls=[]
        with patch('sys.argv',['generate_layer_targets.py','--configuration',str(path),'--device','cpu','--models','all']), \
             patch('vit_quantization.layerwise_data.generate_model_targets',side_effect=lambda name,*a,**kw:calls.append(name)):
            generate_layer_targets.main()
        self.assertEqual(calls,list(TIMM_MODEL_NAMES))

    def test_generation_cli_always_requests_fresh_capture(self):
        import generate_layer_targets
        config=dict(layerwise=dict(targets_root=str(self.root/'targets'),generation_max_images=2,
                    generation_batch_size=2,shard_size=2,generation_seed=0),
                    data=dict(dataset_root=str(self.root),train_directory='train'),
                    model={'num-classes':2},runtime=dict(num_workers=0))
        path=self.root/'config';path.write_text(json.dumps(config))
        with patch('sys.argv',['generate_layer_targets.py','--configuration',str(path),'--device','cpu']), \
             patch('vit_quantization.layerwise_data.generate_model_targets') as capture:
            generate_layer_targets.main()
        self.assertTrue(capture.call_args.kwargs['fresh'])

    def test_generation_cli_defaults_to_tiny_only(self):
        import generate_layer_targets
        config=dict(layerwise=dict(targets_root=str(self.root/'targets'),generation_max_images=2,
                    generation_models=['deit_tiny'],generation_batch_size=2,shard_size=2,generation_seed=0),
                    data=dict(dataset_root=str(self.root),train_directory='train'),
                    model={'num-classes':2},runtime=dict(num_workers=0))
        path=self.root/'config';path.write_text(json.dumps(config))
        calls=[]
        with patch('sys.argv',['generate_layer_targets.py','--configuration',str(path),'--device','cpu']), \
             patch('vit_quantization.layerwise_data.generate_model_targets',side_effect=lambda name,*a,**kw:calls.append(name)):
            generate_layer_targets.main()
        self.assertEqual(calls,['deit_tiny'])

    def test_epoch_mse_improvement(self):
        self.assertIsNone(training.mse_improvement_percentage(None,0.3))
        self.assertAlmostEqual(training.mse_improvement_percentage(0.2,0.18),10.)
        self.assertAlmostEqual(training.mse_improvement_percentage(0.2,0.21),-5.)
        self.assertEqual(training.mse_improvement_percentage(0.,0.),0.)
        self.assertLess(training.mse_improvement_percentage(0.,0.1),0.)

    def test_embedding_capture_stops_before_first_block(self):
        calls=[]
        hook=self.teacher.blocks[0].register_forward_hook(lambda *args:calls.append(True))
        try:
            output=training.forward_embedding(self.teacher,torch.randn(1,3,16,16))
            self.assertEqual(output.shape,(1,5,12))
            self.assertFalse(calls)
            output.square().mean().backward()
            self.assertIsNotNone(self.teacher.patch_embed.proj.weight.grad)
            self.assertIsNone(self.teacher.blocks[0].attn.qkv.weight.grad)
        finally:hook.remove()

    def test_prefix_stops_without_executing_later_layers(self):
        calls=[]
        hook=self.teacher.blocks[1].register_forward_hook(lambda *args:calls.append(True))
        output=training.forward_through_block(self.teacher,torch.randn(1,3,16,16),0)
        self.assertEqual(output.shape,(1,5,12))
        self.assertFalse(calls)
        hook.remove()

    def test_skipped_embedding_and_head_train_in_end_to_end_phase(self):
        self.check_skipped_embedding_and_head('layer_wise_train_freeze')

    def test_no_freeze_updates_previous_blocks_and_respects_skips(self):
        self.check_skipped_embedding_and_head('layer_train_no_freeze')

    def check_skipped_embedding_and_head(self, mode):
        self.generate()
        # No embedding/logit targets should be needed when both reconstruction stages are skipped.
        (self.root/'targets/deit_tiny/train/auxiliary_manifest.json').unlink()
        argv=['--model-name','deit_tiny','--num-classes','2','--device','cpu',
              '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
              '--softmax-default-function','original','--gelu-default-function','original',
              '--apply-quantization-wrappers','--eval-num-workers','0','--eval-batch-size','2',
              '--first-layernorm-output-quantization-scheme','shared-scale-power-of-two',
              '--second-layernorm-output-quantization-scheme','shared-scale-power-of-two',
              '--first-layernorm-output-scaling-mode','trainable','--second-layernorm-output-scaling-mode','trainable']
        def fixture_config(*args,**kwargs):
            return {key:value for key,value in build_vit_config(*args,**kwargs).items()
                    if not key.startswith('blocks.') or int(key.split('.')[1])<2}
        activate=training.activate_layerwise_stage
        activate_full=training.activate_full_model
        stages=[];snapshots={};prefix_snapshot={}
        def stage_spy(model,index,original,selected_mode,skip_embedding):
            stages.append(index)
            if index==0:
                snapshots.update({name:p.detach().clone() for name,p in model.named_parameters()
                                  if name.startswith(('patch_embed.','head.')) or name in ('cls_token','pos_embed')})
            if index == 1:
                prefix_snapshot.update({name:p.detach().clone() for name,p in model.named_parameters() if name.startswith('blocks.0.')})
            roots=activate(model,index,original,selected_mode,skip_embedding)
            allowed=tuple(f'blocks.{i}.' for i in (range(index+1) if mode=='layer_train_no_freeze' else [index]))
            self.assertTrue(all(name.startswith(allowed) for name,p in model.named_parameters() if p.requires_grad))
            return roots
        def full_spy(model,original):
            for name,p in model.named_parameters():
                if name in snapshots:torch.testing.assert_close(p,snapshots[name],rtol=0,atol=0)
            changed=any(not torch.equal(p,prefix_snapshot[name]) for name,p in model.named_parameters() if name in prefix_snapshot)
            self.assertEqual(changed,mode=='layer_train_no_freeze')
            activate_full(model,original)
            self.assertTrue(all(p.requires_grad for p in model.head.parameters()))
            self.assertTrue(all(p.requires_grad for p in model.patch_embed.parameters()))
        with patch.object(training,'load_vit_model',side_effect=lambda *a,**k:copy.deepcopy(self.teacher)), \
             patch.object(training,'build_vit_config',side_effect=fixture_config), \
             patch.object(training,'activate_layerwise_stage',side_effect=stage_spy), \
             patch.object(training,'activate_full_model',side_effect=full_spy):
            model,config,metrics=training.train_layerwise(argv,train_dir=self.root/'train',validation_dir=self.root/'val',
                output_dir=self.root/'skip-run/Results',save_outputs=False,train_batch_size=2,learning_rate=1e-4,
                layerwise=dict(targets_root=self.root/'targets',layer_epochs=[1,1],head_epochs=1,embedding_epochs=1,
                               finetune_epochs=1,training_mode=mode))
        self.assertEqual(stages,[0,1])
        self.assertEqual(metrics['layerwise_training_mode'],mode)
        self.assertEqual([row['stage'] for row in metrics['training']],['block_01','block_02','full_model'])
        self.assertTrue(any(not torch.equal(p,snapshots[name]) for name,p in model.named_parameters() if name.startswith('head.') and name in snapshots))
        self.assertTrue(any(not torch.equal(p,snapshots[name]) for name,p in model.named_parameters() if name.startswith('patch_embed.') and name in snapshots))

    def test_sequential_training_freezes_prefix_and_validates(self):
        self.generate()
        argv=['--model-name','deit_tiny','--num-classes','2','--device','cpu',
              '--first-layernorm-default-function','original','--second-layernorm-default-function','original',
              '--softmax-default-function','original','--gelu-default-function','original',
              '--apply-quantization-wrappers','--eval-num-workers','0','--eval-batch-size','2',
              '--first-layernorm-output-quantization-scheme','shared-scale-power-of-two',
              '--second-layernorm-output-quantization-scheme','shared-scale-power-of-two',
              '--first-layernorm-output-scaling-mode','trainable','--second-layernorm-output-scaling-mode','trainable']
        for flag in ('embedding-weight','wq-weight','wk-weight','wv-weight','wo-weight','mlp-fc1-weight','mlp-fc2-weight','output-fc-weight'):
            argv+=['--'+flag+'-scaling-mode','trainable']
        original_config=build_vit_config
        def config_for_fixture(*args,**kwargs):
            config=original_config(*args,**kwargs)
            return {key:value for key,value in config.items()
                    if not key.startswith('blocks.') or int(key.split('.')[1])<2}
        stage_parameters=[];frozen_snapshots={}
        activate=training.activate_stage
        def spy(model,index,originally_trainable):
            if index==0:
                frozen_snapshots.update({name:p.detach().clone() for name,p in model.named_parameters()
                    if name.startswith('patch_embed.') or name in ('cls_token','pos_embed')})
            if index==1:
                frozen_snapshots.update({name:p.detach().clone() for name,p in model.named_parameters()
                    if name.startswith(('blocks.0.','patch_embed.')) or name in ('cls_token','pos_embed')})
                from vit_quantization.quant_modules import ViTQuantQKVWeightWrapper
                future=next(module for module in model.blocks[1].modules() if isinstance(module,ViTQuantQKVWeightWrapper))
                torch.testing.assert_close(future.weight,self.teacher.blocks[1].attn.qkv.weight,rtol=0,atol=0)
            roots=activate(model,index,originally_trainable)
            names=[name for name,p in model.named_parameters() if p.requires_grad]
            stage_parameters.append((index,names))
            return roots
        full_activation = training.activate_full_model
        before_finetune = {}
        def activate_all(model, originally_trainable):
            for name,parameter in model.named_parameters():
                if name in frozen_snapshots:
                    torch.testing.assert_close(parameter,frozen_snapshots[name],rtol=0,atol=0)
            before_finetune.update({name:parameter.detach().clone() for name,parameter in model.named_parameters()})
            full_activation(model,originally_trainable)
            self.assertEqual({id(p) for p in model.parameters() if p.requires_grad},originally_trainable)
        original_save = training.save_checkpoint
        from vit_quantization.layerwise_mse_plot import LayerwiseMSEPlot
        original_mse_render = LayerwiseMSEPlot.render
        mse_render_counts = []
        def render_mse(plot):
            mse_render_counts.append(sum(len(history) for history in plot.histories))
            original_mse_render(plot)
        original_dataset = training.LayerTargetDataset
        target_selections = []
        shared_indices = []
        def target_dataset(*args, **kwargs):
            target_selections.append(args[2])
            dataset = original_dataset(*args, **kwargs)
            shared_indices.append(dataset.sample_index)
            return dataset
        original_loader = training.DataLoader
        training_loaders = []
        def data_loader(*args, **kwargs):
            loader = original_loader(*args, **kwargs)
            if isinstance(args[0],LayerTargetDataset):
                training_loaders.append(loader)
            return loader
        validate_epoch = training.validate_layerwise_epoch
        validation_calls = []
        def verify_validation(model, *args, **kwargs):
            before = {name: value.detach().clone() for name, value in model.state_dict().items()}
            modes = [module.training for module in model.modules()]
            rng = torch.get_rng_state().clone()
            result = validate_epoch(model, *args, **kwargs)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            self.assertEqual(modes, [module.training for module in model.modules()])
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            validation_calls.append(result)
            return result
        root=self.root/'run/Results'
        with patch.object(training,'load_vit_model',side_effect=lambda *a,**k:copy.deepcopy(self.teacher)), \
             patch.object(training,'build_vit_config',side_effect=config_for_fixture), \
             patch.object(training,'activate_stage',side_effect=spy), \
             patch.object(training,'LayerTargetDataset',side_effect=target_dataset), \
             patch.object(training,'DataLoader',side_effect=data_loader), \
             patch.object(training,'activate_full_model',side_effect=activate_all), \
             patch.object(training,'save_checkpoint',wraps=original_save) as checkpoint_writes, \
             patch.object(LayerwiseMSEPlot,'render',new=render_mse), \
             patch.object(training,'validate_layerwise_epoch',side_effect=verify_validation), \
             patch.object(training,'mse_improvement_percentage',side_effect=lambda previous,current: None if previous is None else 0.0), \
             patch.object(LayerNormProgress,'_render'):
            model,config,metrics=training.train_layerwise(argv,train_dir=self.root/'train',validation_dir=self.root/'val',
                output_dir=root,layerwise=dict(targets_root=self.root/'targets',layer_epochs=[5,1],head_epochs=1,embedding_epochs=1,finetune_epochs=2,
                               skip_embedding_optimization=False,skip_output_layer_optimization=False),
                train_batch_size=2,learning_rate=1e-4)
        self.assertEqual(target_selections,['embedding_input',0,1,'logits',0])
        self.assertIsNotNone(shared_indices[0])
        self.assertEqual(len({id(index) for index in shared_indices}),len(shared_indices))
        from torch.utils.data import RandomSampler
        self.assertTrue(training_loaders)
        self.assertTrue(all(isinstance(loader.sampler,RandomSampler) for loader in training_loaders))
        self.assertTrue(all(not loader.sampler.replacement for loader in training_loaders))
        self.assertTrue(all(loader.persistent_workers == (loader.num_workers > 0) for loader in training_loaders))
        self.assertEqual(len(validation_calls),5)
        self.assertTrue(metrics['training'][2]['early_stopped'])
        self.assertEqual(metrics['training'][2]['mse_improvement_percentage'],0.0)
        self.assertTrue((root.parent/'layerwise_mse.png').exists())
        self.assertEqual([index for index,_ in stage_parameters],[-1,0,1,None])
        self.assertTrue(all(name.startswith('blocks.0.') for name in stage_parameters[1][1]))
        self.assertTrue(all(not name.startswith(('blocks.','head.')) for name in stage_parameters[0][1]))
        self.assertTrue(all(name.startswith('blocks.1.') for name in stage_parameters[2][1]))
        self.assertTrue(all(name.startswith('head.') for name in stage_parameters[3][1]))
        self.assertTrue(any(not torch.equal(p,before_finetune[name]) for name,p in model.named_parameters()
                            if name.startswith('patch_embed.')))
        self.assertTrue(any(not torch.equal(p,before_finetune[name]) for name,p in model.named_parameters()
                            if name.startswith('blocks.0.')))
        self.assertTrue((root/'pre_finetune_validation_metrics.json').exists())
        self.assertFalse((root/'finetune_latest.pt').exists())
        self.assertFalse((root/'pre_finetune_model.pt').exists())
        saved_names=[Path(call.args[1]).name for call in checkpoint_writes.call_args_list]
        self.assertEqual([name for name in saved_names if name != 'best_quantized_model.pt'],
                         ['layerwise_latest.pt']*4+['finetune_latest.pt']*2)
        self.assertIn('best_quantized_model.pt',saved_names)
        best = torch.load(root/'best_quantized_model.pt',weights_only=True)
        best_metrics = json.loads((root/'best_validation_accuracy.json').read_text())
        self.assertEqual(best['progress']['validation_metrics']['validation_top1_accuracy_percent'],
                         max(row['validation_top1_accuracy_percent'] for row in validation_calls + metrics['training'] if 'validation_top1_accuracy_percent' in row))
        self.assertEqual(best['progress']['validation_metrics']['validation_top1_accuracy_percent'],best_metrics['validation_top1_accuracy_percent'])
        self.assertEqual(best['progress']['completed_stage'],best_metrics['stage'])
        restored_best=training.apply_quantization_wrappers(copy.deepcopy(self.teacher),config)
        training.load_quantized_checkpoint(restored_best,root/'best_quantized_model.pt')
        self.assertFalse(restored_best.training)
        for name,value in restored_best.state_dict().items():
            if name in best['model_state']:
                torch.testing.assert_close(value,best['model_state'][name],rtol=0,atol=0)
        self.assertEqual(mse_render_counts,[2,4,6,8,10])
        self.assertEqual(torch.load(root/'final_quantized_model.pt',weights_only=True)['progress']['completed_stage'],'complete')
        self.assertTrue((root.parent/'layerwise_validation_accuracy.png').exists())
        accuracy_progress=json.loads((root/'layerwise_validation_accuracy.json').read_text())
        self.assertEqual([row['label'] for row in accuracy_progress],['Initial','Embedding','Block 1','Block 2','Head','Fine-tune 1','Fine-tune 2'])
        self.assertNotIn('validation_images',metrics['training'][1])
        self.assertTrue(all(row['validation_images'] == 4 for row in [row for row in metrics['training'] if row is not metrics['training'][1]]))
        validation_history=json.loads((root/'layerwise_validation_history.json').read_text())
        self.assertEqual(len(validation_history),6)
        self.assertTrue((root/'layerwise_validation_history.json').exists())
        self.assertEqual(metrics['validation_images'],4)
        self.assertTrue(0<=metrics['validation_top1_accuracy_percent']<=100)
        self.assertEqual([row['stage'] for row in metrics['training']],['embedding','block_01','block_01','block_02','classification_head','full_model','full_model'])
        with (root/'layerwise_batch_losses.csv').open() as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),14)
        self.assertTrue(all(row['loss_type']=='mse' for row in rows[:10]))
        self.assertEqual(rows[-1]['loss_type'],'cross_entropy')
        finetune_records=[row for row in metrics['training'] if row['stage']=='full_model']
        self.assertEqual([row['epoch'] for row in finetune_records],[1,2])
        self.assertTrue(all(row['validation_images']==4 for row in finetune_records))
        self.assertEqual(metrics['validation_loss'],finetune_records[-1]['validation_loss'])
        self.assertTrue((root/'final_quantized_model.pt').exists())
        self.assertTrue((root/'final_validation_metrics.json').exists())
        from vit_quantization.model_loading import apply_quantization_wrappers
        from vit_quantization.training import install_training_surrogates
        restored=apply_quantization_wrappers(copy.deepcopy(self.teacher),config)
        install_training_surrogates(restored)
        training.load_quantized_checkpoint(restored,root/'final_quantized_model.pt')
        images=torch.randn(2,3,16,16)
        with torch.no_grad():
            torch.testing.assert_close(restored(images),model(images))

        history=[json.loads(line) for line in (root/'layernorm_quantization_history.jsonl').read_text().splitlines()]
        self.assertTrue(any(value is None for value in history[1]['common_scales']))
        # Completed first-block observers must remain unchanged in later stages.
        for name,module in model.named_modules():
            if name.startswith('blocks.0') and hasattr(module,'_runtime_observer_active'):
                self.assertFalse(module._runtime_observer_active())
