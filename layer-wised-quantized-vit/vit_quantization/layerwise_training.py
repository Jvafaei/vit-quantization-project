"""Sequential block reconstruction training, followed by classifier-only fitting."""
import csv
from itertools import islice
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from timm.data import create_transform

from .cli import _build_parser, _args_to_config_kwargs, _disable_warning_prints
from .layerwise_data import LayerTargetDataset, atomic_json, weight_fingerprint
from .model_loading import load_vit_model, apply_quantization_wrappers
from .quantization_config import build_vit_config, initialize_vit_config_from_pretrained_weights
from .scale_learning import project_scales
from .history_buffer import BufferedHistoryWriter
from .training_parameters import save_training_parameter_table


class _CapturedBlock(Exception):
    def __init__(self, output):self.output=output


def forward_through_block(model, images, index):
    """Use the real quantized embedding/prefix path; do not execute later blocks."""
    def capture(module, args, output):raise _CapturedBlock(output)
    hook=model.blocks[index].register_forward_hook(capture)
    try:
        model(images)
    except _CapturedBlock as result:
        return result.output
    finally:
        hook.remove()
    raise RuntimeError('Requested Transformer block did not execute')


def forward_embedding(model, images):
    """Capture the exact block-1 input and stop before executing any block."""
    def capture(module, args):raise _CapturedBlock(args[0])
    hook = model.blocks[0].register_forward_pre_hook(capture)
    try:
        model(images)
    except _CapturedBlock as result:
        return result.output
    finally:
        hook.remove()
    raise RuntimeError('First Transformer block input was not reached')


def stage_modules(model, index):
    if index is None:
        return [model.head]
    if index == -1:
        return [module for name,module in model.named_children()
                if name not in ('blocks','head','head_drop','norm','fc_norm')]
    return [model.blocks[index]]


def activate_stage(model, index, originally_trainable):
    """Disable all parameters first, then enable only original stage parameters."""
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.eval()
    roots=stage_modules(model,index)
    ids={id(parameter) for root in roots for parameter in root.parameters()}
    if index==-1:
        # Direct root parameters include class and positional embeddings.
        ids.update(id(parameter) for parameter in model.parameters(recurse=False))
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in ids and id(parameter) in originally_trainable)
    for root in roots:root.train()
    return roots


LAYERWISE_TRAINING_MODES = ('layer_wise_train_freeze', 'layer_train_no_freeze')


def activate_layerwise_stage(model, index, originally_trainable, mode, skip_embedding=False):
    if mode == 'layer_wise_train_freeze':
        return activate_stage(model,index,originally_trainable)
    if mode != 'layer_train_no_freeze':
        raise ValueError('Unknown layer-wise training mode: '+str(mode))
    model.eval()
    last = len(model.blocks)-1 if index is None else index
    indices = list(range(0,last+1))
    if not skip_embedding or index == -1:
        indices.insert(0,-1)
    if index is None:
        indices.append(None)
    roots=[module for stage in indices for module in stage_modules(model,stage)]
    active={id(parameter) for module in roots for parameter in module.parameters()}
    if -1 in indices:
        active.update(id(parameter) for parameter in model.parameters(recurse=False))
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in active and id(parameter) in originally_trainable)
    for module in roots:module.train()
    return roots


def activate_full_model(model, originally_trainable):
    """Resume all originally learnable parameters without resetting learned scales."""
    from .training import freeze_observers
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in originally_trainable)
    model.train()
    freeze_observers(model)


def save_checkpoint(model, path, config, progress):
    """Keep learned/calibration state, excluding recomputable full activation codes."""
    state={name:value.detach().cpu() for name,value in model.state_dict().items()
           if not name.rsplit('.',1)[-1].endswith(('_integer','_log2'))}
    temporary=Path(path).with_name(Path(path).name+'.tmp')
    torch.save(dict(model_state=state,quantization_config=config,progress=progress),temporary)
    temporary.replace(path)


def _load_quantized_state(model, state):
    parameters=dict(model.named_parameters())
    buffers=dict(model.named_buffers())
    for name,value in state.items():
        if name in parameters and parameters[name].shape!=value.shape:
            parameters[name].data=torch.empty_like(value,device=parameters[name].device)
        elif name in buffers and buffers[name].shape!=value.shape:
            parent,leaf=name.rsplit('.',1) if '.' in name else ('',name)
            setattr(model.get_submodule(parent) if parent else model,leaf,
                    torch.empty_like(value,device=buffers[name].device))
    result=model.load_state_dict(state,strict=False)
    unexpected=result.unexpected_keys
    missing=[name for name in result.missing_keys if not name.rsplit('.',1)[-1].endswith(('_integer','_log2'))]
    if unexpected or missing:raise ValueError(f'Checkpoint mismatch: missing={missing}, unexpected={unexpected}')


def load_quantized_checkpoint(model, path):
    """Load variable-size first-batch quantizer state into a freshly wrapped model."""
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    state=checkpoint['model_state']
    _load_quantized_state(model,state)
    if checkpoint['progress'].get('completed_stage') == 'complete' or checkpoint['progress'].get('evaluation_ready', False):
        from .training import freeze_observers
        freeze_observers(model)
        model.eval()
    return checkpoint


def validate_layerwise_epoch(model, config, args, loader, calibration_images, stage_index, *, on_evaluated=None):
    # Constructing a fresh copy must not perturb subsequent training randomness.
    device = torch.device(args.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        return _validate_layerwise_copy(model, config, args, loader, calibration_images, stage_index, on_evaluated=on_evaluated)


def _validate_layerwise_copy(model, config, args, loader, calibration_images, stage_index, *, on_evaluated=None):
    """Evaluate a separate student copy; future observers see training images only."""
    from .training import freeze_observers, _validate_epoch
    # Construct fresh wrappers: deepcopy would retain surrogate closures bound to the training model.
    evaluation = load_vit_model(args.model_name, pretrained=False, num_classes=args.num_classes,
                               timm_name=args.timm_model_name, device='cpu')
    evaluation = apply_quantization_wrappers(evaluation, config).to(args.device)
    state = {name: value.detach() for name, value in model.state_dict().items()
             if not name.rsplit('.',1)[-1].endswith(('_integer','_log2'))}
    _load_quantized_state(evaluation, state)
    evaluation.eval()
    # Preserve scales of the trained prefix/current block, including calibration-mode scales.
    for name, module in evaluation.named_children():
        if stage_index >= -1 and name not in ('blocks', 'norm', 'fc_norm', 'head'):
            freeze_observers(module)
    for index, block in enumerate(evaluation.blocks):
        if index <= stage_index:
            freeze_observers(block)
    if stage_index >= len(evaluation.blocks):
        freeze_observers(evaluation)
    try:
        with torch.no_grad():
            evaluation(calibration_images.to(args.device))
        metrics = _validate_epoch(evaluation, loader, nn.CrossEntropyLoss(), torch.device(args.device))
        if on_evaluated is not None:
            on_evaluated(evaluation, metrics)
        return metrics
    finally:
        del evaluation


def mse_improvement_percentage(previous, current):
    if previous is None:
        return None
    if previous == 0:
        return 0.0 if current == 0 else float('-inf')
    return 100.0 * (previous-current)/previous


def _write_statistics(root, model_name, records, stage, status):
    atomic_json(root/'layerwise_training_statistics.json',dict(model=model_name,status=status,
        current_stage=stage,completed_epochs=records))
    lines=[f'Model: {model_name}',f'Status: {status}',f'Current stage: {stage}',
           '| Stage | Epoch | Loss type | Mean loss | Images | Val loss | Val top-1 (%) | Val top-5 (%) | MSE improvement (%) |',
           '| ----- | ----- | --------- | --------- | ------ | -------- | ------------- | ------------- | ------------------- |']
    for row in records:
        lines.append(f"| {row['stage']} | {row['epoch']} | {row['loss_type']} | {row['mean_loss']:.10g} | {row['images']} | {row.get('validation_loss', 'pending')} | {row.get('validation_top1_accuracy_percent', 'pending')} | {row.get('validation_top5_accuracy_percent', 'pending')} | {row.get('mse_improvement_percentage', 'N/A')} |")
    path=root/'Training_statistics.txt';temporary=path.with_name(path.name+'.tmp')
    temporary.write_text('\n'.join(lines)+'\n');temporary.replace(path)


def train_layerwise(argv, *, train_dir, validation_dir, output_dir, layerwise,
                    save_outputs=True, learning_rate=5e-7, theta_learning_rate_multiplier=None, scaling_factor_learning_rate_multiplier=None, train_batch_size=32,
                    max_train_images=None, max_validation_images=None,
                    training_early_stop_batch=1000, training_early_stop_epoch=None, **unused):
    from .training import (_build_training_optimizer,install_training_surrogates,
                           freeze_observers,_validate_epoch,_limited)
    from .scale_report import BestScaleReport
    from .layernorm_progress import LayerNormProgress
    args=_build_parser().parse_args(argv)
    if args.disable_warning_print:_disable_warning_prints()
    if not args.apply_quantization_wrappers or args.activate_all_quantization!='enable':
        raise ValueError('Layer-wise QAT requires enabled quantization wrappers')
    if args.use_amp:raise ValueError('Layer-wise QAT currently uses float32 simulation, without AMP')
    train_batch_size = args.eval_batch_size if train_batch_size is None else train_batch_size
    if learning_rate<=0 or train_batch_size<1:raise ValueError('Learning rate and batch size must be positive')
    if Path(train_dir).resolve()==Path(validation_dir).resolve():raise ValueError('Train and validation directories must differ')
    for name,limit in [('training_early_stop_batch',training_early_stop_batch),('training_early_stop_epoch',training_early_stop_epoch)]:
        if limit is not None and (type(limit) is not int or limit<1):
            raise ValueError(name+' must be positive or null')
    target_root=Path(layerwise['targets_root'])/args.model_name/'train'
    training_mode = layerwise.get('training_mode','layer_wise_train_freeze')
    if training_mode not in LAYERWISE_TRAINING_MODES:
        raise ValueError('layerwise.training_mode must be one of '+str(LAYERWISE_TRAINING_MODES))
    skip_embedding = layerwise.get('skip_embedding_optimization',True)
    skip_head = layerwise.get('skip_output_layer_optimization',True)
    if type(skip_embedding) is not bool or type(skip_head) is not bool:
        raise ValueError('Layer-wise skip optimization settings must be true or false')
    if not skip_embedding or not skip_head:
        if not (target_root/'auxiliary_manifest.json').exists():
            raise ValueError('Required embedding/logit targets are missing. Generate teacher targets first.')
    dataset=LayerTargetDataset(target_root,train_dir,0 if skip_embedding else 'embedding_input',max_images=max_train_images)
    manifest=dataset.manifest
    if manifest['model_name']!=args.model_name:raise ValueError('Teacher model does not match student model')
    model=load_vit_model(args.model_name,pretrained=args.pretrained,num_classes=args.num_classes,
                         timm_name=args.timm_model_name,device='cpu')
    if weight_fingerprint(model)!=manifest['teacher_weights_sha256']:
        raise ValueError('Student initialization differs from saved teacher weights; use the same pretrained checkpoint')
    layer_epochs=layerwise['layer_epochs']
    if isinstance(layer_epochs,int):layer_epochs=[layer_epochs]*len(model.blocks)
    if len(layer_epochs)!=len(model.blocks) or any(type(n) is not int or n<1 for n in layer_epochs):
        raise ValueError('layer_epochs must be a positive count or one positive count for every Transformer block')
    improvement_percentage = layerwise.get('improvement_percentage', 5.0)
    if isinstance(improvement_percentage, bool) or not isinstance(improvement_percentage, (int,float)) or not math.isfinite(improvement_percentage) or not 0 <= improvement_percentage <= 100:
        raise ValueError('improvement_percentage must be between 0 and 100')
    finetune_epochs=layerwise.get('finetune_epochs',5)
    if type(finetune_epochs) is not int or finetune_epochs < 1:raise ValueError('finetune_epochs must be positive')
    embedding_epochs=layerwise.get('embedding_epochs',5)
    if type(embedding_epochs) is not int or embedding_epochs < 1:raise ValueError('embedding_epochs must be positive')
    head_epochs=layerwise['head_epochs']
    if type(head_epochs) is not int or head_epochs<1:raise ValueError('head_epochs must be positive')
    if training_early_stop_epoch is not None:
        layer_epochs=[min(n,training_early_stop_epoch) for n in layer_epochs]
        head_epochs=min(head_epochs,training_early_stop_epoch)
        embedding_epochs=min(embedding_epochs,training_early_stop_epoch)
        finetune_epochs=min(finetune_epochs,training_early_stop_epoch)
    config=build_vit_config(**_args_to_config_kwargs(args))
    if args.initialize_scales_from_model:config=initialize_vit_config_from_pretrained_weights(config,model)
    model=apply_quantization_wrappers(model,config).to(args.device)
    originally_trainable={id(p) for p in model.parameters() if p.requires_grad}
    validation=ImageFolder(validation_dir,transform=create_transform(**manifest['preprocessing'],is_training=False))
    if validation.class_to_idx!=manifest['class_to_idx'] or len(validation.classes)!=args.num_classes:
        raise ValueError('Validation classes do not match the cached training class mapping')
    validation_loader=DataLoader(_limited(validation,max_validation_images),batch_size=args.eval_batch_size,
        shuffle=False,num_workers=args.eval_num_workers,persistent_workers=args.eval_num_workers > 0,pin_memory=str(args.device).startswith('cuda'))
    root=Path(output_dir)
    if save_outputs:
        root.mkdir(parents=True,exist_ok=True)
        save_training_parameter_table(root/'quantization_parameters.txt',argv)
    handles=install_training_surrogates(model)
    scale_report=BestScaleReport(model)
    monitor=LayerNormProgress(model,root,allow_uninitialized=True) if save_outputs else None
    loader=None
    records=[];validation_progress=[];batch_stream=None;global_batch=0;best_validation=float('-inf')

    def capture_best(evaluation, validation_metrics, stage, epoch):
        nonlocal best_validation
        accuracy = validation_metrics['validation_top1_accuracy_percent']
        if not save_outputs or accuracy <= best_validation:
            return
        progress = dict(completed_stage=stage, epoch=epoch, global_batch=global_batch,
                        layerwise_training_mode=training_mode, evaluation_ready=True,
                        validation_metrics=dict(validation_metrics))
        save_checkpoint(evaluation, root/'best_quantized_model.pt', config, progress)
        atomic_json(root/'best_validation_accuracy.json',dict(stage=stage,epoch=epoch,**validation_metrics))
        best_validation = accuracy

    from .layerwise_accuracy_plot import save_layerwise_accuracy_progress
    from .layerwise_mse_plot import LayerwiseMSEPlot
    mse_plot = LayerwiseMSEPlot(len(model.blocks), root, include_embedding=True, include_head=True) if save_outputs else None
    fields=['model','stage','layer','epoch','total_epochs','batch','total_batches','loss_type','loss','images','global_batch','cumulative_loss']
    if save_outputs:
        batch_stream=BufferedHistoryWriter((root/'layerwise_batch_losses.csv').open('w',newline='',encoding='utf-8'))
        writer=csv.DictWriter(batch_stream,fieldnames=fields);writer.writeheader();batch_stream.flush()
    print('Training Has been started...',flush=True)
    try:
        initial_images=torch.stack([dataset[index][0] for index in range(min(train_batch_size,len(dataset)))])
        initial_metrics=validate_layerwise_epoch(model,config,args,validation_loader,initial_images,-2,
            on_evaluated=lambda evaluation, metrics: capture_best(evaluation,metrics,'initial',0))
        if skip_embedding:
            # Initialize the frozen embedding quantizers from training data, without optimizing them.
            for parameter in model.parameters():parameter.requires_grad_(False)
            model.eval()
            with torch.no_grad():forward_embedding(model,initial_images.to(args.device))
            for module in stage_modules(model,-1):freeze_observers(module)
        del initial_images
        validation_progress.append(dict(stage='initial',epoch=0,label='Initial',**initial_metrics))
        print('Initial quantized validation: '+json.dumps(initial_metrics),flush=True)
        if save_outputs:save_layerwise_accuracy_progress(root,validation_progress)
        for stage_index in range(-1,len(model.blocks)+1):
            if stage_index == -1 and skip_embedding:
                print('Skipping layer-wise embedding optimization; end-to-end training remains enabled.',flush=True)
                continue
            if stage_index == len(model.blocks) and skip_head:
                print('Skipping layer-wise output-head optimization; end-to-end training remains enabled.',flush=True)
                continue
            head=stage_index==len(model.blocks)
            stage='classification_head' if head else ('embedding' if stage_index == -1 else f'block_{stage_index+1:02d}')
            roots=activate_layerwise_stage(model,None if head else stage_index,originally_trainable,training_mode,skip_embedding)
            count=sum(p.numel() for p in model.parameters() if p.requires_grad)
            embedding_active=not skip_embedding and (stage_index==-1 or training_mode=='layer_train_no_freeze')
            print(f'Layer-wise stage | mode={training_mode} | model={args.model_name} | layer={stage} | trainable_parameters={count} | embeddings_trainable={embedding_active}',flush=True)
            optimizer=_build_training_optimizer(model,learning_rate,theta_learning_rate_multiplier,scaling_factor_learning_rate_multiplier)
            epochs=head_epochs if head else (embedding_epochs if stage_index == -1 else layer_epochs[stage_index])
            if stage_index >= 0:
                dataset.close()
                dataset=LayerTargetDataset(target_root,train_dir,'logits' if head else stage_index,max_images=max_train_images)
            loader=DataLoader(dataset,batch_size=train_batch_size,shuffle=True,num_workers=args.eval_num_workers,persistent_workers=args.eval_num_workers > 0,
                pin_memory=str(args.device).startswith('cuda'))
            total_batches=len(loader) if training_early_stop_batch is None else min(len(loader),training_early_stop_batch)
            if total_batches<1:raise ValueError('No training batches selected')
            if save_outputs:_write_statistics(root,args.model_name,records,stage,'training')
            previous_mse = None
            for epoch in range(1,epochs+1):
                loss_sum=seen=correct=0
                for step,(images,target,labels) in enumerate(islice(loader,total_batches),1):
                    images=images.to(args.device,non_blocking=True)
                    if step == 1:
                        calibration_images = images.detach().cpu()
                    optimizer.zero_grad(set_to_none=True)
                    if head:
                        labels=labels.to(args.device,non_blocking=True)
                        output=model(images)
                        # Final norm is frozen, but its scales must initialize on first head use.
                        if epoch==1 and step==1:
                            for name in ('norm','fc_norm'):
                                if hasattr(model,name):freeze_observers(getattr(model,name))
                        target=target.to(args.device,non_blocking=True)
                        if output.shape != target.shape:raise ValueError('Student and cached teacher logits shapes differ')
                        loss=nn.functional.mse_loss(output,target)
                        correct+=int((output.detach().argmax(1)==labels).sum())
                        loss_type='mse'
                    else:
                        output=forward_embedding(model,images) if stage_index == -1 else forward_through_block(model,images,stage_index)
                        target=target.to(args.device,non_blocking=True)
                        if output.shape!=target.shape:raise ValueError('Student and cached teacher target shapes differ')
                        loss=nn.functional.mse_loss(output,target)
                        loss_type='mse'
                    if not torch.isfinite(loss):raise RuntimeError(f'Non-finite loss in {stage}')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                    optimizer.step()
                    project_scales(model)
                    global_batch+=1
                    if monitor is not None:monitor.update(epoch,step,stage=stage,render=False)
                    value=float(loss.item());seen+=len(images);loss_sum+=value*len(images)
                    if mse_plot is not None:
                        mse_plot.append(stage_index+1, value)
                    if step % 100 == 0 or step == total_batches:
                        print(f'Model={args.model_name} | layer={stage} | epoch={epoch}/{epochs} | batch={step}/{total_batches} | {loss_type}_loss={value:.10g} | cumulative_{loss_type}={loss_sum/seen:.10g}',flush=True)
                    if batch_stream is not None:
                        writer.writerow(dict(zip(fields,[args.model_name,stage,None if head or stage_index == -1 else stage_index+1,
                            epoch,epochs,step,total_batches,loss_type,value,len(images),global_batch,loss_sum/seen])))
                    del output,loss,target,images,labels
                if batch_stream is not None:batch_stream.flush()
                if monitor is not None:monitor.flush();monitor.render()
                if mse_plot is not None:mse_plot.render()
                records.append(dict(stage=stage,epoch=epoch,total_epochs=epochs,loss_type=loss_type,
                                    mean_loss=loss_sum/seen,images=seen,batches=total_batches))
                improvement = mse_improvement_percentage(previous_mse, loss_sum/seen)
                # Non-finite percentage only occurs when a previous zero MSE becomes nonzero.
                records[-1]['mse_improvement_percentage'] = improvement if improvement is None or math.isfinite(improvement) else None
                stop_layer = improvement is not None and improvement < improvement_percentage
                records[-1]['early_stopped'] = stop_layer
                description = 'N/A (first epoch)' if improvement is None else f'{improvement:.4f}%'
                print(f'Epoch MSE | layer={stage} | epoch={epoch}/{epochs} | cumulative_mse={loss_sum/seen:.10g} | '
                      f'improvement_vs_previous_epoch={description} | required={improvement_percentage:g}% | '
                      f'next={"freeze and advance" if stop_layer or epoch == epochs else "continue epoch"}',flush=True)
                previous_mse = loss_sum/seen
                if head:records[-1]['training_accuracy_percent']=100*correct/seen
                if save_outputs:_write_statistics(root,args.model_name,records,stage,'training')
                if stop_layer:break
            if skip_head and stage_index == len(model.blocks)-1:
                # Initialize untouched head/final-normalization quantizers using training images only.
                for block in model.blocks:freeze_observers(block)
                model.eval()
                with torch.no_grad():model(calibration_images.to(args.device))
                for name in ('norm','fc_norm','head'):
                    if hasattr(model,name):freeze_observers(getattr(model,name))
            stage_metrics = validate_layerwise_epoch(model, config, args, validation_loader,
                                                     calibration_images, stage_index,
                on_evaluated=lambda evaluation, metrics: capture_best(evaluation,metrics,stage,epoch))
            records[-1].update(stage_metrics)
            label='Embedding' if stage_index==-1 else ('Head' if head else f'Block {stage_index+1}')
            validation_progress.append(dict(stage=stage,epoch=epoch,label=label,**stage_metrics))
            if save_outputs:save_layerwise_accuracy_progress(root,validation_progress)
            print(f"Layer completed validation | model={args.model_name} | layer={stage} | epoch={epoch}/{epochs} | "
                  f"top1={stage_metrics['validation_top1_accuracy_percent']:.4f}% | "
                  f"top5={stage_metrics['validation_top5_accuracy_percent']:.4f}% | "
                  f"loss={stage_metrics['validation_loss']:.6f}", flush=True)
            if save_outputs:
                atomic_json(root/'layerwise_validation_history.json', [row for row in records if 'validation_images' in row])
            del calibration_images
            if save_outputs:_write_statistics(root,args.model_name,records,stage,'validated')
            if training_mode == 'layer_wise_train_freeze':
                # Freeze parameters and observers only in the sequential-freeze mode.
                for module in roots:freeze_observers(module)
                for p in model.parameters():p.requires_grad_(False)
            if save_outputs:
                save_checkpoint(model,root/'layerwise_latest.pt',config,
                                dict(completed_stage=stage,epoch=epoch,global_batch=global_batch,layerwise_training_mode=training_mode))
            del optimizer
            # Release the loader before selecting another target layer.
            loader=None
        # The final reconstruction-stage validation is the pre-finetuning baseline.
        pre_finetune_metrics=dict(stage_metrics)
        if save_outputs:
            atomic_json(root/'pre_finetune_validation_metrics.json',pre_finetune_metrics)
            # layerwise_latest.pt already contains these exact reconstruction weights.
        dataset.close()
        dataset=LayerTargetDataset(target_root,train_dir,0,max_images=max_train_images,load_targets=False)
        loader=DataLoader(dataset,batch_size=train_batch_size,shuffle=True,num_workers=args.eval_num_workers,persistent_workers=args.eval_num_workers > 0,
                          pin_memory=str(args.device).startswith('cuda'))
        total_batches=len(loader) if training_early_stop_batch is None else min(len(loader),training_early_stop_batch)
        activate_full_model(model,originally_trainable)
        optimizer=_build_training_optimizer(model,learning_rate,theta_learning_rate_multiplier,scaling_factor_learning_rate_multiplier)
        print(f'End-to-end classification training | epochs={finetune_epochs} | all originally trainable parameters enabled',flush=True)
        for epoch in range(1,finetune_epochs+1):
            loss_sum=seen=correct=0
            model.train()
            for step,(images,unused_target,labels) in enumerate(islice(loader,total_batches),1):
                images=images.to(args.device,non_blocking=True)
                labels=labels.to(args.device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                output=model(images)
                loss=nn.functional.cross_entropy(output,labels)
                if not torch.isfinite(loss):raise RuntimeError('Non-finite end-to-end cross-entropy loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                optimizer.step()
                project_scales(model)
                global_batch+=1
                if monitor is not None:monitor.update(epoch,step,stage='full_model',render=False)
                value=float(loss.item());seen+=len(images);loss_sum+=value*len(images)
                correct+=int((output.detach().argmax(1)==labels).sum())
                if step % 100 == 0 or step == total_batches:
                    print(f'Model={args.model_name} | stage=full_model | epoch={epoch}/{finetune_epochs} | batch={step}/{total_batches} | '
                          f'cross_entropy={value:.10g} | cumulative_loss={loss_sum/seen:.10g} | accuracy={100*correct/seen:.4f}%',flush=True)
                if batch_stream is not None:
                    writer.writerow(dict(zip(fields,[args.model_name,'full_model',None,epoch,finetune_epochs,step,total_batches,
                        'cross_entropy',value,len(images),global_batch,loss_sum/seen])))
                del output,loss,images,labels,unused_target
            if batch_stream is not None:batch_stream.flush()
            if monitor is not None:monitor.flush();monitor.render()
            # No new MSE samples are produced by classification fine-tuning.
            records.append(dict(stage='full_model',epoch=epoch,total_epochs=finetune_epochs,loss_type='cross_entropy',
                mean_loss=loss_sum/seen,training_accuracy_percent=100*correct/seen,images=seen,batches=total_batches))
            metrics=_validate_epoch(model,validation_loader,nn.CrossEntropyLoss(),torch.device(args.device))
            records[-1].update(metrics)
            validation_progress.append(dict(stage='full_model',epoch=epoch,label=f'Fine-tune {epoch}',**metrics))
            if save_outputs:save_layerwise_accuracy_progress(root,validation_progress)
            print(f"Fine-tuning validation | epoch={epoch}/{finetune_epochs} | "
                  f"top1={metrics['validation_top1_accuracy_percent']:.4f}% | "
                  f"top5={metrics['validation_top5_accuracy_percent']:.4f}% | "
                  f"loss={metrics['validation_loss']:.6f}",flush=True)
            if save_outputs:
                _write_statistics(root,args.model_name,records,'full_model','training')
                atomic_json(root/'layerwise_validation_history.json',[row for row in records if 'validation_images' in row])
                capture_best(model,metrics,'full_model',epoch)
                save_checkpoint(model,root/'finetune_latest.pt',config,
                                dict(completed_stage='complete' if epoch==finetune_epochs else 'full_model',
                                     epoch=epoch,global_batch=global_batch))
        # Reuse the final fine-tuning epoch's validation; do not evaluate twice.
        model.eval()
        metrics.update(model=args.model_name,training_mode='layerwise',layerwise_training_mode=training_mode,training=records,
                       teacher_weights_sha256=manifest['teacher_weights_sha256'],pre_finetune_validation=pre_finetune_metrics)
        if save_outputs:
            atomic_json(root/'final_validation_metrics.json',metrics)
            _write_statistics(root,args.model_name,records,'validation','complete')
            scale_report.update(model,len(records),metrics['validation_top1_accuracy_percent'],root)
            # Promote the final epoch checkpoint without serializing identical tensors twice.
            (root/'finetune_latest.pt').replace(root/'final_quantized_model.pt')
        print('Final layer-wise validation: '+json.dumps({k:v for k,v in metrics.items() if k!='training'}),flush=True)
        return model,config,metrics
    finally:
        # Release loaders before closing the dataset.
        loader=None
        validation_loader=None
        dataset.close()
        if batch_stream is not None:batch_stream.close()
        if monitor is not None:monitor.close()
        scale_report.close()
        for handle in handles:handle.remove()
