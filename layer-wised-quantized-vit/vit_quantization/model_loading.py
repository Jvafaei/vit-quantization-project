"""
Utilities for loading ViT/DeiT models and applying quantization wrappers.
"""

TIMM_MODEL_NAMES = {
    "deit_tiny": "deit_tiny_patch16_224",
    "deit_small": "deit_small_patch16_224",
    "deit_base": "deit_base_patch16_224",
    "vit_tiny": "vit_tiny_patch16_224",
    "vit_small": "vit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
}


def _combine_input_embedding_scales(input_scale, embedding_scale, columns):
    scales = embedding_scale if isinstance(embedding_scale, list) else [embedding_scale] * columns
    return [
        float(input_scale) * float(value)
        for value in scales
    ]


def _sync_input_dependent_embedding_config(quant_config):
    if not quant_config:
        return
    input_config = quant_config.get("model_input", {})
    if not input_config.get("quantization_enabled", True):
        return
    from .quantization_config import _input_accumulator_scale, _embedding_bias_granularity
    input_scale = _input_accumulator_scale(input_config.get("scaling_factor", 1.0))
    embedding_config = quant_config.get("patch_embed.proj.weight", {})
    embedding_scale = embedding_config.get("embedding_weight_scaling_factor")
    if embedding_scale is None:
        return

    embedding_bias_config = quant_config.get("patch_embed.proj.bias")
    if embedding_bias_config is not None:
        embedding_bias_config['granularity'] = _embedding_bias_granularity(
            input_config.get('granularity', 'per_tensor'),
            embedding_config.get('embedding_weight_scaling_granularity', 'per_tensor'))
        current_scale = embedding_bias_config.get("scaling_factor", 1.0)
        bias_columns = len(current_scale) if isinstance(current_scale, list) else 1
        combined_scale = _combine_input_embedding_scales(
            input_scale,
            embedding_scale,
            bias_columns,
        )
        embedding_bias_config["input_scaling_factor"] = input_scale
        embedding_bias_config["scaling_factor"] = (
            combined_scale[0]
            if not isinstance(current_scale, list) and len(combined_scale) == 1
            else combined_scale
        )


def _sync_input_dependent_embedding_modules(model, quant_config):
    if model is None or not quant_config:
        return
    input_config = quant_config.get("model_input", {})
    if not input_config.get("quantization_enabled", True):
        return
    input_scale = input_config.get("scaling_factor", 1.0)

    patch_embed = getattr(model, "patch_embed", None)
    projection = getattr(patch_embed, "proj", None)
    if projection is not None:
        projection_module = getattr(projection, "projection_module", projection)
        if hasattr(projection_module, "set_input_scaling_factor"):
            projection_module.set_input_scaling_factor(input_scale)


def timm_model_name(model_name):
    try:
        return TIMM_MODEL_NAMES[model_name]
    except KeyError:
        supported = ", ".join(sorted(TIMM_MODEL_NAMES))
        raise ValueError("unsupported model_name '{}'. Supported models: {}".format(
            model_name,
            supported,
        ))


def load_vit_model(model_name,
                   pretrained=False,
                   num_classes=1000,
                   device="cpu",
                   timm_name=None):
    """
    Load a timm ViT/DeiT model.

    torch and timm are imported lazily so config generation can run without
    these packages installed.
    """
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "Model loading requires timm. Install it with: pip install timm"
        ) from exc

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Model loading requires PyTorch. Install it before loading a model."
        ) from exc

    model_id = timm_name or timm_model_name(model_name)
    model = timm.create_model(
        model_id,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    model.to(torch.device(device))
    model.eval()
    return model


def apply_quantization_wrappers(model, quant_config):
    """
    Apply all currently implemented quantization wrappers in dependency order.
    """
    from .quant_modules import (
        apply_vit_cls_token_quantization,
        apply_vit_classification_head_quantization,
        apply_vit_embedding_projection_output_requantization,
        apply_vit_gelu_function_selection,
        apply_vit_gelu_output_requantization,
        apply_vit_layernorm_quantization,
        apply_vit_mlp_fc1_output_requantization,
        apply_vit_mlp_fc2_output_requantization,
        apply_vit_pos_embed_quantization,
        apply_vit_qkt_requantization,
        apply_vit_qkv_requantization,
        apply_vit_weight_quantization,
        apply_vit_wo_output_requantization,
        apply_vit_first_residual_quantization,
    )

    model = apply_vit_cls_token_quantization(model, quant_config)
    model = apply_vit_pos_embed_quantization(model, quant_config)
    model = apply_vit_layernorm_quantization(model, quant_config)
    model = apply_vit_weight_quantization(model, quant_config)
    model = apply_vit_classification_head_quantization(model, quant_config)
    model = apply_vit_embedding_projection_output_requantization(model, quant_config)
    model = apply_vit_qkv_requantization(model, quant_config)
    model = apply_vit_wo_output_requantization(model, quant_config)
    model = apply_vit_mlp_fc1_output_requantization(model, quant_config)
    model = apply_vit_gelu_function_selection(model, quant_config)
    model = apply_vit_gelu_output_requantization(model, quant_config)
    model = apply_vit_mlp_fc2_output_requantization(model, quant_config)
    model = apply_vit_qkt_requantization(model, quant_config)
    model = apply_vit_first_residual_quantization(model, quant_config)
    from .input_wrapper import apply_input_quantization
    return apply_input_quantization(model, quant_config)


def make_inference_input(model,
                         device="cpu",
                         input_image=None,
                         random_input=False,
                         batch_size=1):
    """
    Build an input tensor for inference from an image path or random data.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Inference requires PyTorch.") from exc

    if input_image is not None:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Image inference requires Pillow. Install it with: pip install pillow"
            ) from exc
        try:
            from timm.data import create_transform, resolve_model_data_config
        except ImportError as exc:
            raise ImportError(
                "Image preprocessing requires timm. Install it with: pip install timm"
            ) from exc

        data_config = resolve_model_data_config(model)
        transform = create_transform(**data_config, is_training=False)
        image = Image.open(input_image).convert("RGB")
        tensor = transform(image).unsqueeze(0)
        return tensor.to(torch.device(device))

    if random_input:
        input_size = getattr(model, "default_cfg", {}).get(
            "input_size",
            (3, 224, 224),
        )
        return torch.randn(
            int(batch_size),
            int(input_size[0]),
            int(input_size[1]),
            int(input_size[2]),
            device=torch.device(device),
        )

    raise ValueError("provide input_image or set random_input=True")


def run_quantized_inference(model, input_tensor, topk=5):
    """
    Run a forward pass and return logits plus top-k predictions.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Inference requires PyTorch.") from exc

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=-1)
        k = min(int(topk), probabilities.shape[-1])
        top_probabilities, top_indices = torch.topk(probabilities, k=k, dim=-1)

    return {
        "logits": logits.detach().cpu(),
        "top_probabilities": top_probabilities.detach().cpu(),
        "top_indices": top_indices.detach().cpu(),
    }


def save_inference_outputs(inference_outputs, output_logits):
    """
    Save logits and top-k tensors as JSON-serializable lists.
    """
    import json

    payload = {
        "logits": inference_outputs["logits"].tolist(),
        "top_probabilities": inference_outputs["top_probabilities"].tolist(),
        "top_indices": inference_outputs["top_indices"].tolist(),
    }
    with open(output_logits, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
        output_file.write("\n")
    return payload


def evaluate_imagefolder_validation(model,
                                    validation_dir,
                                    quant_config=None,
                                    device="cpu",
                                    batch_size=32,
                                    num_workers=2,
                                    max_images=None,
                                    use_amp=False):
    """
    Evaluate top-1/top-5 accuracy on an ImageFolder validation directory.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Validation evaluation requires PyTorch.") from exc
    try:
        from torch.utils.data import DataLoader, Subset
        from torchvision.datasets import ImageFolder
    except ImportError as exc:
        raise ImportError(
            "Validation evaluation requires torchvision."
        ) from exc
    try:
        from timm.data import create_transform, resolve_model_data_config
    except ImportError as exc:
        raise ImportError(
            "Validation preprocessing requires timm. Install it with: pip install timm"
        ) from exc
    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)
    print("Reading validation dataset: {}".format(validation_dir), flush=True)
    dataset = ImageFolder(validation_dir, transform=transform)

    total_dataset_images = len(dataset)
    if max_images is not None:
        max_images = min(int(max_images), total_dataset_images)
        dataset = Subset(dataset, range(max_images))

    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.device(device).type == "cuda",
    )

    model.eval()
    total = 0
    top1_correct = 0
    top5_correct = 0

    autocast_enabled = bool(use_amp) and torch.device(device).type == "cuda"
    total_batches = len(loader)
    progress_print_interval = max(1, min(50, total_batches // 20 or 1))
    printed_validation_progress = False

    print("Starting validation inference over {} batches...".format(total_batches), flush=True)

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader, start=1):
            images = images.to(torch.device(device), non_blocking=True)
            targets = targets.to(torch.device(device), non_blocking=True)
            with torch.cuda.amp.autocast(enabled=autocast_enabled):
                logits = model(images)

            maxk = min(5, logits.shape[-1])
            _, predictions = logits.topk(maxk, dim=1)
            correct = predictions.eq(targets.view(-1, 1))
            top1_correct += correct[:, :1].any(dim=1).sum().item()
            top5_correct += correct[:, :maxk].any(dim=1).sum().item()
            total += targets.numel()
            if (
                    batch_index == 1
                    or batch_index == total_batches
                    or batch_index % progress_print_interval == 0):
                progress_percent = 100.0 * batch_index / total_batches
                print(
                    (
                        "Validation progress: {:6.2f}% complete | "
                        "batch {:>4}/{} | images={:>6} | "
                        "top1={:6.2f}% | top5={:6.2f}%"
                    ).format(
                        progress_percent,
                        batch_index,
                        total_batches,
                        total,
                        100.0 * top1_correct / total if total else 0.0,
                        100.0 * top5_correct / total if total else 0.0,
                    ),
                    end="\r",
                    flush=True,
                )
                printed_validation_progress = True

    if printed_validation_progress:
        print()

    return {
        "validation_dir": str(validation_dir),
        "images_evaluated": int(total),
        "dataset_images": int(total_dataset_images),
        "top1_correct": int(top1_correct),
        "top5_correct": int(top5_correct),
        "top1_accuracy": float(top1_correct / total) if total else 0.0,
        "top5_accuracy": float(top5_correct / total) if total else 0.0,
        "top1_accuracy_percent": float(100.0 * top1_correct / total) if total else 0.0,
        "top5_accuracy_percent": float(100.0 * top5_correct / total) if total else 0.0,
    }


def save_metrics(metrics, output_metrics):
    import json

    with open(output_metrics, "w", encoding="utf-8") as output_file:
        json.dump(metrics, output_file, indent=2)
        output_file.write("\n")
    return metrics
