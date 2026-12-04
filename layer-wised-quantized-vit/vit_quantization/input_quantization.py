"""
Offline symmetric quantization for the main ViT/DeiT input.

This is a preprocessing step before fine-tuning. It reads all input tensors,
finds one global symmetric range, quantizes every input using the same scaling
factor, and saves integer-valued floating-point placeholders.
"""

import math
import os

import torch


def signed_symmetric_qrange(value_bitwidth):
    qmax = 2 ** (int(value_bitwidth) - 1) - 1
    qmin = -qmax - 1
    return qmin, qmax


def input_scaling_factor_from_range(symmetric_real_range, input_bitwidth):
    _, qmax = signed_symmetric_qrange(input_bitwidth)
    return max(float(symmetric_real_range), 1e-8) / qmax


def quantize_main_input(x, scaling_factor, input_bitwidth):
    qmin, qmax = signed_symmetric_qrange(input_bitwidth)
    scale = torch.as_tensor(scaling_factor, dtype=x.dtype, device=x.device)
    scale = torch.clamp(scale, min=1e-8)
    x_integer = torch.round(x / scale)
    x_integer = torch.clamp(x_integer, qmin, qmax)
    return x_integer


def dequantize_main_input(x_integer, scaling_factor):
    return x_integer.float() * float(scaling_factor)


def _combined_scale_for_granularity(input_scale, embedding_scale, granularity, columns):
    if granularity in ("per_row", "per_column"):
        if isinstance(embedding_scale, list):
            return [input_scale * float(scale) for scale in embedding_scale]
        return [input_scale * float(embedding_scale)] * columns
    if granularity == "per_tensor":
        return input_scale * float(embedding_scale)
    raise ValueError("granularity must be per_tensor, per_row, or per_column")


def _ceil_log2(value):
    value = int(value)
    if value <= 0:
        raise ValueError("ceil(log2(value)) requires a positive value")
    return int(math.ceil(math.log2(value)))


def _default_input_getter(batch):
    if torch.is_tensor(batch):
        return batch, None
    if isinstance(batch, dict):
        input_keys = ("input", "inputs", "image", "images", "pixel_values", "x")
        target_keys = ("target", "targets", "label", "labels", "y")
        x = next((batch[key] for key in input_keys if key in batch), None)
        y = next((batch[key] for key in target_keys if key in batch), None)
        if x is None:
            raise KeyError("could not find an input tensor in the batch dictionary")
        return x, y
    if isinstance(batch, (tuple, list)):
        if len(batch) == 0:
            raise ValueError("empty batch")
        x = batch[0]
        y = batch[1] if len(batch) > 1 else None
        return x, y
    raise TypeError("unsupported batch type: {}".format(type(batch).__name__))


def _to_cpu(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _read_all_inputs(data_loader, input_getter=None, device=None):
    input_getter = input_getter or _default_input_getter
    batches = []
    max_abs = torch.tensor(0.0)

    with torch.no_grad():
        for batch in data_loader:
            x, target = input_getter(batch)
            x_for_range = x.to(device) if device is not None else x
            batch_max = x_for_range.detach().float().abs().max().cpu()
            max_abs = torch.maximum(max_abs, batch_max)
            batches.append((x.detach().cpu(), _to_cpu(target)))

    return batches, float(torch.clamp(max_abs, min=1e-8).item())


def prequantize_main_inputs(data_loader, output_path, input_bitwidth=8,
                            input_getter=None, device=None):
    """
    Quantize all main input tensors with one shared signed symmetric scale.

    The scale is computed once from all inputs:

        symmetric_real_range = max(abs(all_inputs))
        scaling_factor = symmetric_real_range / (2 ** (input_bitwidth - 1) - 1)

    The saved checkpoint contains integer-valued floating-point input tensors
    and the single shared scaling factor needed to dequantize them during
    fine-tuning.
    """
    batches, symmetric_real_range = _read_all_inputs(
        data_loader,
        input_getter=input_getter,
        device=device,
    )
    scaling_factor = input_scaling_factor_from_range(
        symmetric_real_range,
        input_bitwidth,
    )
    qmin, qmax = signed_symmetric_qrange(input_bitwidth)

    quantized_batches = []
    for x, target in batches:
        quantized_batches.append({
            "input_integer": quantize_main_input(x, scaling_factor, input_bitwidth),
            "target": target,
        })

    checkpoint = {
        "input_bitwidth": int(input_bitwidth),
        "quantization_scheme": "symmetric",
        "signed": True,
        "granularity": "per_all_inputs",
        "symmetric_real_range": float(symmetric_real_range),
        "scaling_factor": float(scaling_factor),
        "zero_point": 0,
        "qmin": int(qmin),
        "qmax": int(qmax),
        "batches": quantized_batches,
    }

    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(checkpoint, output_path)
    return checkpoint


def update_model_input_config_from_prequantized(bit_config, checkpoint):
    input_config = bit_config.setdefault("model_input", {})
    input_config["input_bitwidth"] = int(checkpoint["input_bitwidth"])
    input_config["quantization_scheme"] = "symmetric"
    input_config["signed"] = True
    input_config["granularity"] = "per_all_inputs"
    input_config["symmetric_real_range"] = float(checkpoint["symmetric_real_range"])
    input_config["scaling_factor"] = float(checkpoint["scaling_factor"])
    input_config["zero_point"] = 0

    embedding_config = bit_config.get("patch_embed.proj.weight")
    embedding_projection_output_config = bit_config.get(
        "patch_embed.proj.output_requant",
        {},
    )
    token_bitwidth = int(
        embedding_projection_output_config.get(
            "output_bitwidth",
            bit_config.get("cls_token", {}).get("cls_token_bitwidth", 8),
        )
    )
    cls_config = bit_config.get("cls_token")
    if cls_config is not None:
        cls_config["cls_token_bitwidth"] = token_bitwidth
        cls_config["source_scale_param"] = "patch_embed.proj.output_requant"
        cls_config["scaling_mode"] = "from_embedding_projection_output_requant"
        cls_config["scaling_factor"] = (
            "patch_embed.proj.output_requant.scaling_factor"
        )

    for derived_config, extra_bitwidth in (
        (bit_config.get("patch_embed.proj.bias"), 0),
    ):
        if embedding_config is None or derived_config is None:
            continue
        embedding_weight_scale = embedding_config["embedding_weight_scaling_factor"]
        input_scale = float(checkpoint["scaling_factor"])
        input_bitwidth = int(checkpoint["input_bitwidth"])
        embedding_weight_bitwidth = int(embedding_config["embedding_weight_bitwidth"])
        if derived_config is bit_config.get("patch_embed.proj.bias"):
            multiplication_count = int(
                derived_config.get("embedding_projection_multiplication_count", 1)
            )
            extra_bitwidth = _ceil_log2(multiplication_count)
            derived_config["embedding_projection_accumulation_bitwidth"] = (
                extra_bitwidth
            )
        derived_bitwidth = (
            input_bitwidth + embedding_weight_bitwidth + extra_bitwidth
        )
        derived_config["embedding_bias_bitwidth"] = derived_bitwidth
        derived_config["quantization_scheme"] = "symmetric"
        derived_config["signed"] = True
        derived_config["granularity"] = embedding_config[
            "embedding_weight_scaling_granularity"
        ]
        columns = (
            len(derived_config["scaling_factor"])
            if isinstance(derived_config["scaling_factor"], list)
            else 1
        )
        derived_config["scaling_factor"] = _combined_scale_for_granularity(
            input_scale,
            embedding_weight_scale,
            derived_config["granularity"],
            columns,
        )
    pos_config = bit_config.get("pos_embed")
    if pos_config is not None:
        pos_config["pos_embed_bitwidth"] = token_bitwidth
        pos_config["source_scale_param"] = "patch_embed.proj.output_requant"
        pos_config["scaling_mode"] = "from_embedding_projection_output_requant"
        pos_config["scaling_factor"] = (
            "patch_embed.proj.output_requant.scaling_factor"
        )
    return bit_config


class QuantizedMainInputDataset(torch.utils.data.Dataset):
    """
    Dataset view over saved prequantized main-input placeholders.
    """

    def __init__(self, checkpoint_path, dequantize=True):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.input_bitwidth = int(checkpoint["input_bitwidth"])
        self.scaling_factor = float(checkpoint["scaling_factor"])
        self.symmetric_real_range = float(checkpoint["symmetric_real_range"])
        self.batches = checkpoint["batches"]
        self.dequantize = bool(dequantize)

    def __len__(self):
        return sum(item["input_integer"].shape[0] for item in self.batches)

    def __getitem__(self, index):
        for item in self.batches:
            batch_size = item["input_integer"].shape[0]
            if index >= batch_size:
                index -= batch_size
                continue

            x = item["input_integer"][index]
            if self.dequantize:
                x = dequantize_main_input(x, self.scaling_factor)
            target = item["target"]
            if target is None:
                return x
            if torch.is_tensor(target) and target.shape[0] == batch_size:
                return x, target[index]
            return x, target

        raise IndexError("index out of range")
