"""
Symmetric quantization configuration for the DeiT/ViT embedding-to-LayerNorm path.

Each weight entry is keyed by a logical parameter name and contains:

    <name>_bitwidth: integer width for the quantized value
    quantization_scheme: always "symmetric"
    granularity: "per_tensor" or "per_row"
    scaling_factor: materialized scale for the configured value
    scaling_mode: optional "calibration" or "trainable" scale mode
    symmetric_real_range: optional real range used to derive scaling_factor

This file configures quantization from the model input through the transformer
blocks, the final LayerNorm, MLP projections, and the classification head.

The raw model input is quantized with one signed symmetric scale shared by all
input images and stores integer-valued floating-point placeholders.

Embedding weights support two granularities:

    per_tensor: one range/scale for the whole patch_embed.proj.weight tensor
    per_row: one range/scale for each embedding output filter/row

For DeiT-Tiny, per_row has embed_dim = 192 ranges.
Embedding weight scaling mode can be:

    calibration: range is max(abs(weight)) and remains fixed
    trainable: step size is initialized from max(abs(weight)) on first use and learned

CLS quantization follows output-requantization bitwidth when enabled, otherwise
uses input bits + weight bits + ceil(log2(patch features)) + one bias-addition bit.
Tensor/channel source scales are shared. Patch-row source scales initialize
independent learned CLS scales from their detached first-batch row mean.
Position embeddings share concatenated-token scales and bitwidth from output
requantization when enabled, or from the accumulator and CLS when disabled.
The embedding projection bias uses
the product of the input scale and embedding weight scale, but stores only the
final materialized quantization configuration. The embedding projection bias bitwidth is
input_bitwidth + embedding_weight_bitwidth +
ceil(log2(embedding_projection_multiplication_count)).

The first LayerNorm function is selected separately from quantization. Each
entry is keyed like:

    blocks.N.norm1

and contains layernorm_function, which can be "original", "I_ViT_layernorm", "I_BERT_layernorm", or "Model_2". layernorm_default_function is always required. If
build_vit_config uses layernorm_function_assignment_mode="global", that default
function is used for every blocks.N.norm1. If it uses
layernorm_function_assignment_mode="standalone", each blocks.N.norm1 starts
from layernorm_default_function and can be overridden by
standalone_layernorm_function_overrides.

First-LayerNorm input and post-First-LayerNorm requantization are configured
separately from LayerNorm weights. Each requantization entry is keyed like:

    blocks.N.norm1.input_requant
    blocks.N.norm1.output_requant
    blocks.N.norm2.input_requant
    blocks.N.norm2.output_requant

The input entry contains layernorm_input_bitwidth, quantization_scheme,
granularity, and scaling_mode. The input requantization granularity is always
"per_tensor". The post-norm1 output entry contains layernorm_output_bitwidth,
quantization_scheme, granularity, and scaling_mode. For post-norm1 output requantization,
granularity can be "per_tensor" or "per_channel"; per_channel means one
range/scale per final hidden channel.
The second LayerNorm output entry uses the same quantization behavior as
post-norm1 output, but stores second_layernorm_output_bitwidth.
Calibration mode measures every fine-tuning batch and keeps the maximum
observed range. Trainable mode uses the first fine-tuning batch to initialize
the range, then updates it by loss gradients.

The same type of weight quantization configuration is used after the first
LayerNorm path for Wq, Wk, Wv, Wo, and the first MLP projection, but each one
is configured separately:

    blocks.N.attn.q.weight
    blocks.N.attn.k.weight
    blocks.N.attn.v.weight
    blocks.N.attn.proj.weight
    blocks.N.mlp.fc1.weight

The Q, K, and V requantizers use the same type of quantization parameters:

    blocks.N.attn.q.requant
    blocks.N.attn.k.requant
    blocks.N.attn.v.requant

The QK^T attention score matrix is configured after Q and K are calculated:

    blocks.N.attn.qkt.requant

QK^T requantization granularity can be:

    per_tensor: one range/scale for all batches, heads, and token scores
    per_head: one range/scale for each attention head
    per_row: one range/scale for each query-token row
"""

import math

DEFAULT_EMBEDDING_WEIGHT_BITWIDTH = 8
DEFAULT_INPUT_BITWIDTH = 8
DEFAULT_LAYERNORM_INPUT_BITWIDTH = 8
DEFAULT_LAYERNORM_OUTPUT_BITWIDTH = 8
DEFAULT_QKT_BITWIDTH = 8
DEFAULT_SOFTMAX_OUTPUT_BITWIDTH = 8
DEFAULT_ATTENTION_VALUE_BITWIDTH = 8
DEFAULT_MLP_FC1_OUTPUT_BITWIDTH = 8
DEFAULT_GELU_OUTPUT_BITWIDTH = 8
DEFAULT_CLASSIFICATION_HEAD_NUM_CLASSES = 1000
DEFAULT_SCALING_FACTOR = 1.0
DEFAULT_INPUT_CHANNELS = 3
DEFAULT_PATCH_SIZE = 16
DEFAULT_EMBEDDING_PROJECTION_MULTIPLICATION_COUNT = (
    DEFAULT_INPUT_CHANNELS * DEFAULT_PATCH_SIZE * DEFAULT_PATCH_SIZE
)
MODEL_INPUT_CONFIG_KEY = "model_input"
SUPPORTED_LAYERNORM_OUTPUT_REQUANT_GRANULARITIES = ("per_tensor", "per_column", "per_row")
SUPPORTED_QKT_REQUANT_GRANULARITIES = ("per_tensor", "per_head", "per_row_per_tensor", "per_row_per_head")
SUPPORTED_SOFTMAX_OUTPUT_REQUANT_GRANULARITIES = (
    "per_tensor", "per_head", "per_channel",
)
SUPPORTED_ATTENTION_VALUE_REQUANT_GRANULARITIES = ("per_tensor",)
SUPPORTED_LAYERNORM_FUNCTIONS = (
    "original", "I_ViT_layernorm", "I_BERT_layernorm", "Model_2",
)
SUPPORTED_LAYERNORM_FUNCTION_ASSIGNMENT_MODES = ("global", "standalone")
SUPPORTED_SOFTMAX_FUNCTIONS = (
    "original", "I_ViT_softmax", "I_ViT_softmax_unsigned", "I_BERT_softmax", "Model_2",
)
SUPPORTED_SOFTMAX_FUNCTION_ASSIGNMENT_MODES = ("global", "standalone")
SUPPORTED_GELU_FUNCTIONS = (
    "original", "I_ViT_gelu", "I_BERT_gelu", "Model_2",
)
SUPPORTED_GELU_FUNCTION_ASSIGNMENT_MODES = ("global", "standalone")
LAYER_NORM_GLOBAL_MODE = "global"
LAYER_NORM_STANDALONE_MODE = "standalone"
SOFTMAX_GLOBAL_MODE = "global"
SOFTMAX_STANDALONE_MODE = "standalone"
GELU_GLOBAL_MODE = "global"
GELU_STANDALONE_MODE = "standalone"
SUPPORTED_VIT_MODELS = {
    "deit_tiny": {
        "embed_dim": 192,
        "depth": 12,
        "mlp_hidden_dim": 768,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "patch_size": DEFAULT_PATCH_SIZE,
    },
    "deit_small": {
        "embed_dim": 384,
        "depth": 12,
        "mlp_hidden_dim": 1536,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "patch_size": DEFAULT_PATCH_SIZE,
    },
    "deit_base": {
        "embed_dim": 768,
        "depth": 12,
        "mlp_hidden_dim": 3072,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "patch_size": DEFAULT_PATCH_SIZE,
    },
    "vit_tiny": {
        "embed_dim": 192,
        "depth": 12,
        "mlp_hidden_dim": 768,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "patch_size": DEFAULT_PATCH_SIZE,
    },
    "vit_small": {
        "embed_dim": 384,
        "depth": 12,
        "mlp_hidden_dim": 1536,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "patch_size": DEFAULT_PATCH_SIZE,
    },
    "vit_base": {
        "embed_dim": 768,
        "depth": 12,
        "mlp_hidden_dim": 3072,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "patch_size": DEFAULT_PATCH_SIZE,
    },
}


def _scaling_for_granularity(scaling_factor, granularity, values):
    if granularity == "per_tensor":
        return float(scaling_factor)
    if granularity in ("per_row", "per_column"):
        if isinstance(scaling_factor, list):
            if len(scaling_factor) != values:
                raise ValueError(
                    "{} scaling_factor length must match configured values".format(
                        granularity
                    )
                )
            return [float(v) for v in scaling_factor]
        return [float(scaling_factor)] * values
    raise ValueError("unknown granularity: {}".format(granularity))


def _symmetric_range_from_tensor(weight, granularity):
    import torch

    with torch.no_grad():
        w = weight.detach().float().cpu()
        if granularity == "per_tensor":
            return float(torch.clamp(w.abs().max(), min=1e-8).item())
        if granularity == "per_row":
            if w.dim() == 2:
                max_abs = w.abs().max(dim=1).values
            elif w.dim() == 4:
                max_abs = w.abs().amax(dim=(1, 2, 3))
            else:
                raise ValueError("per_row granularity expects a 2D or 4D weight tensor")
            max_abs = torch.clamp(max_abs, min=1e-8)
            return [float(v) for v in max_abs.tolist()]
        if granularity == "per_column":
            if w.dim() != 2:
                raise ValueError("per_column granularity expects a 2D tensor")
            max_abs = torch.clamp(w.abs().max(dim=0).values, min=1e-8)
            return [float(v) for v in max_abs.tolist()]
        raise ValueError("unknown granularity: {}".format(granularity))


def _symmetric_scaling_from_range(symmetric_real_range, value_bitwidth):
    qmax = 2 ** (value_bitwidth - 1) - 1
    if isinstance(symmetric_real_range, list):
        return [max(abs(float(v)), 1e-8) / qmax for v in symmetric_real_range]
    return max(abs(float(symmetric_real_range)), 1e-8) / qmax


def _symmetric_scaling_from_tensor(weight, value_bitwidth, granularity):
    real_range = _symmetric_range_from_tensor(weight, granularity)
    return _symmetric_scaling_from_range(real_range, value_bitwidth)


def _embedding_projection_multiplication_count(model_spec):
    input_channels = int(model_spec.get("input_channels", DEFAULT_INPUT_CHANNELS))
    patch_size = model_spec.get("patch_size", DEFAULT_PATCH_SIZE)
    if isinstance(patch_size, (list, tuple)):
        patch_height, patch_width = patch_size
    else:
        patch_height = patch_size
        patch_width = patch_size
    return int(input_channels) * int(patch_height) * int(patch_width)


def _ceil_log2(value):
    value = int(value)
    if value <= 0:
        raise ValueError("ceil(log2(value)) requires a positive value")
    return int(math.ceil(math.log2(value)))


def _layernorm_input_requant(layernorm_input_bitwidth=DEFAULT_LAYERNORM_INPUT_BITWIDTH,
                             scaling_mode="calibration",
                             enable="enable",
                             granularity="per_tensor"):
    if enable not in ("enable", "disable"):
        raise ValueError("layernorm input enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown layernorm input scaling mode: {}".format(scaling_mode))
    if granularity not in ("per_tensor", "per_channel", "per_column", "per_row"):
        raise ValueError("layernorm input granularity must be per_tensor, per_column, or per_row")
    return {
        "enable": enable,
        "layernorm_input_bitwidth": layernorm_input_bitwidth,
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "scaling_mode": scaling_mode,
    }


def _second_layernorm_input_requant(second_layernorm_input_bitwidth=16,
                                    scaling_mode="calibration", enable="enable",
                                    granularity="per_tensor"):
    if int(second_layernorm_input_bitwidth) < 2:
        raise ValueError('Second LayerNorm input bitwidth must be >= 2')
    if granularity not in ('per_tensor', 'per_row'):
        raise ValueError('Second LayerNorm input granularity must be per_tensor or per_row')
    entry = _layernorm_input_requant(second_layernorm_input_bitwidth, scaling_mode, enable, granularity)
    entry['second_layernorm_input_bitwidth'] = entry.pop('layernorm_input_bitwidth')
    return entry


def _layernorm_function(layernorm_function="original"):
    if layernorm_function not in SUPPORTED_LAYERNORM_FUNCTIONS:
        raise ValueError("unknown layernorm function: {}".format(layernorm_function))
    return {
        "layernorm_function": layernorm_function,
    }


def _resolve_layernorm_function(layernorm_function_assignment_mode,
                                layernorm_default_function,
                                standalone_layernorm_functions,
                                block_idx):
    if layernorm_function_assignment_mode == LAYER_NORM_GLOBAL_MODE:
        return layernorm_default_function
    return standalone_layernorm_functions[block_idx]


def _init_standalone_layernorm_functions(
        layernorm_default_function,
        standalone_layernorm_function_overrides,
        depth):
    _layernorm_function(layernorm_default_function)
    initialized_functions = [layernorm_default_function] * depth
    if standalone_layernorm_function_overrides is None:
        return initialized_functions
    if isinstance(standalone_layernorm_function_overrides, dict):
        for block_idx, layernorm_function in standalone_layernorm_function_overrides.items():
            if block_idx < 0 or block_idx >= depth:
                raise ValueError("standalone layernorm block index is out of range")
            _layernorm_function(layernorm_function)
            initialized_functions[block_idx] = layernorm_function
        return initialized_functions
    if isinstance(standalone_layernorm_function_overrides, (list, tuple)):
        if len(standalone_layernorm_function_overrides) != depth:
            raise ValueError(
                "standalone_layernorm_function_overrides length must match transformer depth"
            )
        for layernorm_function in standalone_layernorm_function_overrides:
            _layernorm_function(layernorm_function)
        return list(standalone_layernorm_function_overrides)
    raise TypeError(
        "standalone_layernorm_function_overrides must be None, dict, list, or tuple"
    )


def _softmax_function(softmax_function="original"):
    if softmax_function not in SUPPORTED_SOFTMAX_FUNCTIONS:
        raise ValueError("unknown softmax function: {}".format(softmax_function))
    return {
        "softmax_function": softmax_function,
    }


def _resolve_softmax_function(softmax_function_assignment_mode,
                              softmax_default_function,
                              standalone_softmax_functions,
                              block_idx):
    if softmax_function_assignment_mode == SOFTMAX_GLOBAL_MODE:
        return softmax_default_function
    return standalone_softmax_functions[block_idx]


def _init_standalone_softmax_functions(
        softmax_default_function,
        standalone_softmax_function_overrides,
        depth):
    _softmax_function(softmax_default_function)
    initialized_functions = [softmax_default_function] * depth
    if standalone_softmax_function_overrides is None:
        return initialized_functions
    if isinstance(standalone_softmax_function_overrides, dict):
        for block_idx, softmax_function in standalone_softmax_function_overrides.items():
            if block_idx < 0 or block_idx >= depth:
                raise ValueError("standalone softmax block index is out of range")
            _softmax_function(softmax_function)
            initialized_functions[block_idx] = softmax_function
        return initialized_functions
    if isinstance(standalone_softmax_function_overrides, (list, tuple)):
        if len(standalone_softmax_function_overrides) != depth:
            raise ValueError(
                "standalone_softmax_function_overrides length must match transformer depth"
            )
        for softmax_function in standalone_softmax_function_overrides:
            _softmax_function(softmax_function)
        return list(standalone_softmax_function_overrides)
    raise TypeError(
        "standalone_softmax_function_overrides must be None, dict, list, or tuple"
    )


def _gelu_function(gelu_function="original"):
    if gelu_function not in SUPPORTED_GELU_FUNCTIONS:
        raise ValueError("unknown gelu function: {}".format(gelu_function))
    return {
        "gelu_function": gelu_function,
    }


def _resolve_gelu_function(gelu_function_assignment_mode,
                           gelu_default_function,
                           standalone_gelu_functions,
                           block_idx):
    if gelu_function_assignment_mode == GELU_GLOBAL_MODE:
        return gelu_default_function
    return standalone_gelu_functions[block_idx]


def _init_standalone_gelu_functions(
        gelu_default_function,
        standalone_gelu_function_overrides,
        depth):
    _gelu_function(gelu_default_function)
    initialized_functions = [gelu_default_function] * depth
    if standalone_gelu_function_overrides is None:
        return initialized_functions
    if isinstance(standalone_gelu_function_overrides, dict):
        for block_idx, gelu_function in standalone_gelu_function_overrides.items():
            if block_idx < 0 or block_idx >= depth:
                raise ValueError("standalone gelu block index is out of range")
            _gelu_function(gelu_function)
            initialized_functions[block_idx] = gelu_function
        return initialized_functions
    if isinstance(standalone_gelu_function_overrides, (list, tuple)):
        if len(standalone_gelu_function_overrides) != depth:
            raise ValueError(
                "standalone_gelu_function_overrides length must match transformer depth"
            )
        for gelu_function in standalone_gelu_function_overrides:
            _gelu_function(gelu_function)
        return list(standalone_gelu_function_overrides)
    raise TypeError(
        "standalone_gelu_function_overrides must be None, dict, list, or tuple"
    )


def _layernorm_output_requant(
        layernorm_output_bitwidth=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
        scaling_mode="calibration",
        granularity="per_tensor",
        enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("layernorm output enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown layernorm output scaling mode: {}".format(
            scaling_mode
        ))
    if granularity not in ("per_tensor", "per_row"):
        raise ValueError("First LayerNorm output supports only per_tensor or per_row; got: {}".format(
            granularity
        ))
    return {
        "enable": enable,
        "layernorm_output_bitwidth": layernorm_output_bitwidth,
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "scaling_mode": scaling_mode,
    }


def _projection_output_requant(
        output_bitwidth=DEFAULT_LAYERNORM_INPUT_BITWIDTH,
        scaling_mode="calibration", enable="enable", granularity="per_tensor",
        quantization_mode="independent", exponent_bitwidth=4):
    if quantization_mode not in ('independent', 'dependent'):
        raise ValueError('embedding output quantization mode must be independent or dependent')
    supported = ('per_tensor', 'per_column') if quantization_mode == 'independent' else (
        'per_tensor', 'per_column', 'per_row', 'per_row_per_column')
    if granularity not in supported:
        raise ValueError('unsupported embedding output granularity')
    if enable not in ('enable', 'disable'):
        raise ValueError('projection output enable must be enable or disable')
    if type(exponent_bitwidth) is not int or not 1 <= exponent_bitwidth <= 6:
        raise ValueError('embedding output exponent bitwidth must be between 1 and 6')
    if int(output_bitwidth) < 2:
        raise ValueError('embedding output bitwidth must be at least 2')
    supported_modes = ('calibration', 'trainable') if quantization_mode == 'independent' else ('detached', 'trainable')
    if scaling_mode not in supported_modes:
        raise ValueError('unsupported embedding output scaling mode for '+quantization_mode)
    return {
        'enable': enable, 'output_bitwidth': int(output_bitwidth),
        'quantization_scheme': 'symmetric', 'signed': True,
        'granularity': granularity, 'scaling_mode': scaling_mode,
        'quantization_mode': quantization_mode, 'exponent_bitwidth': exponent_bitwidth,
    }


def _second_layernorm_output_requant(
        second_layernorm_output_bitwidth=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
        scaling_mode="calibration",
        granularity="per_tensor",
        enable="enable", final_output=False):
    if enable not in ("enable", "disable"):
        raise ValueError("second layernorm output enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown second layernorm output scaling mode: {}".format(
            scaling_mode
        ))
    if granularity not in (SUPPORTED_LAYERNORM_OUTPUT_REQUANT_GRANULARITIES if final_output else ("per_tensor", "per_row")):
        raise ValueError("unknown second layernorm output granularity: {}".format(
            granularity
        ))
    return {
        "enable": enable,
        "second_layernorm_output_bitwidth": int(second_layernorm_output_bitwidth),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "scaling_mode": scaling_mode,
    }


def _qkt_requant(qkt_bitwidth=DEFAULT_QKT_BITWIDTH,
                 scaling_mode="trainable",
                 granularity="per_tensor",
                 enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("qkt enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown qkt scaling mode: {}".format(scaling_mode))
    if granularity not in SUPPORTED_QKT_REQUANT_GRANULARITIES:
        raise ValueError("unknown qkt granularity: {}".format(granularity))
    return {
        "enable": enable,
        "qkt_bitwidth": qkt_bitwidth,
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "scaling_mode": scaling_mode,
    }


def _softmax_output_requant(
        softmax_output_bitwidth=DEFAULT_SOFTMAX_OUTPUT_BITWIDTH,
        scaling_mode="trainable",
        granularity="per_tensor",
        enable="enable", quantization_scheme="uniform", scaling_initialization_multiplier=1.0):
    if not 0 < scaling_initialization_multiplier < float('inf'):
        raise ValueError('Softmax scaling initialization multiplier must be finite and positive')
    if quantization_scheme not in ("uniform", "logarithmic"):
        raise ValueError("unknown softmax output quantization scheme")
    if enable not in ("enable", "disable"):
        raise ValueError("softmax output enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown softmax output scaling mode: {}".format(
            scaling_mode
        ))
    if granularity not in SUPPORTED_SOFTMAX_OUTPUT_REQUANT_GRANULARITIES:
        raise ValueError("unknown softmax output granularity: {}".format(
            granularity
        ))
    return {
        "enable": enable,
        "softmax_output_bitwidth": softmax_output_bitwidth,
        "scaling_initialization_multiplier": float(scaling_initialization_multiplier),
        "quantization_scheme": quantization_scheme, "signed": False,
        "granularity": granularity,
        "softmax_output_scaling_mode": scaling_mode,
    }


def _attention_value_requant(
        attention_value_bitwidth=DEFAULT_ATTENTION_VALUE_BITWIDTH,
        scaling_mode="trainable",
        granularity="per_tensor",
        enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("attention value enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown attention value scaling mode: {}".format(
            scaling_mode
        ))
    if granularity not in SUPPORTED_ATTENTION_VALUE_REQUANT_GRANULARITIES:
        raise ValueError("unknown attention value granularity: {}".format(
            granularity
        ))
    return {
        "enable": enable,
        "attention_value_bitwidth": attention_value_bitwidth,
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "attention_value_scaling_mode": scaling_mode,
    }


def _mlp_fc1_output_requant(
        mlp_fc1_output_bitwidth=DEFAULT_MLP_FC1_OUTPUT_BITWIDTH,
        scaling_mode="calibration",
        enable="enable", granularity="per_tensor"):
    if granularity not in ("per_tensor", "per_column"):
        raise ValueError("FC1 output granularity must be per_tensor or per_column")
    if enable not in ("enable", "disable"):
        raise ValueError("mlp fc1 output enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown mlp fc1 output scaling mode: {}".format(
            scaling_mode
        ))
    return {
        "enable": enable,
        "mlp_fc1_output_bitwidth": int(mlp_fc1_output_bitwidth),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "scaling_mode": scaling_mode,
    }


def _gelu_output_requant(
        gelu_output_bitwidth=DEFAULT_GELU_OUTPUT_BITWIDTH,
        scaling_mode="calibration",
        enable="enable", granularity="per_tensor", quantization_scheme="uniform", scaling_initialization_multiplier=1.0):
    if not 0 < scaling_initialization_multiplier < float('inf'):
        raise ValueError('GELU scaling initialization multiplier must be finite and positive')
    if quantization_scheme not in ("uniform", "signed-logarithmic", "unsigned-logarithmic"):
        raise ValueError("unknown GELU output quantization scheme")
    if enable not in ("enable", "disable"):
        raise ValueError("gelu output enable must be enable or disable")
    if scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown gelu output scaling mode: {}".format(
            scaling_mode
        ))
    if granularity != "per_tensor":
        raise ValueError("GELU output granularity must be per_tensor")
    return {
        "enable": enable,
        "gelu_output_bitwidth": int(gelu_output_bitwidth),
        "scaling_initialization_multiplier": float(scaling_initialization_multiplier),
        "quantization_scheme": quantization_scheme, "signed": quantization_scheme != "unsigned-logarithmic",
        "granularity": granularity, "scaling_mode": scaling_mode,
    }


def _wo_output_requant(layernorm_input_config, source_scale_param,
                       enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("wo output enable must be enable or disable")
    if enable == 'enable' and layernorm_input_config.get('enable', 'enable') != 'enable':
        raise ValueError('wo-output-requant requires first-layernorm-input-requant')
    return {
        "enable": enable,
        "wo_output_bitwidth": int(layernorm_input_config["layernorm_input_bitwidth"]),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": layernorm_input_config["granularity"],
        "scaling_mode": "inherited",
        "scaling_factor": "from_first_layernorm_input_requant", "source_scale_param": source_scale_param,
    }


def _mlp_fc2_output_requant(second_layernorm_input_config, source_scale_param,
                            enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("mlp fc2 output enable must be enable or disable")
    if enable == 'enable' and second_layernorm_input_config.get('enable', 'enable') != 'enable':
        raise ValueError('mlp-fc2-output-requant requires second-layernorm-input-requant')
    return {
        "enable": enable,
        "mlp_fc2_output_bitwidth": int(
            second_layernorm_input_config["second_layernorm_input_bitwidth"]
        ),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": second_layernorm_input_config["granularity"],
        "scaling_mode": "inherited",
        "scaling_factor": "from_second_layernorm_input_requant", "source_scale_param": source_scale_param,
    }


def _per_tensor(embedding_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                scaling_factor=DEFAULT_SCALING_FACTOR,
                scaling_mode=None, symmetric_real_range=None):
    entry = {
        "embedding_weight_bitwidth": embedding_weight_bitwidth,
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": "per_tensor", "scaling_factor": _scaling_for_granularity(
            scaling_factor, "per_tensor", 1
        ),
    }
    if scaling_mode is not None:
        entry["scaling_mode"] = scaling_mode
    if symmetric_real_range is not None:
        entry["symmetric_real_range"] = float(symmetric_real_range)
        entry["scaling_factor"] = _symmetric_scaling_from_range(
            symmetric_real_range, embedding_weight_bitwidth
        )
    return entry


def _per_row(rows,
             embedding_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
             scaling_factor=DEFAULT_SCALING_FACTOR,
             scaling_mode=None, symmetric_real_range=None):
    entry = {
        "embedding_weight_bitwidth": embedding_weight_bitwidth,
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": "per_row", "scaling_factor": _scaling_for_granularity(
            scaling_factor, "per_row", rows
        ),
    }
    if scaling_mode is not None:
        entry["scaling_mode"] = scaling_mode
    if symmetric_real_range is not None:
        if not isinstance(symmetric_real_range, list):
            symmetric_real_range = [float(symmetric_real_range)] * rows
        if len(symmetric_real_range) != rows:
            raise ValueError("per-row symmetric_real_range length must match rows")
        entry["symmetric_real_range"] = [float(v) for v in symmetric_real_range]
        entry["scaling_factor"] = _symmetric_scaling_from_range(
            entry["symmetric_real_range"], embedding_weight_bitwidth
        )
    return entry


def _embedding_weight(columns,
                      embedding_weight_bitwidth,
                      embedding_weight_scaling_factor,
                      embedding_weight_scaling_granularity,
                      embedding_weight_scaling_mode,
                      enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("embedding weight enable must be enable or disable")
    if embedding_weight_scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown embedding weight scaling mode: {}".format(
            embedding_weight_scaling_mode
        ))
    if embedding_weight_scaling_granularity == "per_tensor":
        entry = _per_tensor(
            embedding_weight_bitwidth,
            embedding_weight_scaling_factor,
            scaling_mode=embedding_weight_scaling_mode,
        )
        entry["embedding_weight_scaling_granularity"] = entry.pop("granularity")
        entry["embedding_weight_scaling_factor"] = entry.pop("scaling_factor")
        entry["embedding_weight_scaling_mode"] = entry.pop("scaling_mode")
        entry["enable"] = enable
        return entry
    if embedding_weight_scaling_granularity == "per_row":
        entry = _per_row(
            columns,
            embedding_weight_bitwidth,
            embedding_weight_scaling_factor,
            scaling_mode=embedding_weight_scaling_mode,
        )
        entry["embedding_weight_scaling_granularity"] = "per_row"
        entry["embedding_weight_scaling_factor"] = entry.pop("scaling_factor")
        entry["embedding_weight_scaling_mode"] = entry.pop("scaling_mode")
        entry.pop("granularity")
        entry["enable"] = enable
        return entry
    raise ValueError("unknown embedding weight granularity: {}".format(
        embedding_weight_scaling_granularity
    ))


def _qkv_projection_weight(columns,
                           weight_name,
                           weight_bitwidth,
                           weight_scaling_factor,
                           weight_scaling_granularity,
                           weight_scaling_mode,
                           enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("{} enable must be enable or disable".format(weight_name))
    if weight_scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown {} scaling mode: {}".format(
            weight_name,
            weight_scaling_mode,
        ))
    if weight_scaling_granularity not in ("per_tensor", "per_row"):
        raise ValueError("unknown {} scaling granularity: {}".format(
            weight_name,
            weight_scaling_granularity,
        ))
    return {
        "enable": enable,
        "{}_bitwidth".format(weight_name): int(weight_bitwidth),
        "quantization_scheme": "symmetric", "signed": True,
        "{}_scaling_granularity".format(weight_name): (
            weight_scaling_granularity
        ),
        "{}_scaling_factor".format(weight_name): _scaling_for_granularity(
            weight_scaling_factor,
            weight_scaling_granularity,
            columns,
        ),
        "{}_scaling_mode".format(weight_name): weight_scaling_mode,
    }


def _projection_weight(columns,
                       weight_bitwidth,
                       weight_scaling_factor,
                       weight_scaling_granularity,
                       weight_scaling_mode,
                       enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("weight enable must be enable or disable")
    if weight_scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown weight scaling mode: {}".format(
            weight_scaling_mode
        ))
    if weight_scaling_granularity not in ("per_tensor", "per_row"):
        raise ValueError("unknown weight scaling granularity: {}".format(
            weight_scaling_granularity
        ))
    return {
        "enable": enable,
        "weight_bitwidth": int(weight_bitwidth),
        "quantization_scheme": "symmetric", "signed": True,
        "weight_scaling_granularity": weight_scaling_granularity,
        "weight_scaling_factor": _scaling_for_granularity(
            weight_scaling_factor,
            weight_scaling_granularity,
            columns,
        ),
        "weight_scaling_mode": weight_scaling_mode,
    }


def _qkv_projection_requant(columns,
                                   qkv_bitwidth,
                                   qkv_scaling_factor,
                                   qkv_scaling_granularity,
                                   qkv_scaling_mode,
                                   enable="enable", num_heads=None):
    if enable not in ("enable", "disable"):
        raise ValueError("qkv enable must be enable or disable")
    if qkv_scaling_mode not in ("calibration", "trainable"):
        raise ValueError("unknown qkv scaling mode: {}".format(
            qkv_scaling_mode
        ))
    if qkv_scaling_granularity not in ("per_tensor", "per_column", "per_head", "per_row_per_head", "per_row_per_tensor"):
        raise ValueError("unknown qkv scaling granularity: {}".format(
            qkv_scaling_granularity
        ))
    if qkv_scaling_granularity in ('per_head', 'per_row_per_head') and (not num_heads or columns % num_heads):
        raise ValueError('per_head QKV requires a head count dividing the feature count')
    return {
        "enable": enable,
        "qkv_bitwidth": int(qkv_bitwidth),
        "num_heads": num_heads,
        "quantization_scheme": "symmetric", "signed": True,
        "qkv_scaling_granularity": qkv_scaling_granularity,
        "qkv_scaling_factor": _scaling_for_granularity(
            qkv_scaling_factor,
            ('per_column' if qkv_scaling_granularity == 'per_head' else
             'per_tensor' if qkv_scaling_granularity in ('per_row_per_head', 'per_row_per_tensor', 'per_tensor') else qkv_scaling_granularity),
            num_heads if qkv_scaling_granularity == 'per_head' else columns,
        ),
        "qkv_scaling_mode": qkv_scaling_mode,
    }


def _input_accumulator_scale(scale):
    # Match the embedding wrapper's common bias scale for spatial input scales.
    if isinstance(scale, (list, tuple)):
        return max(_input_accumulator_scale(value) for value in scale)
    return float(scale)


def _combine_input_embedding_weight_scales(input_scaling_factor,
                                           embedding_weight_scaling_factor,
                                           columns):
    input_scaling_factor = _input_accumulator_scale(input_scaling_factor)
    if isinstance(embedding_weight_scaling_factor, list):
        if len(embedding_weight_scaling_factor) != columns:
            raise ValueError("embedding weight scale length must match columns")
        return [
            input_scaling_factor * float(v)
            for v in embedding_weight_scaling_factor
        ]
    return [input_scaling_factor * float(embedding_weight_scaling_factor)] * columns


def _combined_scale_for_granularity(input_scaling_factor,
                                    embedding_weight_scaling_factor,
                                    granularity,
                                    columns):
    if granularity in ("per_row", "per_column"):
        return _combine_input_embedding_weight_scales(
            input_scaling_factor,
            embedding_weight_scaling_factor,
            columns,
        )
    if granularity == "per_tensor":
        return _input_accumulator_scale(input_scaling_factor) * float(embedding_weight_scaling_factor)
    raise ValueError("granularity must be per_tensor, per_row, or per_column")


def _cls_token(input_bitwidth, embedding_weight_bitwidth, columns,
               output_config, multiplication_count, source_granularity,
               enable="enable", scaling_mode="detached"):
    if enable not in ("enable", "disable"):
        raise ValueError("cls token enable must be enable or disable")
    if scaling_mode not in ('detached', 'trainable'):
        raise ValueError('cls token scaling mode must be detached or trainable')
    output_enabled = output_config['enable'] == 'enable'
    granularity = output_config['granularity'] if output_enabled else source_granularity
    independent = granularity in ('per_row', 'per_row_per_column')
    source = 'patch_embed.proj.output_requant' if output_enabled else 'patch_embed.proj.accumulator'
    bitwidth = (output_config['output_bitwidth'] if output_enabled else
                int(input_bitwidth) + int(embedding_weight_bitwidth)
                + int(math.ceil(math.log2(multiplication_count))) + 1)
    return {
        'enable': enable, 'cls_token_bitwidth': bitwidth,
        'granularity': 'per_column' if granularity in ('per_column', 'per_row_per_column') else 'per_tensor',
        'source_granularity': granularity,
        'quantization_scheme': 'symmetric_uniform', 'signed': True,
        'scale_policy': 'independent_patch_mean' if independent else 'shared',
        'scaling_mode': 'trainable' if independent else (output_config['scaling_mode'] if output_enabled else scaling_mode),
        'dependency_scaling_mode': scaling_mode,
        'source_scale_param': source,
        'scaling_factor': ('first_batch_detached_mean_over_patch_rows(' + source + '.scaling_factor); independently learned'
                           if independent else source + '.scaling_factor'),
        'embedding_dim': int(columns),
    }


def _pos_embed(input_bitwidth, embedding_weight_bitwidth, columns, granularity,
               pos_embed_bitwidth=None,
               input_scaling_factor=DEFAULT_SCALING_FACTOR,
               embedding_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
               source_scale_param="patch_embed.proj.output_requant",
               enable="enable", scaling_mode="detached"):
    if enable not in ("enable", "disable"):
        raise ValueError("pos embed enable must be enable or disable")
    if scaling_mode not in ('detached', 'trainable'):
        raise ValueError('position embedding scaling mode must be detached or trainable')
    if granularity not in ("per_tensor", "per_row", "per_column", "per_row_per_column"):
        raise ValueError(
            "unsupported pos_embed granularity"
        )
    return {
        "enable": enable,
        "pos_embed_bitwidth": int(
            pos_embed_bitwidth
            if pos_embed_bitwidth is not None
            else int(input_bitwidth) + int(embedding_weight_bitwidth) + 1
        ),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "scaling_mode": scaling_mode, "source_scale_param": source_scale_param,
        "scaling_factor": "{}.scaling_factor".format(source_scale_param),
    }


def _embedding_bias_granularity(input_granularity, weight_granularity):
    row_scaled = input_granularity == 'per_row'
    column_scaled = weight_granularity in ('per_row', 'per_column')
    return {
        (False, False): 'per_tensor',
        (False, True): 'per_column',
        (True, False): 'per_row',
        (True, True): 'per_row_per_column',
    }[(row_scaled, column_scaled)]


def _embedding_bias(
        input_bitwidth,
        embedding_weight_bitwidth,
        columns,
        granularity,
        embedding_projection_multiplication_count=(
            DEFAULT_EMBEDDING_PROJECTION_MULTIPLICATION_COUNT
        ),
        input_scaling_factor=DEFAULT_SCALING_FACTOR,
        embedding_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
        enable="enable",
        input_scaling_granularity="per_tensor", scaling_mode="detached"):
    if enable not in ("enable", "disable"):
        raise ValueError("embedding bias enable must be enable or disable")
    if granularity not in ("per_tensor", "per_row", "per_column"):
        raise ValueError(
            "embedding bias granularity must be per_tensor, per_row, or per_column"
        )
    if scaling_mode not in ('detached', 'trainable'):
        raise ValueError('embedding bias scaling mode must be detached or trainable')
    return {
        "enable": enable,
        "embedding_bias_bitwidth": (
            int(input_bitwidth)
            + int(embedding_weight_bitwidth)
            + _ceil_log2(embedding_projection_multiplication_count)
        ),
        "embedding_projection_multiplication_count": int(
            embedding_projection_multiplication_count
        ),
        "embedding_projection_accumulation_bitwidth": _ceil_log2(
            embedding_projection_multiplication_count
        ),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": _embedding_bias_granularity(input_scaling_granularity, granularity),
        "weight_scaling_granularity": granularity,
        "activation_scaling_granularity": input_scaling_granularity,
        "scaling_mode": scaling_mode,
        "scaling_factor": _combined_scale_for_granularity(
            input_scaling_factor,
            embedding_weight_scaling_factor,
            granularity,
            columns,
        ),
    }


def _projection_bias(activation_bitwidth,
                     weight_bitwidth,
                     values,
                     granularity,
                     activation_scaling_factor=DEFAULT_SCALING_FACTOR,
                     weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     source_activation_scale_param=None,
                     source_weight_scale_param=None,
                     accumulation_count=1,
                     enable="enable"):
    if enable not in ("enable", "disable"):
        raise ValueError("projection bias enable must be enable or disable")
    if granularity not in ("per_tensor", "per_row"):
        raise ValueError("projection bias granularity must be per_tensor or per_row")
    entry = {
        "enable": enable,
        "bias_bitwidth": (
            int(activation_bitwidth)
            + int(weight_bitwidth)
            + _ceil_log2(accumulation_count)
        ),
        "accumulation_count": int(accumulation_count),
        "accumulation_bitwidth": _ceil_log2(accumulation_count),
        "quantization_scheme": "symmetric", "signed": True,
        "granularity": granularity,
        "activation_scaling_factor": activation_scaling_factor,
        "scaling_factor": _combined_scale_for_granularity(
            activation_scaling_factor,
            weight_scaling_factor,
            granularity,
            values,
        ),
    }
    if source_activation_scale_param is not None:
        entry["source_activation_scale_param"] = source_activation_scale_param
    if source_weight_scale_param is not None:
        entry["source_weight_scale_param"] = source_weight_scale_param
    return entry


def _fill_scaling_from_model(config, model):
    if model is None:
        return config

    param_dict = dict(model.named_parameters())
    for name, entry in config.items():
        if entry.get("scaling_mode") == "from_input_and_embedding_weight":
            continue
        if name in ("patch_embed.proj.bias", "cls_token", "pos_embed"):
            continue
        weight = None
        if name in param_dict:
            weight = param_dict[name]
        elif name.endswith(".attn.q.weight"):
            qkv_weight = param_dict.get(name.replace(".attn.q.weight", ".attn.qkv.weight"))
            if qkv_weight is not None:
                weight = qkv_weight.chunk(3, dim=0)[0]
        elif name.endswith(".attn.k.weight"):
            qkv_weight = param_dict.get(name.replace(".attn.k.weight", ".attn.qkv.weight"))
            if qkv_weight is not None:
                weight = qkv_weight.chunk(3, dim=0)[1]
        elif name.endswith(".attn.v.weight"):
            qkv_weight = param_dict.get(name.replace(".attn.v.weight", ".attn.qkv.weight"))
            if qkv_weight is not None:
                weight = qkv_weight.chunk(3, dim=0)[2]
        if weight is None:
            continue

        if name.endswith(".attn.q.weight"):
            weight_name = "wq_weight"
        elif name.endswith(".attn.k.weight"):
            weight_name = "wk_weight"
        elif name.endswith(".attn.v.weight"):
            weight_name = "wv_weight"
        elif name.endswith(".attn.proj.weight"):
            weight_name = "weight"
        elif name.endswith(".mlp.fc1.weight"):
            weight_name = "weight"
        elif name.endswith(".mlp.fc2.weight"):
            weight_name = "weight"
        elif name == "head.weight":
            weight_name = "weight"
        else:
            weight_name = "embedding_weight"

        scaling_granularity_key = "{}_scaling_granularity".format(weight_name)
        scaling_mode_key = "{}_scaling_mode".format(weight_name)
        scaling_factor_key = "{}_scaling_factor".format(weight_name)
        bitwidth_key = "{}_bitwidth".format(weight_name)
        if (
                scaling_granularity_key not in entry
                or scaling_factor_key not in entry
                or bitwidth_key not in entry):
            continue

        weight_scaling_granularity = entry[scaling_granularity_key]
        if entry.get(scaling_mode_key) in (
                "calibration", "trainable"):
            real_range = _symmetric_range_from_tensor(
                weight,
                weight_scaling_granularity,
            )
            entry["symmetric_real_range"] = real_range
        entry[scaling_factor_key] = _symmetric_scaling_from_tensor(
            weight,
            entry[bitwidth_key],
            weight_scaling_granularity,
        )

    embedding_config = config.get("patch_embed.proj.weight")
    input_config = config.get(MODEL_INPUT_CONFIG_KEY, {})
    for derived_config in (config.get("patch_embed.proj.bias"),):
        if embedding_config is None or derived_config is None:
            continue
        input_scaling_factor = input_config.get(
            "scaling_factor",
            DEFAULT_SCALING_FACTOR,
        )
        embedding_weight_scaling_factor = embedding_config[
            "embedding_weight_scaling_factor"
        ]
        columns = (
            len(derived_config["scaling_factor"])
            if isinstance(derived_config["scaling_factor"], list)
            else 1
        )
        derived_config["scaling_factor"] = _combined_scale_for_granularity(
            input_scaling_factor,
            embedding_weight_scaling_factor,
            derived_config.get("weight_scaling_granularity", derived_config["granularity"]),
            columns,
        )
    for name, derived_config in config.items():
        if not (
                name.endswith(".attn.q.bias")
                or name.endswith(".attn.k.bias")
                or name.endswith(".attn.v.bias")
                or name.endswith(".attn.proj.bias")
                or name.endswith(".mlp.fc1.bias")
                or name.endswith(".mlp.fc2.bias")
                or name == "head.bias"):
            continue
        weight_config = config.get(derived_config.get("source_weight_scale_param"))
        activation_config = config.get(
            derived_config.get("source_activation_scale_param"),
            {},
        )
        if weight_config is None:
            continue
        weight_scaling_factor = weight_config.get("weight_scaling_factor")
        if weight_scaling_factor is None:
            for key, value in weight_config.items():
                if key.endswith("_scaling_factor"):
                    weight_scaling_factor = value
                    break
        if weight_scaling_factor is None:
            continue
        activation_scaling_factor = activation_config.get(
            "scaling_factor",
            derived_config.get("activation_scaling_factor", DEFAULT_SCALING_FACTOR),
        )
        columns = (
            len(derived_config["scaling_factor"])
            if isinstance(derived_config["scaling_factor"], list)
            else 1
        )
        derived_config["activation_scaling_factor"] = activation_scaling_factor
        derived_config["scaling_factor"] = _combined_scale_for_granularity(
            activation_scaling_factor,
            weight_scaling_factor,
            derived_config.get("weight_scaling_granularity", derived_config["granularity"]),
            columns,
        )
    return config


def initialize_vit_config_from_pretrained_weights(config, model):
    """
    Initialize configured weight and dependent bias scales from a pretrained model.

    This is separate from build_vit_config because the model object is not a
    configuration value. The function updates config["patch_embed.proj.weight"]
    from real pretrained weights, then refreshes dependent projection-bias
    scales, including the classification head.
    """
    return _fill_scaling_from_model(config, model)
    

def _model_shape(model_name):
    try:
        return SUPPORTED_VIT_MODELS[model_name]
    except KeyError:
        supported = ", ".join(sorted(SUPPORTED_VIT_MODELS))
        raise ValueError("unsupported model_name '{}'. Supported models: {}".format(
            model_name, supported
        ))


def build_vit_config(model_name,
                     input_bitwidth=DEFAULT_INPUT_BITWIDTH,
                     use_quantized_input_values=True,
                     embedding_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     embedding_weight_quantization="enable",
                     embedding_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     embedding_weight_scaling_mode="calibration",
                     embedding_weight_scaling_granularity="per_tensor",
                     embedding_projection_output_bitwidth=DEFAULT_LAYERNORM_INPUT_BITWIDTH,
                     embedding_projection_output_requant_enable="enable",
                     embedding_projection_output_scaling_mode="calibration",
                     embedding_projection_output_scaling_granularity="per_tensor",
                     embedding_projection_output_quantization_mode="independent",
                     embedding_projection_output_exponent_bitwidth=4,
                     layernorm_input_bitwidth=16,
                     layernorm_input_requant_enable="enable",
                     layernorm_input_scaling_mode="calibration",
                     layernorm_input_scaling_granularity="per_tensor",
                     second_layernorm_input_bitwidth=16,
                     second_layernorm_input_requant_enable="enable",
                     second_layernorm_input_scaling_mode="calibration",
                     second_layernorm_input_scaling_granularity="per_tensor",
                     layernorm_function_assignment_mode="global",
                     layernorm_default_function=None,
                     standalone_layernorm_function_overrides=None,
                     second_layernorm_function_assignment_mode="global",
                     second_layernorm_default_function=None,
                     standalone_second_layernorm_function_overrides=None,
                     output_layernorm_input_bitwidth=DEFAULT_LAYERNORM_INPUT_BITWIDTH,
                     output_layernorm_input_requant_enable="enable",
                     output_layernorm_input_scaling_mode="calibration",
                     output_layernorm_input_scaling_granularity="per_tensor",
                     output_layernorm_function="I_ViT_layernorm",
                     layernorm_output_quantization_scheme="uniform",
                     layernorm_output_exponent_bitwidth=4,
                     second_layernorm_output_quantization_scheme="uniform",
                     second_layernorm_output_exponent_bitwidth=4,
                     output_layernorm_output_quantization_scheme="uniform",
                     output_layernorm_output_exponent_bitwidth=4,
                     output_layernorm_output_bitwidth=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
                     output_layernorm_output_requant_enable="enable",
                     output_layernorm_output_scaling_mode="calibration",
                     output_layernorm_output_scaling_granularity="per_tensor",
                     output_fc_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     output_fc_weight_quantization="enable",
                     output_fc_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     output_fc_weight_scaling_mode="calibration",
                     output_fc_weight_scaling_granularity="per_row",
                     output_fc_bias_quantization="enable",
                     layernorm_output_bitwidth=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
                     layernorm_output_requant_enable="enable",
                     layernorm_output_scaling_mode="calibration",
                     layernorm_output_scaling_granularity="per_tensor",
                     second_layernorm_output_bitwidth=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
                     second_layernorm_output_requant_enable="enable",
                     second_layernorm_output_scaling_mode="calibration",
                     second_layernorm_output_scaling_granularity="per_tensor",
                     mlp_fc1_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     mlp_fc1_weight_quantization="enable",
                     mlp_fc1_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     mlp_fc1_weight_scaling_mode="calibration",
                     mlp_fc1_weight_scaling_granularity="per_row",
                     mlp_fc1_bias_quantization="enable",
                     mlp_fc1_output_bitwidth=DEFAULT_MLP_FC1_OUTPUT_BITWIDTH,
                     mlp_fc1_output_requant_enable="enable",
                     mlp_fc1_output_scaling_mode="calibration",
                     mlp_fc1_output_scaling_granularity="per_tensor",
                     gelu_function_assignment_mode="global",
                     gelu_default_function=None,
                     standalone_gelu_function_overrides=None,
                     gelu_output_bitwidth=DEFAULT_GELU_OUTPUT_BITWIDTH,
                     gelu_output_requant_enable="enable",
                     gelu_output_scaling_mode="calibration",
                     gelu_output_scaling_initialization_multiplier=1.0,
                     softmax_output_scaling_initialization_multiplier=1.0,
                     layernorm_output_scaling_initialization_multiplier=1.0,
                     second_layernorm_output_scaling_initialization_multiplier=1.0,
                     output_layernorm_output_scaling_initialization_multiplier=1.0,

                     gelu_output_scaling_granularity="per_tensor",
                     gelu_output_quantization_scheme="uniform",
                     mlp_fc2_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     mlp_fc2_weight_quantization="enable",
                     mlp_fc2_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     mlp_fc2_weight_scaling_mode="calibration",
                     mlp_fc2_weight_scaling_granularity="per_row",
                     mlp_fc2_bias_quantization="enable",
                     mlp_fc2_output_requant_enable="enable",
                     wq_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     wq_weight_quantization="enable",
                     wq_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     wq_weight_scaling_mode="calibration",
                     wq_weight_scaling_granularity="per_tensor",
                     wq_bias_quantization="enable",
                     wk_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     wk_weight_quantization="enable",
                     wk_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     wk_weight_scaling_mode="calibration",
                     wk_weight_scaling_granularity="per_tensor",
                     wk_bias_quantization="enable",
                     wv_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     wv_weight_quantization="enable",
                     wv_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     wv_weight_scaling_mode="calibration",
                     wv_weight_scaling_granularity="per_tensor",
                     wv_bias_quantization="enable",
                     wo_weight_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     wo_weight_quantization="enable",
                     wo_weight_scaling_factor=DEFAULT_SCALING_FACTOR,
                     wo_weight_scaling_mode="calibration",
                     wo_weight_scaling_granularity="per_row",
                     wo_bias_quantization="enable",
                     wo_output_requant_enable="enable",
                     q_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     q_requant_enable="enable",
                     q_scaling_factor=DEFAULT_SCALING_FACTOR,
                     q_scaling_mode="calibration",
                     q_scaling_granularity="per_tensor",
                     k_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     k_requant_enable="enable",
                     k_scaling_factor=DEFAULT_SCALING_FACTOR,
                     k_scaling_mode="calibration",
                     k_scaling_granularity="per_tensor",
                     v_bitwidth=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
                     v_requant_enable="enable",
                     v_scaling_factor=DEFAULT_SCALING_FACTOR,
                     v_scaling_mode="calibration",
                     v_scaling_granularity="per_tensor",
                     qkt_bitwidth=DEFAULT_QKT_BITWIDTH,
                     qkt_requant_enable="enable",
                     qkt_scaling_mode="trainable",
                     qkt_scaling_granularity="per_tensor",
                     softmax_function_assignment_mode="global",
                     softmax_default_function=None,
                     standalone_softmax_function_overrides=None,
                     softmax_output_quantization_scheme="uniform",
                     softmax_output_bitwidth=DEFAULT_SOFTMAX_OUTPUT_BITWIDTH,
                     softmax_output_requant_enable="enable",
                     softmax_output_scaling_mode="trainable",
                     softmax_output_scaling_granularity="per_tensor",
                     attention_value_bitwidth=DEFAULT_ATTENTION_VALUE_BITWIDTH,
                     attention_value_requant_enable="enable",
                     attention_value_scaling_mode="trainable",
                     attention_value_scaling_granularity="per_tensor",
                     embedding_bias_quantization="enable",
                     embedding_bias_scaling_mode="detached",
                     cls_token_quantization="enable",
                     cls_token_scaling_mode="detached",
                     pos_embed_quantization="enable",
                     pos_embed_scaling_mode="detached",
                     input_scaling_mode="calibration",
                     input_scaling_factor=1.0,
                     input_scaling_granularity="per_tensor"):
    """
    Build a DeiT/ViT Patch16/224 input-to-LayerNorm quantization config.

    Available configuration parameters and values:

        embedding_bias_quantization, cls_token_quantization, pos_embed_quantization:
            "enable" (default) or "disable". Disabling bypasses quantization of
            that value, independently of embedding weight quantization. The
            corresponding config entry stores enable="enable" or enable="disable".

        model_name:
            "deit_tiny", "deit_small", "deit_base", "vit_tiny", "vit_small", "vit_base"

        input_bitwidth:
            Integer bitwidth for config["model_input"].
            Default: DEFAULT_INPUT_BITWIDTH = 8

        use_quantized_input_values:
            True: config["model_input"] uses signed symmetric quantization.
            False: model input values remain unquantized floating-point values.

        embedding_weight_bitwidth:
            Integer bitwidth for config["patch_embed.proj.weight"].
            Default: DEFAULT_EMBEDDING_WEIGHT_BITWIDTH = 8

        embedding_weight_scaling_factor:
            Float for per-tensor scaling, or a list of floats for per-column
            scaling. Used as the initial/default scale for
            config["patch_embed.proj.weight"] and the Q, K, V projection
            weight configs.
            Default: DEFAULT_SCALING_FACTOR = 1.0

        embedding_weight_scaling_mode:
            "calibration": use max(abs(weight)) to calculate a fixed scale.
            "trainable": initialize from max(abs(weight)), then train the
            symmetric real range during fine-tuning. Used for embedding,
            Q, K, and V weights.

        embedding_weight_scaling_granularity:
            "per_tensor": one scale for all embedding projection weights.
            "per_row": one scale per embedding output filter/row.
            Used for embedding, Q, K, and V weights.

        layernorm_input_bitwidth:
            Integer bitwidth for config["blocks.N.norm1.input_requant"].
            Default: DEFAULT_LAYERNORM_INPUT_BITWIDTH = 8

        First LayerNorm input clips existing integer codes with inherited scales.

        layernorm_output_bitwidth:
            Integer bitwidth for post-norm1 output requantization in
            config["blocks.N.norm1.output_requant"].
            Default: DEFAULT_LAYERNORM_OUTPUT_BITWIDTH = 8

        layernorm_output_scaling_mode:
            "calibration": every batch updates the max observed post-norm1
            output range if larger.
            "trainable": first batch initializes the post-norm1 output range,
            then gradients update it.

        layernorm_output_scaling_granularity:
            "per_tensor": one scale for the whole post-norm1 output tensor.
            "per_column": one scale per final hidden channel.

        second_layernorm_output_bitwidth:
            Integer bitwidth for post-norm2 output requantization in
            config["blocks.N.norm2.output_requant"].
            Default: DEFAULT_LAYERNORM_OUTPUT_BITWIDTH = 8

        second_layernorm_output_scaling_mode:
            "calibration": every batch updates the max observed post-norm2
            output range if larger.
            "trainable": first batch initializes the post-norm2 output range,
            then gradients update it.

        second_layernorm_output_scaling_granularity:
            "per_tensor": one scale for the whole post-norm2 output tensor.

        mlp_fc1_weight_bitwidth:
            Integer bitwidth for the first MLP projection weight,
            config["blocks.N.mlp.fc1.weight"].

        mlp_fc1_weight_scaling_factor:
            Initial/default scaling factor for the first MLP projection weight.
            Float for per_tensor, or list of floats for per_row.

        mlp_fc1_weight_scaling_mode:
            "calibration": use max(abs(weight)) to calculate a fixed scale.
            "trainable": initialize from max(abs(weight)), then train the
            symmetric real range during fine-tuning.

        mlp_fc1_weight_scaling_granularity:
            "per_tensor": one scale for the whole first MLP projection weight.
            "per_row": one scale per expanded MLP output row.

        mlp_fc1_output_bitwidth:
            Integer bitwidth for config["blocks.N.mlp.fc1.requant"], which
            requantizes the first MLP projection output after fc1 multiplication.

        mlp_fc1_output_scaling_mode:
            "calibration": every batch updates the max observed fc1 output
            range if larger.
            "trainable": first batch initializes the fc1 output range, then
            gradients update it.

        mlp_fc1_output_requant_enable:
            "enable": wrap blocks.N.mlp.fc1 with output requantization.
            "disable": leave the fc1 output un-requantized.

        gelu_function_assignment_mode:
            Default: "global".
            "global": use gelu_default_function for every blocks.N.mlp.act.
            "standalone": use gelu_default_function for every blocks.N.mlp.act,
            then apply standalone_gelu_function_overrides.

        gelu_default_function:
            Required for every gelu_function_assignment_mode.
            Initializes every blocks.N.mlp.act function before overrides.
            In "global" mode, this is the GELU function used for all MLPs.
            In "standalone" mode, this is the default before overrides.
            Possible values: "original", "I_ViT_gelu", "I_BERT_gelu", "Model_2".

        standalone_gelu_function_overrides:
            Used only when gelu_function_assignment_mode="standalone".
            None: keep gelu_default_function for every blocks.N.mlp.act.
            Dict: override selected block indexes, for example
            {0: "I_ViT_gelu", 3: "Model_2"}.
            List/tuple: provide one function name per transformer block. The
            length must match transformer depth.

        gelu_output_bitwidth:
            Integer bitwidth for config["blocks.N.mlp.act.requant"], which
            requantizes the GELU output.

        gelu_output_scaling_mode:
            "calibration": every batch updates the max observed GELU output
            range if larger.
            "trainable": first batch initializes the GELU output range, then
            gradients update it.

        gelu_output_requant_enable:
            "enable": wrap blocks.N.mlp.act with output requantization.
            "disable": leave the GELU output un-requantized.

        mlp_fc2_weight_bitwidth:
            Integer bitwidth for the second MLP projection weight,
            config["blocks.N.mlp.fc2.weight"].

        mlp_fc2_weight_scaling_factor:
            Initial/default scaling factor for the second MLP projection weight.
            Float for per_tensor, or list of floats for per_row.

        mlp_fc2_weight_scaling_mode:
            "calibration": use max(abs(weight)) to calculate a fixed scale.
            "trainable": initialize from max(abs(weight)), then train the
            symmetric real range during fine-tuning.

        mlp_fc2_weight_scaling_granularity:
            "per_tensor": one scale for the whole second MLP projection weight.
            "per_row": one scale per model-hidden output row.

        wq_weight_bitwidth, wk_weight_bitwidth, wv_weight_bitwidth:
            Integer bitwidths for Wq, Wk, and Wv projection weights.

        wq_weight_scaling_factor, wk_weight_scaling_factor,
        wv_weight_scaling_factor:
            Initial/default scaling factors for Wq, Wk, and Wv weights.
            Float for per_tensor, or list of floats for per_row.

        wq_weight_scaling_mode, wk_weight_scaling_mode,
        wv_weight_scaling_mode:
            "calibration": use max(abs(weight)) to calculate a fixed scale.
            "trainable": initialize from max(abs(weight)), then train the
            symmetric real range during fine-tuning.

        wq_weight_scaling_granularity, wk_weight_scaling_granularity,
        wv_weight_scaling_granularity:
            "per_tensor": one scale for the whole projection weight.
            "per_row": one scale per output hidden row.

        wo_weight_bitwidth:
            Integer bitwidth for Wo output projection weight quantization.

        wo_weight_scaling_factor:
            Initial/default scaling factor for Wo weights. Float for
            per_tensor, or list of floats for per_row.

        wo_weight_scaling_mode:
            "calibration": use max(abs(weight)) to calculate a fixed scale.
            "trainable": initialize from max(abs(weight)), then train the
            symmetric real range during fine-tuning.

        wo_weight_scaling_granularity:
            "per_tensor": one scale for the whole Wo projection weight.
            "per_row": one scale per output hidden row.

        Wo output projection requantization:
            config["blocks.N.attn.proj.requant"] uses the same quantization
            parameters as config["blocks.N.norm1.input_requant"]:
            layernorm_input_bitwidth, signed symmetric quantization,
            per_tensor granularity, and the calculated layernorm input
            scaling_factor.

        q_bitwidth, k_bitwidth, v_bitwidth:
            Integer bitwidths for Q, K, and V matrix requantization.

        q_scaling_factor, k_scaling_factor, v_scaling_factor:
            Initial/default scaling factors for Q, K, and V requantization.
            Float for per_tensor, or list of floats for per_column.

        q_scaling_mode, k_scaling_mode, v_scaling_mode:
            "calibration": every batch updates the observed Q/K/V range if
            larger.
            "trainable": first batch initializes the Q/K/V range, then
            gradients update it.

        q_scaling_granularity, k_scaling_granularity,
        v_scaling_granularity:
            Q: per_row_per_head, per_head, per_row_per_tensor,
            or per_tensor. Rows are tokens; batch items share scales.
            K: per_row_per_head, per_head, per_tensor,
            or per_row_per_tensor.
            V: per_tensor, per_column, or per_head.

        qkt_bitwidth:
            Integer bitwidth for config["blocks.N.attn.qkt.requant"].
            Default: DEFAULT_QKT_BITWIDTH = 8.

        qkt_scaling_mode:
            "calibration": every batch updates the max observed QK^T range if
            larger.
            "trainable": first batch initializes the QK^T range, then gradients
            update it.

        qkt_scaling_granularity:
            "per_tensor": one scale for the whole QK^T score tensor.
            "per_head": one scale per attention head.
            "per_row_per_tensor": one scale per query-token row, shared across heads and batch.
            "per_row_per_head": one scale per head and query row, shared across batch.

        softmax_function_assignment_mode:
            Default: "global".
            "global": use softmax_default_function for every
            blocks.N.attn.softmax.
            "standalone": use softmax_default_function for every
            blocks.N.attn.softmax, then apply
            standalone_softmax_function_overrides.

        softmax_default_function:
            Required for every softmax_function_assignment_mode.
            Initializes every blocks.N.attn.softmax function before overrides.
            In "global" mode, this is the function used for all softmax calls.
            In "standalone" mode, this is the default before overrides.
            Possible values: "original", "I_ViT_softmax", "I_ViT_softmax_unsigned", "I_BERT_softmax", "Model_2".

        standalone_softmax_function_overrides:
            Used only when softmax_function_assignment_mode="standalone".
            None: keep softmax_default_function for every blocks.N.attn.softmax.
            Dict: override selected block indexes, for example
            {0: "I_ViT_softmax_unsigned", 3: "Model_2"}.
            List/tuple: provide one function name per transformer block. The
            length must match transformer depth.

        softmax_output_bitwidth:
            Integer bitwidth for config["blocks.N.attn.softmax.output_requant"].
            Default: DEFAULT_SOFTMAX_OUTPUT_BITWIDTH = 8.

        softmax_output_scaling_mode:
            "calibration": every batch updates the max observed softmax output
            range if larger.
            "trainable": first batch initializes the softmax output range, then
            gradients update it.

        softmax_output_scaling_granularity:
            "per_tensor": one scale for the whole softmax output tensor.
            "per_channel": one scale per final key-token position.

        Softmax output requantization is unsigned asymmetric because softmax
        output is nonnegative.

        layernorm_function_assignment_mode:
            Default: "global".
            "global": use layernorm_default_function for every blocks.N.norm1.
            "standalone": use layernorm_default_function for every
            blocks.N.norm1, then apply standalone_layernorm_function_overrides.

        layernorm_default_function:
            Required for every layernorm_function_assignment_mode.
            Initializes every blocks.N.norm1 function before overrides.
            In "global" mode, this is the function used for all blocks.N.norm1.
            In "standalone" mode, this is the default before overrides.
            Possible values: "original", "I_BERT_layernorm", "Model_2".

        standalone_layernorm_function_overrides:
            Used only when layernorm_function_assignment_mode="standalone".
            None: keep layernorm_default_function for every blocks.N.norm1.
            Dict: override selected block indexes, for example
            {0: "I_BERT_layernorm", 3: "Model_2"}.
            List/tuple: provide one function name per transformer block. The
            length must match transformer depth.

    Generated quantization is signed symmetric, so zero point is always 0.

    To initialize embedding_weight_scaling_factor from pretrained weights, first
    build the config, then call:

        initialize_vit_config_from_pretrained_weights(config, model)
    """
    quantization_controls = {
        "patch_embed.proj.weight": embedding_weight_quantization,
        "patch_embed.proj.bias": embedding_bias_quantization,
        "cls_token": cls_token_quantization,
        "pos_embed": pos_embed_quantization,
        "blocks.N.attn.q.weight": wq_weight_quantization,
        "blocks.N.attn.q.bias": wq_bias_quantization,
        "blocks.N.attn.k.weight": wk_weight_quantization,
        "blocks.N.attn.k.bias": wk_bias_quantization,
        "blocks.N.attn.v.weight": wv_weight_quantization,
        "blocks.N.attn.v.bias": wv_bias_quantization,
        "blocks.N.attn.proj.weight": wo_weight_quantization,
        "blocks.N.attn.proj.bias": wo_bias_quantization,
        "blocks.N.mlp.fc1.weight": mlp_fc1_weight_quantization,
        "blocks.N.mlp.fc1.bias": mlp_fc1_bias_quantization,
        "blocks.N.mlp.fc2.weight": mlp_fc2_weight_quantization,
        "blocks.N.mlp.fc2.bias": mlp_fc2_bias_quantization,
    }
    for target, control in quantization_controls.items():
        if control not in ("enable", "disable"):
            raise ValueError("{} quantization must be enable or disable".format(target))
    if layernorm_input_scaling_granularity not in ('per_tensor', 'per_row'):
        raise ValueError('First LayerNorm input granularity must be per_tensor or per_row')
    if int(layernorm_input_bitwidth) < 2:
        raise ValueError('First LayerNorm input bitwidth must be >= 2')
    shape = _model_shape(model_name)
    embed_dim = shape["embed_dim"]
    depth = shape["depth"]
    mlp_hidden_dim = shape["mlp_hidden_dim"]
    embedding_projection_multiplication_count = (
        _embedding_projection_multiplication_count(shape)
    )
    standalone_layernorm_functions = None
    standalone_second_layernorm_functions = None
    standalone_softmax_functions = None
    standalone_gelu_functions = None
    if (
            layernorm_function_assignment_mode
            not in SUPPORTED_LAYERNORM_FUNCTION_ASSIGNMENT_MODES):
        raise ValueError("unknown layernorm function assignment mode: {}".format(
            layernorm_function_assignment_mode
        ))
    if (
            second_layernorm_function_assignment_mode
            not in SUPPORTED_LAYERNORM_FUNCTION_ASSIGNMENT_MODES):
        raise ValueError(
            "unknown second layernorm function assignment mode: {}".format(
                second_layernorm_function_assignment_mode
            )
        )
    if (
            softmax_function_assignment_mode
            not in SUPPORTED_SOFTMAX_FUNCTION_ASSIGNMENT_MODES):
        raise ValueError("unknown softmax function assignment mode: {}".format(
            softmax_function_assignment_mode
        ))
    if (
            gelu_function_assignment_mode
            not in SUPPORTED_GELU_FUNCTION_ASSIGNMENT_MODES):
        raise ValueError("unknown gelu function assignment mode: {}".format(
            gelu_function_assignment_mode
        ))
    if layernorm_default_function is None:
        raise ValueError(
            "no layer norm function has been provided: "
            "set layernorm_default_function"
        )
    if layernorm_function_assignment_mode == LAYER_NORM_GLOBAL_MODE:
        _layernorm_function(layernorm_default_function)
    else:
        standalone_layernorm_functions = _init_standalone_layernorm_functions(
            layernorm_default_function,
            standalone_layernorm_function_overrides,
            depth,
        )
    if second_layernorm_default_function is None:
        raise ValueError(
            "no second layer norm function has been provided: "
            "set second_layernorm_default_function"
        )
    if second_layernorm_function_assignment_mode == LAYER_NORM_GLOBAL_MODE:
        _layernorm_function(second_layernorm_default_function)
    else:
        standalone_second_layernorm_functions = _init_standalone_layernorm_functions(
            second_layernorm_default_function,
            standalone_second_layernorm_function_overrides,
            depth,
        )
    _layernorm_function(output_layernorm_function)
    if softmax_default_function is None:
        raise ValueError(
            "no softmax function has been provided: "
            "set softmax_default_function"
        )
    if softmax_function_assignment_mode == SOFTMAX_GLOBAL_MODE:
        _softmax_function(softmax_default_function)
    else:
        standalone_softmax_functions = _init_standalone_softmax_functions(
            softmax_default_function,
            standalone_softmax_function_overrides,
            depth,
        )
    if gelu_default_function is None:
        raise ValueError(
            "no gelu function has been provided: set gelu_default_function"
        )
    if gelu_function_assignment_mode == GELU_GLOBAL_MODE:
        _gelu_function(gelu_default_function)
    else:
        standalone_gelu_functions = _init_standalone_gelu_functions(
            gelu_default_function,
            standalone_gelu_function_overrides,
            depth,
        )

    if int(input_bitwidth) < 2:
        raise ValueError("input_bitwidth must be at least 2")
    if input_scaling_mode not in ("calibration", "trainable", "fixed"):
        raise ValueError("input_scaling_mode must be calibration, trainable, or fixed")
    if not math.isfinite(float(input_scaling_factor)) or float(input_scaling_factor) <= 0:
        raise ValueError("input_scaling_factor must be finite and positive")
    if input_scaling_granularity not in ("per_tensor", "per_row"):
        raise ValueError("input_scaling_granularity must be per_tensor or per_row")

    config = {
        MODEL_INPUT_CONFIG_KEY: {
            "input_bitwidth": int(input_bitwidth),
            "quantization_enabled": bool(use_quantized_input_values),
            "quantization_scheme": (
                "symmetric" if use_quantized_input_values else "none"
            ),
            "signed": True if use_quantized_input_values else None,
            "granularity": (
                input_scaling_granularity if use_quantized_input_values else "none"
            ),
            "scaling_factor": float(input_scaling_factor),
            "scaling_mode": input_scaling_mode,
            "implementation": "flattened_patch_input_wrapper",
            "location": "flattened_patches_before_embedding_projection", "value_type": (
                "quantized" if use_quantized_input_values else "floating_point"
            ),
        }
    }
    config["patch_embed.proj.weight"] = _embedding_weight(
        embed_dim,
        embedding_weight_bitwidth,
        embedding_weight_scaling_factor,
        embedding_weight_scaling_granularity,
        embedding_weight_scaling_mode,
        enable="enable" if embedding_weight_quantization == "enable" else "disable",
    )
    embedding_weight_scale = config["patch_embed.proj.weight"][
        "embedding_weight_scaling_factor"
    ]
    input_scale = config[MODEL_INPUT_CONFIG_KEY]["scaling_factor"]
    config["patch_embed.proj.bias"] = _embedding_bias(
        input_bitwidth,
        embedding_weight_bitwidth,
        embed_dim,
        config["patch_embed.proj.weight"]["embedding_weight_scaling_granularity"],
        embedding_projection_multiplication_count,
        input_scaling_factor=input_scale,
        embedding_weight_scaling_factor=embedding_weight_scale,
        enable="enable" if embedding_bias_quantization == "enable" else "disable",
        input_scaling_granularity=config[MODEL_INPUT_CONFIG_KEY]["granularity"],
        scaling_mode=embedding_bias_scaling_mode,
    )
    config["patch_embed.proj.output_requant"] = _projection_output_requant(
        embedding_projection_output_bitwidth,
        embedding_projection_output_scaling_mode,
        embedding_projection_output_requant_enable,
        (_embedding_bias_granularity(
            input_scaling_granularity if use_quantized_input_values else 'per_tensor',
            embedding_weight_scaling_granularity if embedding_weight_quantization == 'enable' else 'per_tensor')
         if embedding_projection_output_quantization_mode == 'dependent'
         else embedding_projection_output_scaling_granularity),
        embedding_projection_output_quantization_mode,
        embedding_projection_output_exponent_bitwidth,
    )
    output_granularity = config["patch_embed.proj.output_requant"]["granularity"]
    config["cls_token"] = _cls_token(
        input_bitwidth, embedding_weight_bitwidth, embed_dim,
        config["patch_embed.proj.output_requant"], embedding_projection_multiplication_count,
        _embedding_bias_granularity(
            input_scaling_granularity if use_quantized_input_values else 'per_tensor',
            embedding_weight_scaling_granularity if embedding_weight_quantization == 'enable' else 'per_tensor'),
        enable=cls_token_quantization, scaling_mode=cls_token_scaling_mode,
    )
    config["pos_embed"] = _pos_embed(
        input_bitwidth,
        embedding_weight_bitwidth,
        embed_dim,
        (output_granularity if embedding_projection_output_requant_enable == 'enable'
         else config['cls_token']['source_granularity']),
        (embedding_projection_output_bitwidth if embedding_projection_output_requant_enable == 'enable'
         else config['cls_token']['cls_token_bitwidth']),
        input_scaling_factor=input_scale,
        embedding_weight_scaling_factor=embedding_weight_scale,
        source_scale_param=('patch_embed.proj.output_requant'
                            if embedding_projection_output_requant_enable == 'enable' else 'concatenated_tokens'),
        enable="enable" if pos_embed_quantization == "enable" else "disable",
        scaling_mode=pos_embed_scaling_mode,
    )
    for block_idx in range(depth):
        prefix = "blocks.{}".format(block_idx)
        layernorm_input_requant_name = "{}.norm1.input_requant".format(prefix)
        config[layernorm_input_requant_name] = _layernorm_input_requant(
            layernorm_input_bitwidth, layernorm_input_scaling_mode,
            layernorm_input_requant_enable, layernorm_input_scaling_granularity,
        )
        norm_name = "{}.norm1".format(prefix)
        block_layernorm_function = _resolve_layernorm_function(
            layernorm_function_assignment_mode,
            layernorm_default_function,
            standalone_layernorm_functions,
            block_idx,
        )
        config[norm_name] = _layernorm_function(block_layernorm_function)
        requant_name = "{}.norm1.output_requant".format(prefix)
        config[requant_name] = _layernorm_output_requant(
            layernorm_output_bitwidth,
            layernorm_output_scaling_mode,
            layernorm_output_scaling_granularity,
            layernorm_output_requant_enable,
        )
        if q_scaling_granularity not in ("per_row_per_head", "per_head", "per_row_per_tensor", "per_tensor"):
            raise ValueError("unknown Q scaling granularity: {}".format(q_scaling_granularity))
        if k_scaling_granularity not in ("per_row_per_head", "per_head", "per_tensor", "per_row_per_tensor"):
            raise ValueError("unknown K scaling granularity: {}".format(k_scaling_granularity))
        qkv_settings = {
            "q": (
                q_bitwidth,
                q_scaling_factor,
                q_scaling_mode,
                q_scaling_granularity,
            ),
            "k": (
                k_bitwidth,
                k_scaling_factor,
                k_scaling_mode,
                k_scaling_granularity,
            ),
            "v": (
                v_bitwidth,
                v_scaling_factor,
                v_scaling_mode,
                v_scaling_granularity,
            ),
        }
        qkv_weight_settings = {
            "q": (
                "wq_weight",
                wq_weight_bitwidth,
                wq_weight_scaling_factor,
                wq_weight_scaling_granularity,
                wq_weight_scaling_mode,
                wq_bias_quantization,
            ),
            "k": (
                "wk_weight",
                wk_weight_bitwidth,
                wk_weight_scaling_factor,
                wk_weight_scaling_granularity,
                wk_weight_scaling_mode,
                wk_bias_quantization,
            ),
            "v": (
                "wv_weight",
                wv_weight_bitwidth,
                wv_weight_scaling_factor,
                wv_weight_scaling_granularity,
                wv_weight_scaling_mode,
                wv_bias_quantization,
            ),
        }
        for qkv_name in ("q", "k", "v"):
            (
                qkv_weight_name,
                qkv_weight_bitwidth,
                qkv_weight_scaling_factor,
                qkv_weight_scaling_granularity,
                qkv_weight_scaling_mode,
                qkv_bias_quantization,
            ) = qkv_weight_settings[qkv_name]
            config["{}.attn.{}.weight".format(prefix, qkv_name)] = (
                _qkv_projection_weight(
                    embed_dim,
                    qkv_weight_name,
                    qkv_weight_bitwidth,
                    qkv_weight_scaling_factor,
                    qkv_weight_scaling_granularity,
                    qkv_weight_scaling_mode,
                    enable=(
                        "enable" if (
                            (qkv_name == "q" and wq_weight_quantization == "enable")
                            or (qkv_name == "k" and wk_weight_quantization == "enable")
                            or (qkv_name == "v" and wv_weight_quantization == "enable")
                        ) else "disable"
                    ),
                )
            )
            config["{}.attn.{}.bias".format(prefix, qkv_name)] = (
                _projection_bias(
                    layernorm_output_bitwidth,
                    qkv_weight_bitwidth,
                    embed_dim,
                    qkv_weight_scaling_granularity,
                    DEFAULT_SCALING_FACTOR,
                    qkv_weight_scaling_factor,
                    "{}.norm1.output_requant".format(prefix),
                    "{}.attn.{}.weight".format(prefix, qkv_name),
                    accumulation_count=embed_dim,
                    enable=(
                        "enable" if qkv_bias_quantization == "enable" else "disable"
                    ),
                )
            )
            (
                qkv_bitwidth,
                qkv_scaling_factor,
                qkv_scaling_mode,
                qkv_scaling_granularity,
            ) = qkv_settings[qkv_name]
            config["{}.attn.{}.requant".format(prefix, qkv_name)] = (
                _qkv_projection_requant(
                    embed_dim,
                    qkv_bitwidth,
                    qkv_scaling_factor,
                    qkv_scaling_granularity,
                    qkv_scaling_mode,
                    num_heads=embed_dim // 64,
                    enable=(
                        "enable" if (
                            (qkv_name == "q" and q_requant_enable == "enable")
                            or (qkv_name == "k" and k_requant_enable == "enable")
                            or (qkv_name == "v" and v_requant_enable == "enable")
                        ) else "disable"
                    ),
                )
            )
        config["{}.attn.qkt.requant".format(prefix)] = _qkt_requant(
            qkt_bitwidth,
            qkt_scaling_mode,
            qkt_scaling_granularity,
            qkt_requant_enable,
        )
        softmax_name = "{}.attn.softmax".format(prefix)
        block_softmax_function = _resolve_softmax_function(
            softmax_function_assignment_mode,
            softmax_default_function,
            standalone_softmax_functions,
            block_idx,
        )
        config[softmax_name] = _softmax_function(block_softmax_function)
        config["{}.attn.softmax.output_requant".format(prefix)] = (
            _softmax_output_requant(
                softmax_output_bitwidth,
                softmax_output_scaling_mode,
                softmax_output_scaling_granularity,
                softmax_output_requant_enable,
                softmax_output_quantization_scheme,
                softmax_output_scaling_initialization_multiplier,
            )
        )
        config["{}.attn.value.requant".format(prefix)] = (
            _attention_value_requant(
                attention_value_bitwidth,
                attention_value_scaling_mode,
                attention_value_scaling_granularity,
                attention_value_requant_enable,
            )
        )
        config["{}.attn.proj.weight".format(prefix)] = _projection_weight(
            embed_dim,
            wo_weight_bitwidth,
            wo_weight_scaling_factor,
            wo_weight_scaling_granularity,
            wo_weight_scaling_mode,
            enable="enable" if wo_weight_quantization == "enable" else "disable",
        )
        config["{}.attn.proj.bias".format(prefix)] = _projection_bias(
            attention_value_bitwidth,
            wo_weight_bitwidth,
            embed_dim,
            wo_weight_scaling_granularity,
            DEFAULT_SCALING_FACTOR,
            wo_weight_scaling_factor,
            "{}.attn.value.requant".format(prefix),
            "{}.attn.proj.weight".format(prefix),
            accumulation_count=embed_dim,
            enable="enable" if wo_bias_quantization == "enable" else "disable",
        )
        config["{}.attn.proj.requant".format(prefix)] = _wo_output_requant(
            config[layernorm_input_requant_name],
            layernorm_input_requant_name,
            wo_output_requant_enable,
        )
        second_layernorm_input_requant_name = "{}.norm2.input_requant".format(prefix)
        config[second_layernorm_input_requant_name] = (
            _second_layernorm_input_requant(
                second_layernorm_input_bitwidth,
                second_layernorm_input_scaling_mode,
                second_layernorm_input_requant_enable,
                second_layernorm_input_scaling_granularity,
            )
        )
        second_norm_name = "{}.norm2".format(prefix)
        block_second_layernorm_function = _resolve_layernorm_function(
            second_layernorm_function_assignment_mode,
            second_layernorm_default_function,
            standalone_second_layernorm_functions,
            block_idx,
        )
        config[second_norm_name] = _layernorm_function(
            block_second_layernorm_function
        )
        config["{}.norm2.output_requant".format(prefix)] = (
            _second_layernorm_output_requant(
                second_layernorm_output_bitwidth,
                second_layernorm_output_scaling_mode,
                second_layernorm_output_scaling_granularity,
                second_layernorm_output_requant_enable,
            )
        )
        config["{}.mlp.fc1.weight".format(prefix)] = _projection_weight(
            mlp_hidden_dim,
            mlp_fc1_weight_bitwidth,
            mlp_fc1_weight_scaling_factor,
            mlp_fc1_weight_scaling_granularity,
            mlp_fc1_weight_scaling_mode,
            enable="enable" if mlp_fc1_weight_quantization == "enable" else "disable",
        )
        config["{}.mlp.fc1.bias".format(prefix)] = _projection_bias(
            second_layernorm_output_bitwidth,
            mlp_fc1_weight_bitwidth,
            mlp_hidden_dim,
            mlp_fc1_weight_scaling_granularity,
            DEFAULT_SCALING_FACTOR,
            mlp_fc1_weight_scaling_factor,
            "{}.norm2.output_requant".format(prefix),
            "{}.mlp.fc1.weight".format(prefix),
            accumulation_count=embed_dim,
            enable="enable" if mlp_fc1_bias_quantization == "enable" else "disable",
        )
        fc1_bias = config["{}.mlp.fc1.bias".format(prefix)]
        fc1_bias['activation_scaling_granularity'] = second_layernorm_output_scaling_granularity
        fc1_bias['weight_scaling_granularity'] = mlp_fc1_weight_scaling_granularity
        fc1_bias['accumulator_scaling_granularity'] = (
            'per_row_per_column' if second_layernorm_output_scaling_granularity == 'per_row' and mlp_fc1_weight_scaling_granularity == 'per_row' else
            'per_row' if second_layernorm_output_scaling_granularity == 'per_row' else
            'per_column' if mlp_fc1_weight_scaling_granularity == 'per_row' else 'per_tensor')
        fc1_bias['granularity'] = fc1_bias['accumulator_scaling_granularity']
        config["{}.mlp.fc1.requant".format(prefix)] = _mlp_fc1_output_requant(
            mlp_fc1_output_bitwidth,
            mlp_fc1_output_scaling_mode,
            mlp_fc1_output_requant_enable,
            mlp_fc1_output_scaling_granularity,
        )
        block_gelu_function = _resolve_gelu_function(
            gelu_function_assignment_mode,
            gelu_default_function,
            standalone_gelu_functions,
            block_idx,
        )
        config["{}.mlp.act".format(prefix)] = _gelu_function(
            block_gelu_function
        )
        config["{}.mlp.act.requant".format(prefix)] = _gelu_output_requant(
            gelu_output_bitwidth,
            gelu_output_scaling_mode,
            gelu_output_requant_enable,
            gelu_output_scaling_granularity,
            gelu_output_quantization_scheme,
            gelu_output_scaling_initialization_multiplier,
        )
        config["{}.mlp.fc2.weight".format(prefix)] = _projection_weight(
            embed_dim,
            mlp_fc2_weight_bitwidth,
            mlp_fc2_weight_scaling_factor,
            mlp_fc2_weight_scaling_granularity,
            mlp_fc2_weight_scaling_mode,
            enable="enable" if mlp_fc2_weight_quantization == "enable" else "disable",
        )
        config["{}.mlp.fc2.bias".format(prefix)] = _projection_bias(
            gelu_output_bitwidth,
            mlp_fc2_weight_bitwidth,
            embed_dim,
            mlp_fc2_weight_scaling_granularity,
            DEFAULT_SCALING_FACTOR,
            mlp_fc2_weight_scaling_factor,
            "{}.mlp.act.requant".format(prefix),
            "{}.mlp.fc2.weight".format(prefix),
            accumulation_count=mlp_hidden_dim,
            enable="enable" if mlp_fc2_bias_quantization == "enable" else "disable",
        )
        fc2_bias = config["{}.mlp.fc2.bias".format(prefix)]
        fc2_bias['activation_scaling_granularity'] = gelu_output_scaling_granularity
        fc2_bias['weight_scaling_granularity'] = mlp_fc2_weight_scaling_granularity
        fc2_bias['accumulator_scaling_granularity'] = (
            'per_column' if mlp_fc2_weight_scaling_granularity == 'per_row' else 'per_tensor')
        fc2_bias['granularity'] = fc2_bias['accumulator_scaling_granularity']
        config["{}.mlp.fc2.requant".format(prefix)] = (
            _mlp_fc2_output_requant(
                config[second_layernorm_input_requant_name],
                second_layernorm_input_requant_name,
                enable=mlp_fc2_output_requant_enable,
            )
        )
    config["norm.input_requant"] = _layernorm_input_requant(
        output_layernorm_input_bitwidth,
        output_layernorm_input_scaling_mode,
        output_layernorm_input_requant_enable,
        output_layernorm_input_scaling_granularity,
    )
    config["norm"] = _layernorm_function(output_layernorm_function)
    config["norm.output_requant"] = _second_layernorm_output_requant(
        output_layernorm_output_bitwidth,
        output_layernorm_output_scaling_mode,
        output_layernorm_output_scaling_granularity,
        output_layernorm_output_requant_enable,
        final_output=True,
    )
    config["head.weight"] = _projection_weight(
        DEFAULT_CLASSIFICATION_HEAD_NUM_CLASSES,
        output_fc_weight_bitwidth,
        output_fc_weight_scaling_factor,
        output_fc_weight_scaling_granularity,
        output_fc_weight_scaling_mode,
        enable="enable" if output_fc_weight_quantization == "enable" else "disable",
    )
    config["head.bias"] = _projection_bias(
        output_layernorm_output_bitwidth,
        output_fc_weight_bitwidth,
        DEFAULT_CLASSIFICATION_HEAD_NUM_CLASSES,
        output_fc_weight_scaling_granularity,
        DEFAULT_SCALING_FACTOR,
        output_fc_weight_scaling_factor,
        "norm.output_requant", "head.weight",
        accumulation_count=embed_dim,
        enable="enable" if output_fc_bias_quantization == "enable" else "disable",
    )
    for prefix, scheme, exponent_bits, init_multiplier in (
            ('norm1', layernorm_output_quantization_scheme, layernorm_output_exponent_bitwidth, layernorm_output_scaling_initialization_multiplier),
            ('norm2', second_layernorm_output_quantization_scheme, second_layernorm_output_exponent_bitwidth, second_layernorm_output_scaling_initialization_multiplier),
            ('norm', output_layernorm_output_quantization_scheme, output_layernorm_output_exponent_bitwidth, output_layernorm_output_scaling_initialization_multiplier)):
        if not 0 < init_multiplier < float('inf'):
            raise ValueError('LayerNorm scaling initialization multiplier must be finite and positive')
        if scheme not in ('uniform', 'shared-scale-power-of-two'):
            raise ValueError('unknown LayerNorm output quantization scheme')
        if type(exponent_bits) is not int or not 1 <= exponent_bits <= 6:
            raise ValueError('LayerNorm exponent bitwidth must be between 1 and 6')
        for name, entry in config.items():
            if (name.endswith('.' + prefix + '.output_requant') or name == prefix + '.output_requant'):
                entry['scaling_initialization_multiplier'] = float(init_multiplier)
                entry['quantization_scheme'] = scheme
                entry['exponent_bitwidth'] = exponent_bits
                if scheme == 'shared-scale-power-of-two':
                    entry['granularity'] = 'per_column'
                    entry['integer_min'] = -(2 ** ((entry.get('layernorm_output_bitwidth') or entry['second_layernorm_output_bitwidth']) - 1) - 1)
                    entry['scale_derivation'] = 'shared_scaling_factor * 2**round(channel_exponents)'
                    if prefix == 'norm2':
                        bias_name = name.replace('.norm2.output_requant', '.mlp.fc1.bias')
                        bias = config[bias_name]
                        bias['activation_scaling_granularity'] = 'per_tensor'
                        bias['scale_derivation'] = 'shared LayerNorm base scale * weight scale; channel multipliers align to this base'
                        bias['granularity'] = bias['accumulator_scaling_granularity'] = (
                            'per_column' if bias['weight_scaling_granularity'] == 'per_row' else 'per_tensor')

    # Channel shifts are accumulated at the shared base scale. Reserve enough
    # bias/accumulator range for every legal exponent, including learned changes.
    for entry in config.values():
        if not isinstance(entry, dict) or 'bias_bitwidth' not in entry:
            continue
        source = config.get(entry.get('source_activation_scale_param'), {})
        if (source.get('quantization_scheme') == 'shared-scale-power-of-two'
                and source.get('enable', 'enable') == 'enable'):
            headroom = 2 ** source['exponent_bitwidth'] - 1
            entry['base_bias_bitwidth'] = entry['bias_bitwidth']
            entry['activation_exponent_headroom'] = headroom
            entry['bias_bitwidth'] += headroom
            entry['scale_derivation'] = 'shared LayerNorm base scale * weight scale; bias bits include maximum channel shift'
    return config


def build_deit_tiny_config(**kwargs):
    return build_vit_config("deit_tiny", **kwargs)


def build_deit_small_config(**kwargs):
    return build_vit_config("deit_small", **kwargs)


def build_deit_base_config(**kwargs):
    return build_vit_config("deit_base", **kwargs)


def build_vit_tiny_config(**kwargs):
    return build_vit_config("vit_tiny", **kwargs)


def build_vit_small_config(**kwargs):
    return build_vit_config("vit_small", **kwargs)


def build_vit_base_config(**kwargs):
    return build_vit_config("vit_base", **kwargs)


bit_config_deit_tiny_embedding_weight_uniform8 = build_deit_tiny_config(
    embedding_weight_bitwidth=8,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_deit_tiny_embedding_weight_uniform4 = build_deit_tiny_config(
    embedding_weight_bitwidth=4,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_deit_small_embedding_weight_uniform8 = build_deit_small_config(
    embedding_weight_bitwidth=8,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_deit_small_embedding_weight_uniform4 = build_deit_small_config(
    embedding_weight_bitwidth=4,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_deit_base_embedding_weight_uniform8 = build_deit_base_config(
    embedding_weight_bitwidth=8,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_deit_base_embedding_weight_uniform4 = build_deit_base_config(
    embedding_weight_bitwidth=4,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_vit_tiny_embedding_weight_uniform8 = build_vit_tiny_config(
    embedding_weight_bitwidth=8,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_vit_tiny_embedding_weight_uniform4 = build_vit_tiny_config(
    embedding_weight_bitwidth=4,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_vit_small_embedding_weight_uniform8 = build_vit_small_config(
    embedding_weight_bitwidth=8,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_vit_small_embedding_weight_uniform4 = build_vit_small_config(
    embedding_weight_bitwidth=4,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_vit_base_embedding_weight_uniform8 = build_vit_base_config(
    embedding_weight_bitwidth=8,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)
bit_config_vit_base_embedding_weight_uniform4 = build_vit_base_config(
    embedding_weight_bitwidth=4,
    layernorm_default_function="original",
    second_layernorm_default_function="original",
    softmax_default_function="original",
    gelu_default_function="original",
)

vit_bit_config_dict = {
    "bit_config_deit_tiny_embedding_weight_uniform8": (
        bit_config_deit_tiny_embedding_weight_uniform8
    ),
    "bit_config_deit_tiny_embedding_weight_uniform4": (
        bit_config_deit_tiny_embedding_weight_uniform4
    ),
    "bit_config_deit_small_embedding_weight_uniform8": (
        bit_config_deit_small_embedding_weight_uniform8
    ),
    "bit_config_deit_small_embedding_weight_uniform4": (
        bit_config_deit_small_embedding_weight_uniform4
    ),
    "bit_config_deit_base_embedding_weight_uniform8": (
        bit_config_deit_base_embedding_weight_uniform8
    ),
    "bit_config_deit_base_embedding_weight_uniform4": (
        bit_config_deit_base_embedding_weight_uniform4
    ),
    "bit_config_vit_tiny_embedding_weight_uniform8": (
        bit_config_vit_tiny_embedding_weight_uniform8
    ),
    "bit_config_vit_tiny_embedding_weight_uniform4": (
        bit_config_vit_tiny_embedding_weight_uniform4
    ),
    "bit_config_vit_small_embedding_weight_uniform8": (
        bit_config_vit_small_embedding_weight_uniform8
    ),
    "bit_config_vit_small_embedding_weight_uniform4": (
        bit_config_vit_small_embedding_weight_uniform4
    ),
    "bit_config_vit_base_embedding_weight_uniform8": (
        bit_config_vit_base_embedding_weight_uniform8
    ),
    "bit_config_vit_base_embedding_weight_uniform4": (
        bit_config_vit_base_embedding_weight_uniform4
    ),
}

