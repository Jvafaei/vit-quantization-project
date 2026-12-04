"""
Command-line interface for building ViT/DeiT quantization configurations.
"""

import argparse
import json
import logging
import math
import os
import sys
import warnings

from .quantization_config import (
    _embedding_bias_granularity,
    _cls_token,
    DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
    DEFAULT_INPUT_BITWIDTH,
    DEFAULT_LAYERNORM_INPUT_BITWIDTH,
    DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
    DEFAULT_MLP_FC1_OUTPUT_BITWIDTH,
    DEFAULT_GELU_OUTPUT_BITWIDTH,
    DEFAULT_QKT_BITWIDTH,
    DEFAULT_SOFTMAX_OUTPUT_BITWIDTH,
    DEFAULT_ATTENTION_VALUE_BITWIDTH,
    DEFAULT_SCALING_FACTOR,
    SUPPORTED_ATTENTION_VALUE_REQUANT_GRANULARITIES,
    SUPPORTED_LAYERNORM_FUNCTIONS,
    SUPPORTED_LAYERNORM_FUNCTION_ASSIGNMENT_MODES,
    SUPPORTED_GELU_FUNCTIONS,
    SUPPORTED_GELU_FUNCTION_ASSIGNMENT_MODES,
    SUPPORTED_LAYERNORM_OUTPUT_REQUANT_GRANULARITIES,
    SUPPORTED_QKT_REQUANT_GRANULARITIES,
    SUPPORTED_SOFTMAX_OUTPUT_REQUANT_GRANULARITIES,
    SUPPORTED_SOFTMAX_FUNCTIONS,
    SUPPORTED_SOFTMAX_FUNCTION_ASSIGNMENT_MODES,
    SUPPORTED_VIT_MODELS,
    build_vit_config,
    initialize_vit_config_from_pretrained_weights,
)
from .model_loading import (
    TIMM_MODEL_NAMES,
    apply_quantization_wrappers,
    load_vit_model,
    make_inference_input,
    evaluate_imagefolder_validation,
    run_quantized_inference,
    save_inference_outputs,
    save_metrics,
)


SCALING_MODES = ("calibration", "trainable")
LAYERNORM_INPUT_GRANULARITIES = ("per_tensor", "per_channel")
WEIGHT_GRANULARITIES = ("per_tensor", "per_row")
Q_REQUANT_GRANULARITIES = ("per_row_per_head", "per_head", "per_row_per_tensor", "per_tensor")
K_REQUANT_GRANULARITIES = ("per_row_per_head", "per_head", "per_tensor", "per_row_per_tensor")
QKV_REQUANT_GRANULARITIES = ("per_tensor", "per_column", "per_head")
ENABLE_DISABLE_CHOICES = ("enable", "disable")
ENABLE_CHOICES = ENABLE_DISABLE_CHOICES
ARGUMENT_ROW_COLOR = "\033[91m"
RESET_COLOR = "\033[0m"


def _json_or_float(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return float(value)
    if isinstance(parsed, (int, float)):
        return float(parsed)
    if isinstance(parsed, list):
        return [float(item) for item in parsed]
    raise argparse.ArgumentTypeError(
        "expected a float or a JSON list of floats"
    )


def _standalone_overrides(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            "expected JSON, for example '{\"0\": \"I_BERT_layernorm\"}'"
        ) from exc
    if isinstance(parsed, dict):
        return {int(block_idx): function for block_idx, function in parsed.items()}
    if isinstance(parsed, list):
        return parsed
    raise argparse.ArgumentTypeError("expected a JSON object or JSON list")


def _standalone_softmax_overrides(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            "expected JSON, for example '{\"0\": \"I_BERT_softmax\"}'"
        ) from exc
    if isinstance(parsed, dict):
        return {int(block_idx): function for block_idx, function in parsed.items()}
    if isinstance(parsed, list):
        return parsed
    raise argparse.ArgumentTypeError("expected a JSON object or JSON list")


def _standalone_gelu_overrides(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            "expected JSON, for example '{\"0\": \"I_BERT_gelu\"}'"
        ) from exc
    if isinstance(parsed, dict):
        return {int(block_idx): function for block_idx, function in parsed.items()}
    if isinstance(parsed, list):
        return parsed
    raise argparse.ArgumentTypeError("expected a JSON object or JSON list")


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Build a ViT/DeiT symmetric quantization configuration."
    )
    parser.add_argument(
        "--model-name",
        required=True,
        choices=sorted(SUPPORTED_VIT_MODELS),
        help="ViT/DeiT model family to configure.",
    )
    parser.add_argument(
        "--input-bitwidth",
        type=int,
        default=DEFAULT_INPUT_BITWIDTH,
        help="Bitwidth for model_input.",
    )
    parser.add_argument('--input-scaling-mode', choices=('calibration', 'trainable', 'fixed'),
                        default='calibration', help='Running-max calibration, first-batch-initialized trainable scale, or fixed scale.')
    parser.add_argument('--input-scaling-factor', type=float, default=1.0,
                        help='Input scale for fixed mode; calibration and trainable initialize from observed inputs.')
    parser.add_argument('--input-scaling-granularity', choices=('per_tensor', 'per_row'), default='per_tensor',
                        help='per_row uses one scale per flattened patch, shared across batch and patch features.')
    parser.add_argument(
        "--input-quantization", "--use-quantized-input-values",
        dest="input_quantization",
        default="enable",
        choices=ENABLE_DISABLE_CHOICES,
        help=(
            "Enable or disable signed symmetric quantization for the main "
            "model input values in config[\"model_input\"]."
        ),
    )
    parser.add_argument(
        "--embedding-weight-bitwidth",
        type=int,
        default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
        help="Bitwidth for patch_embed.proj.weight.",
    )
    parser.add_argument(
        "--embedding-weight-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable patch_embed.proj.weight quantization.",
    )
    parser.add_argument(
        "--embedding-weight-scaling-factor",
        type=_json_or_float,
        default=DEFAULT_SCALING_FACTOR,
        help="Float scale or JSON list of scales for embedding weights.",
    )
    parser.add_argument(
        "--embedding-weight-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How embedding weight scales are initialized/updated.",
    )
    parser.add_argument(
        "--embedding-weight-scaling-granularity",
        choices=WEIGHT_GRANULARITIES,
        default="per_tensor",
        help="Embedding weight scale granularity.",
    )
    parser.add_argument('--embedding-projection-output-quantization-mode',
                        choices=('independent', 'dependent'), default='independent')
    parser.add_argument('--embedding-projection-output-exponent-bitwidth', type=int, default=4,
                        help='Unsigned exponent precision in dependent mode (1 to 6 bits).')
    parser.add_argument(
        "--embedding-projection-output-bitwidth",
        type=int,
        default=DEFAULT_LAYERNORM_INPUT_BITWIDTH,
        help="Bitwidth for patch_embed.proj output requantization.",
    )
    parser.add_argument(
        "--embedding-projection-output-scaling-granularity",
        choices=("per_tensor", "per_column"), default="per_tensor",
        help="Embedding output: one scale for the tensor or each output channel.",
    )
    parser.add_argument(
        "--embedding-projection-output-requant",
        dest="embedding_projection_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable patch_embed.proj output requantization.",
    )
    parser.add_argument(
        "--embedding-projection-output-scaling-mode",
        choices=("calibration", "trainable", "detached"),
        default="calibration",
        help="How patch_embed.proj output requantization scales are updated.",
    )
    parser.add_argument(
        "--first-layernorm-input-bitwidth", dest="layernorm_input_bitwidth",
        type=int, default=16, help="Signed bitwidth for first LayerNorm input requantization.",
    )
    parser.add_argument(
        "--first-layernorm-input-requant", dest="layernorm_input_requant_enable",
        choices=ENABLE_DISABLE_CHOICES, default="enable",
        help="Enable or disable first LayerNorm input requantization.",
    )
    parser.add_argument(
        "--first-layernorm-input-scaling-mode", dest="layernorm_input_scaling_mode",
        choices=SCALING_MODES, default="calibration",
        help="Calibrate first LayerNorm input scales or learn them after first-batch initialization.",
    )
    parser.add_argument(
        "--first-layernorm-input-scaling-granularity", dest="layernorm_input_scaling_granularity",
        choices=("per_tensor", "per_row"), default="per_tensor",
        help="One input scale for the tensor or one per token row.",
    )
    parser.add_argument('--pos-embed-scaling-mode', choices=('detached', 'trainable'), default='detached',
                        help='Share concatenated-token scales from output requantization or the accumulator/CLS, with detached references or trainable scale dependencies.')
    parser.add_argument('--cls-token-scaling-mode', choices=('detached', 'trainable'), default='detached',
                        help='Scale dependency when embedding output requantization is disabled. Patch-row CLS scales are always independently learned; enabled output requantization supplies its own mode.')
    parser.add_argument('--embedding-bias-scaling-mode', choices=('detached', 'trainable'), default='detached',
                        help='Derive the bias scale with detached source scales, or pass scale gradients to input and weight scales.')
    for target, description in (
            ("embedding-bias", "patch_embed.proj.bias"),
            ("cls-token", "cls_token"),
            ("pos-embed", "pos_embed")):
        parser.add_argument(
            "--{}-quantization".format(target),
            choices=ENABLE_DISABLE_CHOICES,
            default="enable",
            help="Enable quantization of {}, or disable to keep it floating-point.".format(
                description
            ),
        )
    parser.add_argument(
        "--second-layernorm-input-bitwidth", type=int, default=16,
        help="Signed bitwidth for second LayerNorm input requantization.",
    )
    parser.add_argument(
        "--second-layernorm-input-requant", dest="second_layernorm_input_requant_enable",
        choices=ENABLE_CHOICES, default="enable",
        help="Enable or disable second LayerNorm input requantization.",
    )
    parser.add_argument(
        "--second-layernorm-input-scaling-mode", choices=SCALING_MODES, default="calibration",
        help="Calibrate second LayerNorm input scales or learn them after first-batch initialization.",
    )
    parser.add_argument(
        "--second-layernorm-input-scaling-granularity", choices=("per_tensor", "per_row"), default="per_tensor",
        help="One input scale for the tensor or one per token row.",
    )
    parser.add_argument(
        "--first-layernorm-function-assignment-mode",
        dest="layernorm_function_assignment_mode",
        choices=SUPPORTED_LAYERNORM_FUNCTION_ASSIGNMENT_MODES,
        default="global",
        help="Use one first-LayerNorm function globally, or standalone choices.",
    )
    parser.add_argument(
        "--first-layernorm-default-function",
        dest="layernorm_default_function",
        required=True,
        choices=SUPPORTED_LAYERNORM_FUNCTIONS,
        help="Required default function for every first LayerNorm.",
    )
    parser.add_argument(
        "--standalone-layernorm-function-overrides",
        type=_standalone_overrides,
        default=None,
        help=(
            "JSON object or list used only in standalone mode. Example: "
            "'{\"0\": \"I_BERT_layernorm\", \"3\": \"Model_2\"}'"
        ),
    )
    parser.add_argument(
        "--second-layernorm-function-assignment-mode",
        choices=SUPPORTED_LAYERNORM_FUNCTION_ASSIGNMENT_MODES,
        default="global",
        help="Use one second-LayerNorm function globally, or standalone choices.",
    )
    parser.add_argument(
        "--second-layernorm-default-function",
        required=True,
        choices=SUPPORTED_LAYERNORM_FUNCTIONS,
        help="Required default function for every second LayerNorm.",
    )
    parser.add_argument(
        "--standalone-second-layernorm-function-overrides",
        type=_standalone_overrides,
        default=None,
        help=(
            "JSON object or list used only in standalone mode. Example: "
            "'{\"0\": \"I_BERT_layernorm\", \"3\": \"Model_2\"}'"
        ),
    )
    parser.add_argument(
        "--output-layernorm-input-bitwidth",
        type=int,
        default=DEFAULT_LAYERNORM_INPUT_BITWIDTH,
        help="Bitwidth for final output LayerNorm input requantization.",
    )
    parser.add_argument(
        "--output-layernorm-input-requant",
        dest="output_layernorm_input_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable final output LayerNorm input requantization.",
    )
    parser.add_argument(
        "--output-layernorm-input-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How final output LayerNorm input scales are updated.",
    )
    parser.add_argument(
        "--output-layernorm-input-scaling-granularity",
        choices=LAYERNORM_INPUT_GRANULARITIES,
        default="per_tensor",
        help="Use one input scale for the tensor or one scale per feature channel.",
    )
    parser.add_argument(
        "--output-layernorm-default-function",
        "--output-layernorm-function",
        dest="output_layernorm_function",
        choices=SUPPORTED_LAYERNORM_FUNCTIONS,
        default="I_ViT_layernorm",
        help="Function for the final LayerNorm before the classification head.",
    )
    parser.add_argument("--output-layernorm-output-quantization-scheme",
                        dest="output_layernorm_output_quantization_scheme",
                        choices=("uniform", "shared-scale-power-of-two"), default="uniform")
    parser.add_argument("--output-layernorm-output-exponent-bitwidth",
                        dest="output_layernorm_output_exponent_bitwidth", type=int, choices=range(1, 7), default=4)
    parser.add_argument(
        "--output-layernorm-output-bitwidth",
        type=int,
        default=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
        help="Bitwidth for final LayerNorm output requantization.",
    )
    parser.add_argument(
        "--output-layernorm-output-requant",
        dest="output_layernorm_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable final LayerNorm output requantization.",
    )
    parser.add_argument(
        "--output-layernorm-output-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How final LayerNorm output scales are updated.",
    )
    parser.add_argument(
        "--output-layernorm-output-scaling-granularity",
        choices=SUPPORTED_LAYERNORM_OUTPUT_REQUANT_GRANULARITIES,
        default="per_tensor",
        help="Final LayerNorm output scale granularity.",
    )
    parser.add_argument(
        "--output-fc-weight-bitwidth",
        type=int,
        default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
        help="Bitwidth for classification-head weight quantization.",
    )
    parser.add_argument(
        "--output-fc-weight-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable classification-head weight quantization.",
    )
    parser.add_argument(
        "--output-fc-weight-scaling-factor",
        type=_json_or_float,
        default=DEFAULT_SCALING_FACTOR,
        help="Float or JSON list of classification-head weight scales.",
    )
    parser.add_argument(
        "--output-fc-weight-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How classification-head weight scales are initialized/updated.",
    )
    parser.add_argument(
        "--output-fc-weight-scaling-granularity",
        choices=WEIGHT_GRANULARITIES,
        default="per_row",
        help="Classification-head weight scale granularity.",
    )
    parser.add_argument(
        "--output-fc-bias-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable classification-head bias quantization.",
    )
    parser.add_argument("--first-layernorm-output-quantization-scheme",
                        dest="layernorm_output_quantization_scheme",
                        choices=("uniform", "shared-scale-power-of-two"), default="uniform")
    parser.add_argument("--first-layernorm-output-exponent-bitwidth",
                        dest="layernorm_output_exponent_bitwidth", type=int, choices=range(1, 7), default=4)
    parser.add_argument(
        "--first-layernorm-output-bitwidth",
        dest="layernorm_output_bitwidth",
        type=int,
        default=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
        help="Bitwidth for post first-LayerNorm output requantization.",
    )
    parser.add_argument(
        "--first-layernorm-output-requant",
        dest="layernorm_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable post first-LayerNorm output requantization.",
    )
    parser.add_argument(
        "--first-layernorm-output-scaling-mode",
        dest="layernorm_output_scaling_mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How post first-LayerNorm output requantization scales are updated.",
    )
    parser.add_argument(
        "--first-layernorm-output-scaling-granularity",
        dest="layernorm_output_scaling_granularity",
        choices=("per_tensor", "per_row"),
        default="per_tensor",
        help="Post first-LayerNorm output requantization granularity.",
    )
    parser.add_argument("--second-layernorm-output-quantization-scheme",
                        dest="second_layernorm_output_quantization_scheme",
                        choices=("uniform", "shared-scale-power-of-two"), default="uniform")
    parser.add_argument("--second-layernorm-output-exponent-bitwidth",
                        dest="second_layernorm_output_exponent_bitwidth", type=int, choices=range(1, 7), default=4)
    parser.add_argument(
        "--second-layernorm-output-bitwidth",
        type=int,
        default=DEFAULT_LAYERNORM_OUTPUT_BITWIDTH,
        help="Bitwidth for post second-LayerNorm output requantization.",
    )
    parser.add_argument(
        "--second-layernorm-output-requant",
        dest="second_layernorm_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable post second-LayerNorm output requantization.",
    )
    parser.add_argument(
        "--second-layernorm-output-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How post second-LayerNorm output requantization scales are updated.",
    )
    parser.add_argument(
        "--second-layernorm-output-scaling-granularity",
        choices=("per_tensor", "per_row"),
        default="per_tensor",
        help="Post second-LayerNorm output requantization granularity.",
    )
    parser.add_argument(
        "--mlp-fc1-weight-bitwidth",
        type=int,
        default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
        help="Bitwidth for the first MLP projection weight quantization.",
    )
    parser.add_argument(
        "--mlp-fc1-weight-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable first MLP projection weight quantization.",
    )
    parser.add_argument(
        "--mlp-fc1-weight-scaling-factor",
        type=_json_or_float,
        default=DEFAULT_SCALING_FACTOR,
        help=(
            "Float scale or JSON list of scales for the first MLP projection "
            "weight quantization."
        ),
    )
    parser.add_argument(
        "--mlp-fc1-weight-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help=(
            "How the first MLP projection weight scales are "
            "initialized/updated."
        ),
    )
    parser.add_argument(
        "--mlp-fc1-weight-scaling-granularity",
        choices=WEIGHT_GRANULARITIES,
        default="per_row",
        help="First MLP projection weight scale granularity.",
    )
    parser.add_argument(
        "--mlp-fc1-bias-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable first MLP projection bias quantization.",
    )
    parser.add_argument(
        "--mlp-fc1-output-bitwidth",
        type=int,
        default=DEFAULT_MLP_FC1_OUTPUT_BITWIDTH,
        help="Bitwidth for first MLP projection output requantization.",
    )
    parser.add_argument(
        "--mlp-fc1-output-requant",
        dest="mlp_fc1_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable first MLP projection output requantization.",
    )
    parser.add_argument(
        "--mlp-fc1-output-scaling-granularity",
        choices=("per_tensor", "per_column"), default="per_tensor",
        help="FC1 output scale granularity: one tensor scale or one per feature column.",
    )
    parser.add_argument(
        "--mlp-fc1-output-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How first MLP projection output requantization scales are updated.",
    )
    parser.add_argument(
        "--gelu-function-assignment-mode",
        choices=SUPPORTED_GELU_FUNCTION_ASSIGNMENT_MODES,
        default="global",
        help="Use one GELU function globally, or standalone choices.",
    )
    parser.add_argument(
        "--gelu-default-function",
        required=True,
        choices=SUPPORTED_GELU_FUNCTIONS,
        help="Required default function for every MLP GELU.",
    )
    parser.add_argument(
        "--standalone-gelu-function-overrides",
        type=_standalone_gelu_overrides,
        default=None,
        help=(
            "JSON object or list used only in standalone mode. Example: "
            "'{\"0\": \"I_BERT_gelu\", \"3\": \"Model_2\"}'"
        ),
    )
    parser.add_argument("--gelu-output-quantization-scheme",
                        choices=("uniform", "signed-logarithmic", "unsigned-logarithmic"), default="uniform",
                        help="Uniform, signed-logarithmic, or unsigned-logarithmic GELU output quantization.")
    parser.add_argument(
        "--gelu-output-bitwidth",
        type=int,
        default=DEFAULT_GELU_OUTPUT_BITWIDTH,
        help="Bitwidth for GELU output requantization.",
    )
    parser.add_argument(
        "--gelu-output-requant",
        dest="gelu_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable GELU output requantization.",
    )
    parser.add_argument(
        "--gelu-output-scaling-granularity",
        choices=("per_tensor",), default="per_tensor",
        help="GELU output uses one scale for the whole tensor.",
    )
    parser.add_argument('--softmax-output-scaling-initialization-multiplier', dest='softmax_output_scaling_initialization_multiplier', type=float, default=1.0)
    parser.add_argument('--first-layernorm-output-scaling-initialization-multiplier', dest='layernorm_output_scaling_initialization_multiplier', type=float, default=1.0)
    parser.add_argument('--second-layernorm-output-scaling-initialization-multiplier', dest='second_layernorm_output_scaling_initialization_multiplier', type=float, default=1.0)
    parser.add_argument('--output-layernorm-output-scaling-initialization-multiplier', dest='output_layernorm_output_scaling_initialization_multiplier', type=float, default=1.0)
    parser.add_argument('--gelu-output-scaling-initialization-multiplier', type=float, default=1.0,
                        help='Multiplier for first-batch GELU output scale initialization.')
    parser.add_argument(
        "--gelu-output-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How GELU output requantization scales are updated.",
    )
    parser.add_argument(
        "--mlp-fc2-weight-bitwidth",
        type=int,
        default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
        help="Bitwidth for the second MLP projection weight quantization.",
    )
    parser.add_argument(
        "--mlp-fc2-weight-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable second MLP projection weight quantization.",
    )
    parser.add_argument(
        "--mlp-fc2-weight-scaling-factor",
        type=_json_or_float,
        default=DEFAULT_SCALING_FACTOR,
        help=(
            "Float scale or JSON list of scales for the second MLP projection "
            "weight quantization."
        ),
    )
    parser.add_argument(
        "--mlp-fc2-weight-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help=(
            "How the second MLP projection weight scales are "
            "initialized/updated."
        ),
    )
    parser.add_argument(
        "--mlp-fc2-weight-scaling-granularity",
        choices=WEIGHT_GRANULARITIES,
        default="per_row",
        help="Second MLP projection weight scale granularity.",
    )
    parser.add_argument(
        "--mlp-fc2-bias-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable second MLP projection bias quantization.",
    )
    parser.add_argument(
        "--mlp-fc2-output-requant",
        dest="mlp_fc2_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable second MLP projection output requantization.",
    )
    for name in ("wq", "wk", "wv"):
        label = name.upper()
        parser.add_argument(
            "--{}-weight-bitwidth".format(name),
            type=int,
            default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
            help="Bitwidth for {} projection weight quantization.".format(label),
        )
        parser.add_argument(
            "--{}-weight-quantization".format(name),
            choices=ENABLE_DISABLE_CHOICES,
            default="enable",
            help="Enable or disable {} projection weight quantization.".format(
                label
            ),
        )
        parser.add_argument(
            "--{}-weight-scaling-factor".format(name),
            type=_json_or_float,
            default=DEFAULT_SCALING_FACTOR,
            help=(
                "Float scale or JSON list of scales for {} projection "
                "weight quantization."
            ).format(label),
        )
        parser.add_argument(
            "--{}-weight-scaling-mode".format(name),
            choices=SCALING_MODES,
            default="calibration",
            help="How {} projection weight scales are initialized/updated.".format(
                label
            ),
        )
        parser.add_argument(
            "--{}-weight-scaling-granularity".format(name),
            choices=WEIGHT_GRANULARITIES,
            default="per_tensor",
            help="{} projection weight scale granularity.".format(label),
        )
        parser.add_argument(
            "--{}-bias-quantization".format(name),
            choices=ENABLE_DISABLE_CHOICES,
            default="enable",
            help="Enable or disable {} projection bias quantization.".format(label),
        )
    parser.add_argument(
        "--wo-weight-bitwidth",
        type=int,
        default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
        help="Bitwidth for Wo output projection weight quantization.",
    )
    parser.add_argument(
        "--wo-weight-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable Wo output projection weight quantization.",
    )
    parser.add_argument(
        "--wo-weight-scaling-factor",
        type=_json_or_float,
        default=DEFAULT_SCALING_FACTOR,
        help=(
            "Float scale or JSON list of scales for Wo output projection "
            "weight quantization."
        ),
    )
    parser.add_argument(
        "--wo-weight-scaling-mode",
        choices=SCALING_MODES,
        default="calibration",
        help="How Wo output projection weight scales are initialized/updated.",
    )
    parser.add_argument(
        "--wo-weight-scaling-granularity",
        choices=WEIGHT_GRANULARITIES,
        default="per_row",
        help="Wo output projection weight scale granularity.",
    )
    parser.add_argument(
        "--wo-bias-quantization",
        choices=ENABLE_DISABLE_CHOICES,
        default="enable",
        help="Enable or disable Wo output projection bias quantization.",
    )
    parser.add_argument(
        "--wo-output-requant",
        dest="wo_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable Wo output requantization.",
    )

    for name in ("q", "k", "v"):
        parser.add_argument(
            "--{}-bitwidth".format(name),
            type=int,
            default=DEFAULT_EMBEDDING_WEIGHT_BITWIDTH,
            help="Bitwidth for {} requantization.".format(name.upper()),
        )
        parser.add_argument(
            "--{}-requant".format(name),
            dest="{}_requant_enable".format(name),
            choices=ENABLE_CHOICES,
            default="enable",
            help="Enable or disable {} requantization.".format(name.upper()),
        )
        parser.add_argument(
            "--{}-scaling-factor".format(name),
            type=_json_or_float,
            default=DEFAULT_SCALING_FACTOR,
            help="Float scale or JSON list of scales for {} requantization.".format(
                name.upper()
            ),
        )
        parser.add_argument(
            "--{}-scaling-mode".format(name),
            choices=SCALING_MODES,
            default="calibration",
            help="How {} requantization scales are initialized/updated.".format(
                name.upper()
            ),
        )
        parser.add_argument(
            "--{}-scaling-granularity".format(name),
            choices=(Q_REQUANT_GRANULARITIES if name == "q" else K_REQUANT_GRANULARITIES if name == "k" else QKV_REQUANT_GRANULARITIES),
            default="per_tensor",
            help="{} requantization scale granularity.".format(name.upper()),
        )

    parser.add_argument(
        "--qkt-bitwidth",
        type=int,
        default=DEFAULT_QKT_BITWIDTH,
        help="Bitwidth for QK^T requantization.",
    )
    parser.add_argument(
        "--qkt-requant",
        dest="qkt_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable QK^T requantization.",
    )
    parser.add_argument(
        "--qkt-scaling-mode",
        choices=SCALING_MODES,
        default="trainable",
        help="How QK^T requantization scales are initialized/updated.",
    )
    parser.add_argument(
        "--qkt-scaling-granularity",
        choices=SUPPORTED_QKT_REQUANT_GRANULARITIES,
        default="per_tensor",
        help="QK^T requantization scale granularity.",
    )
    parser.add_argument(
        "--softmax-function-assignment-mode",
        choices=SUPPORTED_SOFTMAX_FUNCTION_ASSIGNMENT_MODES,
        default="global",
        help="Use one softmax function globally, or standalone choices.",
    )
    parser.add_argument(
        "--softmax-default-function",
        required=True,
        choices=SUPPORTED_SOFTMAX_FUNCTIONS,
        help="Required default function for every attention softmax.",
    )
    parser.add_argument(
        "--standalone-softmax-function-overrides",
        type=_standalone_softmax_overrides,
        default=None,
        help=(
            "JSON object or list used only in standalone mode. Example: "
            "'{\"0\": \"I_BERT_softmax\", \"3\": \"Model_2\"}'"
        ),
    )
    parser.add_argument("--softmax-output-quantization-scheme",
                        choices=("uniform", "logarithmic"), default="uniform",
                        help="Uniform or reconstructed base-two logarithmic softmax output quantization.")
    parser.add_argument(
        "--softmax-output-bitwidth",
        type=int,
        default=DEFAULT_SOFTMAX_OUTPUT_BITWIDTH,
        help="Bitwidth for unsigned asymmetric softmax output requantization.",
    )
    parser.add_argument(
        "--softmax-output-requant",
        dest="softmax_output_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable softmax output requantization.",
    )
    parser.add_argument(
        "--softmax-output-scaling-mode",
        choices=SCALING_MODES,
        default="trainable",
        help="How softmax output requantization scales are initialized/updated.",
    )
    parser.add_argument(
        "--softmax-output-scaling-granularity",
        choices=SUPPORTED_SOFTMAX_OUTPUT_REQUANT_GRANULARITIES,
        default="per_tensor",
        help="Softmax output requantization scale granularity.",
    )
    parser.add_argument(
        "--attention-value-bitwidth",
        type=int,
        default=DEFAULT_ATTENTION_VALUE_BITWIDTH,
        help="Bitwidth for attention value requantization after head concatenation, before Wo.",
    )
    parser.add_argument(
        "--attention-value-requant",
        dest="attention_value_requant_enable",
        choices=ENABLE_CHOICES,
        default="enable",
        help="Enable or disable attention value requantization.",
    )
    parser.add_argument(
        "--attention-value-scaling-mode",
        choices=SCALING_MODES,
        default="trainable",
        help="How attention value requantization scales are initialized/updated.",
    )
    parser.add_argument(
        "--attention-value-scaling-granularity",
        choices=SUPPORTED_ATTENTION_VALUE_REQUANT_GRANULARITIES,
        default="per_tensor",
        help="Attention value requantization scale granularity.",
    )
    parser.add_argument(
        "--output-config",
        default=None,
        help="Optional JSON path where the generated config is saved.",
    )
    parser.add_argument(
        "--load-model",
        action="store_true",
        help="Load the selected timm model after building the config.",
    )
    parser.add_argument(
        "--timm-model-name",
        default=None,
        choices=sorted(TIMM_MODEL_NAMES.values()),
        help="Optional explicit timm model name. Defaults from --model-name.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load pretrained timm weights. This may download weights.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=1000,
        help="Number of output classes passed to timm.create_model.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for the loaded model, for example cpu or cuda.",
    )
    parser.add_argument(
        "--initialize-scales-from-model",
        action="store_true",
        help=(
            "After loading a model, initialize weight scales from its actual "
            "weights before saving the config."
        ),
    )
    parser.add_argument(
        "--apply-quantization-wrappers",
        action="store_true",
        help="After loading a model, apply the configured quantization wrappers.",
    )
    parser.add_argument(
        "--activate-all-quantization",
        default="enable",
        choices=ENABLE_DISABLE_CHOICES,
        help=(
            "Enable or disable all quantization wrappers. When set to disable, "
            "wrappers are skipped even if --apply-quantization-wrappers is "
            "also provided."
        ),
    )
    parser.add_argument(
        "--save-model-state",
        default=None,
        help="Optional path where the loaded/wrapped model state_dict is saved.",
    )
    parser.add_argument(
        "--run-inference",
        action="store_true",
        help="Run one forward inference pass after loading the model.",
    )
    parser.add_argument(
        "--input-image",
        default=None,
        help="Image path for inference. Uses timm ImageNet preprocessing.",
    )
    parser.add_argument(
        "--random-input",
        action="store_true",
        help="Use a random input tensor for inference instead of an image.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size used with --random-input.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Number of top predictions to print after inference.",
    )
    parser.add_argument(
        "--output-logits",
        default=None,
        help="Optional JSON path for logits and top-k inference outputs.",
    )
    parser.add_argument(
        "--evaluate-validation",
        action="store_true",
        help="Evaluate top-1/top-5 accuracy on an ImageFolder validation set.",
    )
    parser.add_argument(
        "--validation-dir",
        default=None,
        help="Path to ImageFolder validation directory with class subfolders.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Batch size for validation-set evaluation.",
    )
    parser.add_argument(
        "--eval-num-workers",
        type=int,
        default=2,
        help="DataLoader workers for validation-set evaluation.",
    )
    parser.add_argument(
        "--max-eval-images",
        type=int,
        default=None,
        help="Optional limit for quick validation evaluation smoke tests.",
    )
    parser.add_argument(
        "--use-amp",
        action="store_true",
        help="Use CUDA autocast during validation evaluation.",
    )
    parser.add_argument(
        "--output-metrics",
        default=None,
        help="Optional JSON path for validation accuracy metrics.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the complete generated config as JSON.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored rows in the parsed quantization parameter table.",
    )
    parser.add_argument(
        "--hide-parameter-table",
        action="store_true",
        help="Do not print the parsed quantization parameter table.",
    )
    parser.add_argument(
        "--disable-warning-print",
        action="store_true",
        help="Suppress warning output from Python and common model-loading libraries.",
    )
    return parser


def _args_to_config_kwargs(args):
    return {
        "model_name": args.model_name,
        "input_bitwidth": args.input_bitwidth,
        "input_scaling_mode": args.input_scaling_mode,
        "input_scaling_factor": args.input_scaling_factor,
        "input_scaling_granularity": args.input_scaling_granularity,
        "use_quantized_input_values": _enable_disable_enabled(
            args.input_quantization
        ),
        "embedding_weight_bitwidth": args.embedding_weight_bitwidth,
        "embedding_weight_quantization": args.embedding_weight_quantization,
        "embedding_bias_quantization": args.embedding_bias_quantization,
        "embedding_bias_scaling_mode": args.embedding_bias_scaling_mode,
        "cls_token_quantization": args.cls_token_quantization,
        "cls_token_scaling_mode": args.cls_token_scaling_mode,
        "pos_embed_quantization": args.pos_embed_quantization,
        "pos_embed_scaling_mode": args.pos_embed_scaling_mode,
        "embedding_weight_scaling_factor": args.embedding_weight_scaling_factor,
        "embedding_weight_scaling_mode": args.embedding_weight_scaling_mode,
        "embedding_weight_scaling_granularity": (
            args.embedding_weight_scaling_granularity
        ),
        "embedding_projection_output_quantization_mode": args.embedding_projection_output_quantization_mode,
        "embedding_projection_output_exponent_bitwidth": args.embedding_projection_output_exponent_bitwidth,
        "embedding_projection_output_bitwidth": (
            args.embedding_projection_output_bitwidth
        ),
        "embedding_projection_output_requant_enable": (
            args.embedding_projection_output_requant_enable
        ),
        "embedding_projection_output_scaling_granularity": args.embedding_projection_output_scaling_granularity,
        "embedding_projection_output_scaling_mode": (
            args.embedding_projection_output_scaling_mode
        ),
        "layernorm_input_bitwidth": args.layernorm_input_bitwidth,
        "layernorm_input_requant_enable": args.layernorm_input_requant_enable,
        "layernorm_input_scaling_mode": args.layernorm_input_scaling_mode,
        "layernorm_input_scaling_granularity": args.layernorm_input_scaling_granularity,
        "second_layernorm_input_bitwidth": args.second_layernorm_input_bitwidth,
        "second_layernorm_input_requant_enable": (
            args.second_layernorm_input_requant_enable
        ),
        "second_layernorm_input_scaling_mode": args.second_layernorm_input_scaling_mode,
        "second_layernorm_input_scaling_granularity": args.second_layernorm_input_scaling_granularity,
        "layernorm_function_assignment_mode": (
            args.layernorm_function_assignment_mode
        ),
        "layernorm_default_function": args.layernorm_default_function,
        "standalone_layernorm_function_overrides": (
            args.standalone_layernorm_function_overrides
        ),
        "second_layernorm_function_assignment_mode": (
            args.second_layernorm_function_assignment_mode
        ),
        "second_layernorm_default_function": (
            args.second_layernorm_default_function
        ),
        "standalone_second_layernorm_function_overrides": (
            args.standalone_second_layernorm_function_overrides
        ),
        "output_layernorm_input_bitwidth": (
            args.output_layernorm_input_bitwidth
        ),
        "output_layernorm_input_requant_enable": (
            args.output_layernorm_input_requant_enable
        ),
        "output_layernorm_input_scaling_mode": (
            args.output_layernorm_input_scaling_mode
        ),
        "output_layernorm_input_scaling_granularity": (
            args.output_layernorm_input_scaling_granularity
        ),
        "output_layernorm_function": args.output_layernorm_function,
        "output_layernorm_output_quantization_scheme": args.output_layernorm_output_quantization_scheme,
        "output_layernorm_output_exponent_bitwidth": args.output_layernorm_output_exponent_bitwidth,
        "output_layernorm_output_bitwidth": (
            args.output_layernorm_output_bitwidth
        ),
        "output_layernorm_output_requant_enable": (
            args.output_layernorm_output_requant_enable
        ),
        "output_layernorm_output_scaling_mode": (
            args.output_layernorm_output_scaling_mode
        ),
        "output_layernorm_output_scaling_granularity": (
            args.output_layernorm_output_scaling_granularity
        ),
        "output_fc_weight_bitwidth": args.output_fc_weight_bitwidth,
        "output_fc_weight_quantization": args.output_fc_weight_quantization,
        "output_fc_weight_scaling_factor": args.output_fc_weight_scaling_factor,
        "output_fc_weight_scaling_mode": args.output_fc_weight_scaling_mode,
        "output_fc_weight_scaling_granularity": (
            args.output_fc_weight_scaling_granularity
        ),
        "output_fc_bias_quantization": args.output_fc_bias_quantization,
        "layernorm_output_quantization_scheme": args.layernorm_output_quantization_scheme,
        "layernorm_output_exponent_bitwidth": args.layernorm_output_exponent_bitwidth,
        "layernorm_output_bitwidth": args.layernorm_output_bitwidth,
        "layernorm_output_requant_enable": args.layernorm_output_requant_enable,
        "layernorm_output_scaling_mode": args.layernorm_output_scaling_mode,
        "layernorm_output_scaling_granularity": (
            args.layernorm_output_scaling_granularity
        ),
        "second_layernorm_output_quantization_scheme": args.second_layernorm_output_quantization_scheme,
        "second_layernorm_output_exponent_bitwidth": args.second_layernorm_output_exponent_bitwidth,
        "second_layernorm_output_bitwidth": (
            args.second_layernorm_output_bitwidth
        ),
        "second_layernorm_output_requant_enable": (
            args.second_layernorm_output_requant_enable
        ),
        "second_layernorm_output_scaling_mode": (
            args.second_layernorm_output_scaling_mode
        ),
        "second_layernorm_output_scaling_granularity": (
            args.second_layernorm_output_scaling_granularity
        ),
        "mlp_fc1_weight_bitwidth": args.mlp_fc1_weight_bitwidth,
        "mlp_fc1_weight_quantization": args.mlp_fc1_weight_quantization,
        "mlp_fc1_weight_scaling_factor": args.mlp_fc1_weight_scaling_factor,
        "mlp_fc1_weight_scaling_mode": args.mlp_fc1_weight_scaling_mode,
        "mlp_fc1_weight_scaling_granularity": (
            args.mlp_fc1_weight_scaling_granularity
        ),
        "mlp_fc1_bias_quantization": args.mlp_fc1_bias_quantization,
        "mlp_fc1_output_bitwidth": args.mlp_fc1_output_bitwidth,
        "mlp_fc1_output_requant_enable": args.mlp_fc1_output_requant_enable,
        "mlp_fc1_output_scaling_mode": args.mlp_fc1_output_scaling_mode,
        "mlp_fc1_output_scaling_granularity": args.mlp_fc1_output_scaling_granularity,
        "gelu_function_assignment_mode": args.gelu_function_assignment_mode,
        "gelu_default_function": args.gelu_default_function,
        "standalone_gelu_function_overrides": (
            args.standalone_gelu_function_overrides
        ),
        "gelu_output_bitwidth": args.gelu_output_bitwidth,
        "gelu_output_requant_enable": args.gelu_output_requant_enable,
        "gelu_output_scaling_mode": args.gelu_output_scaling_mode,
        "gelu_output_scaling_initialization_multiplier": args.gelu_output_scaling_initialization_multiplier,
        "softmax_output_scaling_initialization_multiplier": args.softmax_output_scaling_initialization_multiplier,
        "layernorm_output_scaling_initialization_multiplier": args.layernorm_output_scaling_initialization_multiplier,
        "second_layernorm_output_scaling_initialization_multiplier": args.second_layernorm_output_scaling_initialization_multiplier,
        "output_layernorm_output_scaling_initialization_multiplier": args.output_layernorm_output_scaling_initialization_multiplier,

        "gelu_output_quantization_scheme": args.gelu_output_quantization_scheme,
        "gelu_output_scaling_granularity": args.gelu_output_scaling_granularity,
        "mlp_fc2_weight_bitwidth": args.mlp_fc2_weight_bitwidth,
        "mlp_fc2_weight_quantization": args.mlp_fc2_weight_quantization,
        "mlp_fc2_weight_scaling_factor": args.mlp_fc2_weight_scaling_factor,
        "mlp_fc2_weight_scaling_mode": args.mlp_fc2_weight_scaling_mode,
        "mlp_fc2_weight_scaling_granularity": (
            args.mlp_fc2_weight_scaling_granularity
        ),
        "mlp_fc2_bias_quantization": args.mlp_fc2_bias_quantization,
        "mlp_fc2_output_requant_enable": args.mlp_fc2_output_requant_enable,
        "wq_weight_bitwidth": args.wq_weight_bitwidth,
        "wq_weight_quantization": args.wq_weight_quantization,
        "wq_weight_scaling_factor": args.wq_weight_scaling_factor,
        "wq_weight_scaling_mode": args.wq_weight_scaling_mode,
        "wq_weight_scaling_granularity": args.wq_weight_scaling_granularity,
        "wq_bias_quantization": args.wq_bias_quantization,
        "wk_weight_bitwidth": args.wk_weight_bitwidth,
        "wk_weight_quantization": args.wk_weight_quantization,
        "wk_weight_scaling_factor": args.wk_weight_scaling_factor,
        "wk_weight_scaling_mode": args.wk_weight_scaling_mode,
        "wk_weight_scaling_granularity": args.wk_weight_scaling_granularity,
        "wk_bias_quantization": args.wk_bias_quantization,
        "wv_weight_bitwidth": args.wv_weight_bitwidth,
        "wv_weight_quantization": args.wv_weight_quantization,
        "wv_weight_scaling_factor": args.wv_weight_scaling_factor,
        "wv_weight_scaling_mode": args.wv_weight_scaling_mode,
        "wv_weight_scaling_granularity": args.wv_weight_scaling_granularity,
        "wv_bias_quantization": args.wv_bias_quantization,
        "wo_weight_bitwidth": args.wo_weight_bitwidth,
        "wo_weight_quantization": args.wo_weight_quantization,
        "wo_weight_scaling_factor": args.wo_weight_scaling_factor,
        "wo_weight_scaling_mode": args.wo_weight_scaling_mode,
        "wo_weight_scaling_granularity": args.wo_weight_scaling_granularity,
        "wo_bias_quantization": args.wo_bias_quantization,
        "wo_output_requant_enable": args.wo_output_requant_enable,
        "q_bitwidth": args.q_bitwidth,
        "q_requant_enable": args.q_requant_enable,
        "q_scaling_factor": args.q_scaling_factor,
        "q_scaling_mode": args.q_scaling_mode,
        "q_scaling_granularity": args.q_scaling_granularity,
        "k_bitwidth": args.k_bitwidth,
        "k_requant_enable": args.k_requant_enable,
        "k_scaling_factor": args.k_scaling_factor,
        "k_scaling_mode": args.k_scaling_mode,
        "k_scaling_granularity": args.k_scaling_granularity,
        "v_bitwidth": args.v_bitwidth,
        "v_requant_enable": args.v_requant_enable,
        "v_scaling_factor": args.v_scaling_factor,
        "v_scaling_mode": args.v_scaling_mode,
        "v_scaling_granularity": args.v_scaling_granularity,
        "qkt_bitwidth": args.qkt_bitwidth,
        "qkt_requant_enable": args.qkt_requant_enable,
        "qkt_scaling_mode": args.qkt_scaling_mode,
        "qkt_scaling_granularity": args.qkt_scaling_granularity,
        "softmax_function_assignment_mode": (
            args.softmax_function_assignment_mode
        ),
        "softmax_default_function": args.softmax_default_function,
        "standalone_softmax_function_overrides": (
            args.standalone_softmax_function_overrides
        ),
        "softmax_output_quantization_scheme": args.softmax_output_quantization_scheme,
        "softmax_output_bitwidth": args.softmax_output_bitwidth,
        "softmax_output_requant_enable": args.softmax_output_requant_enable,
        "softmax_output_scaling_mode": args.softmax_output_scaling_mode,
        "softmax_output_scaling_granularity": (
            args.softmax_output_scaling_granularity
        ),
        "attention_value_bitwidth": args.attention_value_bitwidth,
        "attention_value_requant_enable": args.attention_value_requant_enable,
        "attention_value_scaling_mode": args.attention_value_scaling_mode,
        "attention_value_scaling_granularity": (
            args.attention_value_scaling_granularity
        ),
    }


def _format_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _enable_disable_enabled(value):
    return value == "enable"


def _disable_warning_prints():
    warnings.filterwarnings("ignore")
    logging.captureWarnings(True)
    logging.getLogger("py.warnings").setLevel(logging.ERROR)
    for logger_name in (
            "huggingface_hub",
            "timm",
            "torch",
            "torchvision"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


def _parser_defaults(parser):
    defaults = {}
    option_flags = {}
    for action in parser._actions:
        if not action.option_strings:
            continue
        defaults[action.dest] = action.default
        option_flags[action.dest] = set(action.option_strings)
    return defaults, option_flags


def _parser_actions(parser):
    actions = {}
    for action in parser._actions:
        if action.option_strings:
            actions[action.dest] = action
    return actions


def _provided_dests(parser, argv):
    _, option_flags = _parser_defaults(parser)
    provided = set()
    argv = list(argv)
    for dest, flags in option_flags.items():
        for flag in flags:
            if flag in argv:
                provided.add(dest)
                break
    return provided


def _row_source(parameter, value, defaults, provided_dests, effective=False):
    if effective:
        return "effective"
    if parameter in ("quantization_scheme", "signed", "granularity"):
        return "fixed"
    if parameter == "effective_value_note":
        return "derived"
    if parameter in provided_dests:
        return "argument"
    default = defaults.get(parameter, argparse.SUPPRESS)
    if default is argparse.SUPPRESS:
        return "fixed"
    if value == default:
        return "default"
    return "derived"


def _qkv_effective_values(args, name):
    return {
        "bitwidth": getattr(args, "{}_bitwidth".format(name)),
        "enable": getattr(args, "{}_requant_enable".format(name)),
        "scaling_factor": getattr(args, "{}_scaling_factor".format(name)),
        "scaling_mode": getattr(args, "{}_scaling_mode".format(name)),
        "scaling_granularity": getattr(args, "{}_scaling_granularity".format(name)),
        "note": "",
    }


def _combined_input_embedding_scale(args):
    return "input_scaling_factor * embedding_weight_scaling_factor"


def _derived_possible_values(target, parameter):
    if target == 'embedding_projection_output_requant' and parameter == 'scaling_mode':
        return 'independent: calibration or trainable; dependent: detached or trainable'
    if target == 'embedding_projection_output_requant' and parameter == 'granularity':
        return 'per_tensor, per_column, per_row, per_row_per_column; inherited in dependent mode'
    if target == "model_input" and parameter == "implementation":
        return "flattened_patch_input_wrapper"
    if target == "model_input" and parameter == "scale_computation":
        return "range per tensor or patch-row / (2^(bits-1)-1); calibrated, first-batch initialized then learned, or fixed"
    if target == "model_input" and parameter == "quantization_enabled":
        return "True when input_quantization=enable, else False"
    if target == "model_input" and parameter == "quantization_scheme":
        return "none or symmetric uniform"
    if target == "model_input" and parameter == "signed":
        return "None or True"
    if target == "model_input" and parameter == "granularity":
        return "none, per_tensor, per_row"
    if target == "model_input" and parameter == "value_type":
        return "floating_point or quantized"
    if target == "embedding_bias" and parameter == "granularity":
        return "per_tensor, per_column, per_row, per_row_per_column; derived from input and weight scales"
    if target == "pos_embed" and parameter == "granularity":
        return "per_tensor, per_column, per_row, per_row_per_column; inherited from concatenated-token scales"
    if target == "pos_embed" and parameter == "scaling_factor":
        return "corresponding concatenated-token scales: output requantization or patch accumulator scales, with the actual CLS scale at the prefix position"
    if target == "cls_token" and parameter == "scaling_factor":
        return "shared source scale, or independently learned scale initialized from the detached patch-row mean"
    if target == "cls_token" and parameter == "granularity":
        return "per_tensor, per_column; determined by the source scale structure"
    if target == "embedding_bias" and parameter == "scaling_factor":
        return "input_scaling_factor * embedding_weight_scaling_factor"
    if target in ("wo_bias", "mlp_fc1_bias", "mlp_fc2_bias") and parameter == "granularity":
        return "per_tensor, per_row; inherited from the matching weight"
    if target == "wo_bias" and parameter == "scaling_factor":
        return "attention_value_scaling_factor * wo_weight_scaling_factor"
    if target == "mlp_fc1_bias" and parameter == "scaling_factor":
        return "second_layernorm_output_scaling_factor * mlp_fc1_weight_scaling_factor"
    if target == "mlp_fc2_bias" and parameter == "scaling_factor":
        return "gelu_output_scaling_factor * mlp_fc2_weight_scaling_factor"
    if target == "wo_bias" and parameter == "source_activation_scale_param":
        return "blocks.N.attn.value.requant"
    if target == "mlp_fc1_bias" and parameter == "source_activation_scale_param":
        return "blocks.N.norm2.output_requant"
    if target == "mlp_fc2_bias" and parameter == "source_activation_scale_param":
        return "blocks.N.mlp.act.requant"
    if target == "wo_bias" and parameter == "source_weight_scale_param":
        return "blocks.N.attn.proj.weight"
    if target == "mlp_fc1_bias" and parameter == "source_weight_scale_param":
        return "blocks.N.mlp.fc1.weight"
    if target == "mlp_fc2_bias" and parameter == "source_weight_scale_param":
        return "blocks.N.mlp.fc2.weight"
    if target == "wo_output_requant" and parameter == "wo_output_bitwidth":
        return "from layernorm_input_bitwidth"
    if target == "wo_output_requant" and parameter == "granularity":
        return "from layernorm_input_requant granularity"
    if target == "wo_output_requant" and parameter == "scaling_factor":
        return "from_first_layernorm_input_requant"
    if target == "wo_output_requant" and parameter == "source_scale_param":
        return "blocks.N.norm1.input_requant"
    if target == "mlp_fc2_output_requant" and parameter == "mlp_fc2_output_bitwidth":
        return "from second_layernorm_input_bitwidth"
    if target == "mlp_fc2_output_requant" and parameter == "granularity":
        return "from second_layernorm_input_requant granularity"
    if target == "mlp_fc2_output_requant" and parameter == "scaling_factor":
        return "from_second_layernorm_input_requant"
    if target == "mlp_fc2_output_requant" and parameter == "source_scale_param":
        return "blocks.N.norm2.input_requant"
    if target == "mlp_fc1_output_requant" and parameter == "granularity":
        return "per_tensor"
    if target == "gelu_output_requant" and parameter == "granularity":
        return "per_tensor"
    if parameter.endswith("_bitwidth"):
        return "derived integer"
    if parameter == "effective_value_note":
        return "independent Q/K/V settings"
    return "derived"


def _possible_values(target, parameter, source_parameter, value, source, actions):
    if target == "model_input" and parameter == "input_scaling_factor":
        return "finite positive float (used in fixed mode)"
    if source == "fixed":
        return _format_value(value)
    if source == "derived":
        return _derived_possible_values(target, parameter)

    action = actions.get(source_parameter)
    if action is not None and action.choices is not None:
        return ", ".join(str(choice) for choice in action.choices)
    if action is not None and action.const is True:
        return "False, True"

    if parameter.endswith("_bitwidth") or source_parameter.endswith("_bitwidth"):
        return "integer"
    if (
            parameter.endswith("_scaling_factor")
            or source_parameter.endswith("_scaling_factor")
            or parameter == "weight_scaling_factor"):
        return "float, JSON list of floats"
    if "overrides" in source_parameter:
        return "None, JSON object, JSON list"
    return "user value"


def _quantization_parameter_priority(parameter):
    if parameter == 'quantization_mode':
        return 0.5
    if parameter == 'enable' or parameter.endswith('_quantization'):
        return 0
    if parameter.endswith('bitwidth') and not parameter.endswith('exponent_bitwidth'):
        return 1
    if parameter.endswith('granularity'):
        return 2
    if parameter.endswith('scaling_mode'):
        return 3
    if parameter.endswith('scaling_factor'):
        return 4
    return 5


def _quantization_parameter_rows(args):
    use_quantized_input_values = _enable_disable_enabled(
        args.input_quantization
    )
    model_shape = SUPPORTED_VIT_MODELS[args.model_name]
    patch_size = model_shape.get("patch_size", 16)
    if isinstance(patch_size, (list, tuple)):
        patch_height, patch_width = patch_size
    else:
        patch_height = patch_size
        patch_width = patch_size
    embedding_projection_multiplication_count = (
        int(model_shape.get("input_channels", 3))
        * int(patch_height)
        * int(patch_width)
    )
    embedding_projection_accumulation_bitwidth = int(math.ceil(math.log2(
        embedding_projection_multiplication_count
    )))
    embedding_bias_bitwidth = (
        int(args.input_bitwidth) + int(args.embedding_weight_bitwidth)
        + embedding_projection_accumulation_bitwidth
    )
    token_bitwidth = int(args.embedding_projection_output_bitwidth)
    dependent_embedding_output = args.embedding_projection_output_quantization_mode == 'dependent'
    embedding_output_granularity = (
        _embedding_bias_granularity(
            args.input_scaling_granularity if use_quantized_input_values else 'per_tensor',
            args.embedding_weight_scaling_granularity if args.embedding_weight_quantization == 'enable' else 'per_tensor')
        if dependent_embedding_output else args.embedding_projection_output_scaling_granularity)
    embedding_output_mode = args.embedding_projection_output_scaling_mode
    cls_config = _cls_token(
        args.input_bitwidth, args.embedding_weight_bitwidth, model_shape['embed_dim'],
        dict(enable=args.embedding_projection_output_requant_enable,
             output_bitwidth=args.embedding_projection_output_bitwidth,
             granularity=embedding_output_granularity, scaling_mode=embedding_output_mode),
        embedding_projection_multiplication_count,
        _embedding_bias_granularity(
            args.input_scaling_granularity if use_quantized_input_values else 'per_tensor',
            args.embedding_weight_scaling_granularity if args.embedding_weight_quantization == 'enable' else 'per_tensor'),
        enable=args.cls_token_quantization, scaling_mode=args.cls_token_scaling_mode,
    )
    output_requant_enabled = args.embedding_projection_output_requant_enable == 'enable'
    positional_bitwidth = token_bitwidth if output_requant_enabled else cls_config['cls_token_bitwidth']
    positional_granularity = embedding_output_granularity if output_requant_enabled else cls_config['source_granularity']
    positional_source = 'patch_embed.proj.output_requant' if output_requant_enabled else 'concatenated_tokens'

    qkv_projection_accumulation_count = int(model_shape["embed_dim"])
    qkv_projection_accumulation_bitwidth = int(math.ceil(math.log2(
        qkv_projection_accumulation_count
    )))
    wo_bias_bitwidth = (
        int(args.attention_value_bitwidth) + int(args.wo_weight_bitwidth)
        + qkv_projection_accumulation_bitwidth
    )
    mlp_fc1_bias_bitwidth = (
        int(args.second_layernorm_output_bitwidth)
        + int(args.mlp_fc1_weight_bitwidth)
        + qkv_projection_accumulation_bitwidth
    )
    mlp_fc2_projection_accumulation_count = int(model_shape["mlp_hidden_dim"])
    mlp_fc2_projection_accumulation_bitwidth = int(math.ceil(math.log2(
        mlp_fc2_projection_accumulation_count
    )))
    mlp_fc2_bias_bitwidth = (
        int(args.gelu_output_bitwidth)
        + int(args.mlp_fc2_weight_bitwidth)
        + mlp_fc2_projection_accumulation_bitwidth
    )
    output_fc_bias_bitwidth = (
        int(args.output_layernorm_output_bitwidth)
        + int(args.output_fc_weight_bitwidth)
        + qkv_projection_accumulation_bitwidth
    )
    first_shift_headroom = (2 ** args.layernorm_output_exponent_bitwidth - 1
        if args.layernorm_output_quantization_scheme == 'shared-scale-power-of-two'
        and args.layernorm_output_requant_enable == 'enable' else 0)
    second_shift_headroom = (2 ** args.second_layernorm_output_exponent_bitwidth - 1
        if args.second_layernorm_output_quantization_scheme == 'shared-scale-power-of-two'
        and args.second_layernorm_output_requant_enable == 'enable' else 0)
    final_shift_headroom = (2 ** args.output_layernorm_output_exponent_bitwidth - 1
        if args.output_layernorm_output_quantization_scheme == 'shared-scale-power-of-two'
        and args.output_layernorm_output_requant_enable == 'enable' else 0)
    mlp_fc1_bias_bitwidth += second_shift_headroom
    output_fc_bias_bitwidth += final_shift_headroom
    rows = [
        ("model_quantization", "activate_all_quantization",
         args.activate_all_quantization),
        ("model_input", "input_quantization",
         args.input_quantization),
        ("model_input", "input_bitwidth", args.input_bitwidth),
        ("model_input", "input_scaling_mode", args.input_scaling_mode),
        ("model_input", "input_scaling_factor", args.input_scaling_factor),
        ("model_input", "input_scaling_granularity", args.input_scaling_granularity),
        ("model_input", "scale_sharing_axes",
         "batch,patch_features; scale shape=(1,N,1)" if args.input_scaling_granularity == "per_row"
         else "batch,patches,patch_features; scalar scale", "derived"),
        ("model_input", "location", "flattened_patches_before_embedding_projection", "fixed"),
        ("model_input", "scale_computation",
         "input_scaling_factor" if args.input_scaling_mode == "fixed" else
         ("running range / Qmax" if args.input_scaling_mode == "calibration" else
          "first-batch range / Qmax; then gradient optimization"), "derived"),
        ("model_input", "quantization_scheme",
         "symmetric uniform" if use_quantized_input_values else "none", "derived"),
        ("model_input", "signed",
         True if use_quantized_input_values else None, "derived"),
        ("embedding_weight", "embedding_weight_quantization",
         args.embedding_weight_quantization),
        ("embedding_weight", "embedding_weight_bitwidth",
         args.embedding_weight_bitwidth),
        ("embedding_weight", "quantization_scheme", "symmetric uniform"),
        ("embedding_weight", "signed", True),
        ("embedding_weight", "embedding_weight_scaling_factor",
         args.embedding_weight_scaling_factor),
        ("embedding_weight", "embedding_weight_scaling_mode",
         args.embedding_weight_scaling_mode),
        ("embedding_weight", "embedding_weight_scaling_granularity",
         args.embedding_weight_scaling_granularity),
        ("embedding_bias", "embedding_bias_quantization", args.embedding_bias_quantization),
        ("embedding_bias", "scaling_mode", args.embedding_bias_scaling_mode),
        ("embedding_bias", "embedding_projection_accumulation_bitwidth",
         embedding_projection_accumulation_bitwidth, "derived"),
        ("embedding_bias", "embedding_bias_bitwidth",
         embedding_bias_bitwidth, "derived"),
        ("embedding_bias", "quantization_scheme", "symmetric_uniform"),
        ("embedding_bias", "signed", True),
        ("embedding_bias", "granularity",
         _embedding_bias_granularity(
             args.input_scaling_granularity if use_quantized_input_values else 'per_tensor',
             args.embedding_weight_scaling_granularity), "derived"),
        ("embedding_bias", "scaling_factor",
         _combined_input_embedding_scale(args), "derived"),
        ("embedding_projection_output_requant", "output_bitwidth",
         args.embedding_projection_output_bitwidth),
        ("embedding_projection_output_requant", "enable",
         args.embedding_projection_output_requant_enable),
        ("embedding_projection_output_requant", "quantization_scheme", "symmetric"),
        ("embedding_projection_output_requant", "signed", True),
        ("embedding_projection_output_requant", "granularity", embedding_output_granularity,
         "derived" if dependent_embedding_output else "argument"),
        ("embedding_projection_output_requant", "scaling_mode", embedding_output_mode),
        ("embedding_projection_output_requant", "quantization_mode", args.embedding_projection_output_quantization_mode),
        ("embedding_projection_output_requant", "exponent_bitwidth", args.embedding_projection_output_exponent_bitwidth),
        ("embedding_projection_output_requant", "scaling_factor",
         "input_scale * weight_scale * 2**clamp(round(theta),0,2**exponent_bits-1)"
         if dependent_embedding_output else "independent calibrated or learned scale", "derived"),
        ("cls_token", "cls_token_quantization", args.cls_token_quantization),
        ("cls_token", "cls_token_bitwidth", cls_config['cls_token_bitwidth'], "derived"),
        ("cls_token", "quantization_scheme", "symmetric_uniform"),
        ("cls_token", "signed", True),
        ("cls_token", "granularity", cls_config['granularity'], "derived"),
        ("cls_token", "scaling_mode", cls_config['scaling_mode'], "derived"),
        ("cls_token", "dependency_scaling_mode", args.cls_token_scaling_mode),
        ("cls_token", "scale_policy", cls_config['scale_policy'], "derived"),
        ("cls_token", "source_scale_param", cls_config['source_scale_param'], "derived"),
        ("cls_token", "scaling_factor", cls_config['scaling_factor'], "derived"),
        ("pos_embed", "pos_embed_quantization", args.pos_embed_quantization),
        ("pos_embed", "pos_embed_bitwidth", positional_bitwidth, "derived"),
        ("pos_embed", "quantization_scheme", "symmetric"),
        ("pos_embed", "signed", True),
        ("pos_embed", "granularity", positional_granularity, "derived"),
        ("pos_embed", "scaling_mode", args.pos_embed_scaling_mode),
        ("pos_embed", "source_scale_param", positional_source, "derived"),
        ("pos_embed", "scaling_factor", positional_source + ".scaling_factor (actual CLS scale at prefix)", "derived"),
        ("layernorm_input_requant", "layernorm_input_bitwidth", args.layernorm_input_bitwidth),
        ("layernorm_input_requant", "enable", args.layernorm_input_requant_enable),
        ("layernorm_input_requant", "quantization_scheme", "symmetric"),
        ("layernorm_input_requant", "signed", True),
        ("layernorm_input_requant", "granularity", args.layernorm_input_scaling_granularity),
        ("layernorm_input_requant", "layernorm_input_scaling_mode", args.layernorm_input_scaling_mode),
        ("layernorm_function", "layernorm_function_assignment_mode",
         args.layernorm_function_assignment_mode),
        ("layernorm_function", "layernorm_default_function",
         args.layernorm_default_function),
        ("layernorm_function", "standalone_layernorm_function_overrides",
         args.standalone_layernorm_function_overrides),
        ("layernorm_output_requant", "layernorm_output_quantization_scheme", args.layernorm_output_quantization_scheme),
        ("layernorm_output_requant", "layernorm_output_exponent_bitwidth", args.layernorm_output_exponent_bitwidth),
        ("layernorm_output_requant", "layernorm_output_bitwidth",
         args.layernorm_output_bitwidth),
        ("layernorm_output_requant", "enable",
         args.layernorm_output_requant_enable),
        ("layernorm_output_requant", "quantization_scheme", "symmetric"),
        ("layernorm_output_requant", "signed", True),
        ("layernorm_output_requant", "layernorm_output_scaling_mode",
         args.layernorm_output_scaling_mode),
        ("layernorm_output_requant", "layernorm_output_scaling_granularity",
         args.layernorm_output_scaling_granularity),
    ]
    for name in ("wq", "wk", "wv"):
        prefix = "{}_weight".format(name)
        bias_prefix = "{}_bias".format(name)
        weight_bitwidth = getattr(args, "{}_weight_bitwidth".format(name))
        weight_granularity = getattr(
            args,
            "{}_weight_scaling_granularity".format(name),
        )
        rows.extend([
            (prefix, "{}_weight_bitwidth".format(name),
            weight_bitwidth),
            (prefix, "{}_weight_quantization".format(name),
             getattr(args, "{}_weight_quantization".format(name))),
            (prefix, "quantization_scheme", "symmetric"),
            (prefix, "signed", True),
            (prefix, "{}_weight_scaling_factor".format(name),
             getattr(args, "{}_weight_scaling_factor".format(name))),
            (prefix, "{}_weight_scaling_mode".format(name),
             getattr(args, "{}_weight_scaling_mode".format(name))),
            (prefix, "{}_weight_scaling_granularity".format(name),
            weight_granularity),
            (bias_prefix, "{}_bias_quantization".format(name),
             getattr(args, "{}_bias_quantization".format(name))),
            (bias_prefix, "accumulation_count",
             qkv_projection_accumulation_count, "derived"),
            (bias_prefix, "accumulation_bitwidth",
             qkv_projection_accumulation_bitwidth, "derived"),
            (bias_prefix, "bias_bitwidth",
             (
                 int(args.layernorm_output_bitwidth)
                 + int(weight_bitwidth)
                 + qkv_projection_accumulation_bitwidth
                 + first_shift_headroom
             ), "derived"),
            (bias_prefix, "quantization_scheme", "symmetric"),
            (bias_prefix, "signed", True),
            (bias_prefix, "granularity", weight_granularity, "derived"),
            (bias_prefix, "scaling_factor",
             "layernorm_output_scaling_factor * {}_weight_scaling_factor".format(
                 name
             ), "derived"),
            (bias_prefix, "source_activation_scale_param",
             "blocks.N.norm1.output_requant", "derived"),
            (bias_prefix, "source_weight_scale_param",
             "blocks.N.attn.{}.weight".format(name[-1]), "derived"),
        ])
    for name in ("q", "k", "v"):
        values = _qkv_effective_values(args, name)
        prefix = "{}_requant".format(name)
        rows.extend([
            (prefix, "{}_bitwidth".format(name), values["bitwidth"]),
            (prefix, "enable", values["enable"]),
            (prefix, "quantization_scheme", "symmetric"),
            (prefix, "signed", True),
            (prefix, "{}_scaling_factor".format(name),
             values["scaling_factor"]),
            (prefix, "{}_scaling_mode".format(name),
             values["scaling_mode"]),
            (prefix, "{}_scaling_granularity".format(name),
             values["scaling_granularity"]),
        ])
        if values["note"]:
            rows.append((prefix, "effective_value_note", values["note"]))
    rows.extend([
        ("qkt_requant", "qkt_bitwidth", args.qkt_bitwidth),
        ("qkt_requant", "enable", args.qkt_requant_enable),
        ("qkt_requant", "quantization_scheme", "symmetric"),
        ("qkt_requant", "signed", True),
        ("qkt_requant", "qkt_scaling_mode", args.qkt_scaling_mode),
        ("qkt_requant", "qkt_scaling_granularity",
         args.qkt_scaling_granularity),
        ("softmax_function", "softmax_function_assignment_mode",
         args.softmax_function_assignment_mode),
        ("softmax_function", "softmax_default_function",
         args.softmax_default_function),
        ("softmax_function", "standalone_softmax_function_overrides",
         args.standalone_softmax_function_overrides),
        ("softmax_output_requant", "softmax_output_bitwidth",
         args.softmax_output_bitwidth),
        ("softmax_output_requant", "enable",
         args.softmax_output_requant_enable),
        ("softmax_output_requant", "quantization_scheme", args.softmax_output_quantization_scheme),
        ("softmax_output_requant", "signed", False),
        ("softmax_output_requant", "softmax_output_scaling_mode",
         args.softmax_output_scaling_mode),
        ("softmax_output_requant", "softmax_output_scaling_granularity",
         args.softmax_output_scaling_granularity),
        ("attention_value_requant", "attention_value_bitwidth",
         args.attention_value_bitwidth),
        ("attention_value_requant", "enable",
         args.attention_value_requant_enable),
        ("attention_value_requant", "quantization_scheme", "symmetric"),
        ("attention_value_requant", "signed", True),
        ("attention_value_requant", "attention_value_scaling_mode",
         args.attention_value_scaling_mode),
        ("attention_value_requant", "attention_value_scaling_granularity",
         args.attention_value_scaling_granularity),
        ("wo_weight", "weight_bitwidth", args.wo_weight_bitwidth),
        ("wo_weight", "wo_weight_quantization", args.wo_weight_quantization),
        ("wo_weight", "quantization_scheme", "symmetric"),
        ("wo_weight", "signed", True),
        ("wo_weight", "weight_scaling_factor",
         args.wo_weight_scaling_factor),
        ("wo_weight", "weight_scaling_mode",
         args.wo_weight_scaling_mode),
        ("wo_weight", "weight_scaling_granularity",
         args.wo_weight_scaling_granularity),
        ("wo_bias", "accumulation_count",
         qkv_projection_accumulation_count, "derived"),
        ("wo_bias", "accumulation_bitwidth",
         qkv_projection_accumulation_bitwidth, "derived"),
        ("wo_bias", "bias_bitwidth",
         wo_bias_bitwidth, "derived"),
        ("wo_bias", "wo_bias_quantization",
         args.wo_bias_quantization),
        ("wo_bias", "quantization_scheme", "symmetric"),
        ("wo_bias", "signed", True),
        ("wo_bias", "granularity",
         args.wo_weight_scaling_granularity, "derived"),
        ("wo_bias", "scaling_factor",
         "attention_value_scaling_factor * wo_weight_scaling_factor",
         "derived"),
        ("wo_bias", "source_activation_scale_param",
         "blocks.N.attn.value.requant", "derived"),
        ("wo_bias", "source_weight_scale_param",
         "blocks.N.attn.proj.weight", "derived"),
        ("wo_output_requant", "wo_output_bitwidth",
         args.layernorm_input_bitwidth, "derived"),
        ("wo_output_requant", "enable", args.wo_output_requant_enable),
        ("wo_output_requant", "quantization_scheme", "symmetric"),
        ("wo_output_requant", "signed", True),
        ("wo_output_requant", "granularity", args.layernorm_input_scaling_granularity, "derived"),
        ("wo_output_requant", "scaling_factor",
         "from_first_layernorm_input_requant", "derived"),
        ("wo_output_requant", "source_scale_param",
         "blocks.N.norm1.input_requant", "derived"),
        ("second_layernorm_input_requant", "second_layernorm_input_bitwidth",
         args.second_layernorm_input_bitwidth),
        ("second_layernorm_input_requant", "enable",
         args.second_layernorm_input_requant_enable),
        ("second_layernorm_input_requant", "quantization_scheme", "symmetric"),
        ("second_layernorm_input_requant", "signed", True),
        ("second_layernorm_input_requant", "granularity", args.second_layernorm_input_scaling_granularity),
        ("second_layernorm_input_requant", "second_layernorm_input_scaling_mode", args.second_layernorm_input_scaling_mode),
        ("second_layernorm_function", "second_layernorm_function_assignment_mode",
         args.second_layernorm_function_assignment_mode),
        ("second_layernorm_function", "second_layernorm_default_function",
         args.second_layernorm_default_function),
        ("second_layernorm_function",
         "standalone_second_layernorm_function_overrides",
         args.standalone_second_layernorm_function_overrides),
        ("second_layernorm_output_requant", "second_layernorm_output_quantization_scheme", args.second_layernorm_output_quantization_scheme),
        ("second_layernorm_output_requant", "second_layernorm_output_exponent_bitwidth", args.second_layernorm_output_exponent_bitwidth),
        ("second_layernorm_output_requant", "second_layernorm_output_bitwidth",
         args.second_layernorm_output_bitwidth),
        ("second_layernorm_output_requant", "enable",
         args.second_layernorm_output_requant_enable),
        ("second_layernorm_output_requant", "quantization_scheme", "symmetric"),
        ("second_layernorm_output_requant", "signed", True),
        ("second_layernorm_output_requant",
         "second_layernorm_output_scaling_mode",
         args.second_layernorm_output_scaling_mode),
        ("second_layernorm_output_requant",
         "second_layernorm_output_scaling_granularity",
         args.second_layernorm_output_scaling_granularity),
        ("mlp_fc1_weight", "weight_bitwidth",
         args.mlp_fc1_weight_bitwidth),
        ("mlp_fc1_weight", "mlp_fc1_weight_quantization",
         args.mlp_fc1_weight_quantization),
        ("mlp_fc1_weight", "quantization_scheme", "symmetric"),
        ("mlp_fc1_weight", "signed", True),
        ("mlp_fc1_weight", "weight_scaling_factor",
         args.mlp_fc1_weight_scaling_factor),
        ("mlp_fc1_weight", "weight_scaling_mode",
         args.mlp_fc1_weight_scaling_mode),
        ("mlp_fc1_weight", "weight_scaling_granularity",
         args.mlp_fc1_weight_scaling_granularity),
        ("mlp_fc1_bias", "accumulation_count",
         qkv_projection_accumulation_count, "derived"),
        ("mlp_fc1_bias", "accumulation_bitwidth",
         qkv_projection_accumulation_bitwidth, "derived"),
        ("mlp_fc1_bias", "bias_bitwidth",
         mlp_fc1_bias_bitwidth, "derived"),
        ("mlp_fc1_bias", "mlp_fc1_bias_quantization",
         args.mlp_fc1_bias_quantization),
        ("mlp_fc1_bias", "quantization_scheme", "symmetric"),
        ("mlp_fc1_bias", "signed", True),
        ("mlp_fc1_bias", "granularity",
         args.mlp_fc1_weight_scaling_granularity, "derived"),
        ("mlp_fc1_bias", "scaling_factor",
         "second_layernorm_output_scaling_factor * mlp_fc1_weight_scaling_factor",
         "derived"),
        ("mlp_fc1_bias", "source_activation_scale_param",
         "blocks.N.norm2.output_requant", "derived"),
        ("mlp_fc1_bias", "source_weight_scale_param",
         "blocks.N.mlp.fc1.weight", "derived"),
        ("mlp_fc1_output_requant", "mlp_fc1_output_bitwidth",
         args.mlp_fc1_output_bitwidth),
        ("mlp_fc1_output_requant", "enable",
         args.mlp_fc1_output_requant_enable),
        ("mlp_fc1_output_requant", "quantization_scheme", "symmetric"),
        ("mlp_fc1_output_requant", "signed", True),
        ("mlp_fc1_output_requant", "granularity", args.mlp_fc1_output_scaling_granularity),
        ("mlp_fc1_output_requant", "mlp_fc1_output_scaling_mode",
         args.mlp_fc1_output_scaling_mode),
        ("gelu_function", "gelu_function_assignment_mode",
         args.gelu_function_assignment_mode),
        ("gelu_function", "gelu_default_function",
         args.gelu_default_function),
        ("gelu_function", "standalone_gelu_function_overrides",
         args.standalone_gelu_function_overrides),
        ("gelu_output_requant", "gelu_output_bitwidth",
         args.gelu_output_bitwidth),
        ("gelu_output_requant", "enable",
         args.gelu_output_requant_enable),
        ("gelu_output_requant", "quantization_scheme", args.gelu_output_quantization_scheme),
        ("gelu_output_requant", "scaling_initialization_multiplier", args.gelu_output_scaling_initialization_multiplier),
        ("softmax_output_requant", "scaling_initialization_multiplier", args.softmax_output_scaling_initialization_multiplier),
        ("layernorm_output_requant", "scaling_initialization_multiplier", args.layernorm_output_scaling_initialization_multiplier),
        ("second_layernorm_output_requant", "scaling_initialization_multiplier", args.second_layernorm_output_scaling_initialization_multiplier),
        ("output_layernorm_output_requant", "scaling_initialization_multiplier", args.output_layernorm_output_scaling_initialization_multiplier),

        ("gelu_output_requant", "signed", args.gelu_output_quantization_scheme != "unsigned-logarithmic"),
        ("gelu_output_requant", "granularity", args.gelu_output_scaling_granularity),
        ("gelu_output_requant", "gelu_output_scaling_mode",
         args.gelu_output_scaling_mode),
        ("mlp_fc2_weight", "weight_bitwidth",
         args.mlp_fc2_weight_bitwidth),
        ("mlp_fc2_weight", "mlp_fc2_weight_quantization",
         args.mlp_fc2_weight_quantization),
        ("mlp_fc2_weight", "quantization_scheme", "symmetric"),
        ("mlp_fc2_weight", "signed", True),
        ("mlp_fc2_weight", "weight_scaling_factor",
         args.mlp_fc2_weight_scaling_factor),
        ("mlp_fc2_weight", "weight_scaling_mode",
         args.mlp_fc2_weight_scaling_mode),
        ("mlp_fc2_weight", "weight_scaling_granularity",
         args.mlp_fc2_weight_scaling_granularity),
        ("mlp_fc2_bias", "accumulation_count",
         mlp_fc2_projection_accumulation_count, "derived"),
        ("mlp_fc2_bias", "accumulation_bitwidth",
         mlp_fc2_projection_accumulation_bitwidth, "derived"),
        ("mlp_fc2_bias", "bias_bitwidth",
         mlp_fc2_bias_bitwidth, "derived"),
        ("mlp_fc2_bias", "mlp_fc2_bias_quantization",
         args.mlp_fc2_bias_quantization),
        ("mlp_fc2_bias", "quantization_scheme", "symmetric"),
        ("mlp_fc2_bias", "signed", True),
        ("mlp_fc2_bias", "granularity",
         args.mlp_fc2_weight_scaling_granularity, "derived"),
        ("mlp_fc2_bias", "scaling_factor",
         "gelu_output_scaling_factor * mlp_fc2_weight_scaling_factor",
         "derived"),
        ("mlp_fc2_bias", "source_activation_scale_param",
         "blocks.N.mlp.act.requant", "derived"),
        ("mlp_fc2_bias", "source_weight_scale_param",
         "blocks.N.mlp.fc2.weight", "derived"),
        ("mlp_fc2_output_requant", "mlp_fc2_output_bitwidth",
         args.second_layernorm_input_bitwidth, "derived"),
        ("mlp_fc2_output_requant", "enable",
         args.mlp_fc2_output_requant_enable),
        ("mlp_fc2_output_requant", "quantization_scheme", "symmetric"),
        ("mlp_fc2_output_requant", "signed", True),
        ("mlp_fc2_output_requant", "granularity", args.second_layernorm_input_scaling_granularity, "derived"),
        ("mlp_fc2_output_requant", "scaling_factor",
         "from_second_layernorm_input_requant", "derived"),
        ("mlp_fc2_output_requant", "source_scale_param",
         "blocks.N.norm2.input_requant", "derived"),
        ("output_layernorm_input_requant",
         "output_layernorm_input_bitwidth",
         args.output_layernorm_input_bitwidth),
        ("output_layernorm_input_requant", "enable",
         args.output_layernorm_input_requant_enable),
        ("output_layernorm_input_requant", "quantization_scheme", "symmetric"),
        ("output_layernorm_input_requant", "signed", True),
        ("output_layernorm_input_requant",
         "output_layernorm_input_scaling_mode",
         args.output_layernorm_input_scaling_mode),
        ("output_layernorm_input_requant", "granularity",
         args.output_layernorm_input_scaling_granularity),
        ("output_layernorm_function", "output_layernorm_function",
         args.output_layernorm_function),
        ("output_layernorm_output_requant", "output_layernorm_output_quantization_scheme", args.output_layernorm_output_quantization_scheme),
        ("output_layernorm_output_requant", "output_layernorm_output_exponent_bitwidth", args.output_layernorm_output_exponent_bitwidth),
        ("output_layernorm_output_requant",
         "output_layernorm_output_bitwidth",
         args.output_layernorm_output_bitwidth),
        ("output_layernorm_output_requant", "enable",
         args.output_layernorm_output_requant_enable),
        ("output_layernorm_output_requant", "quantization_scheme", "symmetric"),
        ("output_layernorm_output_requant", "signed", True),
        ("output_layernorm_output_requant", "scaling_mode",
         args.output_layernorm_output_scaling_mode),
        ("output_layernorm_output_requant", "granularity",
         args.output_layernorm_output_scaling_granularity),
        ("output_fc_weight", "weight_bitwidth", args.output_fc_weight_bitwidth),
        ("output_fc_weight", "output_fc_weight_quantization",
         args.output_fc_weight_quantization),
        ("output_fc_weight", "quantization_scheme", "symmetric"),
        ("output_fc_weight", "signed", True),
        ("output_fc_weight", "weight_scaling_factor",
         args.output_fc_weight_scaling_factor),
        ("output_fc_weight", "weight_scaling_mode",
         args.output_fc_weight_scaling_mode),
        ("output_fc_weight", "weight_scaling_granularity",
         args.output_fc_weight_scaling_granularity),
        ("output_fc_bias", "output_fc_bias_quantization",
         args.output_fc_bias_quantization),
        ("output_fc_bias", "accumulation_count",
         qkv_projection_accumulation_count, "derived"),
        ("output_fc_bias", "accumulation_bitwidth",
         qkv_projection_accumulation_bitwidth, "derived"),
        ("output_fc_bias", "bias_bitwidth", output_fc_bias_bitwidth, "derived"),
        ("output_fc_bias", "quantization_scheme", "symmetric"),
        ("output_fc_bias", "signed", True),
        ("output_fc_bias", "granularity",
         args.output_fc_weight_scaling_granularity, "derived"),
        ("output_fc_bias", "scaling_factor",
         "norm.output_requant.scaling_factor * head.weight.weight_scaling_factor",
         "derived"),
        ("output_fc_bias", "source_activation_scale_param",
         "norm.output_requant", "derived"),
        ("output_fc_bias", "source_weight_scale_param",
         "head.weight", "derived"),
    ])
    shared_targets = {
        'layernorm_output_requant': args.layernorm_output_quantization_scheme,
        'second_layernorm_output_requant': args.second_layernorm_output_quantization_scheme,
        'output_layernorm_output_requant': args.output_layernorm_output_quantization_scheme,
    }
    rows = [(row[0], row[1], 'per_column', 'derived')
            if shared_targets.get(row[0]) == 'shared-scale-power-of-two'
            and (row[1] == 'granularity' or row[1].endswith('_scaling_granularity'))
            else (row[0], row[1], 'shared-scale-power-of-two', 'derived')
            if shared_targets.get(row[0]) == 'shared-scale-power-of-two' and row[1] == 'quantization_scheme'
            else row for row in rows]
    for targets, headroom in ((('wq_bias', 'wk_bias', 'wv_bias'), first_shift_headroom),
                               (('mlp_fc1_bias',), second_shift_headroom),
                               (('output_fc_bias',), final_shift_headroom)):
        if headroom:
            for target in targets:
                rows.append((target, 'activation_exponent_headroom', headroom, 'derived'))
    # Keep extra bias metadata with its group, preserving the established order.
    group_order = {target: i for i, target in enumerate(dict.fromkeys(row[0] for row in rows))}
    rows.sort(key=lambda row: (group_order[row[0]], _quantization_parameter_priority(row[1])))
    return rows


def _print_quantization_parameter_table(args, parser, provided_dests):
    rows = _quantization_parameter_rows(args)
    defaults, _ = _parser_defaults(parser)
    actions = _parser_actions(parser)
    headers = ("target", "parameter", "value", "default", "possible values", "source")
    source_parameter_aliases = {
        ('embedding_bias', 'scaling_mode'): 'embedding_bias_scaling_mode',
        ('cls_token', 'dependency_scaling_mode'): 'cls_token_scaling_mode',
        ('pos_embed', 'scaling_mode'): 'pos_embed_scaling_mode',
        ('embedding_projection_output_requant', 'quantization_mode'): 'embedding_projection_output_quantization_mode',
        ('embedding_projection_output_requant', 'exponent_bitwidth'): 'embedding_projection_output_exponent_bitwidth',
        ('embedding_projection_output_requant', 'granularity'): 'embedding_projection_output_scaling_granularity',
        ("second_layernorm_input_requant", "granularity"): "second_layernorm_input_scaling_granularity",
        ("gelu_output_requant", "granularity"): "gelu_output_scaling_granularity",
        ("layernorm_input_requant", "enable"): "layernorm_input_requant_enable",
        ("layernorm_input_requant", "granularity"): "layernorm_input_scaling_granularity",
        ("mlp_fc1_output_requant", "granularity"): "mlp_fc1_output_scaling_granularity",
        ("layernorm_output_requant", "enable"): "layernorm_output_requant_enable",
        ("second_layernorm_input_requant", "enable"): (
            "second_layernorm_input_requant_enable"
        ),
        ("second_layernorm_output_requant", "enable"): (
            "second_layernorm_output_requant_enable"
        ),
        ("q_requant", "enable"): "q_requant_enable",
        ("k_requant", "enable"): "k_requant_enable",
        ("v_requant", "enable"): "v_requant_enable",
        ("qkt_requant", "enable"): "qkt_requant_enable",
        ("softmax_output_requant", "enable"): "softmax_output_requant_enable",
        ("attention_value_requant", "enable"): "attention_value_requant_enable",
        ("embedding_weight", "embedding_weight_quantization"): (
            "embedding_weight_quantization"
        ),
        ("embedding_projection_output_requant", "output_bitwidth"): (
            "embedding_projection_output_bitwidth"
        ),
        ("embedding_projection_output_requant", "enable"): (
            "embedding_projection_output_requant_enable"
        ),
        ("embedding_projection_output_requant", "scaling_mode"): (
            "embedding_projection_output_scaling_mode"
        ),
        ("wq_bias", "wq_bias_quantization"): "wq_bias_quantization",
        ("wk_bias", "wk_bias_quantization"): "wk_bias_quantization",
        ("wv_bias", "wv_bias_quantization"): "wv_bias_quantization",
        ("wo_weight", "weight_bitwidth"): "wo_weight_bitwidth",
        ("wo_weight", "wo_weight_quantization"): "wo_weight_quantization",
        ("wo_weight", "weight_scaling_factor"): "wo_weight_scaling_factor",
        ("wo_weight", "weight_scaling_mode"): "wo_weight_scaling_mode",
        ("wo_weight", "weight_scaling_granularity"): (
            "wo_weight_scaling_granularity"
        ),
        ("wo_bias", "wo_bias_quantization"): "wo_bias_quantization",
        ("mlp_fc1_weight", "weight_bitwidth"): "mlp_fc1_weight_bitwidth",
        ("mlp_fc1_weight", "weight_scaling_factor"): (
            "mlp_fc1_weight_scaling_factor"
        ),
        ("mlp_fc1_weight", "weight_scaling_mode"): (
            "mlp_fc1_weight_scaling_mode"
        ),
        ("mlp_fc1_weight", "weight_scaling_granularity"): (
            "mlp_fc1_weight_scaling_granularity"
        ),
        ("mlp_fc2_weight", "weight_bitwidth"): "mlp_fc2_weight_bitwidth",
        ("mlp_fc2_weight", "weight_scaling_factor"): (
            "mlp_fc2_weight_scaling_factor"
        ),
        ("mlp_fc2_weight", "weight_scaling_mode"): (
            "mlp_fc2_weight_scaling_mode"
        ),
        ("mlp_fc2_weight", "weight_scaling_granularity"): (
            "mlp_fc2_weight_scaling_granularity"
        ),
        ("wo_output_requant", "enable"): "wo_output_requant_enable",
        ("mlp_fc1_weight", "mlp_fc1_weight_quantization"): (
            "mlp_fc1_weight_quantization"
        ),
        ("mlp_fc1_bias", "mlp_fc1_bias_quantization"): (
            "mlp_fc1_bias_quantization"
        ),
        ("mlp_fc1_output_requant", "enable"): (
            "mlp_fc1_output_requant_enable"
        ),
        ("gelu_output_requant", "enable"): "gelu_output_requant_enable",
        ("mlp_fc2_weight", "mlp_fc2_weight_quantization"): (
            "mlp_fc2_weight_quantization"
        ),
        ("mlp_fc2_bias", "mlp_fc2_bias_quantization"): (
            "mlp_fc2_bias_quantization"
        ),
        ("mlp_fc2_output_requant", "enable"): (
            "mlp_fc2_output_requant_enable"
        ),
    }
    formatted_rows = []
    for row in rows:
        target, parameter, value = row[:3]
        source_parameter = source_parameter_aliases.get(
            (target, parameter),
            parameter,
        )
        source_override = row[3] if len(row) > 3 else None
        source = source_override or _row_source(
            source_parameter,
            value,
            defaults,
            provided_dests,
            False,
        )
        formatted_rows.append((
            target,
            parameter,
            _format_value(value),
            _format_value(defaults.get(source_parameter, "fixed")),
            _possible_values(
                target,
                parameter,
                source_parameter,
                value,
                source,
                actions,
            ),
            source,
        ))
    widths = [
        max(len(headers[idx]), *(len(row[idx]) for row in formatted_rows))
        for idx in range(len(headers))
    ]
    line = "+-{}-+".format("-+-".join("-" * width for width in widths))
    header = "| {} |".format(" | ".join(
        headers[idx].ljust(widths[idx]) for idx in range(len(headers))
    ))
    print("Parsed quantization parameters:")
    print(line)
    print(header)
    print(line)
    previous_target = None
    for row in formatted_rows:
        if previous_target is not None and row[0] != previous_target:
            print()
        table_row = "| {} |".format(" | ".join(
            row[idx].ljust(widths[idx]) for idx in range(len(headers))
        ))
        if _should_color_argument_rows(args) and row[5] == "argument":
            table_row = "{}{}{}".format(ARGUMENT_ROW_COLOR, table_row, RESET_COLOR)
        print(table_row)
        previous_target = row[0]
    print(line)


def _should_color_argument_rows(args):
    if args.no_color:
        return False
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def main(argv=None):
    parser = _build_parser()
    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(argv)
    if args.disable_warning_print:
        _disable_warning_prints()
    provided_dests = _provided_dests(parser, argv)
    config = build_vit_config(**_args_to_config_kwargs(args))
    model = None
    quantization_wrappers_enabled = (
        args.apply_quantization_wrappers
        and _enable_disable_enabled(args.activate_all_quantization)
    )
    scale_initialization_enabled = (
        args.initialize_scales_from_model
        and _enable_disable_enabled(args.activate_all_quantization)
    )

    model_requested = (
        args.load_model
        or scale_initialization_enabled
        or quantization_wrappers_enabled
        or args.run_inference
        or args.input_image is not None
        or args.random_input
        or args.output_logits is not None
        or args.evaluate_validation
        or args.output_metrics is not None
        or args.save_model_state is not None
    )
    if args.input_image is not None and args.random_input:
        parser.error("--input-image and --random-input cannot be used together")
    if args.output_logits is not None and not args.run_inference:
        parser.error("--output-logits requires --run-inference")
    if args.run_inference and args.input_image is None and not args.random_input:
        parser.error("--run-inference requires --input-image or --random-input")
    if args.output_metrics is not None and not args.evaluate_validation:
        parser.error("--output-metrics requires --evaluate-validation")
    if args.evaluate_validation and args.validation_dir is None:
        parser.error("--evaluate-validation requires --validation-dir")

    inference_outputs = None
    validation_metrics = None
    if model_requested:
        print("Loading model {} (pretrained={})...".format(args.model_name, args.pretrained), flush=True)
        model = load_vit_model(
            args.model_name,
            pretrained=args.pretrained,
            num_classes=args.num_classes,
            device=args.device,
            timm_name=args.timm_model_name,
        )
        if scale_initialization_enabled:
            print("Initializing quantization scales from model weights...", flush=True)
            config = initialize_vit_config_from_pretrained_weights(
                config,
                model,
            )
        if quantization_wrappers_enabled:
            print("Applying quantization wrappers...", flush=True)
            model = apply_quantization_wrappers(model, config)
            # Wrappers create new buffers/parameters after the initial device move.
            # Move the complete module tree so observers and scales stay on-device.
            model = model.to(args.device)

    if args.run_inference:
        if model is None:
            parser.error("--run-inference requires model loading")
        input_tensor = make_inference_input(
            model,
            device=args.device,
            input_image=args.input_image,
            random_input=args.random_input,
            batch_size=args.batch_size,
        )
        inference_outputs = run_quantized_inference(
            model,
            input_tensor,
            topk=args.topk,
        )
        if args.output_logits:
            save_inference_outputs(inference_outputs, args.output_logits)

    if args.evaluate_validation:
        if model is None:
            parser.error("--evaluate-validation requires model loading")
        validation_metrics = evaluate_imagefolder_validation(
            model,
            args.validation_dir,
            quant_config=config,
            device=args.device,
            batch_size=args.eval_batch_size,
            num_workers=args.eval_num_workers,
            max_images=args.max_eval_images,
            use_amp=args.use_amp,
        )
        if args.output_metrics:
            save_metrics(validation_metrics, args.output_metrics)

    if model is not None:
        from .input_wrapper import export_input_quantization_config
        export_input_quantization_config(model, config)

    if args.output_config:
        with open(args.output_config, "w", encoding="utf-8") as output_file:
            json.dump(config, output_file, indent=2)
            output_file.write("\n")

    if args.save_model_state:
        if model is None:
            parser.error("--save-model-state requires model loading")
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "Saving a model state requires PyTorch."
            ) from exc
        torch.save(model.state_dict(), args.save_model_state)

    print("Built quantization config for {}".format(args.model_name))
    print("Number of config entries: {}".format(len(config)))
    if model is not None:
        print("Loaded timm model for {}".format(args.model_name))
        print("Pretrained weights: {}".format(bool(args.pretrained)))
        print("Device: {}".format(args.device))
        if scale_initialization_enabled:
            print("Initialized config scales from loaded model weights")
        if quantization_wrappers_enabled:
            print("Applied quantization wrappers to loaded model")
    if inference_outputs is not None:
        print("Ran inference")
        print("Top-{} predictions:".format(args.topk))
        top_indices = inference_outputs["top_indices"].tolist()
        top_probabilities = inference_outputs["top_probabilities"].tolist()
        for batch_idx, (indices, probabilities) in enumerate(
                zip(top_indices, top_probabilities)):
            print("  sample {}:".format(batch_idx))
            for rank, (class_idx, probability) in enumerate(
                    zip(indices, probabilities), start=1):
                print("    {}. class {} probability {:.6f}".format(
                    rank,
                    int(class_idx),
                    float(probability),
                ))
    if validation_metrics is not None:
        print("Ran validation evaluation")
        print("Validation directory: {}".format(
            validation_metrics["validation_dir"]
        ))
        print("Images evaluated: {} / {}".format(
            validation_metrics["images_evaluated"],
            validation_metrics["dataset_images"],
        ))
        print("Top-1 accuracy: {:.4f}% ({}/{})".format(
            validation_metrics["top1_accuracy_percent"],
            validation_metrics["top1_correct"],
            validation_metrics["images_evaluated"],
        ))
        print("Top-5 accuracy: {:.4f}% ({}/{})".format(
            validation_metrics["top5_accuracy_percent"],
            validation_metrics["top5_correct"],
            validation_metrics["images_evaluated"],
        ))
    if not args.hide_parameter_table:
        _print_quantization_parameter_table(args, parser, provided_dests)
    if args.output_config:
        print("Saved config: {}".format(args.output_config))
    if args.save_model_state:
        print("Saved model state: {}".format(args.save_model_state))
    if args.output_logits:
        print("Saved inference outputs: {}".format(args.output_logits))
    if args.output_metrics:
        print("Saved validation metrics: {}".format(args.output_metrics))
    if args.print_config:
        print(json.dumps(config, indent=2))
    return config, model


if __name__ == "__main__":
    main()
