"""Mixed W2/W4 expert feed-forward projection with one BF16 output."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

NAME = "mixed_quant_group_matmul_activation_quant_down"
INPUTS = (
    "x",
    "gate_up_weight",
    "gate_up_weight_table",
    "gate_up_weight_scale",
    "down_weight",
    "down_weight_table",
    "down_weight_scale",
    "x_scale",
    "group_list",
    "is_gate_up_weight_w4",
    "is_down_weight_w4",
)
AXES = (
    ("M", "K"),
    ("GW",),
    ("GA",),
    ("GR", "N"),
    ("DW",),
    ("DA",),
    ("DR", "D"),
    ("M", "KG", "PAIR"),
    ("E",),
    ("WORDS",),
    ("WORDS",),
    ("M", "D"),
)
DTYPES = (
    "float8_e4m3fn",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "float8_e8m0fnu",
    "int64",
    "uint32",
    "uint32",
    "bfloat16",
)


def infer(arguments, layouts):
    tensors = tuple(arguments[key] for key in INPUTS)
    for key, tensor, axes, dtype in zip(INPUTS, tensors, AXES, DTYPES):
        if tensor is None and key in ("gate_up_weight_table", "down_weight_table"):
            continue
        if (
            tensor.ndim != len(axes)
            or str(tensor.dtype).removeprefix("torch.") != dtype
        ):
            raise ValueError(f"{key} requires rank {len(axes)} and dtype {dtype}")
    attrs = {key: arguments[key] for key in ("activation_type", "group_list_type")}
    if attrs["activation_type"] not in ("swiglu", "swiglu_clamped", "situ_glu"):
        raise ValueError("activation_type must be swiglu, swiglu_clamped or situ_glu")
    if attrs["group_list_type"] != 1:
        raise ValueError("group_list_type must be 1 (counts)")
    x, gw, ga, gs, dw, da, ds, xs, groups, gb, db = tensors
    m, k = x.shape
    e = groups.shape[0]
    n, d = gs.shape[1], ds.shape[1]
    if min(m, k, n, d, e) < 1 or k % 64 or n % 128 or d % 32:
        raise ValueError(
            "positive dimensions and K/N/D alignment of 64/128/32 are required"
        )
    if xs.shape != (m, k // 64, 2):
        raise ValueError(
            "scale dimensions disagree with token, channel or expert counts"
        )
    if gb.shape != ((e + 31) // 32,) or db.shape != gb.shape:
        raise ValueError("each route bitmap requires ceil(E / 32) words")
    for w, table, scales, inner, channels in (
        (gw, ga, gs, k, n),
        (dw, da, ds, n // 2, d),
    ):
        base = inner * channels // 4
        blocks, rem = divmod(w.numel(), base)
        if rem or not e <= blocks <= 2 * e:
            raise ValueError(
                "packed weight size is incompatible with the expert dimensions"
            )
        w4 = blocks - e
        w2 = e - w4
        if (table.numel() if table is not None else 0) != w2 * (inner // 32) * channels:
            raise ValueError(
                "the compact FP8 table must contain exactly the W2 expert segments"
            )
        if scales.shape[0] != 8 * w2 + (inner // 32) * w4:
            raise ValueError("weight_scale has an incorrect number of packed rows")
    return Invocation(
        tensors,
        (OutputSpec((m, d), "bfloat16", x.device),),
        attrs,
        InferenceSpec(compute_dtype="float8_e4m3fn", accumulator_dtype="float32"),
    )


def validate_values(arguments):
    counts = arguments["group_list"].cpu().tolist()
    if min(counts) < 0 or sum(counts) != arguments["x"].shape[0]:
        raise ValueError("group_list must contain nonnegative counts that sum to M")
    e = len(counts)
    masks = []
    for stage, inner in (
        ("gate_up", arguments["x"].shape[1]),
        ("down", arguments["gate_up_weight_scale"].shape[1] // 2),
    ):
        words = arguments[f"is_{stage}_weight_w4"].cpu().tolist()
        if e % 32 and words[-1] >> (e % 32):
            raise ValueError("unused route bitmap bits must be zero")
        w4 = sum(bin(word).count("1") for word in words)
        channels = arguments[f"{stage}_weight_scale"].shape[1]
        if arguments[f"{stage}_weight"].numel() != (e + w4) * inner * channels // 4:
            raise ValueError(
                f"{stage} packed weight length disagrees with its route bitmap"
            )
        masks.append(words)
    if any(g & ~d for g, d in zip(*masks)):
        raise ValueError("a W4 gate/up expert requires a W4 down projection")


OPERATOR = OperatorDefinition(
    name=NAME,
    domain="gemm",
    op="gemm." + NAME,
    schema="(Tensor x, Tensor gate_up_weight, Tensor gate_up_weight_scale, "
    "Tensor down_weight, Tensor down_weight_scale, Tensor x_scale, Tensor group_list, "
    "Tensor is_gate_up_weight_w4, Tensor is_down_weight_w4, *, Tensor? gate_up_weight_table=None, "
    'Tensor? down_weight_table=None, str activation_type="swiglu", int group_list_type=1) -> Tensor',
    output_names=("y",),
    tensor_shapes=AXES,
    infer=infer,
    validate_values=validate_values,
    description="Grouped W2/W4 Gate/Up projection, gated activation, MXFP8 quantization and Down projection.",
)
