"""Logical contract for the Kimi-K3.1 indexer prologue."""


from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.indexer_prolog"
HIDDEN = 7168
KW_WIDTH = 160
HEAD_DIM = 128
NUM_HEADS = 32
Q_LORA = 1536
MX_GROUPS = Q_LORA // 32
MX_PAIRS = MX_GROUPS // 2
CACHE_ROWS = 128
MIN_T = 1
MAX_T = 256

INPUT_NAMES = (
    "hidden",
    "wk_w",
    "q_c",
    "q_c_scale",
    "wq_b",
    "wq_b_scale",
    "ln_w",
    "ln_b",
    "had",
    "k_cache",
    "k_scale_cache",
    "slots",
)
OUTPUT_NAMES = ("q_fp8", "q_scale", "k_bf16", "indexer_weights")


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def infer(arguments, layouts):
    """Validate metadata and return the four fresh logical outputs."""
    values = {name: arguments[name] for name in INPUT_NAMES}
    hidden = values["hidden"]
    t = int(hidden.shape[0]) if len(hidden.shape) == 2 else -1
    if not MIN_T <= t <= MAX_T:
        raise ValueError("hidden must have shape [T,7168] with T in [1,256]")

    expected = {
        "hidden": (t, HIDDEN),
        "wk_w": (KW_WIDTH, HIDDEN),
        "q_c": (t, Q_LORA),
        "q_c_scale": (t, MX_PAIRS, 2),
        "wq_b": (NUM_HEADS * HEAD_DIM, Q_LORA),
        "wq_b_scale": (MX_PAIRS, NUM_HEADS * HEAD_DIM, 2),
        "ln_w": (HEAD_DIM,),
        "ln_b": (HEAD_DIM,),
        "had": (HEAD_DIM, HEAD_DIM),
        "slots": (t,),
    }
    for name, shape in expected.items():
        if _shape(values[name]) != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {_shape(values[name])}"
            )

    cache_shape = _shape(values["k_cache"])
    if (
        len(cache_shape) != 4
        or cache_shape[1:] != (CACHE_ROWS, 1, HEAD_DIM)
        or cache_shape[0] < 1
    ):
        raise ValueError(
            "k_cache must have shape [P,128,1,128] with P >= 1"
        )
    pages = cache_shape[0]
    scale_shape = _shape(values["k_scale_cache"])
    if scale_shape != (pages, CACHE_ROWS, 1, 1):
        raise ValueError(
            f"k_scale_cache must have shape {(pages, CACHE_ROWS, 1, 1)}, "
            f"got {scale_shape}"
        )

    dtypes = {
        "hidden": "bfloat16",
        "wk_w": "bfloat16",
        "q_c": "uint8",
        "q_c_scale": "uint8",
        "wq_b": "uint8",
        "wq_b_scale": "uint8",
        "ln_w": "float32",
        "ln_b": "float32",
        "had": "bfloat16",
        "k_cache": "uint8",
        "k_scale_cache": "float32",
        "slots": "int32",
    }
    for name, dtype in dtypes.items():
        if _dtype(values[name]) != dtype:
            raise ValueError(f"{name} requires {dtype}, got {_dtype(values[name])}")
    if layouts is not None and any(layout != "ND" for layout in layouts.values()):
        raise ValueError("indexer_prolog requires ND tensors")

    return Invocation(
        tuple(values[name] for name in INPUT_NAMES),
        (
            OutputSpec((t * NUM_HEADS, HEAD_DIM), "uint8", hidden.device),
            OutputSpec((t * NUM_HEADS,), "float32", hidden.device),
            OutputSpec((t, HEAD_DIM), "bfloat16", hidden.device),
            OutputSpec((t, NUM_HEADS), "bfloat16", hidden.device),
        ),
        {},
        InferenceSpec(),
    )


def validate_values(arguments):
    """Reject slot addresses outside the actual cache capacity."""
    slots = arguments["slots"].detach().cpu()
    pages = int(arguments["k_cache"].shape[0])
    if bool((slots < 0).any()) or bool((slots >= pages * CACHE_ROWS).any()):
        raise ValueError("slots contains an address outside the cache")


def _arguments(*values):
    return dict(zip(INPUT_NAMES, values))


def _check_out(outputs, hidden):
    import torch

    expected = (
        ((int(hidden.shape[0]) * NUM_HEADS, HEAD_DIM), torch.uint8),
        ((int(hidden.shape[0]) * NUM_HEADS,), torch.float32),
        ((int(hidden.shape[0]), HEAD_DIM), torch.bfloat16),
        ((int(hidden.shape[0]), NUM_HEADS), torch.bfloat16),
    )
    for index, (output, (shape, dtype)) in enumerate(zip(outputs, expected)):
        if (
            tuple(output.shape) != shape
            or output.dtype != dtype
            or output.device != hidden.device
        ):
            raise ValueError(f"output {index} has incompatible shape, dtype or device")


def _impl(
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    *,
    q_fp8=None,
    q_scale=None,
    k_bf16=None,
    indexer_weights=None,
    backend=None,
    kernel_id=None,
):
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import (
        build_signature,
        current_hardware,
        dispatch,
    )
    from flashinfer.runtime.runner import run_selected

    arguments = _arguments(
        hidden,
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        ln_w,
        ln_b,
        had,
        k_cache,
        k_scale_cache,
        slots,
    )
    validate_values(arguments)
    invocation = infer(arguments, None)
    supplied = (q_fp8, q_scale, k_bf16, indexer_weights)
    outputs = tuple(
        allocate_output(spec) if output is None else output
        for output, spec in zip(supplied, invocation.outputs)
    )
    _check_out(outputs, hidden)
    tensors = invocation.inputs + outputs
    request = build_signature(
        OP,
        tensors,
        inference=invocation.inference,
        specializations={"tensor_contract": "supported"},
    )
    decision = dispatch(
        request,
        current_hardware(),
        backend=backend,
        kernel_id=kernel_id,
    )
    run_selected(decision.kernel_id, *tensors, **invocation.attributes)
    return outputs


def _functional(
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    *,
    backend=None,
    kernel_id=None,
):
    return _impl(
        hidden,
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        ln_w,
        ln_b,
        had,
        k_cache,
        k_scale_cache,
        slots,
        backend=backend,
        kernel_id=kernel_id,
    )


def _out(
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    q_fp8,
    q_scale,
    k_bf16,
    indexer_weights,
    *,
    backend=None,
    kernel_id=None,
):
    _impl(
        hidden,
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        ln_w,
        ln_b,
        had,
        k_cache,
        k_scale_cache,
        slots,
        q_fp8=q_fp8,
        q_scale=q_scale,
        k_bf16=k_bf16,
        indexer_weights=indexer_weights,
        backend=backend,
        kernel_id=kernel_id,
    )


def _meta(
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    *,
    backend=None,
    kernel_id=None,
):
    import torch

    arguments = _arguments(
        hidden,
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        ln_w,
        ln_b,
        had,
        k_cache,
        k_scale_cache,
        slots,
    )
    return tuple(
        torch.empty(
            specification.shape,
            dtype=getattr(torch, specification.dtype),
            device=hidden.device,
        )
        for specification in infer(arguments, None).outputs
    )


def _out_meta(
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    q_fp8,
    q_scale,
    k_bf16,
    indexer_weights,
    *,
    backend=None,
    kernel_id=None,
):
    del (
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        ln_w,
        ln_b,
        had,
        k_cache,
        k_scale_cache,
        slots,
        backend,
        kernel_id,
    )
    _check_out((q_fp8, q_scale, k_bf16, indexer_weights), hidden)


def torch_declarations():
    """Declare fresh outputs and the two public in-place cache writes."""
    from flashinfer.jit.torch_library import AscendCOp

    inputs = (
        "Tensor hidden, Tensor wk_w, Tensor q_c, Tensor q_c_scale, "
        "Tensor wq_b, Tensor wq_b_scale, Tensor ln_w, Tensor ln_b, "
        "Tensor had, Tensor(a!) k_cache, Tensor(b!) k_scale_cache, "
        "Tensor slots"
    )
    options = "*, str? backend=None, str? kernel_id=None"
    return (
        AscendCOp(
            "flashinfer::indexer_prolog",
            f"({inputs}, {options}) -> (Tensor, Tensor, Tensor, Tensor)",
            _functional,
            _meta,
            ("k_cache", "k_scale_cache"),
        ),
        AscendCOp(
            "flashinfer::indexer_prolog_out",
            (
                f"({inputs}, Tensor(c!) q_fp8, Tensor(d!) q_scale, "
                f"Tensor(e!) k_bf16, Tensor(f!) indexer_weights, {options}) -> ()"
            ),
            _out,
            _out_meta,
            (
                "k_cache",
                "k_scale_cache",
                "q_fp8",
                "q_scale",
                "k_bf16",
                "indexer_weights",
            ),
        ),
    )


OPERATOR = OperatorDefinition(
    name="indexer_prolog",
    domain="attention",
    op=OP,
    public_entry="flashinfer.attention.indexer_prolog:indexer_prolog",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    tensor_shapes=(
        ("T", "HIDDEN"),
        ("KW_WIDTH", "HIDDEN"),
        ("T", "Q_LORA"),
        ("T", "MX_PAIRS", "2"),
        ("Q_HEADS", "Q_LORA"),
        ("MX_PAIRS", "Q_HEADS", "2"),
        ("HEAD_DIM",),
        ("HEAD_DIM",),
        ("HEAD_DIM", "HEAD_DIM"),
        ("CACHE_PAGES", "CACHE_ROWS", "1", "HEAD_DIM"),
        ("CACHE_PAGES", "CACHE_ROWS", "1", "1"),
        ("T",),
        ("Q_ROWS", "HEAD_DIM"),
        ("Q_ROWS",),
        ("T", "HEAD_DIM"),
        ("T", "NUM_HEADS"),
    ),
    description=(
        "Kimi-K3.1 indexer prologue: MXFP8 Q projection, fused K/weights "
        "projection, LayerNorm, Hadamard transform, FP8 dynamic quantization "
        "and in-place K cache scatter for T in [1,256]. Returns q_fp8, "
        "q_scale, k_bf16 and indexer_weights; k_cache and k_scale_cache are "
        "mutated at slots. Ascend950 CATLASS Python DSL implementation."
    ),
)
