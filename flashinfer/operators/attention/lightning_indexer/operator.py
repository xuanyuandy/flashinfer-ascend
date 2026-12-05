"""Dense LightningIndexer, returning causal TopK key indices."""

from functools import lru_cache

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

from .validated import device_sku


@lru_cache(maxsize=128)
def _valid_segments(query_ends, key_ends):
    """Validate immutable CPU offsets once per distinct packed batch."""
    q_start = k_start = 0
    for q_end, k_end in zip(query_ends, key_ends):
        if not (8192 <= q_end - q_start <= 65536 and 16384 <= k_end - k_start <= 1048576):
            return False
        q_start, k_start = q_end, k_end
    return True


def infer(arguments, layouts):
    q, k, w = (arguments[name] for name in ("query", "key", "weights"))
    if len(q.shape) not in (3, 4) or len(k.shape) != len(q.shape):
        raise ValueError("query and key must both use BSND or TND")
    if len(q.shape) == 4 and (q.shape[0] != 1 or k.shape[0] != 1):
        raise ValueError("BSND requires batch size one")
    if q.shape[-2:] != (32, 128) or k.shape[-2:] != (1, 128) or w.shape != q.shape[:-1]:
        raise ValueError("expected 32 query heads, one key head, D=128 and per-query-head weights")
    dtype = str(q.dtype).removeprefix("torch.")
    if dtype not in ("float16", "bfloat16") or any(t.dtype != q.dtype or t.device != q.device for t in (k, w)):
        raise ValueError("query, key and weights must share device and FP16/BF16 dtype")
    if arguments["sparse_count"] != 2048:
        raise ValueError("this implementation supports sparse_count=2048")
    if layouts and any(v != "ND" for v in layouts.values()):
        raise ValueError("LightningIndexer requires ND storage")
    s1, s2 = q.shape[-3], k.shape[-3]
    q_ends = arguments.get("actual_seq_lengths_query")
    k_ends = arguments.get("actual_seq_lengths_key")
    attributes = {}
    short_case = (s1, s2) in ((1024, 102400), (4096, 4096), (4096, 16384))
    if q_ends is None and k_ends is None:
        in_range = short_case or (8192 <= s1 <= 65536 and 16384 <= s2 <= 1048576)
    else:
        if len(q.shape) != 3 or q_ends is None or k_ends is None:
            raise ValueError("TND requires both cumulative length lists when either is supplied")
        if not q_ends or len(q_ends) != len(k_ends) or q_ends[-1] != s1 or k_ends[-1] != s2:
            raise ValueError("TND cumulative lengths must cover T1 and T2 with equal batch counts")
        q_ends, k_ends = tuple(q_ends), tuple(k_ends)
        in_range = (short_case and len(q_ends) == 1) or _valid_segments(q_ends, k_ends)
        attributes = dict(actual_seq_lengths_query=q_ends, actual_seq_lengths_key=k_ends)
    admitted = in_range and device_sku(q.device) == "Ascend950DT"
    return Invocation(
        (q, k, w), (OutputSpec((*q.shape[:-2], 1, 2048), "int32", q.device),), attributes,
        InferenceSpec(compute_dtype=dtype, accumulator_dtype="float32", causal=True),
        specializations=(("li_validated_case", "yes" if admitted else "no"),),
    )


OPERATOR = OperatorDefinition(
    name="lightning_indexer", domain="attention", op="attention.lightning_indexer",
    schema="(Tensor query, Tensor key, Tensor weights, *, int sparse_count=2048, "
           "int[]? actual_seq_lengths_query=None, int[]? actual_seq_lengths_key=None) -> Tensor",
    output_names=("indices",), infer=infer,
    description="Right-aligned causal TopK of the head-weighted sum of ReLU(QK). "
                "Packed TND accepts paired CPU lists of cumulative query/key ends, or a single sequence by default. "
                "Returns unordered sequence-relative key indices with -1 for missing slots.",
)
