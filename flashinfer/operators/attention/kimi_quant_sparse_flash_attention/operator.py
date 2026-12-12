"""Packed Kimi MLA with explicit TND offsets and valid sparse-prefix lengths."""
from flashinfer.operators.definition import OperatorDefinition

OP = "catlass_dsl.kimi_quant_sparse_flash_attention"
OPERATOR = OperatorDefinition(
    name="kimi_quant_sparse_flash_attention", domain="attention", op=OP,
    public_entry="flashinfer.attention.kimi_qsfa:kimi_quant_sparse_flash_attention",
    tensor_shapes=(("T", "H", "Q"), ("P", "S", "N", "D"), ("T", "K"),
                   ("B", "W"), ("B",), ("C",), ("T",)),
    description="BF16 TND queries and byte-packed FP8/BF16/FP32 KV; three outputs. Eager only.",
)
