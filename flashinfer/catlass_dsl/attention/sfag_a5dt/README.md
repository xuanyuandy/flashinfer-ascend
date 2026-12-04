# SFAG on Ascend 950DT

Model-specialized sparse flash attention backward implemented with CATLASS DSL.
The package is imported explicitly and does not register a general FlashInfer operator.

```python
from flashinfer.catlass_dsl.attention.sfag_a5dt import run_sfag

dq, dk, dv, d_query_rope, d_key_rope = run_sfag(
    query, shared_kv, sparse_indices, d_out, out,
    softmax_max, softmax_sum, query_rope, key_rope, scale,
)
```

The full Flash Lab-compatible entry is also available as
`sparse_flash_attention_grad`. The fused model path uses BSND BF16 tensors with
`B=1`, 64 query heads, one KV head, `D=512`, separate 64-dimensional RoPE,
`TopK=2048`, sparse block size 1 and right-aligned causal selection without
sinks. K and V share storage in the primary path. Indexed KV gradients use
nondeterministic FP32 accumulation.

The implementation requires an Ascend 950 device, TorchNPU and
`ascend-catlass-dsl`. The source implementation targets version 2.2.0.
