# Sparse Flash Attention on Ascend950DT

`sparse_flash_attention` accepts the Flash Lab 0.2.8 forward signature and returns
`(attention_out, softmax_max, softmax_sum)`. With Flash Lab 0.2.8 installed,
the source checkout exposes the same function at
`flashinfer.catlass_dsl.attention.sfa_a5dt_v3.sparse_flash_attention`.

| Query and KV | Implementation |
| --- | --- |
| BSND query and continuous BSND KV, eligible 16K training call described below | V3, with FP32 softmax max and sum |
| Other continuous BSND calls | Flash Lab 0.2.8 |
| Packed TND query and KV | Flash Lab 0.2.8 |
| BSND query, PA_BSND KV matching the specialization below | V3 |
| Other calls, including TND query over paged KV | Flash Lab 0.2.8, with its original validation and output contract |

The paged V3 path uses BF16, 64 query heads, one shared K/V head of width 512, separate
64-dimensional RoPE, page size 128, sparse block size 1 and top-k 2048.
It requires right-aligned causal MLA, a page table and actual KV lengths,
with no sinks, explicit query lengths or softmax statistics. The one-shot
call binds the current inputs and stream. The existing `prepare` and `run`
entry points remain available for direct use with the paged specialization.

The continuous training specialization accepts a single batch with query and KV
lengths both 16,384, contiguous tensors, the same head dimensions, top-k 2048
and right-aligned causal MLA. Pass `return_softmax_lse=True` and omit the
page table, explicit lengths and sinks. It reads BSND directly and stores
max and sum as two independent FP32 tensors of shape `[1,1,16384,64]`.
The existing Flash Lab training wrapper passes these statistics to SFAG. Rows
with a full top-k can use the integration package's full-tile executor after
its device check; the native BSND kernel handles the remaining causal rows.

To keep the model's existing `flash_lab_dsl` imports, build from the original
0.2.8 wheel in a source checkout and install the result on the training host.

```bash
python flashinfer/catlass_dsl/attention/sfa_a5dt_v3/build_flash_lab_wheel.py \
  /path/to/flash_lab_dsl-0.2.8-py3-none-any.whl --out-dir dist
python -m pip install --no-deps --force-reinstall \
  dist/flash_lab_dsl-0.2.8-2sfa16kpr24-py3-none-any.whl
```
