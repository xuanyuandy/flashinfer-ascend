# MegaCompressor single-kernel ACLNN entry

Python and standalone ACLNN each launch one MIX_AIC_1_2 task per nonempty
call. For short TH inputs, separate core groups compute QW and Compressor
concurrently. Longer sequences use sequential projections within the same
launch. A mixed barrier joins both branches before Index K. A separate BF16 latent slice feeds both K projection
and long KV scatter. The API returns q, q_descale and FP32 weights and updates
four caches in place. The empty path launches no kernel.

Build with the matching arch22 Compressor and prequantized QW headers.
After sourcing CANN, build the AOT package and standalone host library
(use Ascend910C for A3):

```bash
python -m flashinfer.aot --freeze --all
python -m flashinfer.aot --kernel-id ascendc/attention/mega_compressor/native/Ascend910B --output-dir /tmp/mega-a2
cmake -S csrc/kernels/attention/mega_compressor -B /tmp/mega-compressor-build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mega-compressor-build
cmake --install /tmp/mega-compressor-build --prefix /tmp/mega-compressor-install
```

Link `libflashinfer_mega_compressor.so` and include
`flashinfer/aclnn_mega_compressor.h` from that install prefix. Put the matching
flashinfer_mega_compressor vendor directory on ASCEND_CUSTOM_OPP_PATH before
initializing CANN. Independent operator packages are only needed for comparison.

The entry targets A2/A3 and has been tested on A2. Nonempty inputs must select
Compressor's token-aligned TH inference path (`cmp_ratio=2`, `coff=1`,
`cache_mode=2`, `grad_enabled=false`). Standalone Compressor retains its BSH
interface. Each QLI cache may use its own block and slot strides with a
contiguous last axis. As with the constituent kernels, the caller must pass
valid device metadata and distinct, in-range slot addresses or `[-1,-1]`.
