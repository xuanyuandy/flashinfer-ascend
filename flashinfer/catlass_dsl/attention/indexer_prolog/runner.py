"""Host-side compilation, launch and shape dispatch for indexer prologue."""

from __future__ import annotations

import os
import weakref
from threading import Lock

import torch
import torch_npu  # noqa: F401
from catlass import tla
from catlass.tla.runtime import from_dlpack

from .kernels import (
    CACHE_SLOTS,
    HEAD_DIM,
    HIDDEN,
    KW_WIDTH,
    NUM_HEADS,
    Q_LORA,
    MatmulTiling,
    MxTiling,
    bf16_matmul_double_buffer_kernel,
    bf16_matmul_kernel,
    combined_qk_post_t96_ln_kernel,
    combined_qk_post_t96_wave_kernel,
    k_hadamard_quant_cache_gm_kernel,
    kw_reduce_layernorm_vector_kernel,
    layer_norm_simd_kernel,
    layer_norm_simd_mix_t256_kernel,
    q_hadamard_quant_tile_kernel,
    q_projection_mx_kernel,
    q_projection_mx_m64_n512_kernel,
    q_projection_mx_resident_a_kernel,
)


def _bind(value, layout, origin_shape=None, element_type=None):
    return from_dlpack(
        value,
        layout_tag=layout,
        origin_shape=origin_shape,
        element_type=element_type,
    ).mark_layout_dynamic()


def _bind_static(value, layout, origin_shape=None, element_type=None):
    return from_dlpack(
        value,
        layout_tag=layout,
        origin_shape=origin_shape,
        element_type=element_type,
    )


_ARTIFACTS = {}
_SCALE_B_CACHE = {}
_ARTIFACT_LOCK = Lock()
_SCALE_B_LOCK = Lock()


def _artifact(key, factory):
    artifact = _ARTIFACTS.get(key)
    if artifact is not None:
        return artifact
    with _ARTIFACT_LOCK:
        artifact = _ARTIFACTS.get(key)
        if artifact is None:
            artifact = factory()
            _ARTIFACTS[key] = artifact
    return artifact


def _launch(artifact, args, block_num, device):
    artifact(
        *args,
        block_num=block_num,
        stream=torch.npu.current_stream(device).npu_stream,
    )


def _fractal_scale_b(scale: torch.Tensor) -> torch.Tensor:
    key = (scale.device, scale.data_ptr(), tuple(scale.shape))
    entry = _SCALE_B_CACHE.get(key)
    if entry is not None and entry[0]() is scale:
        return entry[1]
    with _SCALE_B_LOCK:
        entry = _SCALE_B_CACHE.get(key)
        if entry is not None and entry[0]() is scale:
            return entry[1]
        value = scale.permute(1, 0, 2).reshape(scale.shape[1], 48).contiguous()
        _SCALE_B_CACHE[key] = (weakref.ref(scale), value)
    return value


def _bind_bf16(value, origin_shape, layout=None):
    return _bind(value, layout or tla.arch.RowMajor, origin_shape)


def _run_q_projection(
    q_c, q_c_scale, wq_b, wq_b_scale, t, device_index, out=None
):
    a = _bind(
        q_c,
        tla.arch.RowMajor,
        (t, Q_LORA),
        tla.Float8E4M3FN,
    )
    b = _bind(
        wq_b,
        tla.arch.ColumnMajor,
        (Q_LORA, NUM_HEADS * HEAD_DIM),
        tla.Float8E4M3FN,
    )
    sa = _bind(
        q_c_scale.reshape(t, 48),
        tla.arch.RowMajorMxScaleA,
        (t, 48),
        tla.Float8E8M0,
    )
    sb = _bind(
        _fractal_scale_b(wq_b_scale).reshape(NUM_HEADS * HEAD_DIM, 48),
        tla.arch.ColMajorMxScaleB,
        (48, NUM_HEADS * HEAD_DIM),
        tla.Float8E8M0,
    )
    if out is None:
        out = torch.empty(
            (t, NUM_HEADS * HEAD_DIM),
            dtype=torch.bfloat16,
            device=q_c.device,
        )
    c = _bind(out, tla.arch.RowMajor, (t, NUM_HEADS * HEAD_DIM))
    tiling = MxTiling(
        tm=128 if t >= 193 else (256 if t >= 65 else 128),
        tn=256 if t >= 193 else 128,
        tk=256 if t >= 65 else 128,
    )
    if t <= 128 and t % 16 == 0:
        heads_per_block = 2 if t == 32 else 1
        artifact = _artifact(
            ("q_mx_resident_a", t, device_index),
            lambda: tla.compile(
                q_projection_mx_resident_a_kernel,
                a,
                b,
                sa,
                sb,
                c,
                t,
                heads_per_block,
                options="--npu-arch 3510",
            ),
        )
        blocks = NUM_HEADS // heads_per_block
    elif t >= 193:
        artifact = _artifact(
            ("q_mx_m64_n512", t, device_index),
            lambda: tla.compile(
                q_projection_mx_m64_n512_kernel,
                a,
                b,
                sa,
                sb,
                c,
                options="--npu-arch 3510",
            ),
        )
        blocks = ((t + 63) // 64) * 8
    else:
        artifact = _artifact(
            ("q_mx", t, device_index),
            lambda: tla.compile(
                q_projection_mx_kernel,
                a,
                b,
                sa,
                sb,
                c,
                tiling,
                options="--npu-arch 3510",
            ),
        )
        blocks = NUM_HEADS
    _launch(artifact, (a, b, sa, sb, c), blocks, q_c.device)
    return out


def _run_bf16_matmul(
    a_buf,
    a_shape,
    b_buf,
    b_shape,
    c_buf,
    c_shape,
    tiling,
    b_layout=None,
    parts=1,
):
    a = _bind_bf16(a_buf, a_shape)
    b = _bind_bf16(b_buf, b_shape, b_layout or tla.arch.ColumnMajor)
    c = _bind_bf16(c_buf, c_shape)
    key = (
        "bf16",
        a_shape,
        b_shape,
        c_shape,
        tiling,
        b.layout_tag,
        parts,
        a_buf.device,
    )
    if parts == 1:
        artifact = _artifact(
            key + ("double_buffer",),
            lambda: tla.compile(
                bf16_matmul_double_buffer_kernel,
                a,
                b,
                c,
                tiling,
                options="--npu-arch 3510",
            ),
        )
    else:
        artifact = _artifact(
            key,
            lambda: tla.compile(
                bf16_matmul_kernel,
                a,
                b,
                c,
                tiling,
                parts,
                options="--npu-arch 3510",
            ),
        )
    grid = ((a_shape[0] + tiling.l1_tm - 1) // tiling.l1_tm) * (
        (b_shape[1] + tiling.l1_tn - 1) // tiling.l1_tn
    ) * parts
    blocks = min(32, max(1, grid))
    _launch(artifact, (a, b, c), blocks, a_buf.device)


def _run_k_hadamard_quant_cache(
    k_norm,
    had,
    k_cache,
    k_scale_cache,
    slots,
    t,
    device_index,
):
    device = k_norm.device
    k_bf16 = torch.empty((t, HEAD_DIM), dtype=torch.bfloat16, device=device)
    kn_t = _bind_static(k_norm, tla.arch.RowMajor, (t, HEAD_DIM))
    had_t = _bind_static(had, tla.arch.RowMajor, (HEAD_DIM, HEAD_DIM))
    ko_t = _bind_static(k_bf16, tla.arch.RowMajor, (t, HEAD_DIM))
    cache_t = _bind_static(
        k_cache.reshape(CACHE_SLOTS, HEAD_DIM),
        tla.arch.RowMajor,
        (CACHE_SLOTS, HEAD_DIM),
    )
    cache_scale_t = _bind_static(
        k_scale_cache.reshape(CACHE_SLOTS),
        tla.arch.RowMajor,
        (CACHE_SLOTS, 1),
    )
    slots_t = _bind_static(slots, tla.arch.RowMajor, (t, 1))
    artifact = _artifact(
        ("k_hadamard_quant_cache", t, device_index),
        lambda: tla.compile(
            k_hadamard_quant_cache_gm_kernel,
            kn_t,
            had_t,
            ko_t,
            cache_t,
            cache_scale_t,
            slots_t,
            options="--npu-arch 3510",
        ),
    )
    _launch(
        artifact,
        (kn_t, had_t, ko_t, cache_t, cache_scale_t, slots_t),
        (t + 15) // 16,
        device,
    )
    return k_bf16


def _run_q_hadamard_quant(q_li, had, t, device_index):
    rows = t * NUM_HEADS
    block_m = 96 if rows > 2048 else 64
    padded_rows = (rows + block_m - 1) // block_m * block_m
    q_fp8_storage = torch.empty(
        (padded_rows, HEAD_DIM), dtype=torch.uint8, device=q_li.device
    )
    q_scale_storage = torch.empty(
        (padded_rows, 1), dtype=torch.float32, device=q_li.device
    )
    qli_t = _bind_static(q_li, tla.arch.RowMajor, (rows, HEAD_DIM))
    had_t = _bind_static(had, tla.arch.RowMajor, (HEAD_DIM, HEAD_DIM))
    q_t = _bind_static(
        q_fp8_storage, tla.arch.RowMajor, (padded_rows, HEAD_DIM)
    )
    qs_t = _bind_static(q_scale_storage, tla.arch.RowMajor, (padded_rows, 1))
    artifact = _artifact(
        ("q_hadamard_quant_tile", t, device_index),
        lambda: tla.compile(
            q_hadamard_quant_tile_kernel,
            qli_t,
            had_t,
            q_t,
            qs_t,
            options="--npu-arch 3510",
        ),
    )
    _launch(
        artifact,
        (qli_t, had_t, q_t, qs_t),
        (rows + block_m - 1) // block_m,
        q_li.device,
    )
    return q_fp8_storage[:rows], q_scale_storage[:rows]


def _run_combined_qk_post_t96(
    post_input,
    had,
    k_cache,
    k_scale_cache,
    slots,
    t,
    device_index,
):
    rows = t * NUM_HEADS
    l0_k = 128 if t == 256 else 64
    total_rows = post_input.shape[0]
    device = post_input.device
    padded_rows = (rows + 127) // 128 * 128
    q_fp8_storage = torch.empty(
        (padded_rows, HEAD_DIM), dtype=torch.uint8, device=device
    )
    q_scale_storage = torch.empty(
        (padded_rows, 1), dtype=torch.float32, device=device
    )
    k_bf16 = torch.empty((t, HEAD_DIM), dtype=torch.bfloat16, device=device)
    post_t = _bind_static(
        post_input, tla.arch.RowMajor, (total_rows, HEAD_DIM)
    )
    had_t = _bind_static(had, tla.arch.RowMajor, (HEAD_DIM, HEAD_DIM))
    q_t = _bind_static(
        q_fp8_storage, tla.arch.RowMajor, (padded_rows, HEAD_DIM)
    )
    qs_t = _bind_static(
        q_scale_storage, tla.arch.RowMajor, (padded_rows, 1)
    )
    ko_t = _bind_static(k_bf16, tla.arch.RowMajor, (t, HEAD_DIM))
    cache_t = _bind_static(
        k_cache.reshape(CACHE_SLOTS, HEAD_DIM),
        tla.arch.RowMajor,
        (CACHE_SLOTS, HEAD_DIM),
    )
    cache_scale_t = _bind_static(
        k_scale_cache.reshape(CACHE_SLOTS),
        tla.arch.RowMajor,
        (CACHE_SLOTS, 1),
    )
    slots_t = _bind_static(slots, tla.arch.RowMajor, (t, 1))
    artifact = _artifact(
        ("combined_qk_post_t96", t, l0_k, device_index),
        lambda: tla.compile(
            combined_qk_post_t96_wave_kernel,
            post_t,
            had_t,
            q_t,
            qs_t,
            ko_t,
            cache_t,
            cache_scale_t,
            slots_t,
            l0_k,
            options="--npu-arch 3510",
        ),
    )
    _launch(
        artifact,
        (post_t, had_t, q_t, qs_t, ko_t, cache_t, cache_scale_t, slots_t),
        (rows + 127) // 128 + (t + 15) // 16,
        device,
    )
    return (
        q_fp8_storage[:rows],
        q_scale_storage[:rows].reshape(rows),
        k_bf16,
    )


def _run_combined_qk_post_t96_ln(
    post_input,
    kw,
    ln_w,
    ln_b,
    k_norm,
    weights,
    had,
    k_cache,
    k_scale_cache,
    slots,
    t,
    device_index,
):
    rows = t * NUM_HEADS
    total_rows = post_input.shape[0]
    device = post_input.device
    q_storage_rows = (rows + 127) // 128 * 128
    q_fp8_storage = torch.empty(
        (q_storage_rows, HEAD_DIM), dtype=torch.uint8, device=device
    )
    q_scale_storage = torch.empty(
        (q_storage_rows, 1), dtype=torch.float32, device=device
    )
    k_bf16 = torch.empty((t, HEAD_DIM), dtype=torch.bfloat16, device=device)
    post_t = _bind_static(
        post_input, tla.arch.RowMajor, (total_rows, HEAD_DIM)
    )
    kw_t = _bind_static(kw, tla.arch.RowMajor, (t, KW_WIDTH))
    ln_w_t = _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM))
    ln_b_t = _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM))
    kn_t = _bind_static(
        k_norm, tla.arch.RowMajor, (k_norm.shape[0], HEAD_DIM)
    )
    weights_t = _bind_static(weights, tla.arch.RowMajor, (t, 32))
    had_t = _bind_static(had, tla.arch.RowMajor, (HEAD_DIM, HEAD_DIM))
    q_t = _bind_static(
        q_fp8_storage, tla.arch.RowMajor, (q_storage_rows, HEAD_DIM)
    )
    qs_t = _bind_static(
        q_scale_storage, tla.arch.RowMajor, (q_storage_rows, 1)
    )
    ko_t = _bind_static(k_bf16, tla.arch.RowMajor, (t, HEAD_DIM))
    cache_t = _bind_static(
        k_cache.reshape(CACHE_SLOTS, HEAD_DIM),
        tla.arch.RowMajor,
        (CACHE_SLOTS, HEAD_DIM),
    )
    cache_scale_t = _bind_static(
        k_scale_cache.reshape(CACHE_SLOTS),
        tla.arch.RowMajor,
        (CACHE_SLOTS, 1),
    )
    slots_t = _bind_static(slots, tla.arch.RowMajor, (t, 1))
    l0_k = 64
    k_first = 0 if t == 96 else 1
    piggyback_k = 1 if t >= 193 else 0
    artifact = _artifact(
        (
            "combined_qk_post_t96_ln",
            t,
            l0_k,
            k_first,
            piggyback_k,
            device_index,
        ),
        lambda: tla.compile(
            combined_qk_post_t96_ln_kernel,
            post_t,
            kw_t,
            ln_w_t,
            ln_b_t,
            kn_t,
            weights_t,
            had_t,
            q_t,
            qs_t,
            ko_t,
            cache_t,
            cache_scale_t,
            slots_t,
            l0_k,
            k_first,
            rows,
            piggyback_k,
            options="--npu-arch 3510",
        ),
    )
    _launch(
        artifact,
        (
            post_t,
            kw_t,
            ln_w_t,
            ln_b_t,
            kn_t,
            weights_t,
            had_t,
            q_t,
            qs_t,
            ko_t,
            cache_t,
            cache_scale_t,
            slots_t,
        ),
        (rows + 127) // 128
        + (0 if piggyback_k else (t + 15) // 16),
        device,
    )
    return (
        q_fp8_storage[:rows],
        q_scale_storage[:rows].reshape(rows),
        k_bf16,
    )


def run(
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
):
    """Return ``(q_fp8, q_scale, k_bf16, indexer_weights)``."""
    t = int(hidden.shape[0])
    device = hidden.device
    device_index = device.index or 0
    use_fused_ln_post = t != 32
    use_combined_post = use_fused_ln_post
    if t < 1 or t > 256:
        raise ValueError("T must be in 1..256")
    if tuple(q_c.shape) != (t, Q_LORA):
        raise ValueError("q_c shape mismatch")
    if tuple(wq_b.shape) != (NUM_HEADS * HEAD_DIM, Q_LORA):
        raise ValueError("wq_b shape mismatch")
    if tuple(q_c_scale.shape) != (t, 24, 2):
        raise ValueError("q_c_scale shape mismatch")
    if tuple(wq_b_scale.shape) != (24, NUM_HEADS * HEAD_DIM, 2):
        raise ValueError("wq_b_scale shape mismatch")
    if tuple(wk_w.shape) != (KW_WIDTH, HIDDEN):
        raise ValueError("wk_w shape mismatch")
    if tuple(k_cache.shape) != (4096, 128, 1, 128):
        raise ValueError("k_cache shape mismatch")

    # 1. MXFP8 Q projection.
    if os.environ.get("INDEXER_PROLOG_TRACE"):
        print("stage q_projection", flush=True)
    post_input = None
    q_li_out = None
    if t == 96:
        q_storage_rows = (t * NUM_HEADS + 127) // 128 * 128
        post_input = torch.empty(
            (q_storage_rows, HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        q_li_out = post_input[: t * NUM_HEADS].view(
            t, NUM_HEADS * HEAD_DIM
        )
    elif use_combined_post:
        q_storage_rows = (t * NUM_HEADS + 127) // 128 * 128
        k_storage_rows = (t + 15) // 16 * 16
        post_input = torch.empty(
            (q_storage_rows + k_storage_rows, HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        q_li_out = post_input[: t * NUM_HEADS].view(
            t, NUM_HEADS * HEAD_DIM
        )
    q_li = _run_q_projection(
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        t,
        device_index,
        out=q_li_out,
    )
    if os.environ.get("INDEXER_PROLOG_TRACE"):
        torch.npu.synchronize()

    if not use_combined_post:
        if os.environ.get("INDEXER_PROLOG_TRACE"):
            print("stage q_hadamard_quant", flush=True)
        q_fp8, q_scale = _run_q_hadamard_quant(
            q_li.reshape(t * NUM_HEADS, HEAD_DIM),
            had,
            t,
            device_index,
        )

    # 4. K/weights projection.
    if os.environ.get("INDEXER_PROLOG_TRACE"):
        print("stage kw_projection", flush=True)
    kw = torch.empty((t, KW_WIDTH), dtype=torch.bfloat16, device=device)
    if t != 96 and use_combined_post:
        k_norm = post_input[
            q_storage_rows : q_storage_rows + k_storage_rows
        ]
    else:
        k_norm_rows = (t + 15) // 16 * 16 if t == 96 else t
        k_norm = torch.empty(
            (k_norm_rows, HEAD_DIM), dtype=torch.bfloat16, device=device
        )
    weights = torch.empty((t, 32), dtype=torch.bfloat16, device=device)
    if t == 32:
        kw_parts = torch.empty(
            (t * 16, KW_WIDTH), dtype=torch.float32, device=device
        )
        _run_bf16_matmul(
            hidden,
            (t, HIDDEN),
            wk_w,
            (HIDDEN, KW_WIDTH),
            kw_parts,
            (t * 16, KW_WIDTH),
            MatmulTiling(32, 160, 64, 32, 160, 32),
            tla.arch.ColumnMajor,
            16,
        )
        fused_artifact = _artifact(
            ("kw_reduce_layernorm_vector", t, device_index),
            lambda: tla.compile(
                kw_reduce_layernorm_vector_kernel,
                _bind_static(
                    kw_parts, tla.arch.RowMajor, (t * 16, KW_WIDTH)
                ),
                _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM)),
                _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM)),
                _bind_static(k_norm, tla.arch.RowMajor, (t, HEAD_DIM)),
                _bind_static(weights, tla.arch.RowMajor, (t, 32)),
                options="--npu-arch 3510",
            ),
        )
        _launch(
            fused_artifact,
            (
                _bind_static(
                    kw_parts, tla.arch.RowMajor, (t * 16, KW_WIDTH)
                ),
                _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM)),
                _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM)),
                _bind_static(k_norm, tla.arch.RowMajor, (t, HEAD_DIM)),
                _bind_static(weights, tla.arch.RowMajor, (t, 32)),
            ),
            t,
            device,
        )
    else:
        padded_t = (t + 31) // 32 * 32
        kw_storage = torch.empty(
            (padded_t, KW_WIDTH), dtype=torch.bfloat16, device=device
        )
        matmul_tiling = (
            MatmulTiling(48, 32, 256, 48, 32, 256)
            if t >= 192
            else (
                MatmulTiling(32, 32, 256, 32, 32, 256)
                if t >= 65
                else MatmulTiling(16, 32, 256, 16, 32, 256)
            )
        )
        _run_bf16_matmul(
            hidden,
            (t, HIDDEN),
            wk_w,
            (HIDDEN, KW_WIDTH),
            kw_storage,
            (padded_t, KW_WIDTH),
            matmul_tiling,
            tla.arch.ColumnMajor,
            1,
        )
        kw = kw_storage[:t]
    if os.environ.get("INDEXER_PROLOG_TRACE"):
        torch.npu.synchronize()

    # 5. FP32 LayerNorm and weights-tail slice.
    if os.environ.get("INDEXER_PROLOG_TRACE"):
        print("stage k_norm", flush=True)
    if t != 32 and t != 96 and not use_fused_ln_post:
        if t == 256:
            ln_artifact = _artifact(
                ("ln_simd_mix_t256", device_index),
                lambda: tla.compile(
                    layer_norm_simd_mix_t256_kernel,
                    _bind_static(kw, tla.arch.RowMajor, (t, KW_WIDTH)),
                    _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM)),
                    _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM)),
                    _bind_static(k_norm, tla.arch.RowMajor, (t, HEAD_DIM)),
                    _bind_static(weights, tla.arch.RowMajor, (t, 32)),
                    options="--npu-arch 3510",
                ),
            )
        else:
            ln_artifact = _artifact(
                ("ln_simd", t, False, device_index),
                lambda: tla.compile(
                    layer_norm_simd_kernel,
                    _bind_static(kw, tla.arch.RowMajor, (t, KW_WIDTH)),
                    _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM)),
                    _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM)),
                    _bind_static(k_norm, tla.arch.RowMajor, (t, HEAD_DIM)),
                    _bind_static(weights, tla.arch.RowMajor, (t, 32)),
                    False,
                    options="--npu-arch 3510",
                ),
            )
        _launch(
            ln_artifact,
            (
                _bind_static(kw, tla.arch.RowMajor, (t, KW_WIDTH)),
                _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM)),
                _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM)),
                _bind_static(k_norm, tla.arch.RowMajor, (t, HEAD_DIM)),
                _bind_static(weights, tla.arch.RowMajor, (t, 32)),
            ),
            min(32, t),
            device,
        )
    if os.environ.get("INDEXER_PROLOG_TRACE"):
        torch.npu.synchronize()

    if use_combined_post:
        if os.environ.get("INDEXER_PROLOG_TRACE"):
            print("stage combined_qk_post", flush=True)
        if t == 96 or use_fused_ln_post:
            q_fp8, q_scale, k_bf16 = _run_combined_qk_post_t96_ln(
                post_input,
                kw,
                ln_w,
                ln_b,
                k_norm,
                weights,
                had,
                k_cache,
                k_scale_cache,
                slots,
                t,
                device_index,
            )
        else:
            q_fp8, q_scale, k_bf16 = _run_combined_qk_post_t96(
                post_input,
                had,
                k_cache,
                k_scale_cache,
                slots,
                t,
                device_index,
            )
    else:
        if os.environ.get("INDEXER_PROLOG_TRACE"):
            print("stage k_hadamard_quant_cache", flush=True)
        k_bf16 = _run_k_hadamard_quant_cache(
            k_norm,
            had,
            k_cache,
            k_scale_cache,
            slots,
            t,
            device_index,
        )
    torch.npu.synchronize()
    return q_fp8, q_scale.reshape(t * NUM_HEADS), k_bf16, weights


class CatlassDslIndexerPrologRunner:
    """Delegate one logical invocation to the compiled CATLASS DSL chain."""

    def __init__(self, _descriptor):
        self._descriptor = _descriptor

    def __call__(
        self,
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
    ):
        result = run(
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
        for output, value in zip(
            (q_fp8, q_scale, k_bf16, indexer_weights),
            result,
        ):
            output.copy_(value)
