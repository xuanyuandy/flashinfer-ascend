"""Cube projections and vector stages for MLA QKV Prolog on Ascend950."""

import catlass.tla as tla

# Keep the launch-grid dimensions in sync with the tile below.
M_TILE = 128
N_TILE = 128


@tla.kernel
def project(
    x: tla.Tensor,
    weight: tla.Tensor,
    out: tla.Tensor,
    rows: tla.Int32,
    k: tla.Constexpr[int],
    n: tla.Constexpr[int],
) -> None:
    """Compute X @ weight.T with a single FP32 accumulator per output tile."""
    m_tile = 128
    n_tile = 128
    l1_k = 128
    l0_k = 64
    n_tiles = (n + n_tile - 1) // n_tile
    k_tiles = k // l1_k
    tasks = ((rows + m_tile - 1) // m_tile) * n_tiles

    x_matrix = tla.make_tensor(
        x.ptr, tla.make_layout(tla.make_shape(rows, k), tla.make_stride(k, 1))
    )
    # The public [N, K] weight already stores a logical column-major [K, N].
    weight_matrix = tla.make_tensor(
        weight.ptr,
        tla.make_layout(tla.make_shape(k, n), tla.make_stride(1, k),
                        layoutTag=tla.arch.ColumnMajor),
    )
    out_matrix = tla.make_tensor(
        out.ptr, tla.make_layout(tla.make_shape(rows, n), tla.make_stride(n, 1))
    )

    l1_a_ptr = (
        tla.allocate(m_tile * l1_k, tla.BFloat16, tla.AddressSpace.l1, 512),
        tla.allocate(m_tile * l1_k, tla.BFloat16, tla.AddressSpace.l1, 512),
    )
    l1_b_ptr = (
        tla.allocate(l1_k * n_tile, tla.BFloat16, tla.AddressSpace.l1, 512),
        tla.allocate(l1_k * n_tile, tla.BFloat16, tla.AddressSpace.l1, 512),
    )
    l0_a_ptr = (
        tla.allocate(m_tile * l0_k, tla.BFloat16, tla.AddressSpace.l0a, 512),
        tla.allocate(m_tile * l0_k, tla.BFloat16, tla.AddressSpace.l0a, 512),
    )
    l0_b_ptr = (
        tla.allocate(l0_k * n_tile, tla.BFloat16, tla.AddressSpace.l0b, 512),
        tla.allocate(l0_k * n_tile, tla.BFloat16, tla.AddressSpace.l0b, 512),
    )
    accum_ptr = tla.allocate(m_tile * n_tile, tla.Float32, tla.AddressSpace.l0c, 1024)

    l1_a_lock = (tla.mutex("l1a0", id=0), tla.mutex("l1a1", id=1))
    l1_b_lock = (tla.mutex("l1b0", id=2), tla.mutex("l1b1", id=3))
    l0_a_lock = (tla.mutex("l0a0", id=4), tla.mutex("l0a1", id=5))
    l0_b_lock = (tla.mutex("l0b0", id=6), tla.mutex("l0b1", id=7))
    accum_lock = tla.mutex("l0c", id=8)
    fixpipe = tla.params.CopyL0C2DstParams(unit_flag=0b11)

    with tla.cube():
        for task in tla.range(tla.arch.block_idx(), tasks, tla.arch.block_num()):
            mt, nt = task // n_tiles, task % n_tiles
            # tile_view crops the final M and N tiles for load and writeback.
            dst = tla.tile_view(out_matrix, tla.make_shape(m_tile, n_tile), tla.make_coord(mt, nt))
            accum = tla.make_tensor_like(accum_ptr, dst, tla.arch.L0Clayout)

            accum_lock.lock(pipe=tla.pipes.CUBE)
            # Every contracted K is an even number of L1 tiles.
            for group in tla.range(k_tiles // 2):
                for stage in tla.range_constexpr(2):
                    kt = group * 2 + stage
                    a_gm = tla.tile_view(x_matrix, tla.make_shape(m_tile, l1_k), tla.make_coord(mt, kt))
                    b_gm = tla.tile_view(weight_matrix, tla.make_shape(l1_k, n_tile), tla.make_coord(kt, nt))
                    a_l1 = tla.make_tensor_like(l1_a_ptr[stage], a_gm, tla.arch.zN)
                    b_l1 = tla.make_tensor_like(l1_b_ptr[stage], b_gm, tla.arch.nZ)

                    l1_a_lock[stage].lock(pipe=tla.pipes.MTE2)
                    l1_b_lock[stage].lock(pipe=tla.pipes.MTE2)
                    tla.copy(a_l1, a_gm)
                    tla.copy(b_l1, b_gm)
                    l1_a_lock[stage].unlock(pipe=tla.pipes.MTE2)
                    l1_b_lock[stage].unlock(pipe=tla.pipes.MTE2)

                    l1_a_lock[stage].lock(pipe=tla.pipes.MTE1)
                    l1_b_lock[stage].lock(pipe=tla.pipes.MTE1)
                    for fragment in tla.range_constexpr(2):
                        a_step = tla.tile_view(a_l1, tla.make_shape(m_tile, l0_k), tla.make_coord(0, fragment))
                        b_step = tla.tile_view(b_l1, tla.make_shape(l0_k, n_tile), tla.make_coord(fragment, 0))
                        a_l0 = tla.make_tensor_like(l0_a_ptr[fragment], a_step, tla.arch.zN)
                        b_l0 = tla.make_tensor_like(l0_b_ptr[fragment], b_step, tla.arch.nZ)

                        l0_a_lock[fragment].lock(pipe=tla.pipes.MTE1)
                        l0_b_lock[fragment].lock(pipe=tla.pipes.MTE1)
                        tla.copy(a_l0, a_step)
                        tla.copy(b_l0, b_step)
                        l0_a_lock[fragment].unlock(pipe=tla.pipes.MTE1)
                        l0_b_lock[fragment].unlock(pipe=tla.pipes.MTE1)

                        l0_a_lock[fragment].lock(pipe=tla.pipes.CUBE)
                        l0_b_lock[fragment].lock(pipe=tla.pipes.CUBE)
                        init = (kt == 0) and (fragment == 0)
                        last = (kt == k_tiles - 1) and (fragment == 1)
                        tla.mmad(accum, a_l0, b_l0, init_c=init, unit_flag=0b11 if last else 0b10)
                        l0_a_lock[fragment].unlock(pipe=tla.pipes.CUBE)
                        l0_b_lock[fragment].unlock(pipe=tla.pipes.CUBE)
                    l1_a_lock[stage].unlock(pipe=tla.pipes.MTE1)
                    l1_b_lock[stage].unlock(pipe=tla.pipes.MTE1)
            accum_lock.unlock(pipe=tla.pipes.CUBE)

            accum_lock.lock(pipe=tla.pipes.FIX)
            tla.copy(dst, accum, fixpipe)
            accum_lock.unlock(pipe=tla.pipes.FIX)


@tla.jit
def _segment(tensor, index, lanes):
    return tla.tile_view(tensor, tla.make_shape(lanes), tla.make_coord(index))


@tla.jit
def _normalize_row(x, residual, gamma, out, eps, width, raw):
    lanes = 64
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(dtype=tla.Float32, pattern=tla.mask.ALL)
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        widen = tla.params.CastParams()
        narrow = tla.params.CastParams(round_mode=tla.params.RoundMode.CAST_RINT)
        squares = tla.full(0.0, dtype=tla.Float32)
        for chunk in tla.range(width // lanes):
            values = _segment(x, chunk, lanes).load(unpack).to(tla.Float32, widen)
            if tla.const_expr(raw):
                skip = _segment(residual, chunk, lanes).load(unpack).to(tla.Float32, widen)
                values = tla.add(values, skip, mask=mask)
            squares = tla.add(squares, tla.mul(values, values, mask=mask), mask=mask)

        total = tla.full(squares.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
        variance = tla.add(tla.mul(total, 1.0 / width, mask=mask), eps, mask=mask)
        inverse = tla.div(tla.full(1.0, dtype=tla.Float32), tla.sqrt(variance, mask=mask), mask=mask)
        for output_chunk in tla.range(width // lanes):
            normalized = _segment(x, output_chunk, lanes).load(unpack).to(tla.Float32, widen)
            if tla.const_expr(raw):
                residual_chunk = _segment(residual, output_chunk, lanes).load(unpack).to(tla.Float32, widen)
                normalized = tla.add(normalized, residual_chunk, mask=mask)
            normalized = tla.mul(normalized, inverse, mask=mask)
            if tla.const_expr(raw):
                # Input RMSNorm rounds before the learned gamma multiplication.
                normalized = normalized.to(tla.BFloat16, narrow).to(tla.Float32, widen)
            scale = _segment(gamma, output_chunk, lanes).load(unpack).to(tla.Float32, widen)
            result = tla.mul(normalized, scale, mask=mask).to(tla.BFloat16, narrow)
            _segment(out, output_chunk, lanes).store(result, pack)


@tla.kernel
def rms_norm(
    x: tla.Tensor,
    residual: tla.Tensor,
    gamma: tla.Tensor,
    out: tla.Tensor,
    rows: tla.Int32,
    eps: tla.Float32,
    row_stride: tla.Constexpr[int],
    offset: tla.Constexpr[int],
    width: tla.Constexpr[int],
    raw: tla.Constexpr[bool],
):
    """Normalize a contiguous row slice with an optional residual."""
    dtype = tla.BFloat16
    layout = tla.make_layout(tla.make_shape(width), tla.make_stride(1))
    ub_x = tla.make_tensor(tla.allocate(width, dtype, tla.AddressSpace.ub, 256), layout)
    ub_gamma = tla.make_tensor(tla.allocate(width, dtype, tla.AddressSpace.ub, 256), layout)
    ub_out = tla.make_tensor(tla.allocate(width, dtype, tla.AddressSpace.ub, 256), layout)
    if tla.const_expr(raw):
        ub_residual = tla.make_tensor(tla.allocate(width, dtype, tla.AddressSpace.ub, 256), layout)
    else:
        ub_residual = ub_x
    loaded = tla.flag("norm_loaded", tla.arch.MTE2, tla.arch.VECTOR)
    computed = tla.flag("norm_computed", tla.arch.VECTOR, tla.arch.MTE3)
    stored = tla.flag("norm_stored", tla.arch.MTE3, tla.arch.MTE2)

    with tla.vector():
        tla.copy(ub_gamma, tla.make_tensor(gamma.ptr, layout))
        for row in tla.range(tla.arch.block_idx(), rows, tla.arch.block_num()):
            tla.copy(ub_x, tla.make_tensor(x.ptr + row * row_stride + offset, layout))
            if tla.const_expr(raw):
                tla.copy(ub_residual, tla.make_tensor(residual.ptr + row * row_stride, layout))
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            _normalize_row(ub_x, ub_residual, ub_gamma, ub_out, eps, width, raw)
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(tla.make_tensor(out.ptr + row * width, layout), ub_out)
            tla.set_flag(stored)
            tla.wait_flag(stored)


@tla.jit
def _flat_view(tensor, capacity):
    layout = tla.make_layout(tla.make_shape(capacity), tla.make_stride(1))
    return tla.make_tensor(tensor.ptr, layout)


@tla.kernel
def assemble(
    packed_a: tla.Tensor,
    packed_kv: tla.Tensor,
    cos: tla.Tensor,
    sin: tla.Tensor,
    prefix_k: tla.Tensor,
    prefix_v: tla.Tensor,
    q: tla.Tensor,
    k: tla.Tensor,
    v: tla.Tensor,
    rows: tla.Int32,
    prefix: tla.Int32,
    heads: tla.Int32,
    rope_cols: tla.Int32,
):
    """Rotate projected Q in place, copy history and append expanded K/V."""
    head_dim = 256
    content_dim = 192
    threads = head_dim // 2
    rope_pairs = (head_dim - content_dim) // 2
    packed_a_width = 1344
    k_rope_offset = 1280
    # The SIMT region takes static GM views. Runtime row and head bounds below
    # restrict all accesses to the actual allocations supplied by the caller.
    max_rows = 16384
    max_heads = 20
    projection_capacity = max_rows * max_heads * head_dim
    packed_a = _flat_view(packed_a, max_rows * packed_a_width)
    packed_kv = _flat_view(packed_kv, max_rows * max_heads * (head_dim + content_dim))
    cos = _flat_view(cos, max_rows * 2 * rope_pairs)
    sin = _flat_view(sin, max_rows * 2 * rope_pairs)
    prefix_k = _flat_view(prefix_k, projection_capacity)
    prefix_v = _flat_view(prefix_v, projection_capacity)
    q = _flat_view(q, projection_capacity)
    k = _flat_view(k, 2 * projection_capacity)
    v = _flat_view(v, 2 * projection_capacity)
    block = tla.arch.block_idx()
    nblocks = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=threads):
            pair, _, _ = tla.arch.thread_idx()
            channel = pair * 2
            for task in tla.range(block, (rows + prefix) * heads, nblocks):
                dst = task * head_dim + channel
                if task < prefix * heads:
                    k[dst] = prefix_k[dst]
                    k[dst + 1] = prefix_k[dst + 1]
                    v[dst] = prefix_v[dst]
                    v[dst + 1] = prefix_v[dst + 1]
                else:
                    active = task - prefix * heads
                    row = active // heads
                    q_idx = active * head_dim + channel
                    kv_idx = active * (content_dim + head_dim) + channel
                    v[dst] = packed_kv[kv_idx + content_dim]
                    v[dst + 1] = packed_kv[kv_idx + content_dim + 1]
                    if channel < content_dim:
                        k[dst] = packed_kv[kv_idx]
                        k[dst + 1] = packed_kv[kv_idx + 1]
                    else:
                        freq_idx = row * rope_cols + (pair - content_dim // 2) * (rope_cols // rope_pairs)
                        c = cos[freq_idx]
                        s = sin[freq_idx]
                        # The same thread reads both Q channels before writing either one.
                        q_even = q[q_idx].to(tla.Float32)
                        q_odd = q[q_idx + 1].to(tla.Float32)
                        q[q_idx] = (q_even * c - q_odd * s).to(tla.BFloat16)
                        q[q_idx + 1] = (q_odd * c + q_even * s).to(tla.BFloat16)
                        tail_idx = row * packed_a_width + k_rope_offset + channel - content_dim
                        k_even = packed_a[tail_idx].to(tla.Float32)
                        k_odd = packed_a[tail_idx + 1].to(tla.Float32)
                        k[dst] = (k_even * c - k_odd * s).to(tla.BFloat16)
                        k[dst + 1] = (k_odd * c + k_even * s).to(tla.BFloat16)

        tla.pipe_barrier(tla.pipes.ALL)
