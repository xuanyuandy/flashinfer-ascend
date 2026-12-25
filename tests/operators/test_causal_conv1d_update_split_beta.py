"""CPU-only contract, tiling and golden self-checks for the packed QKV Conv1d update and beta extraction."""

import math

import pytest
import torch

from flashinfer.operators.attention.causal_conv1d_update_split_beta import cases
from flashinfer.operators.attention.causal_conv1d_update_split_beta.operator import (
    CONV_WIDTH,
    HISTORY,
    MAX_CHUNK_LEN,
    TENSOR_NAMES,
    infer,
)
from flashinfer.ascendc.attention.causal_conv1d_update_split_beta.runner import (
    UB_BYTES,
    choose_sub_tile,
)


def arguments(**changes):
    tp, capacity, packed_width = 2, 6, 104
    slots, dim = 6, 192
    tokens = 3
    values = {
        "packed_qkv": torch.zeros((tp, capacity, packed_width), dtype=torch.bfloat16),
        "conv_state": torch.zeros((2, slots, dim), dtype=torch.bfloat16),
        "weight": torch.zeros((CONV_WIDTH, dim), dtype=torch.bfloat16),
        "query_start_loc": torch.tensor([0, 1, 3], dtype=torch.int32),
        "conv_state_indices": None,
        "num_accepted_tokens": torch.tensor([1, 2], dtype=torch.int32),
        "y": torch.zeros((tokens, dim), dtype=torch.bfloat16),
        "beta": torch.zeros((tokens, 2 * 8), dtype=torch.bfloat16),
        "num_tokens": tokens,
        "max_chunk_len": 4,
        "use_silu": True,
        "null_block_id": -1,
    }
    values.update(changes)
    return values


def test_infer_derives_no_fresh_outputs_and_keeps_attribute_order():
    values = arguments()
    invocation = infer(values, None)
    assert invocation.outputs == ()
    assert all(actual is values[name] for actual, name in zip(invocation.inputs, TENSOR_NAMES))
    assert invocation.attributes == {
        "num_tokens": 3, "max_chunk_len": 4, "use_silu": True, "null_block_id": -1,
    }
    assert invocation.inference.compute_dtype == "bfloat16"


@pytest.mark.parametrize("change", (
    {"packed_qkv": torch.zeros((2, 6, 105), dtype=torch.bfloat16)},  # odd rank_heads
    {"conv_state": torch.zeros((2, 6, 193), dtype=torch.bfloat16)},  # dim % (3*tp)
    {"conv_state": torch.zeros((2, 2, 192), dtype=torch.bfloat16)},  # slots < 3
    {"weight": torch.zeros((3, 192), dtype=torch.bfloat16)},
    {"query_start_loc": torch.tensor([0], dtype=torch.int32)},  # B must be >= 1
    {"beta": torch.zeros((3, 15), dtype=torch.bfloat16)},
    {"y": torch.zeros((4, 192), dtype=torch.bfloat16)},
    {"num_tokens": 7},
    {"num_tokens": 3.0},
    {"max_chunk_len": 0},
    {"max_chunk_len": MAX_CHUNK_LEN + 1},
    {"use_silu": 1},
    {"null_block_id": 0},  # requires conv_state_indices
    {"packed_qkv": torch.zeros((2, 6, 104), dtype=torch.float16)},
    {"query_start_loc": torch.tensor([0, 1, 3], dtype=torch.int64)},
))
def test_invalid_metadata_is_rejected(change):
    with pytest.raises(ValueError):
        infer(arguments(**change), None)


def test_strided_storage_is_rejected():
    values = arguments()
    layouts = {name: "ND" for name in TENSOR_NAMES}
    layouts["conv_state"] = "strided"
    with pytest.raises(ValueError, match="ND"):
        infer(values, layouts)


@pytest.mark.parametrize("name", TENSOR_NAMES)
def test_public_meta_rejects_actual_strides(name):
    from flashinfer.attention.causal_conv1d import causal_conv1d_update_split_beta

    values = arguments(conv_state_indices=torch.tensor([0, 1], dtype=torch.int32))
    values = {k: v.to("meta") if isinstance(v, torch.Tensor) else v for k, v in values.items()}
    operand = values[name]
    # A strided view with identical logical dimensions, including for 1-D indices.
    values[name] = torch.empty((*operand.shape, 2), dtype=operand.dtype, device="meta")[..., 0]
    assert not values[name].is_contiguous()
    with pytest.raises(ValueError, match=name + " requires contiguous ND storage"):
        causal_conv1d_update_split_beta(**values)


def test_meta_observes_native_packed_width_limit():
    from flashinfer.attention.causal_conv1d import causal_conv1d_update_split_beta

    dim, heads = 1048560, 32

    def tensor(shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="meta", dtype=dtype)

    with pytest.raises(ValueError, match="packed_qkv width"):
        causal_conv1d_update_split_beta(
            tensor((1, 1, dim + heads)), tensor((1, 3, dim)), tensor((4, dim)),
            tensor((2,), torch.int32), tensor((1, dim)), tensor((1, heads)), num_tokens=1,
        )


def test_sub_tile_keeps_two_slots_and_beta_inside_ub():
    assert choose_sub_tile(2, 192, 104, 4) == 32
    assert choose_sub_tile(1, 3 * 768, 3 * 768 + 16, 4) == 768
    assert choose_sub_tile(1, 3 * 32, 3 * 32 + 4, 64) == 32
    # (7 + 2 * 255) rows per slot no longer fit two slots plus beta in 224 KiB.
    assert choose_sub_tile(1, 3 * 32, 3 * 32 + 4, MAX_CHUNK_LEN) is None
    assert 2 * (7 + 2 * 255) * 128 * 2 > UB_BYTES
    # 96 heads: two convolution slots and the actual rank-local beta rows fit.
    assert choose_sub_tile(1, 36864, 36960, 168) == 128
    assert choose_sub_tile(1, 36864, 36960, 190) is None
    assert choose_sub_tile(2, 190, 100, 4) is None  # dim not divisible by 3 * tp


def test_case_matrix_covers_the_declared_paths():
    parameters = cases.CASE_PARAMETERS
    assert any(case.get("lengths") and max(case["lengths"]) == 4 and case["max_chunk_len"] == 4
               for case in parameters)
    assert any(case["max_chunk_len"] == 8 for case in parameters)
    assert cases.make_cpu_inputs(torch)[1]["num_accepted_tokens"] is not None
    assert any(case.get("use_accepted") is False for case in parameters)
    assert any(len(set(case.get("accepted", ()))) > 1 for case in parameters)
    assert any(case.get("use_indices") and case.get("null_block_id", -1) >= 0
               for case in parameters)
    assert any(case.get("use_silu") is False for case in parameters)
    assert any(case.get("tp") == 1 for case in parameters)
    assert any(case.get("rank_width") == 768 for case in parameters)
    for case in parameters:
        assert max(case["lengths"]) <= case.get("max_chunk_len", 8)


def _naive(torch, packed, state, weight, qsl, indices, accepted, *, num_tokens,
           use_silu, null_block_id):
    tp, _, packed_width = packed.shape
    _, slots, dim = state.shape
    rank_width = dim // (3 * tp)
    rank_heads = packed_width - 3 * rank_width
    taps = weight.tolist()
    blocks = state.tolist()
    panels = packed.tolist()
    starts = qsl.tolist()
    y = [[0.0] * dim for _ in range(num_tokens)]
    beta = [[0.0] * (tp * rank_heads) for _ in range(num_tokens)]
    for seq in range(len(starts) - 1):
        start, end = starts[seq], starts[seq + 1]
        if end <= start:
            continue
        block = indices[seq] if indices is not None else seq
        for token in range(start, end):
            for rank in range(tp):
                beta[token][rank * rank_heads:(rank + 1) * rank_heads] = panels[rank][token][-rank_heads:]
        if indices is not None and null_block_id >= 0 and block == null_block_id:
            continue
        offset = 0
        if accepted is not None:
            offset = min(max(accepted[seq] - 1, 0), slots - HISTORY)
        token_rows = [blocks[block][offset + row] for row in range(HISTORY)]
        for token in range(start, end):
            row = []
            for panel in range(3):
                for rank in range(tp):
                    row.extend(panels[rank][token][panel * rank_width:(panel + 1) * rank_width])
            token_rows.append(row)
        for step in range(end - start):
            out = []
            for column in range(dim):
                acc = sum(taps[tap][column] * token_rows[step + tap][column]
                          for tap in range(CONV_WIDTH))
                out.append(acc / (1.0 + math.exp(-acc)) if use_silu else acc)
            y[start + step] = out
        if accepted is not None and len(token_rows) - 1 <= slots:
            rows = token_rows[1:]
        else:
            rows = token_rows[-HISTORY:]
        for index, row in enumerate(rows):
            blocks[block][index] = row
    return y, beta, blocks


def test_golden_matches_an_independent_naive_oracle():
    configurations = (
        dict(seed=71, lengths=(1, 2), max_chunk_len=4),
        dict(seed=73, capacity=10, blocks=2, slots=12, lengths=(4, 3),
             max_chunk_len=4, use_accepted=True, accepted=(2, 4)),
        dict(seed=79, capacity=8, blocks=4, slots=8, lengths=(2, 2, 1),
             max_chunk_len=4, use_indices=True, null_block_id=0),
        dict(seed=83, capacity=6, lengths=(3,), max_chunk_len=4, use_silu=False, use_accepted=False),
        dict(seed=85, capacity=6, slots=4, lengths=(3,), use_accepted=True, accepted=(2,)),
    )
    for configuration in configurations:
        args, options, expected = cases.make_cpu_inputs(torch, **configuration)
        packed, state, weight, qsl, _, _ = args
        y_ref, beta_ref, state_ref = expected
        y, beta, blocks = _naive(
            torch, packed, state, weight, qsl,
            options["conv_state_indices"].to(torch.int64).tolist()
            if options["conv_state_indices"] is not None else None,
            options["num_accepted_tokens"].tolist()
            if options["num_accepted_tokens"] is not None else None,
            num_tokens=options["num_tokens"], use_silu=options["use_silu"],
            null_block_id=options["null_block_id"])
        torch.testing.assert_close(y_ref.double(), torch.tensor(y, dtype=torch.float64),
                                   atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(beta_ref.double(), torch.tensor(beta, dtype=torch.float64),
                                   atol=0, rtol=0)
        torch.testing.assert_close(state_ref.double(), torch.tensor(blocks).bfloat16().double(),
                                   atol=0, rtol=0)


@pytest.mark.parametrize("accept_next", [1, 2, 4])
def test_mtp_next_round_reads_only_committed_tokens(accept_next):
    # Logical sequence 0 is mapped to physical block 2. All lanes contain
    # the same small integers, so a width-4 sum is exact even in BF16.
    dim = 48
    state = torch.full((3, 6, dim), -7, dtype=torch.bfloat16)
    state[2] = torch.tensor([10, 20, 30, 40, 50, 60])[:, None]
    weight = torch.ones((4, dim), dtype=torch.bfloat16)
    block = torch.tensor([2], dtype=torch.int32)

    def step(state, values, accepted):
        packed = torch.zeros((1, len(values), dim + 2), dtype=torch.bfloat16)
        packed[0, :, :dim] = torch.tensor(values)[:, None]
        return cases.golden(
            torch, packed, state, weight, torch.tensor([0, len(values)]), block,
            torch.tensor([accepted]), num_tokens=len(values), max_chunk_len=len(values),
            use_silu=False, null_block_id=-1)

    drafts = [1, 2, 3, 4]
    _, _, window = step(state, drafts, 2)
    expected_window = torch.tensor([30, 40, *drafts], dtype=window.dtype)
    assert torch.equal(window[2], expected_window[:, None].expand(-1, dim))
    assert torch.equal(window[:2], state[:2])

    y, _, after = step(window, [5], accept_next)
    # Sequential Conv1d over committed inputs only, independent of cache indexing.
    history = ([20, 30, 40] + drafts[:accept_next])[-3:]
    assert torch.all(y == sum(history) + 5)
    expected_rows = torch.tensor([*history[1:], 5], dtype=after.dtype)
    assert torch.equal(after[2, :3], expected_rows[:, None].expand(-1, dim))
    assert torch.equal(after[2, 3:], window[2, 3:])
    assert torch.equal(after[:2], state[:2])


@pytest.mark.parametrize("indices", ["int32", "none"])
@pytest.mark.parametrize("accepted", ["int32", "none"])
def test_dispatch_contract_for_optional_operands(indices, accepted):
    from dataclasses import replace
    from flashinfer.ascendc.attention.causal_conv1d_update_split_beta.implementation import IMPLEMENTATION
    from flashinfer.runtime import HardwareSignature, InferenceSpec, InputSignature

    contract = IMPLEMENTATION.native.capability
    hw = HardwareSignature(soc_model="Ascend950")
    bf = "bfloat16"
    dtypes = (bf, bf, bf, "int32", indices, accepted, bf, bf)
    sig = InputSignature(contract.op, dtypes=dtypes,
                         physical_layouts=tuple("" if d == "none" else "ND" for d in dtypes),
                         inference=InferenceSpec(compute_dtype=bf))
    assert not contract.unsupported_reasons(sig, hw)
    assert contract.unsupported_reasons(replace(sig, dtypes=("int32", *dtypes[1:])), hw)
    assert contract.unsupported_reasons(replace(sig, physical_layouts=("NZ", *sig.physical_layouts[1:])), hw)


def _metadata_admission(batch, blocks, dim, packed_width, *, indexed):
    from pathlib import Path
    from flashinfer.ascendc.attention.causal_conv1d_update_split_beta.implementation import IMPLEMENTATION
    from flashinfer.ascendc.attention.causal_conv1d_update_split_beta.runner import admission
    from flashinfer.runtime import InputSignature

    recipe = IMPLEMENTATION.prepare_outputs(Path(__file__).resolve().parents[2])["recipe"]
    bf = "bfloat16"
    signature = InputSignature(
        IMPLEMENTATION.op, shapes=((1, 1, packed_width), (blocks, 6, dim), (4, dim),
                                   (batch + 1,), (batch,) if indexed else (), (batch,), (1, dim),
                                   (1, packed_width - dim)),
        dtypes=(bf, bf, bf, "int32", "int32" if indexed else "none", "int32", bf, bf),
        specializations=(("attribute.max_chunk_len", "4"), ("attribute.null_block_id", "-1")))
    return admission(recipe, signature)


def test_implicit_state_mapping_requires_one_block_per_sequence():
    state = torch.empty((1, 6, 192), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one block per sequence"):
        infer(arguments(conv_state=state), None)
    # The explicit null sentinel does not require a physical block.
    infer(arguments(conv_state=state, conv_state_indices=torch.tensor([1, 0], dtype=torch.int32),
                    null_block_id=1), None)
    assert "one block per sequence" in _metadata_admission(2, 1, 96, 104, indexed=False)[0]
    assert not _metadata_admission(2, 1, 96, 104, indexed=True)


def test_tile_count_limit_uses_sequences_and_excludes_prefix_sentinel():
    # Metadata only: these two batches straddle the native signed work limit.
    width = 174992
    dim, packed = 3 * width, 3 * width + 6
    tile = choose_sub_tile(1, dim, packed, 4)
    last_batch = (2**31 - 1) // (dim // tile)
    assert 1 <= last_batch < 65536
    assert not _metadata_admission(last_batch, 1, dim, packed, indexed=True)
    assert "sub-tile count" in _metadata_admission(last_batch + 1, 1, dim, packed, indexed=True)[0]
