"""Single-kernel MegaCompressor contract tests."""

from types import SimpleNamespace
from importlib import import_module

import pytest
import torch

import flashinfer

mega_operator = import_module(
    "flashinfer.operators.attention.mega_compressor.operator")


def _cpu_inputs(tokens=2):
    return dict(
        x=torch.empty((tokens, 5120), dtype=torch.bfloat16),
        qr=torch.empty((tokens, 1280), dtype=torch.bfloat16),
        wq_b_nz=torch.empty((1280, 4096), dtype=torch.int8),
        wq_b_scale=torch.empty((4096,), dtype=torch.float32),
        w_w=torch.empty((32, 5120), dtype=torch.bfloat16),
        rope_sin=torch.empty((tokens, 64), dtype=torch.float32),
        rope_cos=torch.empty((tokens, 64), dtype=torch.float32),
        wkv=torch.empty((512, 5120), dtype=torch.bfloat16),
        wgate=torch.empty((512, 5120), dtype=torch.bfloat16),
        state_cache=torch.empty((8, 128, 1024), dtype=torch.float32),
        norm_weight=torch.empty((512,), dtype=torch.bfloat16),
        w_k=torch.empty((128, 512), dtype=torch.bfloat16),
        norm_weight_k=torch.empty((128,), dtype=torch.bfloat16),
        cache_index=torch.zeros((tokens, 2), dtype=torch.int32),
        index_kv_cache=torch.empty((8, 64, 1, 128), dtype=torch.int8),
        index_kv_descale_cache=torch.empty((8, 64, 1, 1), dtype=torch.float16),
        long_kv_cache=torch.empty((8, 64, 1, 512), dtype=torch.bfloat16),
        state_block_table=torch.zeros((1,), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        seqused=torch.full((1,), tokens, dtype=torch.int32),
        start_pos=torch.zeros((1,), dtype=torch.int32),
    )


def test_fused_submission_preserves_inputs_mapping_and_cache_aliases(monkeypatch):
    inputs = _cpu_inputs()
    q_outputs = (
        torch.empty((2, 32, 128), dtype=torch.int8),
        torch.empty((2, 32), dtype=torch.float16),
        torch.empty((2, 32), dtype=torch.float32),
    )

    compressor_operator = __import__(
        "flashinfer.operators.attention.compressor.operator",
        fromlist=["infer", "validate_values"])
    monkeypatch.setattr(compressor_operator, "infer", lambda arguments, layouts: SimpleNamespace(
        outputs=(SimpleNamespace(shape=(2, 512)),)))
    # Patch the names imported into the composite from their source modules.
    monkeypatch.setattr(compressor_operator, "validate_values", lambda arguments: None)
    qw_operator = __import__(
        "flashinfer.operators.attention.indexer_prologue_qw.operator",
        fromlist=["infer"])
    monkeypatch.setattr(qw_operator, "infer", lambda arguments, layouts: None)
    indexer_module = __import__(
        "flashinfer.attention.indexer_prologue", fromlist=["indexer_prologue_k"])
    monkeypatch.setattr(indexer_module, "validate_indexer_prologue_k_call",
                        lambda *args, **kwargs: (2, 8, 64))

    calls = []

    def unexpected_component(*args, **kwargs):
        pytest.fail("Mega must submit one fused device task")

    compressor_module = import_module("flashinfer.operators.attention.compressor")
    monkeypatch.setattr(flashinfer, "indexer_prologue_qw", unexpected_component)
    monkeypatch.setattr(compressor_module, "compressor", unexpected_component)
    monkeypatch.setattr(indexer_module, "indexer_prologue_k", unexpected_component)

    def submit(*args, **kwargs):
        calls.append("mega")
        assert len(args) == 22
        for pos, name in enumerate(inputs):
            assert args[pos] is inputs[name], name
        assert args[21] is None
        assert kwargs["cmp_ratio"] == 2
        assert kwargs["coff"] == 1
        assert kwargs["cache_mode"] == 2
        assert kwargs["grad_enabled"] is False
        return q_outputs

    monkeypatch.setattr(mega_operator, "_submit_fused", submit)
    outputs = mega_operator._mega_compressor_impl(
        **inputs, cmp_ratio=2, coff=1, cache_mode=2)
    assert calls == ["mega"]
    assert len(outputs) == len(q_outputs)
    assert all(actual is expected for actual, expected in zip(outputs, q_outputs))


def test_zero_tokens_returns_shape_derived_empty_outputs_without_launches():
    inputs = _cpu_inputs(tokens=0)
    inputs["w_w"] = torch.empty((7, 5120), dtype=torch.bfloat16)
    inputs["wq_b_nz"] = torch.empty((1280, 35), dtype=torch.int8)
    outputs = mega_operator._mega_compressor_impl(**inputs)
    assert tuple(outputs[0].shape) == (0, 7, 5)
    assert tuple(outputs[1].shape) == (0, 7)
    assert tuple(outputs[2].shape) == (0, 7)


def test_single_torch_schema_mutates_all_caller_owned_caches():
    declaration, = mega_operator.torch_declarations()
    assert declaration.name == "flashinfer::mega_compressor"
    assert declaration.mutates_args == (
        "state_cache", "index_kv_cache", "index_kv_descale_cache", "long_kv_cache",
    )
    assert declaration.schema.endswith("-> (Tensor, Tensor, Tensor)")


def test_meta_returns_only_qw_public_outputs():
    args = _cpu_inputs()
    required = (
        "x", "qr", "wq_b_nz", "wq_b_scale", "w_w", "rope_sin", "rope_cos",
        "wkv", "wgate", "state_cache", "norm_weight", "w_k", "norm_weight_k",
        "cache_index", "index_kv_cache", "index_kv_descale_cache", "long_kv_cache",
        "state_block_table", "cu_seqlens", "seqused", "start_pos",
    )
    outputs = mega_operator._meta(*(args[name] for name in required))
    assert tuple(output.shape for output in outputs) == (
        (2, 32, 128), (2, 32), (2, 32),
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("graph_capture", [False, True], ids=["eager", "graph"])
@torch.no_grad()
def test_a2_functional_chain_matches_individual_operator_calls(
        npu_runtime, aot_runtime, graph_capture):
    """Compare one fused launch with the three independent references."""
    torch, torch_npu = npu_runtime
    from flashinfer.operators.attention.indexer_prologue_qw import cases as qw_cases
    from flashinfer.operators.attention.compressor import compressor
    from flashinfer.attention.indexer_prologue import indexer_prologue_k

    tokens = 6  # Frozen model decode shape: [6, 5120].
    qw_args, qw_options, qw_expected = qw_cases.sample(
        torch, torch_npu, tokens=tokens, seed=20261212, x_dtype="bfloat16")
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos = qw_args
    generator = torch.Generator(device="cpu").manual_seed(20261212)
    wkv = (torch.randn((512, 5120), generator=generator) / 5120 ** 0.5).to(
        torch.bfloat16).npu()
    wgate = (torch.randn((512, 5120), generator=generator) / 5120 ** 0.5).to(
        torch.bfloat16).npu()
    norm_weight = (torch.rand((512,), generator=generator) * 0.5 + 0.75).to(
        torch.bfloat16).npu()
    w_k = (torch.randn((128, 512), generator=generator) / 512 ** 0.5).to(
        torch.bfloat16).npu()
    norm_weight_k = (torch.rand((128,), generator=generator) * 0.5 + 0.75).to(
        torch.bfloat16).npu()
    state_base = torch.randn((8, 128, 1024), generator=generator).npu()
    table = torch.tensor([0], dtype=torch.int32).npu()
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32).npu()
    seqused = torch.tensor([tokens], dtype=torch.int32).npu()
    start_pos = torch.tensor([0], dtype=torch.int32).npu()
    ape = None if graph_capture else torch.zeros((2, 512), dtype=torch.float32).npu()
    cache_index = torch.tensor([[0, 3 + token] for token in range(tokens)],
                               dtype=torch.int32).npu()
    key_base = torch.randint(-127, 128, (8, 64, 1, 128), dtype=torch.int8).npu()
    scale_base = torch.randn((8, 64, 1, 1), dtype=torch.float16).npu()
    long_base = torch.randn((8, 64, 1, 512), dtype=torch.bfloat16).npu()

    state_reference = state_base.clone()
    latent_reference, _, _ = compressor(
        x, wkv, wgate, state_reference, norm_weight,
        ape=ape, state_block_table=table, cu_seqlens=cu_seqlens,
        seqused=seqused, start_pos=start_pos, cmp_ratio=2, coff=1, cache_mode=2,
    )
    key_reference, scale_reference, long_reference = (
        key_base.clone(), scale_base.clone(), long_base.clone())
    indexer_prologue_k(
        latent_reference, w_k, norm_weight_k,
        rope_sin.view(tokens, 1, 1, 64), rope_cos.view(tokens, 1, 1, 64),
        cache_index, key_reference, scale_reference, long_reference,
    )

    caches = (state_base, key_base, scale_base, long_base)
    cache_references = (state_reference, key_reference, scale_reference, long_reference)
    initial = tuple(cache.clone() for cache in caches)

    def run():
        return flashinfer.mega_compressor(
            x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos,
            wkv, wgate, state_base, norm_weight, w_k, norm_weight_k,
            cache_index, key_base, scale_base, long_base, table,
            cu_seqlens, seqused, start_pos,
            cmp_ratio=2, coff=1, cache_mode=2,
            softmax_scale=qw_options["softmax_scale"], ape=ape,
        )

    def check_caches():
        for actual, expected, original in zip(caches, cache_references, initial):
            assert not torch.equal(expected, original), "reference did not update cache"
            assert torch.equal(actual, expected)

    outputs = run()  # Warm the same native call before entering capture.
    for actual, expected, (atol, rtol) in zip(outputs, qw_expected, qw_cases.TOLERANCES):
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol)
    check_caches()
    if graph_capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=False):
            captured = run()
        torch.npu.synchronize()
        for _ in range(3):
            for cache, original in zip(caches, initial):
                cache.copy_(original)
            for actual in captured:
                actual.fill_(0)
            graph.replay()
            torch.npu.synchronize()
            check_caches()
            for actual, expected in zip(captured, outputs):
                assert torch.equal(actual, expected)
