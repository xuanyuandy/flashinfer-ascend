"""Exercise the public route and independently calculate causal score selections."""

import pytest


@pytest.fixture
def dt_device():
    import torch
    import torch_npu
    from flashinfer.operators.attention.lightning_indexer.validated import device_sku

    if device_sku(torch.device("npu", torch.npu.current_device())) != "Ascend950DT":
        pytest.skip("LI execution is enabled on Ascend950DT")


@pytest.mark.parametrize("dtype,packed", [("float16", False), ("bfloat16", True)])
def test_lightning_indexer_topk(dt_device, dtype, packed, monkeypatch):
    import torch
    import torch_npu
    import flashinfer

    generator = torch.Generator().manual_seed(42)
    q, k, w = (torch.randn(shape, dtype=getattr(torch, dtype), generator=generator)
               for shape in ((8192, 32, 128), (32768, 1, 128), (8192, 32)))
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        inputs = tuple(torch_npu.npu_format_cast((x if packed else x.unsqueeze(0)).npu(), 2)
                       for x in (q, k, w))
        result = flashinfer.lightning_indexer(*inputs, backend="catlass_dsl")
        supplied = torch_npu.npu_format_cast(torch.full_like(result, -2), 2)
        def unexpected_host_wait(*args, **kwargs):
            pytest.fail("LightningIndexer attempted a host readback or device synchronization")

        # Use the warmed path to exclude one-time JIT initialization.
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "cpu", unexpected_host_wait)
            m.setattr(torch.npu, "synchronize", unexpected_host_wait)
            returned = flashinfer.lightning_indexer(*inputs, out=supplied, backend="catlass_dsl")
        assert returned is supplied
        snapshot = (result.clone(), supplied.clone())
    torch.npu.current_stream().wait_stream(stream)
    actual, out = (t.cpu() for t in snapshot)
    torch.testing.assert_close(out, actual, atol=0, rtol=0)
    assert actual.dtype == torch.int32
    assert actual.shape == (*inputs[0].shape[:-2], 1, 2048)
    for row in (0, 4095, 8191):
        visible = len(k) - len(q) + row + 1
        scores = ((q[row].float() @ k[:visible, 0].float().T).relu() * w[row, :, None].float()).sum(0)
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(actual.reshape(-1, 2048)[row].sort().values, expected)

@pytest.mark.parametrize("packed", [False, True])
def test_lightning_indexer_contract_and_dispatch(packed):
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer.operator import infer
    from flashinfer.runtime import HardwareSignature, dispatch
    from tests.inventory.lightning_indexer_catlass_dsl import KERNELS

    prefix = () if packed else (1,)
    def tensor(shape):
        return SimpleNamespace(dtype="float16", device="npu:0", shape=prefix + shape)
    args = dict(query=tensor((1024, 32, 128)), key=tensor((4096, 1, 128)),
                weights=tensor((1024, 32)), sparse_count=2048)
    result = infer(args, None)
    assert result.outputs[0].shape == prefix + (1024, 1, 2048)
    assert result.outputs[0].dtype == "int32"
    assert dict(result.specializations)["li_sequence_window"] == "unsupported"
    from dataclasses import replace

    (expected,) = KERNELS
    hardware = HardwareSignature("Ascend950", 32)
    chosen = dispatch(expected.smoke_signature, hardware, backend="catlass_dsl")
    assert chosen.kernel_id == expected.kernel_id
    # Missing evidence must also fail for callers constructing a signature directly.
    for facts in ((), result.specializations):
        signature = replace(expected.smoke_signature, specializations=facts)
        assert expected.capability.cases[0].unsupported_reasons(signature)
    with pytest.raises(ValueError, match="sparse_count"):
        infer(dict(args, sparse_count=0), None)

@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("packed,dtype", [(False, "bfloat16"), (True, "float16")])
def test_lightning_indexer_16k_workspace(dt_device, packed, dtype):
    import flashinfer
    import torch
    import torch_npu

    n = 16384
    generator = torch.Generator().manual_seed(281)
    q, k, w = (torch.randn(shape, generator=generator, dtype=getattr(torch, dtype))
               for shape in ((n, 32, 128), (n, 1, 128), (n, 32)))
    # Force exact ties and a zero-weight row beyond the all-visible prefix.
    w[2304].zero_()
    k[1::2] = k[::2].clone()
    inputs = [torch_npu.npu_format_cast((x if packed else x.unsqueeze(0)).npu(), 2)
              for x in (q, k, w)]
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    result = flashinfer.lightning_indexer(*inputs, backend="catlass_dsl")
    torch.npu.synchronize()
    # Includes the 128 MiB index output. The previous score allocation alone was 1 GiB.
    assert torch.npu.max_memory_allocated() - baseline < 200_000_000
    result = result.view(n, 2048)
    # At and beyond row 2047, every slot must hold a visible key.
    for start in range(2047, n, 256):
        actual = result[start:start + 256].cpu()
        visible = torch.arange(start + 1, start + len(actual) + 1)[:, None]
        assert ((actual >= 0) & (actual < visible)).all()
    for row in (2048, 2049, 2051, 2304, 4095, 4096, 8191, 8192, 12287, 12288, n - 1):
        scores = ((q[row].float() @ k[:row + 1, 0].float().T).relu() *
                  w[row, :, None].float()).sum(0)
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(result[row].cpu().sort().values, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", [None, "catlass_dsl"])
def test_unprofitable_lightning_indexer_rejected_before_launch(backend):
    import torch
    import torch_npu
    import flashinfer
    from flashinfer.runtime import DispatchError

    inputs = tuple(torch_npu.npu_format_cast(torch.zeros(shape, dtype=torch.float16, device="npu"), 2)
                   for shape in ((1, 1024, 32, 128), (1, 4096, 1, 128), (1, 1024, 32)))
    with pytest.raises(DispatchError, match="li_sequence_window"):
        flashinfer.lightning_indexer(*inputs, backend=backend)

@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_ragged_tnd_kernel_uses_segment_relative_indices(dt_device, dtype):
    """Exercise the packed kernel's cumulative-length interface directly."""
    import torch
    import torch_npu
    from flashinfer.catlass_dsl.attention.lightning_indexer import kernels

    q_lengths = (7, 9, 17)
    k_lengths = (2047, 2048, 2049)
    q_ends = (7, 16, 33)
    k_ends = (2047, 4095, 6144)
    generator = torch.Generator().manual_seed(534)
    q, k, w = (torch.randn(shape, dtype=getattr(torch, dtype), generator=generator)
               for shape in ((33, 32, 128), (6144, 1, 128), (33, 32)))
    inputs = tuple(torch_npu.npu_format_cast(x.npu(), 2) for x in (q, k, w))
    indices, _ = kernels.run(*inputs, actual_seq_lengths_query=q_ends,
                             actual_seq_lengths_key=k_ends, layout=1)
    assert indices.shape == (33, 1, 2048)
    actual = indices.cpu().squeeze(1).sort().values
    for q_end, k_end, q_len, k_len in zip(q_ends, k_ends, q_lengths, k_lengths):
        q_start, k_start = q_end - q_len, k_end - k_len
        for row in range(q_len):
            visible = k_len - q_len + row + 1
            expected = torch.full((2048,), -1, dtype=torch.int32)
            scores = ((q[q_start + row].float() @ k[k_start:k_start + visible, 0].float().T).relu()
                      * w[q_start + row, :, None].float()).sum(0)
            selected = scores.argsort(descending=True, stable=True)[:2048].int()
            expected[:len(selected)] = selected
            torch.testing.assert_close(actual[q_start + row], expected.sort().values, atol=0, rtol=0)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("layout", [0, 1], ids=["BSND", "TND"])
def test_lightning_indexer_1k_100k_topk_membership(dt_device, dtype, layout):
    import torch
    import torch_npu
    from flashinfer.catlass_dsl.attention.lightning_indexer import kernels

    n, k_len = 1024, 102400
    generator = torch.Generator().manual_seed(2212)
    q, k, w = (torch.randn(shape, dtype=getattr(torch, dtype), generator=generator)
               for shape in ((n, 32, 128), (k_len, 1, 128), (n, 32)))
    inputs = [torch_npu.npu_format_cast((x if layout else x.unsqueeze(0)).npu(), 2)
              for x in (q, k, w)]
    indices, _ = kernels.run(*inputs, actual_seq_lengths_query=[n],
                             actual_seq_lengths_key=[k_len], layout=layout)
    actual = indices.reshape(n, 2048).cpu()
    # Rows 15 and 34 reproduced dropped keys. Also check query-tile boundaries.
    for row in (0, 15, 34, 255, 256, 511, 512, 767, 768, 1023):
        visible = k_len - n + row + 1
        scores = torch.cat([((q[row].float() @ block[:, 0].float().T).relu()
                             * w[row, :, None].float()).sum(0)
                            for block in k[:visible].split(8192)])
        expected = scores.argsort(descending=True, stable=True)[:2048].int()
        torch.testing.assert_close(actual[row].sort().values, expected.sort().values,
                                   atol=0, rtol=0)


@pytest.mark.parametrize("sku,shape,expected_sku,expected_window", [
    ("Ascend950PR", (1024, 102400), "Ascend950PR", "unsupported"),
    ("Ascend950DT", (1024, 102400), "Ascend950DT", "unsupported"),
    ("Ascend950PR", (16384, 16384), "Ascend950PR", "supported"),
    ("Ascend950DT", (16384, 16384), "Ascend950DT", "supported"),
    ("Ascend950", (16384, 16384), "Ascend950", "supported"),
])
def test_device_admission(monkeypatch, sku, shape, expected_sku, expected_window):
    from dataclasses import replace
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer import operator
    from tests.inventory.lightning_indexer_catlass_dsl import KERNELS

    monkeypatch.setattr(operator, "device_sku", lambda device: sku)
    def tensor(shape):
        return SimpleNamespace(dtype="float16", device="npu:1", shape=shape)

    nq, nk = shape
    args = dict(query=tensor((1, nq, 32, 128)), key=tensor((1, nk, 1, 128)),
                weights=tensor((1, nq, 32)), sparse_count=2048)
    inv = operator.infer(args, None)
    specs = dict(inv.specializations)
    assert specs["device_sku"] == expected_sku
    assert specs["li_sequence_window"] == expected_window
    (expected_kernel,) = KERNELS
    sig = replace(expected_kernel.smoke_signature, specializations=inv.specializations + (("tensor_contract", "supported"),))
    reasons = " ".join(expected_kernel.capability.cases[0].unsupported_reasons(sig))
    assert ("device_sku" in reasons) == (expected_sku != "Ascend950DT")
    assert ("li_sequence_window" in reasons) == (expected_window != "supported")


def test_950pr_rejected_before_tiling(monkeypatch):
    from types import SimpleNamespace
    from flashinfer.catlass_dsl.attention.lightning_indexer import kernels

    monkeypatch.setattr(kernels, "device_sku", lambda device: "Ascend950PR")
    query = SimpleNamespace(device="npu:0")
    with pytest.raises(RuntimeError, match="disabled on Ascend950PR"):
        kernels.run(query, None, None)


@pytest.mark.parametrize("layout", ["BSND", "TND"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_public_sequence_window(monkeypatch, layout, dtype):
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer import operator

    monkeypatch.setattr(operator, "device_sku", lambda device: "Ascend950DT")
    prefix = (1,) if layout == "BSND" else ()
    def tensor(shape):
        return SimpleNamespace(dtype=dtype, device="npu:0", shape=prefix + shape)

    for q, k, expected in [
        (8191, 16384, "unsupported"), (65537, 16384, "unsupported"),
        (1024, 102400, "unsupported"), (1024, 102399, "unsupported"), (4096, 4096, "unsupported"),
        (4096, 8192, "unsupported"), (4096, 16384, "unsupported"),
        (8192, 16383, "unsupported"), (8192, 1048577, "unsupported"),
        (8192, 16384, "supported"), (65536, 1048576, "supported"),
        (16384, 32768, "supported"), (65536, 32768, "supported"),
        (8192, 33 * 1024, "supported"), (8193, 16385, "supported"),
    ]:
        args = dict(query=tensor((q, 32, 128)), key=tensor((k, 1, 128)),
                    weights=tensor((q, 32)), sparse_count=2048)
        specs = dict(operator.infer(args, None).specializations)
        assert specs["device_sku"] == "Ascend950DT"
        assert specs["li_sequence_window"] == expected


@pytest.mark.parametrize("packed", [False, True], ids=["BSND", "TND"])
@pytest.mark.parametrize("heads,dim,topk,error", [
    (16, 128, 2048, "32 query heads"), (64, 128, 2048, "32 query heads"),
    (32, 64, 2048, "D=128"), (32, 256, 2048, "D=128"),
    (32, 128, 1024, "sparse_count=2048"), (32, 128, 4096, "sparse_count=2048"),
])
def test_rejects_other_indexer_parameters(packed, heads, dim, topk, error):
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer.operator import infer

    prefix = () if packed else (1,)
    def tensor(shape):
        return SimpleNamespace(dtype="bfloat16", device="npu:0", shape=prefix + shape)

    args = dict(query=tensor((8192, heads, dim)), key=tensor((32768, 1, dim)),
                weights=tensor((8192, heads)), sparse_count=topk)
    with pytest.raises(ValueError, match=error):
        infer(args, None)


@pytest.mark.parametrize("qs,ks,expected", [
    ((32769, 65538), (530000, 1060000), "supported"),
    ((4096, 16384), (16384, 32768), "unsupported"),
    ((8192, 16384), (8192, 32768), "unsupported"),
    ((8192, 73729), (16384, 32768), "unsupported"),
    ((8192, 16384), (16384, 1064961), "unsupported"),
    ((8192, 8192), (16384, 32768), "unsupported"),
])
def test_tnd_admission_per_segment(monkeypatch, qs, ks, expected):
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer import operator

    monkeypatch.setattr(operator, "device_sku", lambda device: "Ascend950DT")
    def tensor(shape):
        return SimpleNamespace(dtype="float16", device="npu:0", shape=shape)
    args = dict(query=tensor((qs[-1], 32, 128)), key=tensor((ks[-1], 1, 128)),
                weights=tensor((qs[-1], 32)), sparse_count=2048,
                actual_seq_lengths_query=qs, actual_seq_lengths_key=ks)
    invocation = operator.infer(args, None)
    specs = dict(invocation.specializations)
    assert specs["device_sku"] == "Ascend950DT"
    assert specs["li_sequence_window"] == expected
    assert invocation.attributes["actual_seq_lengths_query"] == qs
    assert invocation.attributes["actual_seq_lengths_key"] == ks
    with pytest.raises(ValueError, match="cover T1 and T2"):
        operator.infer(dict(args, actual_seq_lengths_query=[1]), None)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_tnd_partial_final_tile_preserves_topk(dt_device, dtype):
    import torch
    import torch_npu
    import flashinfer

    q_ends, k_ends = [8192, 16385], [16384, 49153]
    generator = torch.Generator().manual_seed(571)
    q, k, weights = [
        torch.randn(shape, dtype=getattr(torch, dtype), generator=generator)
        for shape in ((q_ends[-1], 32, 128), (k_ends[-1], 1, 128), (q_ends[-1], 32))
    ]
    inputs = [torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, weights)]
    indices = flashinfer.lightning_indexer(
        *inputs, backend="catlass_dsl", actual_seq_lengths_query=q_ends,
        actual_seq_lengths_key=k_ends,
    ).reshape(-1, 2048)
    # The single remaining query used to overwrite the preceding seven rows.
    for row in range(q_ends[-1] - 8, q_ends[-1]):
        visible_end = k_ends[-1] - q_ends[-1] + row + 1
        scores = torch.cat([
            ((q[row].float() @ block[:, 0].float().T).relu() * weights[row, :, None].float()).sum(0)
            for block in k[k_ends[0]:visible_end].split(8192)
        ])
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(indices[row].cpu().sort().values, expected, atol=0, rtol=0)
