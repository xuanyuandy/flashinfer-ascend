"""Model-specialized SFAG and SMLAG CATLASS DSL tests."""
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from flashinfer.catlass_dsl.attention import sfag_a5dt, smlag_a5dt
from flashinfer.catlass_dsl.attention._sparse_grad_common._attention_device import attention_device


def test_model_entries_are_explicitly_exported():
    assert sfag_a5dt.__all__ == ["sparse_flash_attention_grad", "run_sfag"]
    assert smlag_a5dt.__all__ == ["sparse_flash_mla_grad", "run_smlag"]


def test_operator_modules_resolve_all_relative_imports(monkeypatch):
    catlass = ModuleType("catlass")
    catlass.__path__ = []
    tla = ModuleType("catlass.tla")
    runtime = ModuleType("catlass.tla.runtime")

    class Tensor:
        pass

    class Constexpr:
        @classmethod
        def __class_getitem__(cls, _item):
            return cls

    tla.Tensor = Tensor
    tla.Constexpr = Constexpr
    tla.Float32 = object()
    tla.Int32 = object()
    tla.kernel = lambda function: function
    tla.jit = lambda function: function
    runtime.from_dlpack = lambda *args, **kwargs: None
    catlass.tla = tla
    monkeypatch.setitem(sys.modules, "catlass", catlass)
    monkeypatch.setitem(sys.modules, "catlass.tla", tla)
    monkeypatch.setitem(sys.modules, "catlass.tla.runtime", runtime)

    sfag = importlib.import_module("flashinfer.catlass_dsl.attention.sfag_a5dt.sfag")
    smlag = importlib.import_module("flashinfer.catlass_dsl.attention.smlag_a5dt.smlag")
    assert sfag.run_sfag.__module__ == sfag.__name__
    assert smlag.run_smlag.__module__ == smlag.__name__


def test_attention_device_respects_cube_and_vector_counts(monkeypatch):
    devices = {
        torch.device("cpu"): SimpleNamespace(
            name="Ascend950PR", cube_core_num=28, vector_core_num=56, L2_cache_size=112 << 20,
        ),
        torch.device("meta"): SimpleNamespace(
            name="Ascend950Other", cube_core_num=32, vector_core_num=48, L2_cache_size=96 << 20,
        ),
    }
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_properties=devices.__getitem__), raising=False)
    read = attention_device.__wrapped__
    pr = read(torch.device("cpu"))
    other = read(torch.device("meta"))
    assert (pr.mixed_blocks, pr.l2_bytes) == (28, 112 << 20)
    assert (other.mixed_blocks, other.l2_bytes) == (24, 96 << 20)

    devices[torch.device("meta")].vector_core_num = 1
    with pytest.raises(RuntimeError, match="no resident Cube/Vector"):
        read(torch.device("meta"))


def _assert_gradients(actual, expected, *, atol=0.002, rtol=0.008):
    assert len(actual) == len(expected)
    for result, target in zip(actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.numel():
            result, target = result.cpu(), target.cpu()
            error = (result.float() - target.float()).abs()
            assert error.max().item() <= atol
            assert (error <= 1.e-4 + rtol * target.abs()).float().mean().item() >= 0.999


def _sample(shape, generator):
    return torch.empty(shape, dtype=torch.bfloat16).uniform_(-0.2, 0.2, generator=generator)


def _sfag_reference(query, key_score, key_value, query_rope, key_rope, indices, dy):
    outputs, maxima, sums = [], [], []
    scale = 576 ** -0.5
    for row, selected in enumerate(indices):
        keys = key_score[0, selected, 0]
        values = key_value[0, selected, 0]
        ropes = key_rope[0, selected, 0]
        scores = (query[0, row] @ keys.T + query_rope[0, row] @ ropes.T) * scale
        maximum = scores.max(-1).values
        total = (scores - maximum[:, None]).exp().sum(-1)
        probabilities = (scores - maximum[:, None]).exp() / total[:, None]
        value_weights = probabilities.detach().bfloat16().float()
        output = probabilities @ values.detach() + value_weights @ (values - values.detach())
        outputs.append(output)
        maxima.append(maximum)
        sums.append(total)
    saved = torch.stack(outputs)[None]
    saved.backward(dy.float())
    stats = torch.stack(maxima)[None, None], torch.stack(sums)[None, None]
    return saved.detach(), stats


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_sfag_full_tile_matches_independent_autograd():
    generator = torch.Generator().manual_seed(37)
    rows, kv_rows = 3, 2080
    query = _sample((1, rows, 64, 512), generator)
    key = _sample((1, kv_rows, 1, 512), generator)
    query_rope = _sample((1, rows, 64, 64), generator)
    key_rope = _sample((1, kv_rows, 1, 64), generator)
    indices = torch.randperm(2048, generator=generator).repeat(rows, 1)
    indices[:, -1] = indices[:, 0]
    dy = _sample(query.shape, generator)

    leaves = [tensor.float().requires_grad_() for tensor in (query, key, key, query_rope, key_rope)]
    saved, stats = _sfag_reference(*leaves, indices, dy)
    actual = sfag_a5dt.run_sfag(
        query.detach().npu(), key.detach().npu(), indices.int().view(1, rows, 1, 2048).npu(), dy.npu(),
        saved.to(query.dtype).npu(), stats[0].detach().npu(), stats[1].detach().npu(),
        query_rope.detach().npu(), key_rope.detach().npu(), 576 ** -0.5,
    )
    expected = [leaf.grad.to(query.dtype) for leaf in leaves]
    _assert_gradients(actual, expected)


def _smlag_reference(query, original, compressed, rope_inputs, indices, dy):
    outputs, stats, norms = [], [], []
    scale = (576 if rope_inputs else 512) ** -0.5
    query_rope, original_rope, compressed_rope = rope_inputs or (None, None, None)
    rows = query.shape[1]
    original_rows = original.shape[1]
    for row, selected in enumerate(indices):
        valid = selected >= 0
        positions = selected[valid]
        stop = original_rows - rows + row + 1
        window = slice(max(0, stop - 128), stop)
        keys = torch.cat((original[0, window, 0], compressed[0, positions, 0]))
        scores = query[0, row] @ keys.T
        if rope_inputs:
            ropes = torch.cat((original_rope[0, window, 0], compressed_rope[0, positions, 0]))
            scores = scores + query_rope[0, row] @ ropes.T
        scores = scores * scale
        probabilities = scores.softmax(-1)
        value_weights = probabilities.detach().bfloat16().float()
        output = probabilities @ keys.detach() + value_weights @ (keys - keys.detach())
        outputs.append(output)
        stats.append(scores.logsumexp(-1))
        norm = torch.zeros(selected.shape, dtype=torch.float32)
        window_length = keys.shape[0] - positions.shape[0]
        norm[valid] = probabilities[:, window_length:].mean(0).detach()
        norms.append(norm)
    saved = torch.stack(outputs)[None]
    saved.backward(dy.float())
    return saved.detach(), torch.stack(stats)[None, None], torch.stack(norms)[None, :, None]


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize(("use_rope", "full_tile"), [(False, True), (True, True), (True, False)],
                         ids=["no_rope", "three_way_rope", "rope_boundary"])
def test_smlag_matches_independent_autograd(use_rope, full_tile):
    generator = torch.Generator().manual_seed(2026)
    rows = 2
    original_rows, compressed_rows = (132, 2050) if full_tile else (9, 4)
    query = _sample((1, rows, 64, 512), generator)
    original = _sample((1, original_rows, 1, 512), generator)
    compressed = _sample((1, compressed_rows, 1, 512), generator)
    dy = _sample(query.shape, generator)
    rope = ()
    if use_rope:
        rope = tuple(_sample((*tensor.shape[:-1], 64), generator)
                     for tensor in (query, original, compressed))
    if full_tile:
        indices = torch.arange(2048).flip([0]).repeat(rows, 1)
        indices[:, -1] = indices[:, 0]
    else:
        indices = torch.tensor([[2, 0, 2], [2, 0, 2]])
        indices = torch.cat((indices, torch.full((rows, 2045), -1)), dim=1)

    inputs = (query, original, compressed, *rope)
    leaves = [tensor.float().requires_grad_() for tensor in inputs]
    leaf_rope = tuple(leaves[3:]) if use_rope else ()
    saved, lse, norm = _smlag_reference(*leaves[:3], leaf_rope, indices, dy)
    actual = smlag_a5dt.run_smlag(
        query.detach().npu(), dy.npu(), saved.to(query.dtype).npu(), lse.detach().npu(),
        original.detach().npu(), compressed.detach().npu(),
        indices.int().view(1, rows, 1, 2048).npu(), (576 if use_rope else 512) ** -0.5,
        *(tensor.detach().npu() for tensor in rope),
    )
    gradients = [leaf.grad.to(query.dtype) for leaf in leaves]
    empty = norm.new_empty(0)
    expected = (*gradients[:3], empty, empty, norm, *gradients[3:])
    _assert_gradients(actual, expected)


def _ratio1_forward_reference(query, original, compressed, rope, indices, scale):
    outputs, stats, norms = [], [], []
    rows = query.shape[1]
    for row in range(rows):
        stop = original.shape[1] - rows + row + 1
        window = slice(stop - 128, stop)
        selected = indices[0, row, 0]
        keys = torch.cat((original[0, window, 0], compressed[0, selected, 0])).float()
        scores = query[0, row].float() @ keys.T
        if rope:
            query_rope, original_rope, compressed_rope = rope
            ropes = torch.cat((original_rope[0, window, 0], compressed_rope[0, selected, 0])).float()
            scores = scores + query_rope[0, row].float() @ ropes.T
        scores = scores * scale
        probabilities = scores.softmax(-1)
        outputs.append((probabilities @ keys).to(query.dtype))
        stats.append(scores.logsumexp(-1))
        norms.append(probabilities[:, 128:].mean(0))
    norm = torch.zeros_like(indices, dtype=torch.float32)
    norm[0, :, 0] = torch.stack(norms)
    return torch.stack(outputs)[None], torch.stack(stats)[None, None], norm


def _ratio1_cpu_gradients(inputs, rope, indices, dy, samples, scale):
    leaves = [tensor.float().requires_grad_() for tensor in (*inputs, *rope)]
    query, original, compressed = leaves[:3]
    query_rope, original_rope, compressed_rope = (*leaves[3:], None, None, None)[:3]
    outputs, norms = [], []
    rows = query.shape[1]
    for row in samples:
        stop = original.shape[1] - rows + row + 1
        window = slice(stop - 128, stop)
        selected = indices[row]
        keys = torch.cat((original[0, window, 0], compressed[0, selected, 0]))
        scores = query[0, row] @ keys.T
        if rope:
            ropes = torch.cat((original_rope[0, window, 0], compressed_rope[0, selected, 0]))
            scores = scores + query_rope[0, row] @ ropes.T
        scores = scores * scale
        probabilities = scores.softmax(-1)
        outputs.append(probabilities @ keys)
        norms.append(probabilities[:, 128:].mean(0))
    saved = torch.stack(outputs)
    saved.backward(dy[0, list(samples)].float())
    gradients = [leaf.grad.to(inputs[0].dtype) for leaf in leaves]
    norm = torch.zeros((1, rows, 1, indices.shape[1]), dtype=torch.float32)
    for index, row in enumerate(samples):
        norm[0, row, 0] = norms[index]
    empty = norm.new_empty(0)
    return (*gradients[:3], empty, empty, norm, *gradients[3:])


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("use_rope", [False, True], ids=["no_rope", "three_way_rope"])
def test_smlag_uncompressed_dual_bank_matches_independent_autograd(use_rope):
    generator = torch.Generator().manual_seed(91)
    rows, original_rows, compressed_rows = 129, 256, 2177
    query = _sample((1, rows, 64, 512), generator)
    original = _sample((1, original_rows, 1, 512), generator)
    compressed = _sample((1, compressed_rows, 1, 512), generator)
    rope = ()
    if use_rope:
        rope = tuple(_sample((*tensor.shape[:-1], 64), generator)
                     for tensor in (query, original, compressed))
    indices = torch.arange(2048).flip([0]).repeat(rows, 1)
    indices[:, -1] = indices[:, 0]
    samples = (0, 1, 127, 128)
    dy = torch.zeros_like(query)
    dy[0, list(samples)] = _sample((len(samples), 64, 512), generator)
    scale = (576 if use_rope else 512) ** -0.5

    inputs = (query, original, compressed)
    device_inputs = tuple(tensor.npu() for tensor in inputs)
    device_rope = tuple(tensor.npu() for tensor in rope)
    device_indices = indices.int().view(1, rows, 1, 2048).npu()
    out, lse, forward_norms = _ratio1_forward_reference(
        *device_inputs, device_rope, device_indices, scale,
    )
    actual = smlag_a5dt.run_smlag(
        *device_inputs[:1], dy.npu(), out, lse, *device_inputs[1:], device_indices,
        scale, *device_rope, cmp_ratio=1,
    )
    expected = _ratio1_cpu_gradients(inputs, rope, indices, dy, samples, scale)
    expected = (*expected[:5], forward_norms.cpu(), *expected[6:])
    atol, rtol = (0.002, 0.012) if use_rope else (0.006, 0.012)
    _assert_gradients(actual, expected, atol=atol, rtol=rtol)
