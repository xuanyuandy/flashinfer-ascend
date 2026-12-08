"""Sorted-prefix CPU oracle, with duplicate destinations spanning multiple AIVs."""


def golden(x, y, ids, order, scale, k):
    rows = order[:k].long()
    updates = x[rows].double()
    if scale is not None:
        updates *= scale[rows, None].double()
    return y.double().index_add_(0, ids[rows].long(), updates).to(y.dtype)


def sample(torch, torch_npu, *, dtype="float16", n=193, h=33, scaled=True, high=False, k=None):
    rng = torch.Generator().manual_seed(1049)
    dt = getattr(torch, dtype)
    # Dyadic values make intermediate sums exactly representable in both modes.
    x = torch.randint(-2, 3, (n, h), generator=rng).to(dt) / 4
    y = torch.randint(1, 5, (8, h), generator=rng).to(dt)
    ids = torch.randint(7, (n,), generator=rng, dtype=torch.int32)
    order = ids.argsort(stable=True).int()
    s = torch.randint(-2, 3, (n,), generator=rng).to(dt) if scaled else None
    count = torch.tensor([k], dtype=torch.int32) if k is not None else None
    expected = golden(x, y, ids, order, s, n if k is None else k)
    inputs = tuple(None if t is None else torch_npu.npu_format_cast(t.npu(), 2)
                   for t in (x, y, ids, order, s, count))
    return inputs, dict(use_high_precision=high), expected


# The public Python wrapper returns the destination of the void Torch mutation.
MUTATED_RETURN_INDEX = 1


def verify_mutation(torch, args, expected):
    actual = args[1].cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    return [(actual.float() - expected.float()).abs().max().item()]


CASE_PARAMETERS = tuple(dict(dtype=d, scaled=s, high=p, k=k)
                        for d in ("float16", "bfloat16") for s in (False, True)
                        for p in (False, True) for k in (None, 0, 57, 193))
TOLERANCES = ((0, 0),)
