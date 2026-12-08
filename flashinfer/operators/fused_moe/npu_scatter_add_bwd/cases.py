"""Independent CPU gather and dot-product reference for both gradients."""


def golden(y_grad, x, s, indices):
    selected = y_grad[indices.long()].double()
    return (selected * s.double()[:, None]).to(x.dtype), (selected * x.double()).sum(1).to(s.dtype)


def sample(torch, torch_npu, *, dtype="float16", n=73, h=33):
    rng = torch.Generator().manual_seed(679)
    dt = getattr(torch, dtype)
    y_grad, x, s = (torch.randint(-3, 4, shape, generator=rng).to(dt) / 4
                    for shape in ((5, h), (n, h), (n,)))
    indices = torch.randint(5, (n,), generator=rng, dtype=torch.int32)
    args = (y_grad, x, s, indices)
    return tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in args), {}, golden(*args)


CASE_PARAMETERS = tuple(dict(dtype=d, h=h) for d in ("float16", "bfloat16") for h in (1, 33, 512, 6144))
TOLERANCES = ((0, 0), (0, 0))
