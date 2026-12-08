"""Validate and optionally benchmark the installed Ascend950 BSND CSA wheel."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch_npu

import flashinfer_smla_csa


ROWS = 16384
TOPK = 2048
WINDOW = 128
SCALE = 1 / 24
CHECK_ROWS = (0, 1, 127, 128, 2047, 2048, 8192, ROWS - 1)


def inputs(batch, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lengths = np.minimum(np.arange(1, ROWS + 1), TOPK).astype(np.int32)
    lengths[2048] = 129
    indices = np.full((ROWS, TOPK), -1, dtype=np.int32)
    for row, count in enumerate(lengths):
        selected = rng.choice(row + 1, count, replace=False, shuffle=True)
        rng.shuffle(selected)
        indices[row, :count] = selected

    def nd(tensor):
        return torch_npu.npu_format_cast(tensor, 2)

    def features(heads, width):
        tensor = torch.empty((batch, ROWS, heads, width), dtype=torch.bfloat16, device=device)
        return nd(tensor.uniform_(-0.5, 0.5))

    q, ori, cmp = (features(heads, 512) for heads in (64, 1, 1))
    qr, kr, cr = (features(heads, 64) for heads in (64, 1, 1))
    ids = nd(torch.from_numpy(indices).to(device).view(1, ROWS, 1, TOPK)
             .expand(batch, -1, -1, -1).contiguous())
    counts = nd(torch.from_numpy(lengths).to(device).view(1, ROWS, 1)
                .expand(batch, -1, -1).contiguous())
    return (q, ori, cmp, ids, counts, qr, kr, cr), lengths


def check(args, lengths, out, lse, host_sinks, want_lse):
    q, ori, cmp, indices, _, qr, kr, cr = args
    batch = q.shape[0]
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert lse.shape == ((batch, 1, ROWS, 64) if want_lse else (0,))
    assert lse.dtype == torch.float32
    assert out.device == lse.device == q.device
    assert torch_npu.get_npu_format(out) == torch_npu.get_npu_format(lse) == 2
    max_error = 0.0
    checked = 0
    for b in sorted({0, batch - 1}):
        for row in CHECK_ROWS:
            start = max(0, row + 1 - WINDOW)
            selected = indices[b, row, 0, :int(lengths[row])].long()
            values = torch.cat((ori[b, start:row + 1, 0], cmp[b, selected, 0])).cpu().float()
            rope = torch.cat((kr[b, start:row + 1, 0], cr[b, selected, 0])).cpu().float()
            score = (q[b, row].cpu().float() @ values.T + qr[b, row].cpu().float() @ rope.T) * SCALE
            if host_sinks is not None:
                score = torch.cat((score, host_sinks[:, None]), dim=-1)
            expected = score.softmax(-1)[:, :values.shape[0]] @ values
            actual = out[b, row].cpu().float()
            torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.02)
            max_error = max(max_error, (actual - expected).abs().max().item())
            if want_lse:
                torch.testing.assert_close(
                    lse[b, 0, row].cpu(), score.logsumexp(-1), atol=0.002, rtol=0.001,
                )
            checked += 1
    return {"checked_rows": checked, "max_abs_error": max_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, choices=range(1, 21), default=1, metavar="1..20")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--sinks", action="store_true")
    parser.add_argument("--lse", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=0, help="Timed calls after the precision check")
    options = parser.parse_args()
    if options.trials < 0 or options.warmup < 0:
        parser.error("--warmup and --trials must be nonnegative")
    if not torch.npu.is_available():
        parser.error("an Ascend950 NPU with torch_npu is required")
    device = torch.device(f"npu:{options.device}")
    torch.npu.set_device(device)
    device_name = torch.npu.get_device_name(options.device)
    if "950" not in device_name:
        parser.error(f"Ascend950 required, found {device_name}")

    with torch.inference_mode():
        args, lengths = inputs(options.batch, device, options.seed)
        host_sinks = torch.linspace(-8, 8, 64) if options.sinks else None
        sinks = None if host_sinks is None else host_sinks.to(device)

        def call():
            return flashinfer_smla_csa.smla_csa(
                *args, softmax_scale=SCALE, sinks=sinks, return_softmax_lse=options.lse,
            )

        out, lse = call()
        torch.npu.synchronize()
        result = check(args, lengths, out, lse, host_sinks, options.lse)
        del out, lse
        result.update(status="passed", layout="BSND", batch=options.batch, sequence=ROWS,
                      device=device_name,
                      implementation=str(Path(flashinfer_smla_csa.__file__).resolve()))
        if options.trials:
            for _ in range(options.warmup):
                call()
                torch.npu.synchronize()
            samples = []
            for _ in range(options.trials):
                start = perf_counter()
                outputs = call()
                torch.npu.synchronize()
                samples.append((perf_counter() - start) * 1e3)
                del outputs
            result.update(p50_ms=median(samples), samples_ms=samples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
