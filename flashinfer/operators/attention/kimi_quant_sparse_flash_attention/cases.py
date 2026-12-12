"""Independent FP64 mathematical oracle for the encoded Kimi records."""
def golden(query, record_rows, scale=576 ** -0.5):
    import torch
    t, h, _ = query.shape
    output = torch.zeros((t, h, 512), dtype=torch.bfloat16)
    maximum = torch.full((1, t, h), -2e38, dtype=torch.float32)
    total = torch.ones((1, t, h), dtype=torch.float32)
    for row, records in enumerate(record_rows):
        if not len(records):
            continue
        codes = records[:, :512].contiguous().view(torch.float8_e4m3fn).double()
        scales = records[:, 640:].contiguous().view(torch.float32).double()
        values = (codes.reshape(-1, 4, 128) * scales[:, :, None]).reshape(-1, 512)
        rope = records[:, 512:640].contiguous().view(torch.bfloat16).double()
        logits = query[row].double() @ torch.cat((values, rope), dim=1).T * scale
        peak = logits.amax(-1)
        exp = (logits - peak[:, None]).exp()
        sums = exp.sum(-1)
        output[row] = (exp @ values / sums[:, None]).bfloat16()
        maximum[0, row] = peak.float()
        total[0, row] = sums.float()
    return output, maximum, total
