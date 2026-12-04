"""Analytical CPU oracle for the MLA AICPU schedule on Ascend950.

The oracle covers the determinate single-block family: batch=1 with one M block
and one S2 block, so SectionStreamK must emit exactly one section served by core
0 over the whole iteration space, with no FlashDecode reduction. Shapes outside
that family need the full load-balancer reference and are intentionally excluded.
"""

from itertools import accumulate

METADATA_STRIDE = 16
HEAD_METADATA_SIZE = 16
MAX_ASCEND950_CORES = 108
METADATA_ALIGNMENT = 4096


def _bases(aic, aiv):
    """Mirror the kernel's fixed MLA C4A16 split: SOuter=32*cvRatio, SInner=128."""
    return 32 * (aiv // aic), 128


def golden(torch, *, heads, kv_lengths, q_lengths, mask_mode, aic, aiv):
    m_base, s2_base = _bases(aic, aiv)
    batch = len(kv_lengths)
    used = q_lengths
    m_blocks = [(used[b] * heads + m_base - 1) // m_base for b in range(batch)]
    s2_blocks = [(kv_lengths[b] + s2_base - 1) // s2_base for b in range(batch)]
    if batch != 1 or m_blocks[0] * s2_blocks[0] != 1:
        raise ValueError("the analytical oracle only covers the single-block family")

    elements = HEAD_METADATA_SIZE + batch * MAX_ASCEND950_CORES * METADATA_STRIDE
    capacity = (elements + METADATA_ALIGNMENT - 1) // METADATA_ALIGNMENT * METADATA_ALIGNMENT
    metadata = torch.zeros((2, capacity), dtype=torch.int32)
    header = metadata[0]
    header[0] = 1                                    # sectionNum
    header[1] = 0                                    # isFD: no FlashDecode reduction
    header[2] = m_base
    header[3] = s2_base
    header[4] = aic
    header[5] = aiv
    header[15] = 0                                   # needInitOutput
    core0 = header[METADATA_STRIDE:METADATA_STRIDE + 7]
    # [bnStart, mStart, s2Start, bnEnd, mEnd, s2End, workspaceIdx]: core 0 owns
    # the whole space, bnEnd = B*KV_N = 1 stops the iteration without carry.
    core0[:] = torch.tensor([0, 0, 0, 1, 0, 0, 0], dtype=torch.int32)
    return metadata


def sample(torch, torch_npu, *, heads=16, klen=127, causal=False):
    device = torch.device("npu", torch.npu.current_device())
    props = torch.npu.get_device_properties(device.index)
    q_lengths, kv_lengths = (1,), (klen,)
    expected = golden(
        torch, heads=heads, kv_lengths=kv_lengths, q_lengths=q_lengths,
        mask_mode=3 if causal else 0,
        aic=props.cube_core_num, aiv=props.vector_core_num,
    )
    args = (
        torch.tensor(kv_lengths, dtype=torch.int32, device=device),
        heads,
        torch.tensor((0, *accumulate(q_lengths)), dtype=torch.int32, device=device),
    )
    options = dict(quant_mode=2, max_seqlen_q=1, max_seqlen_kv=klen,
                   mask_mode=3 if causal else 0)
    return args, options, expected


def comparison_mask(_output_index, reference):
    import torch

    sections = int(reference[0, 0])
    aic, aiv = reference[0, 4:6].tolist()
    initialized = HEAD_METADATA_SIZE * (1 + sections * (aic + aiv))
    assert sections > 0 and aic > 0 and aiv > 0 and initialized <= reference.shape[1]
    mask = torch.zeros_like(reference, dtype=torch.bool)
    mask[0, :initialized] = True
    return mask


CASE_PARAMETERS = (
    dict(),
    dict(heads=64, klen=128),
    dict(heads=16, klen=1, causal=True),
    dict(heads=64, klen=127, causal=True),
)
TOLERANCES = ((0, 0),)