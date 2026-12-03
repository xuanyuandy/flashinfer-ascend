#include <algorithm>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_tensor.h"
#include "../../mixed_quant_flash_attn/op_kernel/arch35/mixed_quant_flash_attn_tiling_data.h"
#include "../../common/op_kernel/load_balance/section_stream_k/section_stream_k.h"

namespace aicpu {
namespace {
bool ReadAttr(CpuKernelContext& ctx, const char* name, int32_t& value)
{
    const auto* attr = ctx.GetAttr(name);
    if (attr == nullptr || attr->GetInt() < INT32_MIN || attr->GetInt() > INT32_MAX) {
        return false;
    }
    value = static_cast<int32_t>(attr->GetInt());
    return true;
}

const int32_t* AsInt32(Tensor* tensor)
{
    return tensor == nullptr ? nullptr : static_cast<const int32_t*>(tensor->GetData());
}
}

class FiMixedQuantFlashAttnMetadataKernel final : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext& ctx) override
    {
        auto* output = ctx.Output(0);
        auto* schedule = output == nullptr ? nullptr : static_cast<int32_t*>(output->GetData());
        if (schedule == nullptr) {
            return 1;
        }
        schedule[mixed_quant_flash_attn::Sections] = 0;
        using load_balance::KernelSplitMode;
        int32_t batch, heads, kvHeads, mask, maxQ, maxKv, capacity, hasUsedQ, cube, vector, bnSplitMode, dim, kvLayout;
        if (!ReadAttr(ctx, "batch_size", batch) || !ReadAttr(ctx, "num_heads_q", heads) ||
            !ReadAttr(ctx, "num_heads_kv", kvHeads) ||
            !ReadAttr(ctx, "mask_mode", mask) || !ReadAttr(ctx, "max_seqlen_q", maxQ) ||
            !ReadAttr(ctx, "max_seqlen_kv", maxKv) || !ReadAttr(ctx, "capacity", capacity) ||
            !ReadAttr(ctx, "has_used_q", hasUsedQ) || !ReadAttr(ctx, "cube_cores", cube) ||
            !ReadAttr(ctx, "vector_cores", vector) || !ReadAttr(ctx, "bn_split_mode", bnSplitMode) ||
            !ReadAttr(ctx, "head_dim", dim) || !mixed_quant_flash_attn::SupportedHeadDim(dim) ||
            !ReadAttr(ctx, "kv_layout", kvLayout) || kvLayout < 0 ||
            kvLayout >= static_cast<int32_t>(mixed_quant_flash_attn::KvLayout::Invalid) ||
            (bnSplitMode != static_cast<int32_t>(KernelSplitMode::BN2_S1G_S2) &&
             bnSplitMode != static_cast<int32_t>(KernelSplitMode::BN1_S1_S2)) || cube < 1 || vector != 2 * cube ||
            batch < 1 || kvHeads < 1 || heads < 1 || heads % kvHeads != 0 ||
            capacity != mixed_quant_flash_attn::ScheduleCapacity(batch, heads)) {
            return 1;
        }
        const auto splitMode = static_cast<KernelSplitMode>(bnSplitMode);
        const bool mergeHeads = splitMode == KernelSplitMode::BN2_S1G_S2;
        const auto* cuQ = AsInt32(ctx.Input(0));
        const auto* usedKv = AsInt32(ctx.Input(1));
        const auto* usedQ = hasUsedQ ? AsInt32(ctx.Input(2)) : nullptr;
        if (cuQ == nullptr || usedKv == nullptr || (hasUsedQ && usedQ == nullptr) ||
            cuQ[0] != 0 || cuQ[batch] < 1) {
            return 1;
        }

        load_balance::BaseInfo base;
        base.batchSize = batch;
        base.queryHeadNum = heads;
        base.kvHeadNum = kvHeads;
        base.headDimQk = dim;
        base.headDimV = dim;
        base.attenMaskFlag = mask != 0;
        base.sparseMode = mask;
        base.layoutQuery = load_balance::Layout::TND;
        constexpr load_balance::Layout kvLayouts[] = {
            load_balance::Layout::PA_BNBD, load_balance::Layout::PA_BBND, load_balance::Layout::PA_NZ};
        base.layoutKv = kvLayouts[kvLayout];
        base.queryType = load_balance::DataType::BF16;
        base.kvType = load_balance::DataType::FP4_E2M1;
        base.actualQuerySeqSize.reserve(batch);
        base.actualKvSeqSize.reserve(batch);
        bool needInit = false;
        for (int32_t b = 0; b < batch; ++b) {
            if (cuQ[b + 1] < cuQ[b]) {
                return 1;
            }
            const int32_t span = cuQ[b + 1] - cuQ[b];
            const int32_t q = usedQ == nullptr ? span : usedQ[b];
            const int32_t kv = usedKv[b];
            if (q < 0 || q > span || kv < 0 || (maxQ != -1 && q > maxQ) || (maxKv != -1 && kv > maxKv) ||
                (mergeHeads && q > INT32_MAX / (heads / kvHeads))) {
                return 1;
            }
            base.actualQuerySeqSize.push_back(q);
            base.actualKvSeqSize.push_back(kv);
            base.querySeqSize = std::max(base.querySeqSize, static_cast<uint32_t>(q));
            base.kvSeqSize = std::max(base.kvSeqSize, static_cast<uint32_t>(kv));
            needInit |= q == 0 || q < span || kv == 0 || (mask == 3 && q > kv);
        }

        load_balance::DeviceInfo device;
        device.aicCoreMaxNum = cube;
        device.aivCoreMaxNum = vector;
        device.aicCoreMinNum = cube;
        device.aivCoreMinNum = vector;
        load_balance::SectionStreamKParam param;
        const auto configIndex = mixed_quant_flash_attn::SelectKernelConfig(dim, maxQ);
        const auto& config = mixed_quant_flash_attn::ConfigValue[configIndex];
        param.mBaseSize = config.s1;
        param.s2BaseSize = config.s2;
        param.fdOn = mixed_quant_flash_attn::EnableFlashDecode(maxKv, config.s2);
        param.kernelSplitMode = splitMode;
        param.l2Byte = 96U * 1024U * 1024U;
        param.fdTolerance = 10;
        param.fdLeastBlock = 3;
        load_balance::SectionStreamKResult result;
        if (load_balance::SectionStreamK::Compute(device, base, param, result) != SECTION_STREAM_K_SUCCESS) {
            return 1;
        }
        const int64_t faWords = static_cast<int64_t>(result.sectionNum) * cube * mixed_quant_flash_attn::kRecordWords;
        const int64_t fdWords = static_cast<int64_t>(result.sectionNum) * vector * mixed_quant_flash_attn::kRecordWords;
        const int64_t usedWords = mixed_quant_flash_attn::kRecordWords + faWords + fdWords;
        if (usedWords > capacity) {
            return 1;
        }
        std::fill_n(schedule, usedWords, 0);
        auto* faTable = schedule + mixed_quant_flash_attn::kRecordWords;
        auto* fdTable = faTable + faWords;
        int32_t bn = 0, m = 0, s2 = 0;
        bool hasFd = false;
        for (uint32_t i = 0; i < result.sectionNum; ++i) {
            const auto& fa = result.sectionFaResult[i];
            const auto& fd = result.sectionFdResult[i];
            auto* record = faTable + static_cast<int64_t>(i) * cube * mixed_quant_flash_attn::kRecordWords;
            for (uint32_t core = 0; core < fa.usedCoreNum; ++core, record += mixed_quant_flash_attn::kRecordWords) {
                record[mixed_quant_flash_attn::BnBegin] = bn;
                record[mixed_quant_flash_attn::MBegin] = m;
                record[mixed_quant_flash_attn::S2Begin] = s2;
                record[mixed_quant_flash_attn::BnEnd] = bn = fa.bNEnd[core];
                record[mixed_quant_flash_attn::MEnd] = m = fa.mEnd[core];
                record[mixed_quant_flash_attn::S2End] = s2 = fa.s2End[core];
                record[mixed_quant_flash_attn::FirstPartial] = fa.firstFdDataWorkspaceIdx[core];
            }
            record = fdTable + static_cast<int64_t>(i) * vector * mixed_quant_flash_attn::kRecordWords;
            for (uint32_t core = 0; core < fd.usedVecNum; ++core, record += mixed_quant_flash_attn::kRecordWords) {
                const uint32_t task = fd.taskIdx[core];
                if (fd.workspaceIdx[task] + fd.s2SplitNum[task] > static_cast<uint32_t>(2 * cube)) {
                    return 1;
                }
                record[mixed_quant_flash_attn::FdBn] = fd.bNIdx[task];
                record[mixed_quant_flash_attn::FdM] = fd.mIdx[task];
                record[mixed_quant_flash_attn::FdPartial] = fd.workspaceIdx[task];
                record[mixed_quant_flash_attn::FdSplits] = fd.s2SplitNum[task];
                record[mixed_quant_flash_attn::FdRow] = fd.mStart[core];
                record[mixed_quant_flash_attn::FdRows] = fd.mLen[core];
            }
            hasFd |= fd.usedVecNum != 0;
        }
        schedule[mixed_quant_flash_attn::HasFd] = hasFd;
        schedule[mixed_quant_flash_attn::QueryTileRows] = param.mBaseSize;
        schedule[mixed_quant_flash_attn::KvTile] = param.s2BaseSize;
        schedule[mixed_quant_flash_attn::CubeCores] = cube;
        schedule[mixed_quant_flash_attn::VectorCores] = vector;
        schedule[mixed_quant_flash_attn::IsS1G] = mergeHeads;
        schedule[mixed_quant_flash_attn::NeedInitOutput] = needInit;
        schedule[mixed_quant_flash_attn::Sections] = result.sectionNum;
        return 0;
    }
};

namespace {
constexpr char kKernelType[] = "FiMixedQuantFlashAttnMetadata";
REGISTER_CPU_KERNEL(kKernelType, FiMixedQuantFlashAttnMetadataKernel);
}
}
