#ifndef FI_ACLNN_MIXED_QUANT_FLASH_MLA_METADATA_H
#define FI_ACLNN_MIXED_QUANT_FLASH_MLA_METADATA_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFiMixedQuantFlashMlaMetadataGetWorkspaceSize(
    const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional, const aclTensor* sequsedQOptional,
    int64_t numHeadsQ, int64_t numHeadsKv, int64_t quantMode, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
    int64_t headDimQk, int64_t headDimV, int64_t maskMode, const char* layoutQ, const aclTensor* metadata,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnFiMixedQuantFlashMlaMetadata(void* workspace, uint64_t workspaceSize,
                                         aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif