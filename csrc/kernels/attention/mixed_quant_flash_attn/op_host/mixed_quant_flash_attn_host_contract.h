#ifndef FLASHINFER_MIXED_QUANT_FLASH_ATTN_HOST_CONTRACT_H
#define FLASHINFER_MIXED_QUANT_FLASH_ATTN_HOST_CONTRACT_H

namespace mixed_quant_flash_attn_host {
constexpr int kE8M0WireType = 37;
enum Input { Q, K, V, KScale, VScale, PageTable, CuQ, UsedKv, UsedQ, AttnMask, Metadata };
enum Attribute { SoftmaxScale, MaskMode, MaxQ, MaxKv, Layout, ReturnLse };
} // namespace mixed_quant_flash_attn_host

#endif
