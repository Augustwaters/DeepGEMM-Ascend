#pragma once

// Layout-compatible with the CANN MegaMoE timer-a5 test branch:
//   ops-transformer timer-a5: mc2/mega_moe/op_kernel/arch35/utils/mega_moe_timer_def.h
// Keep these constants in sync with ep_test's tools/timer_render/a5_timing.py.
// The CANN definitions are Huawei Technologies Co., Ltd. code under the CANN Open
// Software License Agreement V2.0; this file restates only the on-wire layout.

#include <cstdint>

namespace deep_gemm::mega_moe::mega_moe_timer {

// ============ magic / version ============

constexpr int64_t kMagic = 0x4D4547414D4F4535LL;  // "MEGAMOE5"
// Only explicitly requested diagnostic JIT sources define DG_MOE_TIMER_CAPACITY.
// V1 stays byte compatible with the CANN renderer. V2 includes full-run statistics.
#ifdef DG_MOE_TIMER_CAPACITY
constexpr int64_t kLayoutVersion = 2;
#else
constexpr int64_t kLayoutVersion = 1;
#endif

// ============ fixed slots (single event per lane) ============

enum FixedSlot : uint32_t {
    kSlotKernel = 0,       // raw duration (cycles)
    kSlotEntry = 1,        // raw absolute cycle anchor
    kSlotInit = 2,
    kSlotInputPrep = 3,
    kSlotSendMask = 4,     // reserved
    kSlotReset = 5,        // reserved
    kSlotCountTable = 6,
    kSlotCountWait = 7,    // renderer names it CROSS_RANK_SYNC
    kSlotRelaySend = 8,    // reserved
    kSlotSharedG1 = 9,
    kSlotMoeLoop = 10,
    kSlotSharedG2 = 11,
    kSlotSyncTail = 12,
    kSlotUnpermuteWait = 13,
    kSlotUnpermute = 14,
    kSlotRelay = 15,       // reserved
    kSlotTail = 16,
    kFixedCount = 17,
};

// ============ dynamic slots (per type, per iteration) ============

enum DynType : uint32_t {
    kDynDispatch = 0,
    kDynG1Mmad = 1,
    kDynG1Prologue = 2,
    kDynG1Epilogue = 3,
    kDynG2Mmad = 4,
    kDynG2Prologue = 5,
    kDynCombineTile = 6,
    kDynCombine = 7,
    kDynMoeLoop = 8,
    kDynG1LoopWait = 9,    // W4A4 carrier slot in the CANN renderer
    kDynG2Wait = 10,       // CANN def: DYN_RELAY carrier slot
    kDynG1Wait = 11,
#ifdef DG_MOE_TIMER_DETAIL
    kDynG1L1A = 12,
    kDynG2L1A = 13,
    kDynG1L1B = 14,
    kDynG2L1B = 15,
    kDynRingReuse = 16,
    kDynFixCredit = 17,
    kDynTypeCount = 18,
#else
    kDynTypeCount = 12,
#endif
};

// ============ capacities ============

// V2: 32 header words, 96 lanes, 64 fixed/stat words per lane, 32 meta
// words per lane, 16 footer words. A detail-only summary has one extra
// 16-word header block so each valid tensor length determines one JIT mode.
constexpr uint32_t extended_slots(uint32_t capacity, bool detail) {
    return 32 + (detail ? 16 : 0) + 96 * (64 + 12 * capacity + 32) + 16;
}
#ifdef DG_MOE_TIMER_CAPACITY
constexpr uint32_t kMaxDynamicIter = DG_MOE_TIMER_CAPACITY;
constexpr uint32_t kNCoreCount = 96;
#ifdef DG_MOE_TIMER_DETAIL
static_assert(kMaxDynamicIter == 0);
constexpr uint32_t kHeaderSlots = 48;
#else
constexpr uint32_t kHeaderSlots = 32;
#endif
constexpr uint32_t kMetaCols = 32;
constexpr uint32_t kFooterSlots = 16;
constexpr uint32_t kPerCoreCounters = 64 + 12 * kMaxDynamicIter;
constexpr uint32_t kStatsBase = kFixedCount + 12 * kMaxDynamicIter;
static_assert(kStatsBase + 2 * kDynTypeCount <= kPerCoreCounters);
#else
constexpr uint32_t kMaxDynamicIter = 512;
constexpr uint32_t kNCoreCount = 192;          // table capacity; real lanes = 96
constexpr uint32_t kHeaderSlots = 16;
constexpr uint32_t kFooterSlots = 16;
constexpr uint32_t kMetaCols = 16;

constexpr uint32_t kPerCoreCounters =
    (static_cast<uint32_t>(kFixedCount) + static_cast<uint32_t>(kDynTypeCount) * kMaxDynamicIter + 15u) / 16u * 16u;

#endif

constexpr uint32_t kMetaBaseSlot = kHeaderSlots + kNCoreCount * kPerCoreCounters;
constexpr uint32_t kFooterBaseSlot = kMetaBaseSlot + kNCoreCount * kMetaCols;
constexpr uint32_t kTotalSlots = kFooterBaseSlot + kFooterSlots;
constexpr int64_t kRegionBytes = static_cast<int64_t>(kTotalSlots) * 8;

constexpr uint32_t kCyclesPerUs = 1000;        // Ascend 950 SYS_CNT is 1 GHz

// ============ header fields ============

enum HeaderField : uint32_t {
    kHdrMagic = 0,
    kHdrLayoutVersion,
    kHdrFixedCount,
    kHdrDynCount,
    kHdrMaxDynamicIter,
    kHdrNCoreCount,
    kHdrAicNum,
    kHdrAivNum,
    kHdrEpWorldSize,
    kHdrExpertsPerRank,
    kHdrCyclesPerUs,
    kHdrPipeline,
    kHdrTopoType,
    kHdrDedupMode,
    kHdrTilingKey,
    kHdrGmmModes,
};

// ============ footer fields ============

enum FooterField : uint32_t {
    kFtrMagic = 0,
    kFtrLayoutVersion,
    kFtrRegionBytes,
    kFtrClampedCores,
    kFtrRankId,
    kFtrOverflowCores,
    kFtrExtFlags,
};

constexpr int64_t kFtrExtFlagHasRank = 1LL << 0;

// ============ meta columns ============

constexpr uint32_t kMetaNumOuterWaves = static_cast<uint32_t>(kDynTypeCount);
constexpr uint32_t kMetaRoleFlags = static_cast<uint32_t>(kDynTypeCount) + 1;
constexpr uint32_t kMetaTilingKey = static_cast<uint32_t>(kDynTypeCount) + 2;

// ============ role / pipeline encodings ============

enum CoreRole : uint32_t {
    kRoleAic = 0,
    kRoleAiv0 = 1,
    kRoleAiv1 = 2,
};

enum Pipeline : uint32_t {
    kPipelineMte = 0,
};

}  // namespace deep_gemm::mega_moe::mega_moe_timer
