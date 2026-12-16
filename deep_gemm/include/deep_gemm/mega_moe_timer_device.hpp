#pragma once

#include <cstdint>

#include <c_api/asc_simd.h>

#include <deep_gemm/mega_moe_timer_def.hpp>

namespace deep_gemm::mega_moe {

// Device-side writer for the CANN-compatible timer region.  Each lane owns
// [lane * kPerCoreCounters, +kPerCoreCounters) plus one 16-slot meta row.
// The caller allocates the region (torch.zeros int64) and keeps it alive until
// the kernel completes; the host reads it back after synchronizing the stream.
template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_ = nullptr;
    uint32_t lane_ = 0;
    uint32_t role_ = mega_moe_timer::kRoleAic;
    uint32_t rank_ = 0;
    int64_t entry_ = 0;
    int64_t kernel_start_ = 0;
    uint32_t iter_[mega_moe_timer::kDynTypeCount]{};
#ifdef DG_MOE_TIMER_CAPACITY
    int64_t total_[mega_moe_timer::kDynTypeCount]{};
    int64_t peak_[mega_moe_timer::kDynTypeCount]{};
#endif
    bool clamped_ = false;
    bool overflow_ = false;
    bool on_ = false;
    bool cross_rank_marked_ = false;
    bool acc_valid_ = false;
    bool acc_has_seg_ = false;
    int64_t acc_start_rel_ = 0;
    int64_t acc_dur_ = 0;
    int64_t seg_start_ = 0;

    __aicore__ void write_slot(uint32_t slot, int64_t value) {
        // Per-core slots start after the 16-slot header, matching the CANN layout.
        asc_store_dev(data_ + mega_moe_timer::kHeaderSlots + lane_ * mega_moe_timer::kPerCoreCounters + slot, value);
    }

    __aicore__ void write_meta(uint32_t col, int64_t value) {
        asc_store_dev(data_ + mega_moe_timer::kMetaBaseSlot + lane_ * mega_moe_timer::kMetaCols + col, value);
    }

    __aicore__ void write_abs(uint32_t slot, int64_t value) {
        asc_store_dev(data_ + slot, value);
    }

    __aicore__ void write_packed_rel(uint32_t slot, int64_t start_rel, int64_t duration) {
        if (start_rel < 0)
            start_rel = 0;
        if (duration < 0)
            duration = 0;
        constexpr int64_t kMask32 = 0xFFFFFFFFLL;
        if (start_rel > kMask32 || duration > kMask32) {
            clamped_ = true;
            start_rel = start_rel > kMask32 ? kMask32 : start_rel;
            duration = duration > kMask32 ? kMask32 : duration;
        }
        write_slot(slot, (start_rel << 32) | (duration & kMask32));
    }

    __aicore__ void write_packed(uint32_t slot, int64_t start, int64_t end) {
        write_packed_rel(slot, start - entry_, end - start);
    }

    __aicore__ void write_dyn(mega_moe_timer::DynType type, int64_t start_rel, int64_t duration) {
        const uint32_t index = static_cast<uint32_t>(type);
        if (index >= mega_moe_timer::kDynTypeCount)
            return;
#ifdef DG_MOE_TIMER_CAPACITY
        // Keep aggregating even after the trace fills. A zero capacity is summary-only.
        const uint32_t occurrence = iter_[index]++;
        total_[index] += duration;
        if (duration > peak_[index])
            peak_[index] = duration;
        if constexpr (mega_moe_timer::kMaxDynamicIter != 0) {
            if (occurrence >= mega_moe_timer::kMaxDynamicIter) {
                overflow_ = true;
                return;
            }
            write_packed_rel(mega_moe_timer::kFixedCount + index * mega_moe_timer::kMaxDynamicIter + occurrence,
                             start_rel, duration);
        }
#else
        if (iter_[index] >= mega_moe_timer::kMaxDynamicIter) {
            overflow_ = true;
            return;
        }
        write_packed_rel(mega_moe_timer::kFixedCount + index * mega_moe_timer::kMaxDynamicIter + iter_[index],
                         start_rel, duration);
        ++iter_[index];
#endif
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane) : data_(data), lane_(lane) {}

    __aicore__ void init(uint32_t role, uint32_t aic, uint32_t aiv, uint32_t ep, uint32_t epr, uint32_t rank) {
        on_ = data_ != nullptr && lane_ < mega_moe_timer::kNCoreCount;
        if (!on_)
            return;
        role_ = role;
        rank_ = rank;
        entry_ = asc_get_system_cycle();

        if (lane_ == 0) {
            using namespace mega_moe_timer;
            write_abs(kHdrMagic, kMagic);
            write_abs(kHdrLayoutVersion, kLayoutVersion);
            write_abs(kHdrFixedCount, static_cast<int64_t>(kFixedCount));
            write_abs(kHdrDynCount, static_cast<int64_t>(kDynTypeCount));
            write_abs(kHdrMaxDynamicIter, static_cast<int64_t>(kMaxDynamicIter));
            write_abs(kHdrNCoreCount, static_cast<int64_t>(kNCoreCount));
            write_abs(kHdrAicNum, static_cast<int64_t>(aic));
            write_abs(kHdrAivNum, static_cast<int64_t>(aiv));
            write_abs(kHdrEpWorldSize, static_cast<int64_t>(ep));
            write_abs(kHdrExpertsPerRank, static_cast<int64_t>(epr));
            write_abs(kHdrCyclesPerUs, static_cast<int64_t>(kCyclesPerUs));
            write_abs(kHdrPipeline, static_cast<int64_t>(kPipelineMte));
            write_abs(kHdrTopoType, int64_t{0});
            write_abs(kHdrDedupMode, int64_t{0});
            write_abs(kHdrTilingKey, int64_t{0});
            write_abs(kHdrGmmModes, int64_t{0});
        }

        // The caller may reuse the tensor; clear this lane's fixed slots and meta row.
        for (uint32_t slot = 0; slot < mega_moe_timer::kFixedCount; ++slot)
            write_slot(slot, 0);
        for (uint32_t col = 0; col < mega_moe_timer::kMetaCols; ++col)
            write_meta(col, 0);
        write_slot(mega_moe_timer::kSlotEntry, entry_);
    }

    __aicore__ void kernel_start() {
        if (on_)
            kernel_start_ = asc_get_system_cycle();
    }

    __aicore__ void kernel_end() {
        if (on_)
            write_slot(mega_moe_timer::kSlotKernel, asc_get_system_cycle() - kernel_start_);
    }

    __aicore__ int64_t now() const {
        return on_ ? asc_get_system_cycle() : int64_t{0};
    }

    __aicore__ void mark_fixed(mega_moe_timer::FixedSlot slot, int64_t start) {
        if (!on_ || start == 0)
            return;
        const uint32_t index = static_cast<uint32_t>(slot);
        if (index >= mega_moe_timer::kFixedCount || index == mega_moe_timer::kSlotKernel ||
            index == mega_moe_timer::kSlotEntry)
            return;
        write_packed(index, start, asc_get_system_cycle());
    }

    __aicore__ void mark_dyn(mega_moe_timer::DynType type, int64_t start) {
        if (!on_ || start == 0)
            return;
        write_dyn(type, start - entry_, asc_get_system_cycle() - start);
    }

    // First cross-rank/count readiness wait of this lane; slot 7 is written once.
    __aicore__ void mark_cross_rank(int64_t start) {
        if (!on_ || cross_rank_marked_ || start == 0)
            return;
        cross_rank_marked_ = true;
        mark_fixed(mega_moe_timer::kSlotCountWait, start);
    }

    // CANN Stage/Seg semantics: accumulate only pure compute segments, leaving waits as gaps.
    __aicore__ void stage_begin() {
        if (!on_)
            return;
        acc_valid_ = true;
        acc_has_seg_ = false;
        acc_start_rel_ = 0;
        acc_dur_ = 0;
    }

    __aicore__ void seg_begin() {
        if (!on_ || !acc_valid_)
            return;
        seg_start_ = asc_get_system_cycle();
    }

    __aicore__ void seg_end() {
        if (!on_ || !acc_valid_)
            return;
        const int64_t now = asc_get_system_cycle();
        int64_t duration = now - seg_start_;
        if (duration < 0)
            duration = 0;
        if (!acc_has_seg_) {
            acc_start_rel_ = seg_start_ - entry_;
            if (acc_start_rel_ < 0)
                acc_start_rel_ = 0;
            acc_has_seg_ = true;
        }
        acc_dur_ += duration;
    }

    __aicore__ void mark_stage(mega_moe_timer::DynType type) {
        if (!on_ || !acc_valid_)
            return;
        acc_valid_ = false;
        if (!acc_has_seg_)
            return;
        write_dyn(type, acc_start_rel_, acc_dur_);
    }

    __aicore__ void flush() {
        if (!on_)
            return;
        for (uint32_t type = 0; type < mega_moe_timer::kDynTypeCount; ++type)
            write_meta(type, static_cast<int64_t>(iter_[type]));
#ifdef DG_MOE_TIMER_CAPACITY
        for (uint32_t type = 0; type < mega_moe_timer::kDynTypeCount; ++type) {
            write_slot(mega_moe_timer::kStatsBase + 2 * type, total_[type]);
            write_slot(mega_moe_timer::kStatsBase + 2 * type + 1, peak_[type]);
        }
#endif
        write_meta(mega_moe_timer::kMetaNumOuterWaves, int64_t{0});
        const int64_t flags = static_cast<int64_t>(role_) | (clamped_ ? int64_t{1} << 8 : 0) |
                              (overflow_ ? int64_t{1} << 9 : 0);
        write_meta(mega_moe_timer::kMetaRoleFlags, flags);
        write_meta(mega_moe_timer::kMetaTilingKey, int64_t{0});

        if (lane_ == 0) {
            using namespace mega_moe_timer;
            write_abs(kFooterBaseSlot + kFtrMagic, kMagic);
            write_abs(kFooterBaseSlot + kFtrLayoutVersion, kLayoutVersion);
            write_abs(kFooterBaseSlot + kFtrRegionBytes, kRegionBytes);
            write_abs(kFooterBaseSlot + kFtrClampedCores, clamped_ ? int64_t{1} : int64_t{0});
            write_abs(kFooterBaseSlot + kFtrRankId, static_cast<int64_t>(rank_));
            write_abs(kFooterBaseSlot + kFtrOverflowCores, overflow_ ? int64_t{1} : int64_t{0});
            write_abs(kFooterBaseSlot + kFtrExtFlags, kFtrExtFlagHasRank);
        }
    }
};

template <>
class PipelineTimer<false> {
public:
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t) {}
    __aicore__ void init(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
    __aicore__ void kernel_start() {}
    __aicore__ void kernel_end() {}
    __aicore__ int64_t now() const { return int64_t{0}; }
    __aicore__ void mark_fixed(mega_moe_timer::FixedSlot, int64_t) {}
    __aicore__ void mark_dyn(mega_moe_timer::DynType, int64_t) {}
    __aicore__ void mark_cross_rank(int64_t) {}
    __aicore__ void stage_begin() {}
    __aicore__ void seg_begin() {}
    __aicore__ void seg_end() {}
    __aicore__ void mark_stage(mega_moe_timer::DynType) {}
    __aicore__ void flush() {}
};

}  // namespace deep_gemm::mega_moe
