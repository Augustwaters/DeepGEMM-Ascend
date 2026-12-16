// Host-only replay of the production scheduler. Keep checks active in release builds.
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

#include <deep_gemm/scheduler/mega_moe.hpp>

using namespace deep_gemm;
using namespace deep_gemm::mega_moe::sched;
using mega_moe::layout::Workspace;
using Task = std::pair<BlockPhase, uint32_t>;

template <const Workspace& ws, bool low_latency = false>
static std::vector<Task> replay(uint32_t tokens, uint32_t blocks, uint32_t core) {
    LinearTaskState state{};
    BlockPhase phase;
    std::vector<Task> tasks;
    if constexpr (ws.config.num_shared_experts == 0) {
        const auto pending = take_linear_task<ws, low_latency>(tokens, blocks, state, core, phase, false);
        assert(pending == ~0u && phase == BlockPhase::kNone);
        assert(state.task_base[0] == 0 && state.task_base[1] == 0);
    }
    while (true) {
        const auto idx = take_linear_task<ws, low_latency>(tokens, blocks, state, core, phase);
        if (phase == BlockPhase::kDone) {
            assert(idx == ~0u);
            return tasks;
        }
        tasks.emplace_back(phase, idx);
    }
}

// Oracle in M-blocks for the 32/24 N-block geometry. Check both the task
// coordinates and the number of Linear1 blocks issued before every Linear2.
static void check_order(const std::vector<Task>& tasks, uint32_t blocks, uint32_t core, bool mix) {
    const uint32_t local = core % 16, domain = core / 16;
    uint32_t m = 0, wave = 0;
    for (auto [phase, idx] : tasks) {
        if (phase == BlockPhase::kLinear1) {
            assert(idx == m * 32 + core);
            ++m;
        } else {
            assert(phase == BlockPhase::kLinear2);
            const uint32_t slot = wave * 16 + local;
            assert(slot < blocks * 12);
            assert(idx == (slot / 12) * 24 + domain * 12 + slot % 12);
            const uint32_t required = ((wave + 1) * 16 + 11) / 12;
            const uint32_t lead = mix && wave > 0 && local >= 12 ? 2 : 1;
            assert(m == std::min(blocks, required + lead));
            ++wave;
        }
    }
    assert(m == blocks && wave * 16 + local >= blocks * 12);
}

template <uint32_t ep, uint32_t local_experts, uint32_t topk = 16, uint32_t capacity = 4096, bool fp4 = true>
static void check_ep() {
    static constexpr Workspace base{{ep, ep * local_experts, 0, capacity, topk, 6144, 4096, fp4}};
    static constexpr Workspace mix{{ep, ep * local_experts, 0, capacity, topk, 6144, 4096, fp4, true}};
    static_assert(base.num_aligned_bytes == mix.num_aligned_bytes);
    static_assert(uint64_t{ep} * capacity * topk < mega_moe::layout::kCountArrivalBit);
    // Received work can be skewed independently of the source token count.
    for (uint32_t blocks : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 47u, 48u, 49u, 70u, 97u, 129u}) {
        for (uint32_t core = 0; core < kNumAICores; ++core) {
            check_order(replay<base>(1024, blocks, core), blocks, core, false);
            const auto tasks = replay<mix>(1024, blocks, core);
            check_order(tasks, blocks, core, true);
            assert(tasks == replay<mix>(capacity, blocks, core));
            if constexpr (ep > 1)
                assert(tasks == replay<mix>(0, blocks, core));
        }
    }
}

template <bool low_latency, bool fp4, uint32_t shared, uint32_t hidden, uint32_t intermediate>
static void check_fallback() {
    static constexpr Workspace base{{8, 56, shared, 1024, 16, hidden, intermediate, fp4}};
    static constexpr Workspace mix{{8, 56, shared, 1024, 16, hidden, intermediate, fp4, true}};
    for (uint32_t core = 0; core < kNumAICores; ++core) {
        const auto expected = replay<base, low_latency>(1024, 70, core);
        assert((expected == replay<mix, low_latency>(1024, 70, core)));
    }
}

// Instantiate each rank count accepted by get_workspace. Keep enough experts
// for TopK 16 without exceeding the global expert limit.
template <uint32_t... I>
static void check_all_ep(std::integer_sequence<uint32_t, I...>) {
    (check_ep<I + 1, std::min(16u, mega_moe::layout::kNumMaxExperts / (I + 1))>(), ...);
}

int main() {
    check_all_ep(std::make_integer_sequence<uint32_t, mega_moe::layout::kNumMaxRanks - 1>{});
    check_ep<2, 8, 2, 16384>();
    check_ep<8, 7, 16, 1024>();
    check_ep<8, 7, 16, 16384>();
    check_ep<128, 7>();
    check_fallback<true, true, 0, 6144, 4096>();
    check_ep<8, 7, 16, 1, false>();
    check_ep<8, 7, 16, 1024, false>();
    check_ep<8, 7, 16, 16384, false>();
    check_ep<128, 7, 16, 1024, false>();
    check_fallback<true, false, 0, 6144, 4096>();
    check_fallback<false, false, 1, 6144, 4096>();
    check_fallback<false, false, 0, 4096, 4096>();
    check_fallback<false, true, 1, 6144, 4096>();
    check_fallback<false, true, 0, 4096, 4096>();
    check_fallback<false, true, 0, 6144, 2048>();
    std::puts("MegaMoE scheduler replay passed");
}
