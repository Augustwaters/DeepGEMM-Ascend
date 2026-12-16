#pragma once

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer_def.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    // Optional CANN-layout-compatible timer region; nullptr selects the no-timer specialization.
    int64_t* timer = nullptr;
    int timer_capacity = -1;  // -1 selects the original CANN-compatible layout
    bool timer_detail = false;
    // Debug mode 2 only: BF16 [rows, 2 * intermediate_hidden] Linear1 output before SwiGLU
    const torch::Tensor* debug_l1_output = nullptr;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }

    // Staged-verification switches compile into separate specializations; mode 0 is the production kernel
    const int debug_mode = runtime->get_mega_moe_debug_mode();
    const bool debug_stop_after_dispatch = debug_mode == 1, debug_dump_gmm1 = debug_mode == 2;
    void* debug_l1_ptr = nullptr;
    uint32_t debug_l1_num_rows = 0;
    if (debug_dump_gmm1) {
        DJ_HOST_ASSERT(args.debug_l1_output != nullptr and args.debug_l1_output->dim() == 2 and
                       args.debug_l1_output->is_contiguous());
        debug_l1_ptr = args.debug_l1_output->data_ptr();
        debug_l1_num_rows = static_cast<uint32_t>(args.debug_l1_output->size(0));
    }

    // Compile distinct schedules for both timed and untimed runs. Leave debug probes unchanged.
    const bool use_mix = debug_mode == 0 and config.supports_mix(is_low_latency) and
                         deep_jit::get_env<bool>("DG_MEGA_MOE_MIX");
    // kIsFp4Act comes from the registered layout: it selects native FP4 x FP4 for routed Linear1
    auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr,
        config.is_fp4_act, debug_stop_after_dispatch, debug_dump_gmm1, args.timer != nullptr, use_mix);
    if (args.timer != nullptr and args.timer_capacity >= 0) {
        // Part of the JIT cache key. Preserve the exact original source when disabled.
        code.insert(0, std::format("#define DG_MOE_TIMER_CAPACITY {}\n", args.timer_capacity));
        if (args.timer_detail)
            code.insert(0, "#define DG_MOE_TIMER_DETAIL 1\n");
    }
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, debug_l1_ptr, debug_l1_num_rows, args.timer);
}

} // namespace deep_gemm
