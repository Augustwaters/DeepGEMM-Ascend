#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../backends/hccl.hpp"
#include "../jit/jit.hpp"
#include "../jit_kernels/mega_moe.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

// is_fp4_act selects the A4W4 layout: routed dispatch activations (Linear1 A) are packed FP4.
// Shared experts stay FP8 x FP8 under both layouts; under A4W4 their Linear1 reads `shared_l1_acts`.
static layout::Workspace get_workspace(uint32_t num_ranks, uint32_t num_experts,
                                       uint32_t num_max_tokens_per_rank, uint32_t num_topk,
                                       uint32_t hidden, uint32_t intermediate_hidden, uint32_t num_shared_experts,
                                       bool is_fp4_act = false) {
    DJ_HOST_ASSERT(num_ranks > 0 and num_ranks < 256);
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_experts <= layout::kNumMaxExperts and num_experts / num_ranks <= layout::kNumMaxLocalExperts);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32);
    DJ_HOST_ASSERT(num_shared_experts <= 2);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 512 and
                   intermediate_hidden % layout::BLOCK_N == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk <
                   layout::kCountArrivalBit);
    return layout::Workspace{{num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank,
                              num_topk, hidden, intermediate_hidden, is_fp4_act}};
}

// The root Tensor owns the HCCL lease and peer offsets; data views borrow its memory
struct SymmBuffer {
    torch::Tensor buffer;
    torch::Tensor buffer_offsets;
    std::vector<int64_t> buffer_ptrs;

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        auto allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes);
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64)).sub_(buffer_ptrs[rank_idx]).to(device);
        buffer = torch::from_blob(allocation->buffer, {num_bytes}, [allocation, device, offsets = buffer_offsets](void*) {
            // Wait for device work before the last owner returns the lease to the pool
            const c10::DeviceGuard guard(device);
            DJ_ACL_CHECK(aclrtSynchronizeDevice());
        }, torch::TensorOptions().dtype(torch::kInt8).device(device));
    }

    layout::Workspace get_workspace(layout::Config config) {
        const layout::Workspace workspace{config, num_max_progress_blocks};
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        return workspace;
    }

private:
    uint32_t num_max_progress_blocks = 0;
};

static torch::Tensor slice_buffer(const torch::Tensor& buffer, uint64_t offset,
                                  torch::IntArrayRef shape, torch::ScalarType dtype) {
    const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
    DJ_HOST_ASSERT(offset <= buffer.nbytes() and num_bytes <= buffer.nbytes() - offset);
    return torch::from_blob(static_cast<uint8_t*>(buffer.data_ptr()) + offset, shape, buffer.options().dtype(dtype));
}

static auto get_symm_buffer_size_for_mega_moe(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, const std::string& mma_type,
    const std::string& activation, uint32_t num_shared_experts = 0) {
    // `fp8xfp4`: FP8 activations x FP4 weights. `fp4xfp4` (A4W4): routed Linear1 runs native FP4 x FP4
    // on packed FP4 dispatch activations; Linear2 stays FP8 x FP4.
    DJ_HOST_ASSERT((mma_type == "fp8xfp4" or mma_type == "fp4xfp4") and activation == "swiglu");
    const bool is_fp4_act = mma_type == "fp4xfp4";
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts, is_fp4_act);
    auto slice_input_buffers = [config = workspace.config](SymmBuffer& handle) {
        const auto workspace = handle.get_workspace(config);
        const auto& buffer = handle.buffer;
        DJ_HOST_ASSERT(buffer.dim() == 1 and buffer.scalar_type() == torch::kInt8 and buffer.is_contiguous());
        const int64_t num_tokens = config.num_max_tokens_per_rank;
        const int64_t intermediate_hidden = config.intermediate_hidden;
        const int64_t num_ring_tokens = config.num_ring_rows;
        const int64_t shared_intermediate_hidden = config.shared_intermediate_hidden;
        // Dispatch activations occupy hidden_act_bytes per row: H FP8 elements or H / 2 packed FP4 bytes.
        // SF views are unchanged (one int16 pair per 64 K elements).
        const auto act_dtype = config.is_fp4_act ? torch::kInt8 : torch::kFloat8_e4m3fn;
        const int64_t act_cols = config.hidden_act_bytes;
        auto x = slice_buffer(buffer, workspace.input.acts.data.offset, {num_tokens, act_cols}, act_dtype);
        auto x_sf = slice_buffer(buffer, workspace.input.acts.sf.offset, {num_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto topk_idx = slice_buffer(buffer, workspace.input.topk_idx.offset, {num_tokens, config.num_topk}, torch::kInt64);
        auto topk_weights = slice_buffer(buffer, workspace.input.topk_weights.offset, {num_tokens, config.num_topk}, torch::kFloat32);

        // Shared Linear1 reads an FP8 copy of the tokens under A4W4, and `x` itself otherwise
        const bool has_fp8_shared_l1 = config.is_fp4_act and config.num_shared_experts > 0;
        auto shared_l1_acts = has_fp8_shared_l1 ? slice_buffer(buffer, workspace.shared_l1_acts.data.offset,
            {num_tokens, config.hidden}, torch::kFloat8_e4m3fn) : x;
        auto shared_l1_acts_sf = has_fp8_shared_l1 ? slice_buffer(buffer, workspace.shared_l1_acts.sf.offset,
            {num_tokens, config.num_input_sf_pairs}, torch::kInt16) : x_sf;
        auto shared_l2_acts = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.data.offset,
            {num_tokens, shared_intermediate_hidden}, torch::kFloat8_e4m3fn) : torch::Tensor();
        // Linear2 SFs are physical storage: [M-block, K-pair, M] with fixed BLOCK_M
        auto shared_l2_acts_sf = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.sf.offset,
            {config.num_padded_shared_rows * (shared_intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16) : torch::Tensor();
        auto l1_acts = slice_buffer(buffer, workspace.routed.l1_acts.data.offset, {num_ring_tokens, act_cols}, act_dtype);
        auto l1_acts_sf = slice_buffer(buffer, workspace.routed.l1_acts.sf.offset, {num_ring_tokens, config.num_input_sf_pairs}, torch::kInt16);
        // Linear2 inputs remain FP8 E4M3 under both mma types
        auto l2_acts = slice_buffer(buffer, workspace.routed.l2_acts.data.offset, {num_ring_tokens, intermediate_hidden}, torch::kFloat8_e4m3fn);
        auto l2_acts_sf = slice_buffer(buffer, workspace.routed.l2_acts.sf.offset,
            {num_ring_tokens * (intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16);
        auto expert_recv_count = slice_buffer(buffer, workspace.expert_recv_stats.offset,
            {config.num_ranks, config.num_experts / config.num_ranks}, torch::kInt32);
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, expert_recv_count);
    };
    return std::make_tuple(workspace.num_aligned_bytes, std::function(slice_input_buffers));
}

// Diagnostic view of the registered GM layout: byte offsets and sizes relative to the buffer base, plus the
// derived row/block counts. It lets verification tools read payload regions that SymmBuffer does not expose
// (routed output, source metadata, combine input). Read-only host computation; it never touches a device.
static std::map<std::string, uint64_t> get_mega_moe_layout_offsets(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, const std::string& mma_type,
    const std::string& activation, uint32_t num_shared_experts = 0) {
    DJ_HOST_ASSERT((mma_type == "fp8xfp4" or mma_type == "fp4xfp4") and activation == "swiglu");
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts, mma_type == "fp4xfp4");
    const auto& config = workspace.config;
    const uint64_t num_tokens = config.num_max_tokens_per_rank, num_ring_rows = config.num_ring_rows;
    const uint64_t num_pool_rows = config.num_full_pool_rows;
    const uint64_t num_sf_pairs = config.num_input_sf_pairs, act_bytes = config.hidden_act_bytes;
    std::map<std::string, uint64_t> offsets;
    const auto entry = [&offsets](const char* name, uint64_t offset, uint64_t bytes) {
        offsets[std::string(name) + ".offset"] = offset;
        offsets[std::string(name) + ".bytes"] = bytes;
    };
    entry("input.acts.data", workspace.input.acts.data.offset, num_tokens * act_bytes);
    entry("input.acts.sf", workspace.input.acts.sf.offset, num_tokens * num_sf_pairs * sizeof(int16_t));
    entry("input.topk_idx", workspace.input.topk_idx.offset, num_tokens * config.num_topk * sizeof(int64_t));
    entry("input.topk_weights", workspace.input.topk_weights.offset, num_tokens * config.num_topk * sizeof(float));
    entry("routed.l1_acts.data", workspace.routed.l1_acts.data.offset, num_ring_rows * act_bytes);
    entry("routed.l1_acts.sf", workspace.routed.l1_acts.sf.offset, num_ring_rows * num_sf_pairs * sizeof(int16_t));
    entry("routed.topk_weights", workspace.routed.topk_weights.offset, num_pool_rows * sizeof(float));
    entry("routed.src_metadata", workspace.routed.src_metadata.offset, num_pool_rows * sizeof(uint32_t));
    entry("routed.l2_acts.data", workspace.routed.l2_acts.data.offset,
          num_ring_rows * static_cast<uint64_t>(config.intermediate_hidden));
    entry("routed.l2_acts.sf", workspace.routed.l2_acts.sf.offset,
          num_ring_rows * (config.intermediate_hidden / MX_SF_DIVISOR) * sizeof(int16_t));
    entry("routed.output", workspace.routed.output.offset, num_ring_rows * config.hidden * 2);
    entry("combine_input", workspace.combine_input.offset,
          static_cast<uint64_t>(config.num_topk + (config.num_shared_experts > 0)) * num_tokens * config.hidden * 2);
    const bool has_fp8_shared_l1 = config.is_fp4_act and config.num_shared_experts > 0;
    entry("shared_l1_acts.data", workspace.shared_l1_acts.data.offset, has_fp8_shared_l1 ? num_tokens * config.hidden : 0);
    entry("shared_l1_acts.sf", workspace.shared_l1_acts.sf.offset,
          has_fp8_shared_l1 ? num_tokens * num_sf_pairs * sizeof(int16_t) : 0);
    entry("shared_l2_acts.data", workspace.shared_l2_acts.data.offset,
          config.num_shared_experts > 0 ? config.num_padded_shared_rows * config.shared_intermediate_hidden : 0);
    entry("shared_l2_acts.sf", workspace.shared_l2_acts.sf.offset,
          config.num_shared_experts > 0 ? config.num_padded_shared_rows * (config.shared_intermediate_hidden / MX_SF_DIVISOR) * sizeof(int16_t) : 0);
    entry("expert_recv_count", workspace.expert_recv_count.offset, layout::kNumMaxExperts * sizeof(uint32_t));
    entry("expert_recv_stats", workspace.expert_recv_stats.offset, layout::kNumMaxExperts * sizeof(uint32_t));
    offsets["num_aligned_bytes"] = workspace.num_aligned_bytes;
    offsets["num_ring_rows"] = num_ring_rows;
    offsets["num_ring_blocks"] = config.get_num_ring_blocks();
    offsets["num_full_pool_rows"] = num_pool_rows;
    offsets["num_max_m_blocks"] = config.get_num_max_m_blocks();
    offsets["hidden_act_bytes"] = act_bytes;
    offsets["num_local_experts"] = config.num_experts / config.num_ranks;
    return offsets;
}

static layout::LinearWeights check_weights(const std::tuple<torch::Tensor, torch::Tensor>& weights_tuple, uint32_t num_n_blocks,
                                           uint32_t num_k, uint32_t num_experts_per_rank = 0) {
    const auto& [weights, weights_sf] = weights_tuple;
    const bool is_shared = num_experts_per_rank == 0;
    DJ_HOST_ASSERT(weights.scalar_type() == (is_shared ? torch::kFloat8_e4m3fn : torch::kInt8) and weights.is_contiguous());
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and weights_sf.is_contiguous());
    DJ_HOST_ASSERT(weights.device().type() == c10::DeviceType::PrivateUse1 and
                   weights_sf.device().type() == c10::DeviceType::PrivateUse1);
    // Shared weights omit the expert dimension and store unpacked FP8 data
    const int64_t weight_shape[]{num_experts_per_rank, num_n_blocks, layout::BLOCK_N, num_k / (is_shared ? 1 : 2)};
    const int64_t sf_shape[]{num_experts_per_rank, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(weight_shape + is_shared, 4 - is_shared));
    DJ_HOST_ASSERT(weights_sf.sizes() == torch::IntArrayRef(sf_shape + is_shared, 4 - is_shared));
    return {static_cast<const uint8_t*>(weights.data_ptr()), static_cast<const int16_t*>(weights_sf.data_ptr())};
}

static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    SymmBuffer& handle,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& num_shared_experts,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<torch::Tensor>& rms_weight,
    const std::optional<float>& rms_eps,
    const std::optional<bool>& low_latency,
    const std::string& mma_type, const std::optional<torch::Tensor>& debug_l1_output,
    const std::optional<torch::Tensor>& timer
) {
    // Config checks
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DJ_HOST_ASSERT(activation == "swiglu" and fast_math);
    DJ_HOST_ASSERT(mma_type == "fp8xfp4" or mma_type == "fp4xfp4");
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_experts > 0 and num_topk > 0);
    DJ_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0 and num_shared_experts >= 0);
    const bool is_fp4_act = mma_type == "fp4xfp4";
    const auto num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    // Use the registered layout dimensions, then validate tensors against them.
    // The mma type selects the payload layout, so both the view and the size check must see it.
    const auto workspace = handle.get_workspace(get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                                              hidden, intermediate_hidden, num_shared_experts, is_fp4_act).config);
    const auto& sym_buffer = handle.buffer;
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const auto num_tokens = static_cast<uint32_t>(y.size(0));
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);

    // Registered allocations must remain valid until completion
    DJ_HOST_ASSERT(rank_idx >= 0 and rank_idx < num_ranks);
    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(sym_buffer.nbytes() >= workspace.num_aligned_bytes);
    DJ_HOST_ASSERT(sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(sym_buffer_ptrs == handle.buffer_ptrs and
                   sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat32) and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1);

    if (rms_weight.has_value()) {
        DJ_HOST_ASSERT(rms_weight->dim() == 1 and rms_weight->size(0) == hidden);
        DJ_HOST_ASSERT(rms_weight->scalar_type() == y.scalar_type() and rms_weight->is_contiguous());
        DJ_HOST_ASSERT(rms_weight->device() == y.device());
        DJ_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    // Check stats counter
    const uint32_t num_experts_per_rank = num_experts / num_ranks;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == y.device());
    }

    // Check transformed weights and scales
    const auto l1 = check_weights(l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank);
    const auto l2 = check_weights(l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank);
    layout::LinearWeights shared_l1{}, shared_l2{};
    if (num_shared_experts > 0) {
        shared_l1 = check_weights(shared_l1_weights_tuple_opt.value(),
                                  workspace.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), hidden);
        shared_l2 = check_weights(shared_l2_weights_tuple_opt.value(),
                                  hidden / layout::BLOCK_N, workspace.config.shared_intermediate_hidden);
    }
    // NOTES: All weights/SFs must be on the current device, like y and sym_buffer
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(activation_clamp >= 0);

    // Debug-only Linear1 dump (staged verification): BF16 [rows, 2 * intermediate_hidden] at logical pool rows
    const int debug_mode = runtime->get_mega_moe_debug_mode();
    DJ_HOST_ASSERT(debug_mode != 2 or debug_l1_output.has_value(), "MegaMoE debug mode 2 requires debug_l1_output");
    if (debug_l1_output.has_value()) {
        const auto& debug = debug_l1_output.value();
        DJ_HOST_ASSERT(debug_mode == 2, "debug_l1_output is consumed only in MegaMoE debug mode 2");
        DJ_HOST_ASSERT(debug.dim() == 2 and debug.size(1) == 2 * intermediate_hidden and debug.is_contiguous());
        DJ_HOST_ASSERT(debug.scalar_type() == torch::kBFloat16 and debug.device() == y.device());
    }

    // Optional CANN-layout-compatible timer region. The caller keeps it alive until the stream completes.
    int timer_capacity = -1;
    bool timer_detail = false;
    if (timer.has_value()) {
        const auto& t = timer.value();
        DJ_HOST_ASSERT(t.dim() == 1 and t.scalar_type() == torch::kInt64 and
                       t.is_contiguous() and
                       t.device() == y.device() and
                       reinterpret_cast<uintptr_t>(t.data_ptr()) % 128 == 0,
                       "MegaMoE timer requires an aligned contiguous int64 vector on the output device");
        if (t.numel() != mega_moe_timer::kTotalSlots) {
            using mega_moe_timer::extended_slots;
            timer_detail = t.numel() == extended_slots(0, true);
            if (timer_detail or t.numel() == extended_slots(0, false))
                timer_capacity = 0;
            for (int cap = 512; cap <= 8192; cap *= 2)
                if (t.numel() == extended_slots(cap, false))
                    timer_capacity = cap;
            DJ_HOST_ASSERT(timer_capacity >= 0, "Invalid MegaMoE timer size. Use deep_gemm.mega.allocate_timer");
        }
    }

    launch_mega_moe({
        .workspace = workspace,
        .sym_buffer = {sym_buffer_ptrs[rank_idx], static_cast<uint32_t>(rank_idx), handle.buffer_offsets.data_ptr<int64_t>()},
        .y = y,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats.has_value() ?
            cumulative_local_expert_recv_stats->data_ptr<int32_t>() : nullptr,
        .weights = {l1, l2, shared_l1, shared_l2},
        .num_tokens = num_tokens,
        .activation_clamp = static_cast<float>(c10::BFloat16(activation_clamp)),
        .rms_weight = rms_weight.has_value() ? rms_weight->data_ptr() : nullptr,
        .rms_eps = rms_eps.value_or(0.0f),
        .low_latency = low_latency,
        .timer = timer.has_value() ? timer->data_ptr<int64_t>() : nullptr,
        .timer_capacity = timer_capacity,
        .timer_detail = timer_detail,
        .debug_l1_output = debug_l1_output.has_value() ? &debug_l1_output.value() : nullptr,
    });
}

static void register_apis(py::module_& m) {
    m.attr("_mega_moe_block_n") = layout::BLOCK_N;
    py::class_<SymmBuffer>(m, "SymmBuffer")
        .def(py::init<uint32_t, uint32_t, const std::string&, int64_t>(),
             py::arg("rank_idx"), py::arg("num_ranks"), py::arg("hccl_group_name"), py::arg("num_bytes"))
        .def_readonly("buffer", &SymmBuffer::buffer)
        .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0);
    m.def("get_mega_moe_layout_offsets", &get_mega_moe_layout_offsets,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          py::arg("y"), py::arg("l1_weights_tuple"), py::arg("l2_weights_tuple"),
          py::arg("shared_l1_weights_tuple_opt"), py::arg("shared_l2_weights_tuple_opt"),
          py::arg("cumulative_local_expert_recv_stats"), py::arg("sym_buffer"),
          py::arg("sym_buffer_ptrs"), py::arg("rank_idx"), py::arg("num_max_tokens_per_rank"),
          py::arg("num_experts"), py::arg("num_topk"), py::arg("hidden"),
          py::arg("intermediate_hidden"), py::arg("num_shared_experts"), py::arg("recipe"),
          py::arg("activation"), py::arg("activation_clamp_opt"), py::arg("fast_math"),
          py::arg("rms_weight") = py::none(), py::arg("rms_eps") = py::none(), py::arg("low_latency") = py::none(),
          py::arg("mma_type") = "fp8xfp4", py::arg("debug_l1_output") = py::none(),
          py::arg("timer") = py::none());
}

} // namespace deep_gemm::mega_moe
