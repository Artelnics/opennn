// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/layer_registry.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include "opennn/network/layers/kernel_recurrent.cuh"

#ifdef EIGEN_USE_MKL_ALL
#include <mkl_vml.h>
#endif

#ifdef OPENNN_HAS_ONEDNN
// MKL's direct-call header exposes the Fortran BLAS entry points as
// function-like macros. oneDNN also declares dnnl::sgemm, so hide the MKL
// spellings only while parsing the oneDNN C++ API and restore them afterward.
#ifdef sgemm
#pragma push_macro("sgemm")
#undef sgemm
#define OPENNN_RESTORE_MKL_SGEMM
#endif
#ifdef sgemm_
#pragma push_macro("sgemm_")
#undef sgemm_
#define OPENNN_RESTORE_MKL_SGEMM_
#endif
#include <oneapi/dnnl/dnnl.hpp>
#ifdef OPENNN_RESTORE_MKL_SGEMM_
#pragma pop_macro("sgemm_")
#undef OPENNN_RESTORE_MKL_SGEMM_
#endif
#ifdef OPENNN_RESTORE_MKL_SGEMM
#pragma pop_macro("sgemm")
#undef OPENNN_RESTORE_MKL_SGEMM
#endif
#endif

namespace opennn
{

// The built-in CPU kernels run each step as matrix products from 96 units
// on. Below that each sample runs its own fused loops.
static constexpr bool uses_gemm(Index hidden) { return hidden >= 96; }

// From this many multiply-adds on, the GEMM forward pass shares the input
// projection by rows when that puts twice the members to work that samples do,
// for one wait for the team. On a quiet machine that took 4 to 7 ms against 11
// for one sample over 1000 steps at H 96 with 1024 inputs on 20 threads, and the
// median shape short of either gained 3%.
static constexpr Index TEAM_PROJECTION_MIN_MACS = Index(1) << 24;

template<typename T>
static array<T*, LSTM::GateCount> gate_data(const LSTM::Gates& gates)
{
    array<T*, LSTM::GateCount> data;
    for (size_t gate = 0; gate < gates.size(); ++gate)
        data[gate] = gates[gate].as<T>();
    return data;
}

// Each row holds the four gates side by side. Biases have just one row.
using GateOrder = array<LSTM::Gate, LSTM::GateCount>;
static constexpr GateOrder gate_order{LSTM::ForgetGate, LSTM::InputGate, LSTM::CandidateGate, LSTM::OutputGate};

static void pack_gates(float* data, const LSTM::Gates& gates, const GateOrder& order)
{
    const Index hidden = gates.front().flat_columns();
    Eigen::Map<MatrixR> packed(data, gates.front().flat_rows(), LSTM::GateCount * hidden);
    for (Index gate = 0; gate < LSTM::GateCount; ++gate)
        packed.middleCols(gate * hidden, hidden) = gates[order[gate]].as_flat_matrix();
}

static MatrixR pack_gates(const LSTM::Gates& gates, const GateOrder& order = gate_order)
{
    MatrixR packed(gates.front().flat_rows(), LSTM::GateCount * gates.front().flat_columns());
    pack_gates(packed.data(), gates, order);
    return packed;
}

static void unpack_gates(const LSTM::Gates& gates, const float* data, const GateOrder& order = gate_order)
{
    const Index hidden = gates.front().flat_columns();
    const Eigen::Map<const MatrixR> packed(data, gates.front().flat_rows(), LSTM::GateCount * hidden);
    for (Index gate = 0; gate < LSTM::GateCount; ++gate)
        gates[order[gate]].as_flat_matrix() = packed.middleCols(gate * hidden, hidden);
}

static void initialize_gate_biases(const LSTM::Gates& biases)
{
    // The forget gate starts biased open. The other gates start at zero.
    biases[LSTM::ForgetGate].fill(1.0f);
    for (const auto& bias : span(biases).subspan(1)) bias.setZero();
}

static void set_uniform_gates(const LSTM::Gates& gates, float limit)
{
    if (!gates.front().get_data()) return;
    for (const TensorView& gate : gates)
        set_random_uniform(gate.as_vector(), -limit, limit);
}

vector<ParameterSlot> LSTM::parameter_slots()
{
    if (output_features == 0)
        return {};

    // Four gates each, in Gate order: biases, then input weights, then
    // recurrent weights.
    vector<ParameterSlot> slots;
    slots.reserve(3 * GateCount);
    const auto add = [&](Gates& values, Gates& gradients, const TensorSpec& spec)
    {
        for (size_t gate = 0; gate < GateCount; ++gate)
            slots.push_back({&values[gate], &gradients[gate], spec});
    };
    add(biases, bias_gradients, {{output_features}, compute_dtype});
    add(weights, weight_gradients, {{get_input_features(), output_features}, compute_dtype});
    add(recurrent_weights, recurrent_weight_gradients, {{output_features, output_features}, compute_dtype});
    return slots;
}

void LSTM::set_parameters_random()
{
    initialize_gate_biases(biases);
    set_uniform_gates(weights, 0.1f);
    set_uniform_gates(recurrent_weights, 0.1f);
}

void LSTM::set_parameters_glorot()
{
    initialize_gate_biases(biases);
    set_uniform_gates(weights, glorot_limit(get_input_features(), output_features));
    if (recurrent_weights[ForgetGate].get_data())
        for (const TensorView& recurrent : recurrent_weights)
            set_random_orthogonal(recurrent.as_matrix());
}

void LSTM::set_parameters_pytorch()
{
    const float limit = pytorch_limit(output_features);
    set_uniform_gates(biases, limit);
    set_uniform_gates(weights, limit);
    set_uniform_gates(recurrent_weights, limit);
}

#ifdef OPENNN_HAS_ONEDNN

namespace
{

using namespace dnnl;

constexpr uint64_t ONEDNN_LSTM_INFERENCE_MAGIC = 0x4f4e4e4c53544d31ULL;
constexpr uint64_t ONEDNN_LSTM_TRAINING_MAGIC  = 0x4f4e4e4c53544d32ULL;
constexpr size_t ONEDNN_LSTM_STATE_HEADER = 64;

struct OneDnnLstmStateHeader
{
    uint64_t magic;
    uint64_t packed_parameters_version;
    uintptr_t packed_plan_identity;
};

static_assert(std::is_trivially_copyable_v<OneDnnLstmStateHeader>);
static_assert(sizeof(OneDnnLstmStateHeader) <= ONEDNN_LSTM_STATE_HEADER);

class ScopedStaticOmpTeams
{
public:
    ScopedStaticOmpTeams() : previous_dynamic(omp_get_dynamic())
    {
        if (previous_dynamic) omp_set_dynamic(0);
    }

    ~ScopedStaticOmpTeams()
    {
        if (previous_dynamic) omp_set_dynamic(previous_dynamic);
    }

private:
    int previous_dynamic;
};

struct OneDnnLstmPlan
{
    engine cpu_engine{engine::kind::cpu, 0};
    memory::desc src_layer_desc;
    memory::desc dst_layer_desc;
    memory::desc iter_desc;
    memory::desc user_weights_layer_desc;
    memory::desc user_weights_iter_desc;
    memory::desc bias_desc;
    lstm_forward::primitive_desc forward_desc;
    lstm_forward forward;
    unique_ptr<lstm_backward::primitive_desc> backward_desc;
    unique_ptr<lstm_backward> backward;

    // A shared part, then one area per concurrent execution, each slice's
    // sequences in it. The forward pass keeps them in the layer state: header,
    // packed weights and zero initial state, then per area the scratchpad,
    // final hidden and cell state and the slice's input and output. The
    // backward pass keeps them in its scratch: the backward weights, then per
    // area the scratchpad, workspace, the slice's sequences, their gradients
    // and its share of the weight gradients.
    size_t weights_layer_offset = 0;
    size_t weights_iter_offset = 0;
    size_t zero_iter_offset = 0;
    size_t iter_state_bytes = 0;
    size_t shared_bytes = 0;

    size_t scratchpad_bytes = 0;          // offsets within an area from here
    size_t workspace_offset = 0;
    size_t source_offset = 0;
    size_t sequence_offset = 0;
    size_t sequence_delta_offset = 0;
    size_t source_delta_offset = 0;
    size_t weights_layer_delta_offset = 0;
    size_t weights_iter_delta_offset = 0;
    size_t bias_delta_offset = 0;
    size_t worker_bytes = 0;

    size_t worker_offset(Index worker) const { return shared_bytes + size_t(worker) * worker_bytes; }
    size_t state_bytes(Index workers) const { return worker_offset(workers); }

    OneDnnLstmPlan(Index batch, Index time, Index inputs, Index hidden, bool training)
    {
        const memory::dims src_dims{time, batch, inputs};
        const memory::dims dst_dims{time, batch, hidden};

        // Time-major (TNC), not batch-major (NTC): oneDNN 3.x runs NTC through
        // the same brgemm kernel but strides across the batch at every step,
        // and LSTM(15->128) over 24 steps at batch 256 took 3.86 ms a primitive
        // on NTC against 3.67 ms on TNC, more than the transpose costs.
        // PyTorch reaches the kernel through TNC too, and oneDNN 2.x drops to
        // its reference RNN on NTC.
        src_layer_desc = memory::desc(src_dims, memory::data_type::f32,
                                      memory::format_tag::tnc);
        dst_layer_desc = memory::desc(dst_dims, memory::data_type::f32,
                                      memory::format_tag::tnc);
        if (!training)
            iter_desc = memory::desc({1, 1, batch, hidden},
                                     memory::data_type::f32,
                                     memory::format_tag::ldnc);

        user_weights_layer_desc = memory::desc(
            {1, 1, inputs, 4, hidden}, memory::data_type::f32,
            memory::format_tag::ldigo);
        user_weights_iter_desc = memory::desc(
            {1, 1, hidden, 4, hidden}, memory::data_type::f32,
            memory::format_tag::ldigo);
        bias_desc = memory::desc({1, 1, 4, hidden}, memory::data_type::f32,
                                 memory::format_tag::ldgo);

        const memory::desc any_weights_layer(
            {1, 1, inputs, 4, hidden}, memory::data_type::f32,
            memory::format_tag::any);
        const memory::desc any_weights_iter(
            {1, 1, hidden, 4, hidden}, memory::data_type::f32,
            memory::format_tag::any);
        const memory::desc& forward_weights_layer_desc =
            training ? user_weights_layer_desc : any_weights_layer;
        const memory::desc& forward_weights_iter_desc =
            training ? user_weights_iter_desc : any_weights_iter;
        const memory::desc none;
        // An explicit zeroed src_iter in inference, rather than none: oneDNN
        // charges more for synthesising the zero state (3.73 ms a primitive
        // against 3.69 ms), and it is what PyTorch passes for the same cell.
        const memory::desc& src_iter_desc = training ? none : iter_desc;
        primitive_attr attributes;
        attributes.set_scratchpad_mode(scratchpad_mode::user);

#if DNNL_VERSION_MAJOR >= 3
        forward_desc = lstm_forward::primitive_desc(
            cpu_engine,
            training ? prop_kind::forward_training : prop_kind::forward_inference,
            rnn_direction::unidirectional_left2right,
            src_layer_desc, src_iter_desc, src_iter_desc,
            forward_weights_layer_desc, forward_weights_iter_desc, bias_desc,
            dst_layer_desc, iter_desc, iter_desc,
            attributes);
#else
        const lstm_forward::desc descriptor(
            training ? prop_kind::forward_training : prop_kind::forward_inference,
            rnn_direction::unidirectional_left2right,
            src_layer_desc, none, none,
            forward_weights_layer_desc, forward_weights_iter_desc, bias_desc,
            dst_layer_desc, iter_desc, iter_desc);

        forward_desc = lstm_forward::primitive_desc(
            descriptor, attributes, cpu_engine);
#endif
        forward = lstm_forward(forward_desc);

        const auto aligned = [](const memory::desc& desc)
        { return (desc.get_size() + 63U) & ~size_t(63U); };

        if (!training)
        {
            weights_layer_offset = ONEDNN_LSTM_STATE_HEADER;
            weights_iter_offset = weights_layer_offset + aligned(forward_desc.weights_layer_desc());
            zero_iter_offset = weights_iter_offset + aligned(forward_desc.weights_iter_desc());
            iter_state_bytes = aligned(iter_desc);
            shared_bytes = zero_iter_offset + iter_state_bytes;

            scratchpad_bytes = aligned(forward_desc.scratchpad_desc());
            source_offset = scratchpad_bytes + 2 * iter_state_bytes;
            sequence_offset = source_offset + aligned(src_layer_desc);
            worker_bytes = sequence_offset + aligned(dst_layer_desc);
            return;
        }

        // oneDNN's f32 backward reference kernel consumes weights with the
        // input channel innermost (ldgoi), while its forward kernel uses
        // ldigo. The backward call therefore has its own packed views.
        const memory::desc backward_weights_layer_desc(
            {1, 1, inputs, 4, hidden}, memory::data_type::f32,
            memory::format_tag::ldgoi);
        const memory::desc backward_weights_iter_desc(
            {1, 1, hidden, 4, hidden}, memory::data_type::f32,
            memory::format_tag::ldgoi);

#if DNNL_VERSION_MAJOR >= 3
        backward_desc = make_unique<lstm_backward::primitive_desc>(
            cpu_engine,
            prop_kind::backward,
            rnn_direction::unidirectional_left2right,
            src_layer_desc, none, none,
            backward_weights_layer_desc,
            backward_weights_iter_desc, bias_desc,
            dst_layer_desc, none, none,
            src_layer_desc, none, none,
            user_weights_layer_desc, user_weights_iter_desc, bias_desc,
            dst_layer_desc, none, none,
            forward_desc,
            attributes);
#else
        const lstm_backward::desc backward_descriptor(
            prop_kind::backward,
            rnn_direction::unidirectional_left2right,
            src_layer_desc, none, none,
            backward_weights_layer_desc,
            backward_weights_iter_desc, bias_desc,
            dst_layer_desc, none, none,
            src_layer_desc, none, none,
            user_weights_layer_desc, user_weights_iter_desc, bias_desc,
            dst_layer_desc, none, none);

        backward_desc = make_unique<lstm_backward::primitive_desc>(
            backward_descriptor, attributes, cpu_engine, forward_desc);
#endif
        backward = make_unique<lstm_backward>(*backward_desc);

        weights_layer_offset = 0;
        weights_iter_offset = aligned(backward_desc->weights_layer_desc());
        shared_bytes = weights_iter_offset + aligned(backward_desc->weights_iter_desc());

        // The forward and backward executions of a slice run one after the
        // other, so they share a scratchpad.
        scratchpad_bytes = max(aligned(forward_desc.scratchpad_desc()),
                               aligned(backward_desc->scratchpad_desc()));
        workspace_offset = scratchpad_bytes;
        source_offset = workspace_offset + aligned(forward_desc.workspace_desc());
        sequence_offset = source_offset + aligned(src_layer_desc);
        sequence_delta_offset = sequence_offset + aligned(dst_layer_desc);
        source_delta_offset = sequence_delta_offset + aligned(dst_layer_desc);
        weights_layer_delta_offset = source_delta_offset + aligned(src_layer_desc);
        weights_iter_delta_offset = weights_layer_delta_offset
            + aligned(backward_desc->diff_weights_layer_desc());
        bias_delta_offset = weights_iter_delta_offset
            + aligned(backward_desc->diff_weights_iter_desc());
        worker_bytes = bias_delta_offset + aligned(bias_desc);
    }
};

shared_ptr<OneDnnLstmPlan> onednn_lstm_plan(Index batch, Index time,
                                            Index inputs, Index hidden,
                                            bool training)
{
    using Key = tuple<Index, Index, Index, Index, bool>;
    // Keep descriptors and JIT kernels alive across batches. A weak cache
    // recreated the primitive on every call because no other long-lived
    // owner exists after apply_onednn() returns.
    static map<Key, shared_ptr<OneDnnLstmPlan>> plans;
    static mutex plans_mutex;

    const Key key{batch, time, inputs, hidden, training};
    const lock_guard lock(plans_mutex);

    if (const auto found = plans.find(key); found != plans.end())
        return found->second;

    auto plan = make_shared<OneDnnLstmPlan>(batch, time, inputs, hidden, training);
    plans[key] = plan;
    return plan;
}

// The batch in slices of `rows` samples, one oneDNN execution each, forward
// and backward, at most `workers` of them at once. oneDNN splits each step of
// the whole batch across the team, so every step ends at a barrier and the
// team waits for its slowest core 24 times a pass. Each thread taking slices
// of the batch through every step on its own, the faster cores taking more
// slices, removes the barriers. LSTM(15->128) over 24 steps at batch 8192 on
// a 20-thread i7-12700H, two passes each:
//
//     whole batch 75.0k samples/s    rows 64  107.2k    rows 128  108.8k
//     rows 208    104.4k             rows 256 106.4k
//
// and in a second session rows 112 110.8k against rows 128 118.6k, so the
// rows are a multiple of 64. Four slices per thread, rounded up to 64 and
// capped at 256; OPENNN_RNN_ONEDNN_ROWS fixes the rows, 0 for the whole
// batch at once.
struct OneDnnSlices
{
    Index rows = 0;
    Index count = 0;
    Index workers = 0;

    explicit OneDnnSlices(Index batch)
    {
        const Index threads = Index(omp_get_max_threads());
        const long long requested = env_int_or("OPENNN_RNN_ONEDNN_ROWS", -1);

        if (requested >= 0)
            rows = requested == 0 ? batch : min(Index(requested), batch);
        else if (threads <= 1)
            rows = batch;
        else
        {
            const Index per_slice = (batch + 4 * threads - 1) / (4 * threads);
            rows = min(batch, clamp((per_slice + 63) / 64 * 64, Index(64), Index(256)));
        }

        count = (batch + rows - 1) / rows;
        workers = min(count, threads);
    }
};

}

// Batch-major rows [rows][time][features] to oneDNN's time-major planes
// [time][plane][features], `plane` rows each, or back with !to_time_major.
// Parallel unless already inside a parallel region.
static void transpose_time_rows(const float* source, float* destination, bool to_time_major,
                                Index rows, Index plane, Index time_steps, Index features)
{
    #pragma omp parallel for schedule(static) if(!omp_in_parallel())
    for (Index time = 0; time < time_steps; ++time)
        for (Index row = 0; row < rows; ++row)
        {
            const Index time_major = (time * plane + row) * features;
            const Index batch_major = (row * time_steps + time) * features;
            memcpy(destination + (to_time_major ? time_major : batch_major),
                   source + (to_time_major ? batch_major : time_major),
                   size_t(features) * sizeof(float));
        }
}

static constexpr Index ONEDNN_MIN_FEATURES = 128;
// Neither oneDNN nor GEMM needs per-sample backward scratch.
static_assert(uses_gemm(ONEDNN_MIN_FEATURES));

// Both built-in CPU paths keep cell states even in inference. The forward
// slots fix the choice for both passes, including after an environment change.
bool LSTM::uses_onednn(const TensorView& input, const vector<TensorView>& slots) const
{
    if (!slots[CellStates].empty()) return false;

    throw_if(!input.is_fp32() || compute_dtype != Type::FP32 || !standard_activations(),
             "LSTM: this propagation was allocated for oneDNN, which requires FP32, Tanh and "
             "Sigmoid gates. Recreate the propagation after changing the layer.");
    return true;
}

// Runs slice(slice, worker, stream) over every slice of the batch: inline
// with oneDNN threading each execution when there is one slice, otherwise
// one execution per thread at a time, slices handed out as threads free up.
// An exception may not leave an OpenMP region, so the first is carried out.
template<typename Slice>
static void for_each_slice(const engine& cpu, const OneDnnSlices& slices, const Slice& slice)
{
    const ScopedStaticOmpTeams static_teams;

    if (slices.count == 1)
    {
        stream slice_stream(cpu);
        slice(Index(0), Index(0), slice_stream);
        return;
    }

    exception_ptr failure;
    #pragma omp parallel num_threads(int(slices.workers))
    {
        stream slice_stream(cpu);
        const Index worker = Index(omp_get_thread_num());
        #pragma omp for schedule(dynamic, 1)
        for (Index index = 0; index < slices.count; ++index)
            try { slice(index, worker, slice_stream); }
            catch (...)
            {
                #pragma omp critical(opennn_onednn_lstm_failure)
                if (!failure) failure = current_exception();
            }
    }
    if (failure) rethrow_exception(failure);
}

void LSTM::apply_onednn(
    const TensorView& input,
    TensorView& output,
    Buffer& forward_state,
    bool is_training,
    uint64_t parameters_version) const
{
    const Index time_steps = get_time_steps();
    const Index input_features = get_input_features();
    const Index batch = input.get_shape()[0];

    try
    {
        // Training too runs forward for inference: the backward pass runs
        // each slice forward again for training, so no workspace is kept.
        const OneDnnSlices slices(batch);
        const Index rows = slices.rows;

        shared_ptr<OneDnnLstmPlan> plan;
        {
            PROFILE_SCOPE_HOST("rnn:onednn_plan");
            plan = onednn_lstm_plan(rows, time_steps, input_features, output_features, false);
        }

        const Index state_bytes = Index(plan->state_bytes(slices.workers));
        const bool retained_state = forward_state.owns_memory()
            && forward_state.get_device() == Device::CPU
            && forward_state.byte_size() == state_bytes;
        forward_state.resize_bytes(state_bytes, Device::CPU);
        char* const state = forward_state.as<char>();
        auto* const header = reinterpret_cast<OneDnnLstmStateHeader*>(state);

        if (!retained_state)
        {
            memset(header, 0, ONEDNN_LSTM_STATE_HEADER);
            memory_debug::record("layer_state", "LSTM::onednn_forward_state", state_bytes,
                                 format("rows={},workers={}", rows, slices.workers));
        }

        const uintptr_t plan_identity = reinterpret_cast<uintptr_t>(plan.get());
        const bool packed_weights_current = !is_training
            && parameters_version != 0
            && header->magic == ONEDNN_LSTM_INFERENCE_MAGIC
            && header->packed_parameters_version == parameters_version
            && header->packed_plan_identity == plan_identity;

        if (!packed_weights_current)
            memset(header, 0, ONEDNN_LSTM_STATE_HEADER);

        const engine& cpu = plan->cpu_engine;
        memory packed_layer(plan->forward_desc.weights_layer_desc(), cpu,
                                  state + plan->weights_layer_offset);
        memory packed_iter(plan->forward_desc.weights_iter_desc(), cpu,
                                 state + plan->weights_iter_offset);

        if (!packed_weights_current)
        {
            PROFILE_SCOPE_HOST("rnn:onednn_pack_weights");
            const auto pack = [&](const Gates& gates, const memory::desc& layout, memory& target)
            {
                if (layout == target.get_desc())
                    return pack_gates(static_cast<float*>(target.get_data_handle()), gates, native_gate_order);

                MatrixR packed = pack_gates(gates, native_gate_order);
                memory source(layout, cpu, packed.data());
                stream reorder_stream(cpu);
                reorder(source, target).execute(reorder_stream, source, target);
                reorder_stream.wait();
            };
            pack(weights, plan->user_weights_layer_desc, packed_layer);
            pack(recurrent_weights, plan->user_weights_iter_desc, packed_iter);
        }

        MatrixR bias = pack_gates(biases, native_gate_order);
        const memory bias_memory(plan->bias_desc, cpu, bias.data());

        // Zeroed every call: it cannot go stale behind the packed-weight cache.
        void* const zero_iter = state + plan->zero_iter_offset;
        memset(zero_iter, 0, plan->iter_state_bytes);

        const float* const batch_major_input = input.as<float>();

        // One slice of `rows` samples through every step. A short last slice
        // runs padded, its extra rows zero in and discarded out.
        const auto run_slice = [&](Index slice, Index worker, stream& slice_stream)
        {
            const Index first = slice * rows;
            const Index count = min(rows, batch - first);
            char* const area = state + plan->worker_offset(worker);
            float* const source = reinterpret_cast<float*>(area + plan->source_offset);
            float* const sequence = reinterpret_cast<float*>(area + plan->sequence_offset);

            if (count < rows) memset(source, 0, plan->src_layer_desc.get_size());
            transpose_time_rows(batch_major_input + first * time_steps * input_features, source, true,
                                count, rows, time_steps, input_features);

            // The final hidden state is the output itself when it fits there.
            float* const final_hidden = !return_sequences && count == rows
                ? output.as<float>() + first * output_features
                : reinterpret_cast<float*>(area + plan->scratchpad_bytes);

            plan->forward.execute(slice_stream, {
                {DNNL_ARG_SRC_LAYER, memory(plan->src_layer_desc, cpu, source)},
                {DNNL_ARG_SRC_ITER, memory(plan->iter_desc, cpu, zero_iter)},
                {DNNL_ARG_SRC_ITER_C, memory(plan->iter_desc, cpu, zero_iter)},
                {DNNL_ARG_WEIGHTS_LAYER, packed_layer},
                {DNNL_ARG_WEIGHTS_ITER, packed_iter},
                {DNNL_ARG_BIAS, bias_memory},
                {DNNL_ARG_DST_LAYER, memory(plan->dst_layer_desc, cpu, sequence)},
                {DNNL_ARG_DST_ITER, memory(plan->iter_desc, cpu, final_hidden)},
                {DNNL_ARG_DST_ITER_C, memory(plan->iter_desc, cpu,
                                             area + plan->scratchpad_bytes + plan->iter_state_bytes)},
                {DNNL_ARG_SCRATCHPAD, memory(plan->forward_desc.scratchpad_desc(), cpu, area)}});
            slice_stream.wait();

            if (return_sequences)
                transpose_time_rows(sequence, output.as<float>() + first * time_steps * output_features,
                                    false, count, rows, time_steps, output_features);
            else if (count < rows)
                memcpy(output.as<float>() + first * output_features, final_hidden,
                       size_t(count * output_features) * sizeof(float));
        };

        {
            PROFILE_SCOPE_HOST("rnn:onednn_forward");
            for_each_slice(cpu, slices, run_slice);
        }

        header->packed_parameters_version =
            !is_training && parameters_version != 0 ? parameters_version : 0;
        header->packed_plan_identity =
            !is_training && parameters_version != 0 ? plan_identity : 0;
        header->magic = is_training
            ? ONEDNN_LSTM_TRAINING_MAGIC
            : ONEDNN_LSTM_INFERENCE_MAGIC;
    }
    catch (const dnnl::error& error)
    {
        // The layer's own kernels cannot take over: their slots are planned
        // only when oneDNN is off. The header needs no reset, since it is
        // zeroed before anything is packed and set only once every slice ran.
        throw runtime_error(format("LSTM: oneDNN failed ({}); set OPENNN_NO_ONEDNN_LSTM=1 "
                                   "to run the layer's own kernels.", error.what()));
    }
}

void LSTM::apply_delta_onednn(
    const TensorView& input,
    const TensorView& output_delta,
    TensorView& input_delta,
    const Buffer& forward_state,
    Buffer& backward_scratch) const
{
    throw_if(forward_state.byte_size() < Index(ONEDNN_LSTM_STATE_HEADER)
             || forward_state.as<OneDnnLstmStateHeader>()->magic != ONEDNN_LSTM_TRAINING_MAGIC,
             "LSTM: oneDNN backward requires a training forward pass.");

    const Index time_steps = get_time_steps();
    const Index input_features = get_input_features();
    // Each slice runs forward for training here, then straight back, so the
    // workspace exists for one slice per thread and never for the batch:
    // 1.49 GiB for LSTM(15->128) over 24 steps at batch 8192, which put the
    // training peak at 2.1 GB; in slices it is 0.85 GB.
    const Index batch = input.get_shape()[0];
    const OneDnnSlices slices(batch);
    const Index rows = slices.rows;
    const Index workers = slices.workers;
    shared_ptr<OneDnnLstmPlan> plan = onednn_lstm_plan(
        rows, time_steps, input_features, output_features, true);

    const Index scratch_bytes = Index(plan->state_bytes(workers));
    if (backward_scratch.byte_size() != scratch_bytes)
        memory_debug::record("layer_state", "LSTM::onednn_backward_scratch", scratch_bytes,
                             format("rows={},workers={}", rows, workers));
    backward_scratch.resize_bytes(scratch_bytes, Device::CPU);
    char* const scratch = backward_scratch.as<char>();
    const engine& cpu = plan->cpu_engine;

    MatrixR layer_weights = pack_gates(weights, native_gate_order);
    MatrixR iter_weights = pack_gates(recurrent_weights, native_gate_order);
    MatrixR bias = pack_gates(biases, native_gate_order);

    memory user_layer(plan->user_weights_layer_desc, cpu, layer_weights.data());
    memory user_iter(plan->user_weights_iter_desc, cpu, iter_weights.data());
    memory backward_layer(plan->backward_desc->weights_layer_desc(), cpu,
                                scratch + plan->weights_layer_offset);
    memory backward_iter(plan->backward_desc->weights_iter_desc(), cpu,
                               scratch + plan->weights_iter_offset);
    {
        stream reorder_stream(cpu);
        reorder(user_layer, backward_layer).execute(reorder_stream, user_layer, backward_layer);
        reorder(user_iter, backward_iter).execute(reorder_stream, user_iter, backward_iter);
        reorder_stream.wait();
    }
    const memory bias_memory(plan->bias_desc, cpu, bias.data());

    // oneDNN adds each slice's weight gradients to its worker's share.
    const size_t delta_bytes = plan->worker_bytes - plan->weights_layer_delta_offset;
    for (Index worker = 0; worker < workers; ++worker)
        memset(scratch + plan->worker_offset(worker) + plan->weights_layer_delta_offset, 0, delta_bytes);

    const float* const batch_major_input = input.as<float>();
    const float* const batch_major_delta = output_delta.as<float>();
    float* const batch_major_input_delta = input_delta.empty() ? nullptr : input_delta.as<float>();
    const size_t sequence_bytes = plan->dst_layer_desc.get_size();

    const auto run_slice = [&](Index slice, Index worker, stream& slice_stream)
    {
        const Index first = slice * rows;
        const Index count = min(rows, batch - first);
        char* const area = scratch + plan->worker_offset(worker);
        float* const source = reinterpret_cast<float*>(area + plan->source_offset);
        float* const sequence_delta = reinterpret_cast<float*>(area + plan->sequence_delta_offset);
        float* const source_delta = reinterpret_cast<float*>(area + plan->source_delta_offset);

        if (count < rows) memset(source, 0, plan->src_layer_desc.get_size());
        transpose_time_rows(batch_major_input + first * time_steps * input_features, source, true,
                            count, rows, time_steps, input_features);

        // Without sequences only the last step's output has a gradient.
        if (return_sequences)
        {
            if (count < rows) memset(sequence_delta, 0, sequence_bytes);
            transpose_time_rows(batch_major_delta + first * time_steps * output_features, sequence_delta,
                                true, count, rows, time_steps, output_features);
        }
        else
        {
            memset(sequence_delta, 0, sequence_bytes);
            memcpy(sequence_delta + (time_steps - 1) * rows * output_features,
                   batch_major_delta + first * output_features,
                   size_t(count * output_features) * sizeof(float));
        }

        const memory source_memory(plan->src_layer_desc, cpu, source);
        const memory sequence_memory(plan->dst_layer_desc, cpu, area + plan->sequence_offset);
        const memory workspace(plan->forward_desc.workspace_desc(), cpu, area + plan->workspace_offset);

        plan->forward.execute(slice_stream, {
            {DNNL_ARG_SRC_LAYER, source_memory},
            {DNNL_ARG_WEIGHTS_LAYER, user_layer},
            {DNNL_ARG_WEIGHTS_ITER, user_iter},
            {DNNL_ARG_BIAS, bias_memory},
            {DNNL_ARG_DST_LAYER, sequence_memory},
            {DNNL_ARG_WORKSPACE, workspace},
            {DNNL_ARG_SCRATCHPAD, memory(plan->forward_desc.scratchpad_desc(), cpu, area)}});

        plan->backward->execute(slice_stream, {
            {DNNL_ARG_SRC_LAYER, source_memory},
            {DNNL_ARG_WEIGHTS_LAYER, backward_layer},
            {DNNL_ARG_WEIGHTS_ITER, backward_iter},
            {DNNL_ARG_BIAS, bias_memory},
            {DNNL_ARG_DST_LAYER, sequence_memory},
            {DNNL_ARG_WORKSPACE, workspace},
            {DNNL_ARG_DIFF_SRC_LAYER, memory(plan->src_layer_desc, cpu, source_delta)},
            {DNNL_ARG_DIFF_WEIGHTS_LAYER, memory(plan->backward_desc->diff_weights_layer_desc(), cpu,
                                                 area + plan->weights_layer_delta_offset)},
            {DNNL_ARG_DIFF_WEIGHTS_ITER, memory(plan->backward_desc->diff_weights_iter_desc(), cpu,
                                                area + plan->weights_iter_delta_offset)},
            {DNNL_ARG_DIFF_BIAS, memory(plan->bias_desc, cpu, area + plan->bias_delta_offset)},
            {DNNL_ARG_DIFF_DST_LAYER, memory(plan->dst_layer_desc, cpu, sequence_delta)},
            {DNNL_ARG_SCRATCHPAD, memory(plan->backward_desc->scratchpad_desc(), cpu, area)}});
        slice_stream.wait();

        if (batch_major_input_delta)
            transpose_time_rows(source_delta, batch_major_input_delta + first * time_steps * input_features,
                                false, count, rows, time_steps, input_features);
    };

    {
        PROFILE_SCOPE_HOST("rnn:onednn_backward");
        for_each_slice(cpu, slices, run_slice);
    }

    // The primitive writes the weight gradients with the input delta, into the
    // workers' shares; a frozen layer leaves them there.
    if (!get_is_trainable()) return;

    // The workers' shares summed into the first, in the user layout the
    // backward primitive was given for them.
    float* const total = reinterpret_cast<float*>(scratch + plan->worker_offset(0)
                                                  + plan->weights_layer_delta_offset);
    for (Index worker = 1; worker < workers; ++worker)
    {
        const float* const share = reinterpret_cast<const float*>(
            scratch + plan->worker_offset(worker) + plan->weights_layer_delta_offset);
        for (size_t i = 0; i < delta_bytes / sizeof(float); ++i)
            total[i] += share[i];
    }

    char* const deltas = scratch + plan->worker_offset(0);
    const auto at = [deltas](size_t offset) { return reinterpret_cast<const float*>(deltas + offset); };
    unpack_gates(weight_gradients, at(plan->weights_layer_delta_offset), native_gate_order);
    unpack_gates(recurrent_weight_gradients, at(plan->weights_iter_delta_offset), native_gate_order);
    unpack_gates(bias_gradients, at(plan->bias_delta_offset), native_gate_order);
}

#endif

#ifdef OPENNN_HAS_CUDA

static array<const TensorView*, 2 * LSTM::GateCount> cudnn_gate_pairs(
    const LSTM::Gates& input, const LSTM::Gates* recurrent = nullptr)
{
    array<const TensorView*, 2 * LSTM::GateCount> views{};
    for (size_t gate = 0; gate < LSTM::GateCount; ++gate)
    {
        const LSTM::Gate native = LSTM::native_gate_order[gate];
        views[gate] = &input[native];
        if (recurrent) views[gate + LSTM::GateCount] = &(*recurrent)[native];
    }
    return views;
}

CudnnRnnState::CudnnRnnDims LSTM::cudnn_dims() const
{
    throw_if(!standard_activations(),
             "LSTM: cuDNN's LSTM supports only the Tanh cell activation with Sigmoid gates; "
             "reconfigure the layer or run it on the CPU.");
    return {get_input_features(), output_features, get_time_steps(), return_sequences,
            {CUDNN_LSTM, compute_dtype}};
}

#endif

void LSTM::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode pass)
{
    auto& slots = fp.slots[layer];
    const TensorView& input = fp.inputs[layer][Input];
    if (!input.get_data() || input.get_shape()[0] == 0 || get_time_steps() == 0 || output_features == 0)
        return;

    const bool training = is_training(pass);

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        const auto weight_views = cudnn_gate_pairs(weights, &recurrent_weights);
        const auto bias_views = cudnn_gate_pairs(biases);
        return cudnn.drive_cudnn_forward_(cudnn_dims(), {2 * GateCount, weight_views.data(), bias_views.data()},
                                          input, slots[Output], slots[CudnnInputSequence], slots[CudnnOutputSequence],
                                          fp.layer_state_storage[layer], training, fp.get_parameters_version());
    }
#endif

#ifdef OPENNN_HAS_ONEDNN
    if (uses_onednn(input, slots))
        return apply_onednn(input, slots[Output], fp.layer_state_storage[layer], training, fp.get_parameters_version());
#endif

    apply_cpu(input, slots, training);
}

// One sample's step of the cell for any activations. z holds the step's four
// gate preactivations H apart in Gate order, previous the cell state a step
// back, null before the first. kept takes the gates and the cell activation,
// in that order, unless its first row is null.
static void update_cell(ActivationFunction activation, ActivationFunction recurrent_activation, Index H,
                        const float* z, const float* previous, float* cell, float* hidden,
                        const array<float*, LSTM::GateCount + 1>& kept)
{
    for (Index h = 0; h < H; ++h)
    {
        const float f = activation_forward_value(recurrent_activation, z[h]);
        const float i = activation_forward_value(recurrent_activation, z[H + h]);
        const float g = activation_forward_value(activation, z[2 * H + h]);
        const float o = activation_forward_value(recurrent_activation, z[3 * H + h]);
        const float c = f * (previous ? previous[h] : 0.0f) + i * g;
        const float a = activation_forward_value(activation, c);

        if (kept[0])
        {
            kept[LSTM::ForgetGate][h] = f;
            kept[LSTM::InputGate][h] = i;
            kept[LSTM::CandidateGate][h] = g;
            kept[LSTM::OutputGate][h] = o;
            kept[LSTM::GateCount][h] = a;
        }

        cell[h] = c;
        hidden[h] = o * a;
    }
}

// Where part `part` of `parts` starts as `count` rows go out in groups of 4, the last taking the rest.
static Index group_start(Index count, Index parts, Index part)
{
    return part < parts ? part * max(Index(1), count / 4) / parts * 4 : count;
}

void LSTM::apply_cpu(const TensorView& input, vector<TensorView>& slots, bool training) const
{
    const Index batch_size = input.get_shape()[0];
    const Index F = get_input_features();
    const Index H = output_features;
    const Index T = get_time_steps();

    // The gates and the cell activation are not planned for an inference pass
    // of the GEMM path, so they are taken without as<>(), which asserts data.
    const float* x = input.as<float>();
    float* y = slots[Output].as<float>();
    float* f_gate = static_cast<float*>(slots[ForgetGates].get_data());
    float* i_gate = static_cast<float*>(slots[InputGates].get_data());
    float* g_gate = static_cast<float*>(slots[CandidateGates].get_data());
    float* o_gate = static_cast<float*>(slots[OutputGates].get_data());
    float* cells = slots[CellStates].as<float>();
    float* hidden = slots[HiddenStates].as<float>();
    float* cell_act = static_cast<float*>(slots[CellActivations].get_data());

    using CellRows = array<float*, GateCount + 1>;
    const auto kept_rows = [=](Index step)
    {
        return CellRows{f_gate + step, i_gate + step, g_gate + step, o_gate + step, cell_act + step};
    };

    const bool standard_gates = standard_activations();

    if (uses_gemm(H))
    {
        const MatrixR Wcat = pack_gates(weights);
        const MatrixR Ucat = pack_gates(recurrent_weights);
        const MatrixR bcat = pack_gates(biases);

        const Index width = GateCount * H;
        const Eigen::Map<const MatrixR> all_x(x, batch_size * T, F);

        using Stride = Eigen::OuterStride<>;
        using Step = Eigen::Map<MatrixR, 0, Stride>;
        using ConstStep = Eigen::Map<const MatrixR, 0, Stride>;
        using Row = Eigen::Map<Eigen::ArrayXf>;
        using ConstRow = Eigen::Map<const Eigen::ArrayXf>;

        // The gate preactivations of every step, a row per sample and step as
        // in the input: the input term, then each step's recurrent term added
        // in place.
        MatrixR Z(batch_size * T, width);

        // One team for the whole pass: a product per step that sized its own
        // team made libgomp end and start threads at every step, 3.8 ms against
        // 0.5 for 24 training steps at H 96 and batch 32 on 12 threads.
        //
        // When the team takes every CPU or the batch is at least H, each member
        // runs its own samples' products, which Eigen keeps on its thread, and
        // waits for no other. Otherwise each step's product is split by columns
        // between a wait for every hidden state and one for every column. On a
        // quiet machine that wins below H, 12 ms against 33 for 24 steps at
        // H 512 and batch 64 on 12 of 20 CPUs, but a wait can last a time slice
        // once a member loses its CPU: by columns, the median shape from H 96 to
        // 512 took 0.8 to 11 times as long in three runs on all 20 threads, and
        // 8 times on 18 beside other work on a quarter of the CPUs.
        //
        // The input is projected by samples too, or by rows over the whole team
        // as TEAM_PROJECTION_MIN_MACS says. Samples and rows go in groups of 4,
        // columns in blocks of 24, the shape of Eigen's float kernel with AVX2,
        // the last member taking the remainder: every sum runs in the order of
        // a product over the whole batch on one thread.
        PROFILE_SCOPE_HOST("rnn:gemm_forward");

        const bool split_columns = omp_get_max_threads() < omp_get_num_procs() && batch_size < H;

        #pragma omp parallel
        {
            const Index team = omp_get_num_threads();
            const Index member = omp_get_thread_num();

            const Index members = min(team, max(Index(1), batch_size / 4));
            const Index first = group_start(batch_size, members, member);
            const Index last = group_start(batch_size, members, member + 1);
            const Index column_block = max(Index(24), ((width + team - 1) / team + 23) / 24 * 24);
            const Index first_column = min(width, member * column_block);
            const Index columns = min(width, first_column + column_block) - first_column;

            const bool share = 2 * members <= min(team, Z.rows() / 4) && Z.size() * F >= TEAM_PROJECTION_MIN_MACS;
            const Index begin = share ? group_start(Z.rows(), team, member) : first * T;
            const Index end = share ? group_start(Z.rows(), team, member + 1) : last * T;
            Z.middleRows(begin, end - begin).noalias() = all_x.middleRows(begin, end - begin) * Wcat;
            Z.middleRows(begin, end - begin).rowwise() += bcat.row(0);

            if (share)
            {
                #pragma omp barrier
            }

            for (Index t = 0; t < T; ++t)
            {
                if (t > 0 && split_columns)
                {
                    #pragma omp barrier

                    Step(Z.data() + t * width, batch_size, width, Stride(T * width))
                        .middleCols(first_column, columns).noalias()
                        += ConstStep(hidden + (t - 1) * H, batch_size, H, Stride(T * H))
                         * Ucat.middleCols(first_column, columns);

                    #pragma omp barrier
                }
                else if (t > 0 && first < last)
                    Step(Z.data() + (first * T + t) * width, last - first, width, Stride(T * width)).noalias()
                        += ConstStep(hidden + (first * T + t - 1) * H, last - first, H, Stride(T * H)) * Ucat;

                for (Index b = first; b < last; ++b)
                {
                    const Index step = (b * T + t) * H;
                    const float* Zrow = Z.data() + (b * T + t) * width;

                    if (!standard_gates)
                    {
                        update_cell(activation_function, recurrent_activation_function, H,
                                    Zrow, t > 0 ? cells + step - H : nullptr,
                                    cells + step, hidden + step, training ? kept_rows(step) : CellRows{});

                        if (return_sequences) copy_n(hidden + step, H, y + step);
                        continue;
                    }

                    // Parallel over the batch, vectorised over hidden units.
                    //
                    // Both matter and neither is enough alone. The scalar form
                    // called libm five times per element -- 3.9M transcendentals
                    // a call at batch 256, T 24, H 128 -- and a scalar loop
                    // vectorises neither `exp` nor `tanh`. But hoisting the
                    // whole step into Eigen array expressions over the
                    // batch-by-H block gave up the thread split and cost 7x more
                    // than it saved.
                    //
                    // A row of a step is contiguous in all four gates and in the
                    // outputs, so each thread can take rows and let Eigen
                    // vectorise along H. Written as two assignments rather than
                    // six named temporaries, so Eigen fuses each into one pass
                    // and allocates nothing.
                    const ConstRow zf(Zrow, H);
                    const ConstRow zi(Zrow + H, H);
                    const ConstRow zg(Zrow + 2 * H, H);
                    const ConstRow zo(Zrow + 3 * H, H);

                    Row cell_now(cells + step, H);
                    Row hidden_now(hidden + step, H);

                    const auto f = 1.0f / (1.0f + (-zf).exp());
                    const auto i = 1.0f / (1.0f + (-zi).exp());
                    const auto g = zg.tanh();
                    const auto o = 1.0f / (1.0f + (-zo).exp());

                    if (t > 0)
                        cell_now = f * ConstRow(cells + step - H, H) + i * g;
                    else
                        cell_now = i * g;

                    hidden_now = o * cell_now.tanh();

                    if (training)
                    {
                        Row(f_gate + step, H) = f;
                        Row(i_gate + step, H) = i;
                        Row(g_gate + step, H) = g;
                        Row(o_gate + step, H) = o;
                        Row(cell_act + step, H) = cell_now.tanh();
                    }

                    if (return_sequences) Row(y + step, H) = hidden_now;
                }
            }
        }

        if (!return_sequences)
            for (Index b = 0; b < batch_size; ++b)
                copy_n(hidden + (b * T + T - 1) * H, H, y + b * H);

        return;
    }

    // Plain named pointers, one per gate parameter, picked out of the Gate-
    // ordered arrays by index. They are deliberately not a structured binding
    // over those arrays: the OpenMP regions below capture them, and Apple Clang
    // cannot capture a structured binding inside an OpenMP region.
    const auto bias_data = gate_data<const float>(biases);
    const auto weight_data = gate_data<const float>(weights);
    const auto recurrent_data = gate_data<const float>(recurrent_weights);

    const float* const bf = bias_data[ForgetGate];
    const float* const bi = bias_data[InputGate];
    const float* const bg = bias_data[CandidateGate];
    const float* const bo = bias_data[OutputGate];

    const float* const Wf = weight_data[ForgetGate];
    const float* const Wi = weight_data[InputGate];
    const float* const Wg = weight_data[CandidateGate];
    const float* const Wo = weight_data[OutputGate];

    const float* const Uf = recurrent_data[ForgetGate];
    const float* const Ui = recurrent_data[InputGate];
    const float* const Ug = recurrent_data[CandidateGate];
    const float* const Uo = recurrent_data[OutputGate];

    vector<float> gate_preactivations(size_t(batch_size) * size_t(GateCount * H));

    #pragma omp parallel for
    for (Index b = 0; b < batch_size; ++b)
    {
        float* zf = gate_preactivations.data() + b * GateCount * H;
        float* zi = zf + H;
        float* zg = zi + H;
        float* zo = zg + H;

        for (Index t = 0; t < T; ++t)
        {
            const float* xt = x + (b * T + t) * F;
            const float* h_prev = t > 0 ? hidden + (b * T + t - 1) * H : nullptr;
            const float* c_prev = t > 0 ? cells + (b * T + t - 1) * H : nullptr;
            const Index step = (b * T + t) * H;

            copy_n(bf, H, zf);
            copy_n(bi, H, zi);
            copy_n(bg, H, zg);
            copy_n(bo, H, zo);

            for (Index k = 0; k < F; ++k)
            {
                const float xk = xt[k];
                const Index row = k * H;

                #pragma omp simd
                for (Index h = 0; h < H; ++h)
                {
                    zf[h] += xk * Wf[row + h];
                    zi[h] += xk * Wi[row + h];
                    zg[h] += xk * Wg[row + h];
                    zo[h] += xk * Wo[row + h];
                }
            }

            if (h_prev)
            {
                for (Index j = 0; j < H; ++j)
                {
                    const float hp = h_prev[j];
                    const Index row = j * H;

                    #pragma omp simd
                    for (Index h = 0; h < H; ++h)
                    {
                        zf[h] += hp * Uf[row + h];
                        zi[h] += hp * Ui[row + h];
                        zg[h] += hp * Ug[row + h];
                        zo[h] += hp * Uo[row + h];
                    }
                }
            }

            if (standard_gates)
            {
#ifdef EIGEN_USE_MKL_ALL
                #pragma omp simd
                for (Index h = 0; h < H; ++h)
                {
                    zf[h] = -zf[h];
                    zi[h] = -zi[h];
                    zo[h] = -zo[h];
                }
                vsExp(MKL_INT(H), zf, zf);
                vsExp(MKL_INT(H), zi, zi);
                vsExp(MKL_INT(H), zo, zo);
                vsTanh(MKL_INT(H), zg, zg);

                #pragma omp simd
                for (Index h = 0; h < H; ++h)
                {
                    const float f = 1.0f / (1.0f + zf[h]);
                    const float i = 1.0f / (1.0f + zi[h]);
                    const float g = zg[h];
                    const float o = 1.0f / (1.0f + zo[h]);
                    const float c = f * (c_prev ? c_prev[h] : 0.0f) + i * g;
                    f_gate[step + h] = f; i_gate[step + h] = i;
                    g_gate[step + h] = g; o_gate[step + h] = o;
                    cells[step + h] = c;
                }
                vsTanh(MKL_INT(H), cells + step, cell_act + step);

                #pragma omp simd
                for (Index h = 0; h < H; ++h)
                {
                    const float h_value = o_gate[step + h] * cell_act[step + h];
                    hidden[step + h] = h_value;
                    if (return_sequences) y[step + h] = h_value;
                }
#else
                #pragma omp simd
                for (Index h = 0; h < H; ++h)
                {
                    const float f = sigmoid_value(zf[h]);
                    const float i = sigmoid_value(zi[h]);
                    const float g = tanhf(zg[h]);
                    const float o = sigmoid_value(zo[h]);
                    const float c = f * (c_prev ? c_prev[h] : 0.0f) + i * g;
                    const float a = tanhf(c);
                    const float h_value = o * a;

                    f_gate[step + h] = f; i_gate[step + h] = i;
                    g_gate[step + h] = g; o_gate[step + h] = o;
                    cells[step + h] = c; cell_act[step + h] = a;
                    hidden[step + h] = h_value;
                    if (return_sequences) y[step + h] = h_value;
                }
#endif
            }
            else
            {
                update_cell(activation_function, recurrent_activation_function, H, zf, c_prev,
                            cells + step, hidden + step, kept_rows(step));
                if (return_sequences) copy_n(hidden + step, H, y + step);
            }
        }

        if (!return_sequences)
            copy_n(hidden + (b * T + T - 1) * H, H, y + b * H);
    }
}

void LSTM::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    auto& gradients = bp.slots[layer];
    if (gradients.size() <= CudnnInputSequenceDelta) return;

    const auto& slots = fp.slots[layer];
    const TensorView& input = fp.inputs[layer][Input];
    const TensorView& output_delta = bp.output_deltas[layer];
    if (!input.get_data() || !output_delta.get_data() || input.get_shape()[0] == 0
        || get_time_steps() == 0 || output_features == 0)
        return;

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        const auto weight_views = cudnn_gate_pairs(weight_gradients, &recurrent_weight_gradients);
        const auto bias_views = cudnn_gate_pairs(bias_gradients);
        // A frozen layer names no gradient regions, and cuDNN computes the data delta alone.
        const int gradient_regions = get_is_trainable() ? 2 * GateCount : 0;
        return cudnn.drive_cudnn_backward_(cudnn_dims(), {gradient_regions, weight_views.data(), bias_views.data()},
                                           input, output_delta, slots[CudnnInputSequence], slots[CudnnOutputSequence],
                                           gradients[InputDelta], gradients[CudnnOutputSequenceDelta],
                                           gradients[CudnnInputSequenceDelta], fp.layer_state_storage[layer],
                                           bp.layer_scratch_storage[layer]);
    }
#endif

#ifdef OPENNN_HAS_ONEDNN
    if (uses_onednn(input, slots))
        return apply_delta_onednn(input, output_delta, gradients[InputDelta],
                                  fp.layer_state_storage[layer], bp.layer_scratch_storage[layer]);
#endif

    apply_delta_cpu(input, output_delta, slots, gradients);
}

void LSTM::apply_delta_cpu(const TensorView& input, const TensorView& output_delta,
                           const vector<TensorView>& slots, vector<TensorView>& backward_slots) const
{
    TensorView& input_delta = backward_slots[InputDelta];

    // A frozen layer passes the delta back and leaves its gradients as they are.
    const bool trains = get_is_trainable();

    const Index B = input.get_shape()[0];
    const Index F = get_input_features();
    const Index H = output_features;
    const Index T = get_time_steps();
    const Index width = GateCount * H;

    const float* x = input.as<float>();
    const float* dy = output_delta.as<float>();
    float* const dx = input_delta.empty() ? nullptr : input_delta.as<float>();

    const float* f_gate = slots[ForgetGates].as<float>();
    const float* i_gate = slots[InputGates].as<float>();
    const float* g_gate = slots[CandidateGates].as<float>();
    const float* o_gate = slots[OutputGates].as<float>();
    const float* cells = slots[CellStates].as<float>();
    const float* hidden = slots[HiddenStates].as<float>();
    const float* activated = slots[CellActivations].as<float>();

    const bool use_gemm = uses_gemm(H);
    const bool standard = !use_gemm && standard_activations();

    using GateRows = array<float*, GateCount>;

    const auto upstream = [&](Index b, Index t) -> const float*
    {
        if (return_sequences) return dy + (b * T + t) * H;
        return t == T - 1 ? dy + b * H : nullptr;
    };

    // The cell state before the first step. Read through a row pointer that is never null, it
    // leaves standard the only condition in the scalar path's cell loop, so GCC versions the loop
    // on it and vectorizes the standard gates; a null check spent the versioning budget instead.
    const vector<float> zero_row(H, 0.0f);

    // Differentiate one cell, previous being its state one step back, and propagate its state
    // gradient to the preceding time step.
    const auto differentiate = [=, this](Index j, float previous, float dh, float& dc_next)
    {
        const float f = f_gate[j], i = i_gate[j], g = g_gate[j], o = o_gate[j];
        const float a = activated[j];

        const auto derivative = [&](float y) {
            return standard ? 1.0f - y * y : activation_derivative_from_output_value(activation_function, y);
        };

        const auto recurrent_derivative = [&](float y) {
            return standard ? y * (1.0f - y)
                            : activation_derivative_from_output_value(recurrent_activation_function, y);
        };

        const float dc = dh * o * derivative(a) + dc_next;
        dc_next = dc * f;

        array<float, GateCount> d;

        d[ForgetGate]    = dc * previous * recurrent_derivative(f);
        d[InputGate]     = dc * g * recurrent_derivative(i);
        d[CandidateGate] = dc * i * derivative(g);
        d[OutputGate]    = dh * a * recurrent_derivative(o);

        return d;
    };

    if (use_gemm)
    {
        using Stride = Eigen::OuterStride<>;
        using ConstStep = Eigen::Map<const MatrixR, 0, Stride>;

        const MatrixR U = pack_gates(recurrent_weights);

        // The columns of dU that the team splits, none for a frozen layer.
        const Index gradient_width = trains ? width : 0;
        MatrixR dU = MatrixR::Zero(H, gradient_width);
        MatrixR dh = MatrixR::Zero(B, H);
        MatrixR dc = MatrixR::Zero(B, H);
        MatrixR all_d(B * T, width);

        // One team for the whole pass, each step's two products split over it,
        // dU by columns and the next step's dh by rows, every block a product
        // Eigen keeps on the calling thread, as it does inside a parallel
        // region. Left whole, a product sizes its own team from its shape, a
        // smaller one at small batches, and libgomp ends and starts threads
        // whenever a region asks for another team size: measured 170 times
        // slower at batch 32 on 20 threads. A block of dh packs all of U, and
        // one of dU all of the step's hidden states, so blocks are at least
        // 16 rows and 32 columns.
        #pragma omp parallel
        {
            const Index team = omp_get_num_threads();
            const Index member = omp_get_thread_num();

            const Index column_block = max(Index(32), ((width + team - 1) / team + 7) / 8 * 8);
            const Index first_column = min(gradient_width, member * column_block);
            const Index columns = min(gradient_width, first_column + column_block) - first_column;

            const Index row_block = max(Index(16), (B + team - 1) / team);
            const Index first_row = min(B, member * row_block);
            const Index rows = min(B, first_row + row_block) - first_row;

            for (Index t = T; t-- > 0;)
            {
                #pragma omp for schedule(static)
                for (Index b = 0; b < B; ++b)
                {
                    const Index step = (b * T + t) * H;
                    const float* extra = upstream(b, t);
                    const float* previous_cell = t > 0 ? cells + step - H : zero_row.data();
                    float* const row = all_d.data() + (b * T + t) * width;

                    for (Index h = 0; h < H; ++h)
                    {
                        const float delta = dh(b, h) + (extra ? extra[h] : 0.0f);
                        const auto gates = differentiate(step + h, previous_cell[h], delta, dc(b, h));

                        for (Index gate = 0; gate < GateCount; ++gate)
                            row[gate * H + h] = gates[gate];
                    }
                }

                if (t == 0) break;

                const ConstStep d(all_d.data() + t * width, B, width, Stride(T * width));

                if (columns > 0)
                    dU.middleCols(first_column, columns).noalias()
                        += ConstStep(hidden + (t - 1) * H, B, H, Stride(T * H)).transpose()
                         * d.middleCols(first_column, columns);

                if (rows > 0)
                    dh.middleRows(first_row, rows).noalias() = d.middleRows(first_row, rows) * U.transpose();

                // The next step reads every row of dh.
                #pragma omp barrier
            }
        }

        if (dx)
        {
            const MatrixR W = pack_gates(weights);

            Eigen::Map<MatrixR>(dx, B * T, F).noalias() = all_d * W.transpose();
        }

        if (!trains) return;

        const Eigen::Map<const MatrixR> all_x(x, B * T, F);

        const MatrixR dW = all_x.transpose() * all_d;
        const VectorR db = all_d.colwise().sum().transpose();

        unpack_gates(weight_gradients, dW.data());
        unpack_gates(recurrent_weight_gradients, dU.data());
        unpack_gates(bias_gradients, db.data());
        return;
    }

    const auto W = gate_data<const float>(weights);
    const auto U = gate_data<const float>(recurrent_weights);

    const int threads = omp_get_max_threads();

    // Each thread owns consecutive blocks for db, dW and dU, in gate order.
    const Index w_offset = width;
    const Index u_offset = w_offset + F * width;
    const Index per_thread = u_offset + H * width;

    vector<float> partials(size_t(threads) * size_t(per_thread), 0.0f);

    float* dh_all = backward_slots[HiddenDeltaScratch].as<float>();
    float* dc_all = backward_slots[CellDeltaScratch].as<float>();

    const GateRows scratch = {backward_slots[ForgetGateDeltaScratch].as<float>(),
                              backward_slots[InputGateDeltaScratch].as<float>(),
                              backward_slots[CandidateGateDeltaScratch].as<float>(),
                              backward_slots[OutputGateDeltaScratch].as<float>()};

    #pragma omp parallel for
    for (Index b = 0; b < B; ++b)
    {
        float* partial = partials.data() + size_t(omp_get_thread_num()) * size_t(per_thread);
        float* dh = dh_all + b * H;
        float* dc = dc_all + b * H;

        fill_n(dh, H, 0.0f);
        fill_n(dc, H, 0.0f);

        GateRows d, dW, dU;

        for (Index gate = 0; gate < GateCount; ++gate)
        {
            d[gate] = scratch[gate] + b * H;
            dW[gate] = partial + w_offset + gate * F * H;
            dU[gate] = partial + u_offset + gate * H * H;
        }

        // Local pointers keep the inner loops vectorisable without OpenMP structured bindings.
        float *df = d[ForgetGate], *di = d[InputGate], *dg = d[CandidateGate], *dout = d[OutputGate];
        float *gwf = dW[ForgetGate], *gwi = dW[InputGate], *gwg = dW[CandidateGate], *gwo = dW[OutputGate];
        float *guf = dU[ForgetGate], *gui = dU[InputGate], *gug = dU[CandidateGate], *guo = dU[OutputGate];

        const float *wf = W[ForgetGate], *wi = W[InputGate], *wg = W[CandidateGate], *wo = W[OutputGate];
        const float *uf = U[ForgetGate], *ui = U[InputGate], *ug = U[CandidateGate], *uo = U[OutputGate];

        for (Index t = T; t-- > 0;)
        {
            const Index step = b * T + t;
            const float* previous = t > 0 ? hidden + (step - 1) * H : nullptr;
            const float* previous_cell = t > 0 ? cells + (step - 1) * H : zero_row.data();

            if (const float* extra = upstream(b, t))
                for (Index h = 0; h < H; ++h) dh[h] += extra[h];

            #pragma omp simd
            for (Index h = 0; h < H; ++h)
            {
                const auto gates = differentiate(step * H + h, previous_cell[h], dh[h], dc[h]);

                df[h]   = gates[ForgetGate];
                di[h]   = gates[InputGate];
                dg[h]   = gates[CandidateGate];
                dout[h] = gates[OutputGate];

                partial[ForgetGate * H + h]    += df[h];
                partial[InputGate * H + h]     += di[h];
                partial[CandidateGate * H + h] += dg[h];
                partial[OutputGate * H + h]    += dout[h];
            }

            for (Index k = 0; k < F; ++k)
            {
                const float value = x[step * F + k];
                float sum = 0.0f;

                #pragma omp simd reduction(+:sum)
                for (Index h = 0; h < H; ++h)
                {
                    const Index j = k * H + h;

                    gwf[j] += value * df[h];
                    gwi[j] += value * di[h];
                    gwg[j] += value * dg[h];
                    gwo[j] += value * dout[h];

                    if (dx)
                        sum += df[h] * wf[j] + di[h] * wi[j]
                             + dg[h] * wg[j] + dout[h] * wo[j];
                }

                if (dx) dx[step * F + k] = sum;
            }

            for (Index k = 0; k < H; ++k)
            {
                const float value = previous ? previous[k] : 0.0f;
                float sum = 0.0f;

                #pragma omp simd reduction(+:sum)
                for (Index h = 0; h < H; ++h)
                {
                    const Index j = k * H + h;

                    if (previous)
                    {
                        guf[j] += value * df[h];
                        gui[j] += value * di[h];
                        gug[j] += value * dg[h];
                        guo[j] += value * dout[h];
                    }

                    sum += df[h] * uf[j] + di[h] * ui[j]
                         + dg[h] * ug[j] + dout[h] * uo[j];
                }

                dh[k] = sum;
            }
        }
    }

    // The steps' loops add each thread's gradient terms as they go, beside
    // the delta; a frozen layer drops them here.
    if (!trains) return;

    // Preserve the per-thread summation order for every gradient element.
    const auto reduce = [&](const GateRows& gradients, Index offset, Index count)
    {
        for (int tid = 0; tid < threads; ++tid)
        {
            const float* src = partials.data() + size_t(tid) * size_t(per_thread) + offset;

            for (Index gate = 0; gate < GateCount; ++gate)
            {
                Eigen::Map<VectorR> dst(gradients[gate], count);
                const Eigen::Map<const VectorR> share(src + gate * count, count);
                if (tid == 0) dst = share;
                else dst += share;
            }
        }
    };

    reduce(gate_data<float>(bias_gradients), 0, H);
    reduce(gate_data<float>(weight_gradients), w_offset, F * H);
    reduce(gate_data<float>(recurrent_weight_gradients), u_offset, H * H);
}

LSTM::LSTM(const Shape& new_input_shape,
           const Shape& new_output_shape,
           const string& new_activation_function,
           const string& new_recurrent_activation_function,
           const string& new_label)
    : Layer(LayerType::LSTM)
{
    set(new_input_shape,
        new_output_shape,
        new_activation_function,
        new_recurrent_activation_function,
        new_label);
}

vector<TensorSpec> LSTM::get_forward_specs(Index batch_size) const
{
    const Index T = get_time_steps();
    const bool cuda = get_compute_device() == Device::CUDA;
    // cuDNN and oneDNN keep their gates and cell states in the layer state.
    Shape gate_shape = cuda ? Shape{} : Shape{batch_size, T, output_features};
#ifdef OPENNN_HAS_ONEDNN
    if (!cuda && output_features >= ONEDNN_MIN_FEATURES && compute_dtype == Type::FP32
        && standard_activations() && !getenv("OPENNN_NO_ONEDNN_LSTM"))
        gate_shape = {};
#endif
    const CudnnSequenceSpecs cudnn_specs = cudnn_sequence_specs(
        batch_size, T, get_input_features(), output_features, return_sequences, cuda, compute_dtype);

    // The GEMM path writes the gates and the cell activation for the backward
    // pass only; the per-sample kernels write them in inference as well.
    const ForwardSlotKind gate_kind = uses_gemm(output_features)
        ? ForwardSlotKind::TrainingOnly
        : ForwardSlotKind::Pooled;

    return {
        {gate_shape,      compute_dtype, gate_kind},
        {gate_shape,      compute_dtype, gate_kind},
        {gate_shape,      compute_dtype, gate_kind},
        {gate_shape,      compute_dtype, gate_kind},
        {gate_shape,      compute_dtype},
        {gate_shape,      compute_dtype},
        {gate_shape,      compute_dtype, gate_kind},
        cudnn_specs.input_sequence,
        cudnn_specs.output_sequence,
        cudnn_specs.output,
    };
}

vector<TensorSpec> LSTM::get_backward_specs(Index batch_size) const
{
    if (!can_train()) return {};

    // The step scratches are the per-sample kernels'; the GEMM path keeps its
    // deltas in matrices of its own, cuDNN has its sequence gradient copies,
    // and oneDNN keeps one slice's per thread in its scratch.
    const bool cuda = get_compute_device() == Device::CUDA;
    const bool per_sample = !cuda && !uses_gemm(output_features);
    const Shape input_delta_shape = Shape{batch_size}.append(get_input_shape());
    const Shape scratch_shape = per_sample ? Shape{batch_size, output_features} : Shape{};
    const CudnnSequenceSpecs cudnn_specs = cudnn_sequence_specs(
        batch_size, get_time_steps(), get_input_features(), output_features, return_sequences, cuda, compute_dtype);

    return {
        {input_delta_shape, compute_dtype},
        {scratch_shape,     compute_dtype},
        {scratch_shape,     compute_dtype},
        {scratch_shape,     compute_dtype},
        {scratch_shape,     compute_dtype},
        {scratch_shape,     compute_dtype},
        {scratch_shape,     compute_dtype},
        cudnn_specs.output_sequence,
        cudnn_specs.input_sequence,
    };
}

void LSTM::set(const Shape& new_input_shape,
               const Shape& new_output_shape,
               const string& new_activation_function,
               const string& new_recurrent_activation_function,
               const string& new_label)
{
    mark_parameter_layout_changed();
    set_label(new_label);
    set_activation_function(new_activation_function);
    set_recurrent_activation_function(new_recurrent_activation_function);

    check_input_rank(new_input_shape);
    check_rank(new_output_shape, {1}, "LSTM", "output");
    throw_if(!new_input_shape.empty() && new_output_shape.empty(),
             "LSTM \"{}\": the output shape, the number of hidden units, is missing.", new_label);

    input_shape = new_input_shape;
    output_features = new_output_shape.empty() ? 0 : new_output_shape[0];
}

void LSTM::set_output_shape(const Shape& new_output_shape)
{
    mark_parameter_layout_changed();
    check_rank(new_output_shape, {1, 2}, "LSTM", "output");
    throw_if(new_output_shape.get_rank() == 2 && !input_shape.empty()
             && new_output_shape[0] != get_time_steps(),
             "LSTM: an output sequence of {} steps does not match the input's {}.",
             new_output_shape[0], get_time_steps());
    output_features = new_output_shape.empty() ? 0 : new_output_shape.back();
}

void LSTM::set_activation_function(const string& new_activation_function)
{
    const ActivationFunction function = activation_function_from_string(new_activation_function);

    using enum ActivationFunction;
    throw_if(!is_one_of(function, Identity, Sigmoid, Tanh, ReLU),
             "LSTM: unsupported activation function \"{}\".", new_activation_function);

    activation_function = function;
}

void LSTM::set_recurrent_activation_function(const string& new_recurrent_activation_function)
{
    const ActivationFunction function = activation_function_from_string(new_recurrent_activation_function);

    using enum ActivationFunction;
    throw_if(!is_one_of(function, Identity, Sigmoid, Tanh, ReLU),
             "LSTM: unsupported recurrent activation function \"{}\".",
                    new_recurrent_activation_function);

    recurrent_activation_function = function;
}

void LSTM::read_JSON_body(const Json* lstm_layer_element)
{
    set_activation_function(read_json_string(lstm_layer_element, "Activation"));
    set_recurrent_activation_function(read_json_string(lstm_layer_element, "RecurrentActivation"));

    // The output dimensions are read before the flag that decides their rank,
    // so the two must agree; a file without the flag takes it from them.
    const string output_dimensions = read_json_string(lstm_layer_element, "OutputDimensions");
    const Shape output_shape = string_to_shape(output_dimensions);
    return_sequences = read_json_bool(lstm_layer_element, "ReturnSequences", output_shape.get_rank() == 2);

    throw_if(get_output_shape() != output_shape,
             "LSTM \"{}\": OutputDimensions \"{}\" do not agree with ReturnSequences {}.",
             get_label(), output_dimensions, return_sequences);
}

void LSTM::write_JSON_body(Json& json) const
{
    json.set("Activation", activation_function_to_string(activation_function));
    json.set("RecurrentActivation", activation_function_to_string(recurrent_activation_function));
    json.set("ReturnSequences", return_sequences);
}

string LSTM::write_expression(const vector<string>& feature_names,
                              const vector<string>& output_names) const
{
    for (const Gates* gates : {&biases, &weights, &recurrent_weights})
        if (ranges::any_of(*gates, [](const TensorView& view) { return !view.get_data(); }))
            return {};

    const string act = activation_function_to_string(activation_function);
    const string ract = activation_function_to_string(recurrent_activation_function);

    const Index T = get_time_steps();
    const Index F = get_input_features();
    const Index H = output_features;

    const auto h_name = [&](Index t, Index j) -> string {
        const string internal = format("lstm_h_{}_{}", t, j);
        if (return_sequences)
        {
            const Index linear = t * H + j;
            if (linear < ssize(output_names)) return output_names[linear];
            return internal;
        }
        if (t == T - 1 && j < ssize(output_names)) return output_names[j];
        return internal;
    };

    ostringstream buf;
    buf.precision(10);

    constexpr array<char, GateCount> letters{'f', 'i', 'g', 'o'};

    for (Index t = 0; t < T; ++t)
    {
        for (Index j = 0; j < H; ++j)
        {
            array<string, GateCount> gate;

            for (size_t g = 0; g < GateCount; ++g)
            {
                const VectorMap b = biases[g].as_vector();
                const MatrixMap W = weights[g].as_matrix();
                const MatrixMap U = recurrent_weights[g].as_matrix();

                gate[g] = format("lstm_{}_{}_{}", letters[g], t, j);
                buf << gate[g] << " = " << (g == CandidateGate ? act : ract) << "( " << b(j);

                for (Index k = 0; k < F; ++k)
                {
                    const Index feature_index = t * F + k;
                    if (feature_index < ssize(feature_names))
                        buf << " + (" << feature_names[feature_index] << "*" << W(k, j) << ")";
                }

                if (t > 0)
                    for (Index p = 0; p < H; ++p)
                        buf << " + (" << h_name(t - 1, p) << "*" << U(p, j) << ")";

                buf << " );\n";
            }

            const string c_var = format("lstm_c_{}_{}", t, j);

            if (t > 0)
                buf << c_var << " = (" << gate[ForgetGate] << " * lstm_c_" << (t - 1) << "_" << j
                    << ") + (" << gate[InputGate] << " * " << gate[CandidateGate] << ");\n";
            else
                buf << c_var << " = " << gate[InputGate] << " * " << gate[CandidateGate] << ";\n";

            buf << h_name(t, j) << " = " << gate[OutputGate] << " * " << act << "( " << c_var << " );\n";
        }
    }

    return buf.str();
}

}
