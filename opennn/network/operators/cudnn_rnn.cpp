// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/operators/cudnn_rnn.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/profiler.h"
#include "opennn/network/layers/kernel_recurrent.cuh"

#ifdef OPENNN_HAS_CUDA

namespace opennn
{

bool cudnn_rnn_supports_bf16()
{
    static const bool supported = []
    {
        CudnnDescriptor<cudnnRNNDescriptor_t> rnn_desc;
        CudnnDescriptor<cudnnDropoutDescriptor_t> dropout_desc;

        if (cudnnCreateRNNDescriptor(&rnn_desc.handle) != CUDNN_STATUS_SUCCESS)
            return false;
        rnn_desc.deleter = &cudnnDestroyRNNDescriptor;

        if (cudnnCreateDropoutDescriptor(&dropout_desc.handle) != CUDNN_STATUS_SUCCESS)
            return false;
        dropout_desc.deleter = &cudnnDestroyDropoutDescriptor;

        cudnnSetDropoutDescriptor(dropout_desc, device::get_cudnn_handle(),
                                  0.0f, nullptr, 0, 0ULL);

        // Smallest descriptor that still exercises the dtype: whatever the
        // shape, an unsupported data type is rejected here.
        const cudnnStatus_t status = cudnnSetRNNDescriptor_v8(
            rnn_desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM,
            CUDNN_RNN_SINGLE_INP_BIAS, CUDNN_UNIDIRECTIONAL, CUDNN_LINEAR_INPUT,
            CUDNN_DATA_BFLOAT16, CUDNN_DATA_FLOAT, CUDNN_TENSOR_OP_MATH,
            1, 1, 1, 1, dropout_desc, CUDNN_RNN_PADDED_IO_ENABLED);

        device::reset_last_error();
        return status == CUDNN_STATUS_SUCCESS;
    }();

    return supported;
}

static bool persist_env_enabled()
{
    static const bool enabled = env_flag_enabled("OPENNN_RNN_PERSIST", true);
    return enabled;
}

bool cudnn_rnn_time_major()
{
    static const bool enabled = env_flag_enabled("OPENNN_RNN_TIME_MAJOR", true);
    return enabled;
}

// cuDNN's inference workspace holds the input projection of every step at
// once -- 644 MiB for 24 steps of an LSTM at batch 8192 and width 128, the
// layer's largest allocation. Long inference sequences run instead in spans
// of steps that hand the hidden and cell state on, keeping the workspace near
// OPENNN_RNN_SPAN_MB (128 by default; 0 runs every sequence whole), read on
// every call so a test can lower it.
static Index inference_span_steps(Index workspace_bytes, Index time_steps)
{
    const Index budget = Index(env_int_or("OPENNN_RNN_SPAN_MB", 128)) << 20;
    if (budget <= 0 || workspace_bytes <= budget) return time_steps;
    const Index spans = (workspace_bytes + budget - 1) / budget;
    return (time_steps + spans - 1) / spans;
}

static Index cudnn_input_features(Index logical_features, bool persistent)
{
    static const bool pad_features = env_flag_enabled("OPENNN_RNN_PAD_FEATURES", true);
    return !persistent && cudnn_rnn_time_major() && pad_features
        ? ((logical_features + 7) / 8) * 8
        : logical_features;
}

static bool tensor_math_env_enabled()
{
    static const bool enabled = env_flag_enabled("OPENNN_RNN_TENSOR_MATH", false);
    return enabled;
}

// Which capture state the compute stream is in, asked after a call has already
// failed. cuDNN answers CUDNN_STATUS_INTERNAL_ERROR -- 4000 -- both when it
// declines a configuration and when the driver has torn the capture down under
// it, and those have different fixes: still Active means cuDNN refused on its
// own terms, Invalidated means something in the captured region did what
// capture forbids. Nothing samples the status before the call, so Invalidated
// narrows the cause to the captured region, not to one call inside it.
static cudaStreamCaptureStatus stream_capture_status()
{
    // Asked on the cold paths only -- a failed status, a topology change, a
    // shape-slot miss -- so the driver query never lands on the steady-state
    // forward. Do not gate it on CudaAllocationGrowthGuard: the two training
    // capture sites (optimizer.cpp:1521, :2021) open no such guard.
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(device::get_compute_stream(), &status) != cudaSuccess)
    {
        device::reset_last_error();
        return cudaStreamCaptureStatusNone;
    }
    return status;
}

static bool stream_is_capturing()
{
    return stream_capture_status() != cudaStreamCaptureStatusNone;
}

// Says what a cuDNN failure under capture actually means; reached only once a
// call has already failed, so the configuration string costs nothing. The code
// alone cost a full round of guesswork once -- the published reason for this
// family's missing graph was a hand-written string, and the first real error,
// 4000 from cudnnRNNForward, named nothing -- so the three readings are
// separated here and the descriptor set that produced them is printed too.
static void throw_cudnn_capture_failure(cudnnStatus_t status,
                                        const char* call,
                                        const string& configuration)
{
    const cudaStreamCaptureStatus capture = stream_capture_status();

    throw_if(capture == cudaStreamCaptureStatusActive,
             "{} returned cuDNN status {} while the compute stream was capturing a "
             "CUDA graph, and the capture is still valid -- cuDNN declined this "
             "configuration under capture rather than being poisoned by an earlier "
             "call. No amount of pre-warming changes that: what is left is a "
             "descriptor set cuDNN will capture -- OPENNN_RNN_PACKED_LAYOUT=1 and "
             "OPENNN_RNN_TIME_MAJOR=0 are the two that reach a different engine -- "
             "or no graph on this family. [{}]",
             call, int(status), configuration);

    throw_if(capture == cudaStreamCaptureStatusInvalidated,
             "{} returned cuDNN status {} and the CUDA graph capture is invalidated: "
             "something in the captured region did what capture forbids -- an "
             "allocation, a synchronization, or an event query. OpenNN's own launches "
             "in that region are status-checked at the launch site and did not throw, "
             "so {} itself is the first place to look. Run again with "
             "CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG=stderr to see which one. [{}]",
             call, int(status), call, configuration);
}

CudnnRnnShapeSlot& CudnnRnnState::cudnn_setup_(const CudnnRnnConfig& config,
                                               Index input_features,
                                               Index output_features,
                                               Index time_steps,
                                               Index batch_size,
                                               bool for_training) const
{
    BackendState& state = backend_state;
    if (!state.persist_algo_failed && persist_env_enabled())
    {
        try
        {
            return cudnn_setup_attempt_(config, input_features, output_features, time_steps,
                                        batch_size, for_training);
        }
        catch (const exception& error)
        {
            // While capturing there is nowhere to put a reconfiguration: the
            // rebuild below drops the RNN descriptor the capture is halfway
            // through using. Let the error reach the capture site, which falls
            // back to eager and re-runs this call with the state untouched.
            if (stream_is_capturing()) throw;

            if (env_flag_enabled("OPENNN_RNN_DEBUG", false))
                logging::warning() << "OpenNN cuDNN RNN: persistent algorithm unavailable: "
                     << error.what() << '\n';
            state.persist_algo_failed = true;
            state.rnn_desc.reset();
            state.cached_input_features = -1;
            state.cached_data_type = Type::Auto;
        }
    }
    return cudnn_setup_attempt_(config, input_features, output_features, time_steps,
                                batch_size, for_training);
}

CudnnRnnShapeSlot& CudnnRnnState::cudnn_setup_attempt_(const CudnnRnnConfig& config,
                                                       Index input_features,
                                                       Index output_features,
                                                       Index time_steps,
                                                       Index batch_size,
                                                       bool for_training) const
{
    BackendState& state = backend_state;
    const Index logical_F = input_features;
    const Index H = output_features;
    const Index T = time_steps;
    const bool is_lstm = (config.cell_mode == CUDNN_LSTM);
    const bool bf16 = config.data_type == Type::BF16;
    throw_if(!is_one_of(config.data_type, Type::FP32, Type::BF16),
             "cuDNN RNN supports FP32 or BF16 data.");

    // Answering here rather than at cudnnSetRNNDescriptor_v8, which reports a
    // bare NOT_SUPPORTED that names neither the dtype nor the runtime.
    throw_if(bf16 && !cudnn_rnn_supports_bf16(),
             "cuDNN {} does not implement BFLOAT16 recurrent layers; every math "
             "type and precision is rejected. Train this network in FP32, or "
             "link a cuDNN that supports it.",
             cudnnGetVersion());
    const cudnnDataType_t cudnn_data_type = bf16 ? CUDNN_DATA_BFLOAT16
                                                 : CUDNN_DATA_FLOAT;
    state.persist_algo_active = !state.persist_algo_failed
                             && persist_env_enabled()
                             && !bf16 && H <= 128
                             && (!is_lstm || batch_size < 512);
    const Index F = cudnn_input_features(logical_F,
                                         state.persist_algo_active);

    const bool topology_changed =
        state.cached_input_features  != F ||
        state.cached_output_features != H ||
        state.cached_data_type       != config.data_type ||
        state.rnn_desc == nullptr;

    // Reconfiguring inside a stream capture is not an option: the rebuild drops
    // and recreates the RNN descriptor the capture is recording against, and the
    // shape-slot branch below stages the sequence lengths with a pageable H2D
    // copy, which capture forbids outright. Everything here is meant to be warm
    // before cudaStreamBeginCapture; when it is not, say which half was cold.
    throw_if(topology_changed && stream_is_capturing(),
             "cuDNN RNN topology (F={}, H={}, {}) was not configured before the CUDA "
             "graph capture began, and reconfiguring inside a capture is illegal. "
             "Run one eager forward with this shape and dtype first.",
             F, H, bf16 ? "BF16" : "FP32");

    if (topology_changed)
    {
        const bool small_lstm = is_lstm && batch_size <= 64;
        const bool large_lstm = is_lstm && batch_size >= 512 && !bf16;
        state.double_bias = env_flag_enabled(
            "OPENNN_RNN_DOUBLE_BIAS",
            state.persist_algo_active || small_lstm || large_lstm);
        state.packed_layout = env_flag_enabled(
            "OPENNN_RNN_PACKED_LAYOUT", false) && !state.persist_algo_active;
        const bool use_default_math = env_flag_enabled(
            "OPENNN_RNN_DEFAULT_MATH", state.persist_algo_active || small_lstm);
        state.rnn_desc.reset();
        CHECK_CUDNN(cudnnCreateRNNDescriptor(&state.rnn_desc.handle));
        state.rnn_desc.deleter = &cudnnDestroyRNNDescriptor;

        if (!state.dropout_desc)
        {
            CHECK_CUDNN(cudnnCreateDropoutDescriptor(&state.dropout_desc.handle));
            state.dropout_desc.deleter = &cudnnDestroyDropoutDescriptor;
        }
        state.dropout_states.resize_bytes(0, Device::CUDA);
        CHECK_CUDNN(cudnnSetDropoutDescriptor(
            state.dropout_desc, device::get_cudnn_handle(),
             0.0f,
            nullptr,
            0,
             0ULL));

        CHECK_CUDNN(cudnnSetRNNDescriptor_v8(
            state.rnn_desc,
            state.persist_algo_active ? CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H
                                      : CUDNN_RNN_ALGO_STANDARD,
            config.cell_mode,
            state.double_bias ? CUDNN_RNN_DOUBLE_BIAS
                              : CUDNN_RNN_SINGLE_INP_BIAS,
            CUDNN_UNIDIRECTIONAL,
            CUDNN_LINEAR_INPUT,
            cudnn_data_type,
            CUDNN_DATA_FLOAT,
            use_default_math ? CUDNN_DEFAULT_MATH
            : tensor_math_env_enabled() ? CUDNN_TENSOR_OP_MATH
                                        : CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION,
            int(F),
            int(H),
              int(H),
            1,
            state.dropout_desc,
            state.packed_layout ? CUDNN_RNN_PADDED_IO_DISABLED
                                : CUDNN_RNN_PADDED_IO_ENABLED));

        size_t weight_bytes = 0;
        CHECK_CUDNN(cudnnGetRNNWeightSpaceSize(
            device::get_cudnn_handle(), state.rnn_desc, &weight_bytes));
        state.weight_space_bytes = Index(weight_bytes);
    }

    if (topology_changed)
        for (CudnnRnnShapeSlot& slot : state.shape_slots)
        {
            slot.batch = -1;
            slot.time  = -1;
        }

    int slot_index = -1;
    for (int s = 0; s < RNN_SHAPE_SLOTS; ++s)
        if (state.shape_slots[s].batch == batch_size && state.shape_slots[s].time == T)
            slot_index = s;

    if (slot_index >= 0 && for_training && !state.shape_slots[slot_index].training_ready)
    {
        CudnnRnnShapeSlot& slot = state.shape_slots[slot_index];
        size_t work_bytes = 0;
        size_t reserve_bytes = 0;
        CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
            device::get_cudnn_handle(), state.rnn_desc,
            CUDNN_FWD_MODE_TRAINING, slot.x_desc,
            &work_bytes, &reserve_bytes));
        slot.workspace_bytes = max(slot.workspace_bytes, Index(work_bytes));
        slot.reserve_space_bytes = Index(reserve_bytes);
        slot.training_ready = true;
    }

    if (slot_index < 0)
    {
        throw_if(stream_is_capturing(),
                 "cuDNN RNN shape (batch={}, T={}) has no warm descriptor slot, and "
                 "building one inside a CUDA graph capture is illegal -- it uploads "
                 "the sequence lengths from pageable host memory. Run one eager "
                 "forward at this shape first, or raise RNN_SHAPE_SLOTS above {}.",
                 batch_size, T, RNN_SHAPE_SLOTS);

        slot_index = 0;
        for (int s = 1; s < RNN_SHAPE_SLOTS; ++s)
        {
            if (state.shape_slots[slot_index].batch < 0) break;
            if (state.shape_slots[s].batch < 0
                || state.shape_slots[s].stamp < state.shape_slots[slot_index].stamp)
                slot_index = s;
        }
        CudnnRnnShapeSlot& slot = state.shape_slots[slot_index];
        slot.batch = batch_size;
        slot.time  = T;
        slot.input_features = F;
        slot.time_major = cudnn_rnn_time_major();

        slot.x_desc.reset();
        slot.y_desc.reset();
        CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&slot.x_desc.handle));
        slot.x_desc.deleter = &cudnnDestroyRNNDataDescriptor;
        CHECK_CUDNN(cudnnCreateRNNDataDescriptor(&slot.y_desc.handle));
        slot.y_desc.deleter = &cudnnDestroyRNNDataDescriptor;

        slot.seq_host.grow_to(batch_size * Index(sizeof(int32_t)));
        int32_t* seq_h = slot.seq_host.as<int32_t>();
        for (Index i = 0; i < batch_size; ++i) seq_h[i] = int32_t(T);

        slot.seq_dev.grow_to(batch_size * Index(sizeof(int32_t)));
        device::copy_async(slot.seq_dev.data(), seq_h,
                           batch_size * Index(sizeof(int32_t)),
                           device::CopyKind::HostToDevice,
                           device::get_compute_stream());

        void* const padding_fill = nullptr;
        const cudnnRNNDataLayout_t layout = state.packed_layout
            ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED
            : (slot.time_major ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED
                               : CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED);
        CHECK_CUDNN(cudnnSetRNNDataDescriptor(
            slot.x_desc, cudnn_data_type,
            layout,
            int(T), int(batch_size), int(F),
            seq_h, padding_fill));
        CHECK_CUDNN(cudnnSetRNNDataDescriptor(
            slot.y_desc, cudnn_data_type,
            layout,
            int(T), int(batch_size), int(H),
            seq_h, padding_fill));

        slot.h_desc.reset();
        if (is_lstm) slot.c_desc.reset();
        CHECK_CUDNN(cudnnCreateTensorDescriptor(&slot.h_desc.handle));
        slot.h_desc.deleter = &cudnnDestroyTensorDescriptor;
        if (is_lstm)
        {
            CHECK_CUDNN(cudnnCreateTensorDescriptor(&slot.c_desc.handle));
            slot.c_desc.deleter = &cudnnDestroyTensorDescriptor;
        }
        const int dimA[5]    = {1, int(batch_size), int(H), 1, 1};
        const int strideA[5] = {int(batch_size * H), int(H), 1, 1, 1};
        CHECK_CUDNN(cudnnSetTensorNdDescriptor(slot.h_desc, cudnn_data_type, 5, dimA, strideA));
        if (is_lstm)
            CHECK_CUDNN(cudnnSetTensorNdDescriptor(slot.c_desc, cudnn_data_type, 5, dimA, strideA));

        size_t work_bytes = 0;
        size_t reserve_bytes = 0;
        if (for_training)
            CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
                device::get_cudnn_handle(), state.rnn_desc,
                CUDNN_FWD_MODE_TRAINING, slot.x_desc,
                &work_bytes, &reserve_bytes));

        size_t inference_work_bytes = 0;
        CHECK_CUDNN(cudnnGetRNNTempSpaceSizes(
            device::get_cudnn_handle(), state.rnn_desc,
            CUDNN_FWD_MODE_INFERENCE, slot.x_desc,
            &inference_work_bytes, nullptr));

        slot.training_ready = for_training;
        slot.workspace_bytes = Index(max(work_bytes, inference_work_bytes));
        slot.reserve_space_bytes = Index(reserve_bytes);

    }

    state.shape_slots[slot_index].stamp = ++state.shape_stamp;

    state.cached_input_features  = F;
    state.cached_output_features = H;
    state.cached_data_type       = config.data_type;
    return state.shape_slots[slot_index];
}

void CudnnRnnState::cudnn_copy_weight_regions_(int num_linear_layers,
                                               Index input_features,
                                               Index output_features,
                                               const TensorView* const* matrices,
                                               const TensorView* const* vectors,
                                               Buffer& packed_weights,
                                               bool to_cudnn) const
{
    BackendState& state = backend_state;
    const int F = int(input_features);
    const int cudnn_F = int(state.cached_input_features);
    const int H = int(output_features);
    const int input_layers = num_linear_layers / 2;

    CudnnDescriptor<cudnnTensorDescriptor_t> matrix_desc;
    CudnnDescriptor<cudnnTensorDescriptor_t> bias_desc;
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&matrix_desc.handle));
    matrix_desc.deleter = &cudnnDestroyTensorDescriptor;
    CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc.handle));
    bias_desc.deleter = &cudnnDestroyTensorDescriptor;

    RnnCopySpec specs[RNN_COPY_MAX_REGIONS];
    int count = 0;
    for (int lin = 0; lin < num_linear_layers; ++lin)
    {
        void* cudnn_matrix = nullptr;
        void* cudnn_vector = nullptr;
        CHECK_CUDNN(cudnnGetRNNWeightParams(
            device::get_cudnn_handle(), state.rnn_desc, 0,
            size_t(state.weight_space_bytes), packed_weights.data(), lin,
            matrix_desc, &cudnn_matrix,
            bias_desc, &cudnn_vector));

        const int rows = lin < input_layers ? F : H;
        const int cudnn_rows = lin < input_layers ? cudnn_F : H;
        if (cudnn_matrix && matrices[lin]->get_data())
        {
            void* ours = const_cast<void*>(matrices[lin]->get_data());
            const int ours_bf16 = matrices[lin]->get_type() == Type::BF16;
            const int packed_bf16 = state.cached_data_type == Type::BF16;
            specs[count++] = to_cudnn
                ? RnnCopySpec{ours, cudnn_matrix, rows, H, 1, H, cudnn_rows,
                              ours_bf16, packed_bf16}
                : RnnCopySpec{cudnn_matrix, ours, H, rows, 1, cudnn_rows, H,
                              packed_bf16, ours_bf16};
        }
        if (cudnn_vector && vectors[lin] && vectors[lin]->get_data())
        {
            void* ours = const_cast<void*>(vectors[lin]->get_data());
            const int ours_bf16 = vectors[lin]->get_type() == Type::BF16;
            const int packed_bf16 = state.cached_data_type == Type::BF16;
            specs[count++] = to_cudnn
                ? RnnCopySpec{ours, cudnn_vector, 1, H, 0, 0, 0,
                              ours_bf16, packed_bf16}
                : RnnCopySpec{cudnn_vector, ours, 1, H, 0, 0, 0,
                              packed_bf16, ours_bf16};
        }
    }
    rnn_copy_regions_cuda(specs, count);
}

void CudnnRnnState::cudnn_pack_weights_(int num_linear_layers,
                                        Index input_features,
                                        Index output_features,
                                        const TensorView* const* weights,
                                        const TensorView* const* biases,
                                        Buffer& forward_state,
                                        uint64_t parameters_version) const
{
    PROFILE_SCOPE("rnn:pack_weights");
    const Index weight_space_bytes = backend_state.weight_space_bytes;
    forward_state.grow_to(get_aligned_bytes(weight_space_bytes));

    // Copying the weights into cuDNN's layout is pure data movement, and it
    // repeats on every forward pass even when nothing changed. Skip it when the
    // destination buffer, the shape and the network's parameter version all
    // still match what was packed last time. A version of 0 means the caller
    // could not tell us, so never trust the cache in that case.
    const bool packed_is_current =
        parameters_version != 0
        && backend_state.packed_parameters_version == parameters_version
        && backend_state.packed_weight_space == forward_state.data()
        && backend_state.packed_input_features == input_features
        && backend_state.packed_output_features == output_features;

    if (packed_is_current) return;

    const bool has_holes = backend_state.double_bias
                        || backend_state.cached_input_features != input_features;

    const bool already_zeroed =
        backend_state.zeroed_weight_space == forward_state.data()
        && backend_state.zeroed_weight_space_bytes == weight_space_bytes
        && backend_state.zeroed_input_features == input_features
        && backend_state.zeroed_double_bias == backend_state.double_bias;

    if (has_holes && !already_zeroed)
    {
        device::set_zero_async(forward_state.data(), weight_space_bytes,
                               device::get_compute_stream());

        backend_state.zeroed_weight_space = forward_state.data();
        backend_state.zeroed_weight_space_bytes = weight_space_bytes;
        backend_state.zeroed_input_features = input_features;
        backend_state.zeroed_double_bias = backend_state.double_bias;
    }
    cudnn_copy_weight_regions_(num_linear_layers, input_features, output_features,
                               weights, biases, forward_state, true);

    backend_state.packed_parameters_version = parameters_version;
    backend_state.packed_weight_space = forward_state.data();
    backend_state.packed_input_features = input_features;
    backend_state.packed_output_features = output_features;
}

void CudnnRnnState::cudnn_unpack_gradients_(int num_linear_layers,
                                            Index input_features,
                                            Index output_features,
                                            const TensorView* const* weight_gradients,
                                            const TensorView* const* bias_gradients,
                                            Buffer& backward_scratch) const
{
    PROFILE_SCOPE("rnn:unpack_gradients");
    cudnn_copy_weight_regions_(num_linear_layers, input_features, output_features,
                               weight_gradients, bias_gradients,
                               backward_scratch, false);
}

void CudnnRnnState::prepare_cudnn_forward_state_(Buffer& forward_state,
                                                 bool is_training,
                                                 const CudnnRnnShapeSlot& shape) const
{
    const Index reserve_offset = get_aligned_bytes(backend_state.weight_space_bytes);
    const Index reserve_bytes = is_training ? shape.reserve_space_bytes : 0;
    forward_state.grow_to(detail::checked_index_add(
        reserve_offset, reserve_bytes, "cuDNN RNN forward state"));
}

string CudnnRnnState::cudnn_rnn_configuration_(const CudnnRnnShapeSlot& shape,
                                               const char* mode) const
{
    const BackendState& state = backend_state;

    return format("algo={}, dtype={}, layout={}, bias={}, mode={}, T={}, N={}, F={}, "
                  "H={}, workspace={} B, reserve={} B, cuDNN {}",
                  state.persist_algo_active ? "PERSIST_STATIC_SMALL_H" : "STANDARD",
                  state.cached_data_type == Type::BF16 ? "BFLOAT16" : "FLOAT",
                  state.packed_layout ? "SEQ_MAJOR_PACKED"
                                      : shape.time_major ? "SEQ_MAJOR_UNPACKED"
                                                         : "BATCH_MAJOR_UNPACKED",
                  state.double_bias ? "DOUBLE" : "SINGLE_INP",
                  mode, shape.time, shape.batch, shape.input_features,
                  state.cached_output_features,
                  shape.workspace_bytes, shape.reserve_space_bytes,
                  cudnnGetVersion());
}

void CudnnRnnState::cudnn_rnn_forward_(const CudnnRnnShapeSlot& initial_shape,
                                       bool is_training, bool has_cell_state,
                                       const void* x, void* y,
                                       Buffer& forward_state,
                                       const function<CudnnRnnShapeSlot&()>& reconfigure,
                                       const CudnnRnnCarry& carry) const
{
    PROFILE_SCOPE("rnn:cudnn_forward");
    BackendState& state = backend_state;
    const CudnnRnnShapeSlot* selected_shape = &initial_shape;
    auto run_forward = [&]() {
        const CudnnRnnShapeSlot& shape = *selected_shape;
        void* workspace = shape.workspace_bytes > 0
            ? ensure_shared_scratch(size_t(shape.workspace_bytes))
            : nullptr;
        void* reserve = is_training && shape.reserve_space_bytes > 0
            ? forward_state.as<uint8_t>() + get_aligned_bytes(state.weight_space_bytes)
            : nullptr;
        return cudnnRNNForward(
            device::get_cudnn_handle(),
            state.rnn_desc,
            is_training ? CUDNN_FWD_MODE_TRAINING : CUDNN_FWD_MODE_INFERENCE,
            shape.seq_dev.as<int32_t>(),
            shape.x_desc, x,
            shape.y_desc, y,
            shape.h_desc, carry.hx, carry.hy,
            has_cell_state ? shape.c_desc : shape.h_desc,
            has_cell_state ? carry.cx : nullptr, has_cell_state ? carry.cy : nullptr,
            size_t(state.weight_space_bytes), forward_state.data(),
            size_t(shape.workspace_bytes), workspace,
            is_training ? size_t(shape.reserve_space_bytes) : 0,
            reserve);
    };

    cudnnStatus_t forward_status = run_forward();

    // The persistent-algorithm fallback rebuilds the descriptor and re-packs the
    // weights, which a capture cannot hold; declining it there leaves the state
    // exactly as the eager path will find it on the fallback pass.
    if (forward_status == CUDNN_STATUS_NOT_SUPPORTED && state.persist_algo_active
        && !stream_is_capturing())
    {
        state.persist_algo_failed = true;
        state.rnn_desc.reset();
        state.cached_input_features = -1;
        state.cached_data_type = Type::Auto;
        selected_shape = &reconfigure();
        forward_status = run_forward();
    }

    if (forward_status != CUDNN_STATUS_SUCCESS)
        throw_cudnn_capture_failure(forward_status, "cudnnRNNForward",
                                    cudnn_rnn_configuration_(*selected_shape,
                                                             is_training ? "TRAINING"
                                                                         : "INFERENCE"));
    CHECK_CUDNN(forward_status);
}

void CudnnRnnState::cudnn_rnn_backward_(const CudnnRnnShapeSlot& shape,
                                        bool has_cell_state,
                                        const void* x, const void* y, const void* dy,
                                        void* dx,
                                        const Buffer& forward_state,
                                        Buffer& backward_scratch) const
{
    PROFILE_SCOPE("rnn:cudnn_backward");
    BackendState& state = backend_state;
    const cudnnTensorDescriptor_t second_state_desc =
        has_cell_state ? shape.c_desc.handle : shape.h_desc.handle;
    void* workspace = shape.workspace_bytes > 0
        ? ensure_shared_scratch(size_t(shape.workspace_bytes))
        : nullptr;
    void* reserve = shape.reserve_space_bytes > 0
        ? static_cast<uint8_t*>(forward_state.data()) + get_aligned_bytes(state.weight_space_bytes)
        : nullptr;

    const cudnnStatus_t backward_data_status = cudnnRNNBackwardData_v8(
        device::get_cudnn_handle(),
        state.rnn_desc,
        shape.seq_dev.as<int32_t>(),
        shape.y_desc, y, dy,
        shape.x_desc, dx,
        shape.h_desc, nullptr, nullptr, nullptr,
        second_state_desc, nullptr, nullptr, nullptr,
        size_t(state.weight_space_bytes), forward_state.data(),
        size_t(shape.workspace_bytes), workspace,
        size_t(shape.reserve_space_bytes), reserve);

    if (backward_data_status != CUDNN_STATUS_SUCCESS)
        throw_cudnn_capture_failure(backward_data_status, "cudnnRNNBackwardData_v8",
                                    cudnn_rnn_configuration_(shape, "BACKWARD_DATA"));
    CHECK_CUDNN(backward_data_status);

    backward_scratch.grow_to(state.weight_space_bytes);
    device::set_zero_async(backward_scratch.data(), state.weight_space_bytes,
                           device::get_compute_stream());

    const cudnnStatus_t backward_weights_status = cudnnRNNBackwardWeights_v8(
        device::get_cudnn_handle(),
        state.rnn_desc,
        CUDNN_WGRAD_MODE_ADD,
        shape.seq_dev.as<int32_t>(),
        shape.x_desc, x,
        shape.h_desc, nullptr,
        shape.y_desc, y,
        size_t(state.weight_space_bytes), backward_scratch.data(),
        size_t(shape.workspace_bytes), workspace,
        size_t(shape.reserve_space_bytes), reserve);

    if (backward_weights_status != CUDNN_STATUS_SUCCESS)
        throw_cudnn_capture_failure(backward_weights_status,
                                    "cudnnRNNBackwardWeights_v8",
                                    cudnn_rnn_configuration_(shape, "BACKWARD_WEIGHTS"));
    CHECK_CUDNN(backward_weights_status);
}

CudnnRnnShapeSlot& CudnnRnnState::ensure_cudnn_setup_(const CudnnRnnDims& dims,
                                                     Index batch_size, Index time_steps,
                                                     bool for_training) const
{
    return cudnn_setup_(dims.config, dims.input_features, dims.output_features,
                        time_steps, batch_size, for_training);
}

void CudnnRnnState::drive_cudnn_forward_(const CudnnRnnDims& dims, WeightLayout weights,
                                         const TensorView& input,
                                         TensorView& sequence_output,
                                         TensorView& output,
                                         TensorView& cudnn_input_sequence,
                                         TensorView& cudnn_output_sequence,
                                         Buffer& forward_state,
                                         bool is_training,
                                         uint64_t parameters_version) const
{
    const Index batch_size = input.get_shape()[0];
    const auto backend_lock = lock_backend_state();

    const auto prepare = [&]() -> CudnnRnnShapeSlot& {
        CudnnRnnShapeSlot& shape = ensure_cudnn_setup_(dims, batch_size, dims.time_steps,
                                                       is_training);
        prepare_cudnn_forward_state_(forward_state, is_training, shape);
        cudnn_pack_weights_(weights.count, dims.input_features, dims.output_features,
                           weights.matrices, weights.biases, forward_state, parameters_version);
        return shape;
    };
    CudnnRnnShapeSlot& shape = prepare();
    // Copied: the span setups below may recycle the slot `shape` refers to.
    const bool time_major = shape.time_major;
    const Index cudnn_features = shape.input_features;

    const void* x_data = input.get_data();
    void* y_data = sequence_output.get_data();
    if (time_major)
    {
        PROFILE_SCOPE("rnn:transpose_input");
        input.dispatch([&]<typename Scalar>()
        {
            batch_time_to_time_batch_padded_cuda<Scalar>(
                batch_size, dims.time_steps, dims.input_features, cudnn_features,
                input.as<Scalar>(), cudnn_input_sequence.as<Scalar>());
        });
        x_data = cudnn_input_sequence.get_data();
        y_data = cudnn_output_sequence.get_data();
    }

    const Index T = dims.time_steps;
    const Index span = is_training || !time_major || backend_state.persist_algo_active
        ? T : inference_span_steps(shape.workspace_bytes, T);
    // Without sequences the last span's hidden state is the output itself.
    const bool output_written = span < T && !dims.return_sequences;

    if (span == T)
        cudnn_rnn_forward_(shape, is_training, dims.has_cell_state,
                           x_data, y_data, forward_state, prepare);
    else
    {
        PROFILE_SCOPE("rnn:inference_spans");
        const size_t element = size_t(input.byte_size() / input.size());
        const size_t state_bytes = size_t(batch_size * dims.output_features) * element;
        // Two (h, c) pairs, one read and one written by each span.
        char* const carry = ensure_workspace<char>(device::GraphWorkspaceKind::RnnCarry,
                                                   Index(4 * state_bytes));
        const auto h = [&](Index k) { return carry + size_t(k % 2) * 2 * state_bytes; };
        const auto c = [&](Index k) { return h(k) + state_bytes; };

        for (Index first = 0, k = 0; first < T; first += span, ++k)
        {
            const Index steps = min(span, T - first);
            const bool last = first + steps == T;
            CudnnRnnShapeSlot& part = ensure_cudnn_setup_(dims, batch_size, steps, false);
            const CudnnRnnCarry state{first ? h(k - 1) : nullptr,
                                      last && output_written ? output.get_data() : h(k),
                                      first ? c(k - 1) : nullptr,
                                      last ? nullptr : c(k)};
            cudnn_rnn_forward_(part, false, dims.has_cell_state,
                               static_cast<const char*>(x_data)
                                   + size_t(first * batch_size * cudnn_features) * element,
                               static_cast<char*>(y_data)
                                   + size_t(first * batch_size * dims.output_features) * element,
                               forward_state, [&]() -> CudnnRnnShapeSlot& { return part; },
                               state);
        }
    }

    if (output_written) return;

    if (dims.return_sequences && time_major)
    {
        PROFILE_SCOPE("rnn:transpose_output");
        output.dispatch([&]<typename Scalar>()
        {
            time_batch_to_batch_time_cuda<Scalar>(
                batch_size, dims.time_steps, dims.output_features,
                cudnn_output_sequence.as<Scalar>(), output.as<Scalar>());
        });
    }
    else if (dims.return_sequences)
        copy(sequence_output, output);
    else if (time_major)
        output.dispatch([&]<typename Scalar>()
        {
            gather_time_major_slice_cuda<Scalar>(
                batch_size, dims.time_steps, dims.output_features, dims.time_steps - 1,
                cudnn_output_sequence.as<Scalar>(), output.as<Scalar>());
        });
    else
        output.dispatch([&]<typename Scalar>()
        {
            gather_time_slice_cuda<Scalar>(
                batch_size, dims.time_steps, dims.output_features, dims.time_steps - 1,
                sequence_output.as<Scalar>(), output.as<Scalar>());
        });
}

void CudnnRnnState::drive_cudnn_backward_(const CudnnRnnDims& dims, WeightLayout gradients,
                                          const TensorView& input,
                                          const TensorView& sequence_output,
                                          const TensorView& output_delta,
                                          const TensorView& cudnn_input_sequence,
                                          const TensorView& cudnn_output_sequence,
                                          TensorView& input_delta,
                                          TensorView& sequence_delta_scratch,
                                          TensorView& input_delta_scratch,
                                          const Buffer& forward_state,
                                          Buffer& backward_scratch) const
{
    const Index batch_size = input.get_shape()[0];
    const Index H = dims.output_features;
    const Index T = dims.time_steps;
    const auto backend_lock = lock_backend_state();

    CudnnRnnShapeSlot& shape = ensure_cudnn_setup_(dims, batch_size, T, true);

    const void* dy_data = output_delta.get_data();
    if (dims.return_sequences && shape.time_major)
    {
        PROFILE_SCOPE("rnn:transpose_delta");
        output_delta.dispatch([&]<typename Scalar>()
        {
            batch_time_to_time_batch_cuda<Scalar>(
                batch_size, T, H,
                output_delta.as<Scalar>(), sequence_delta_scratch.as<Scalar>());
        });
        dy_data = sequence_delta_scratch.get_data();
    }
    else if (!dims.return_sequences)
    {
        device::set_zero_async(sequence_delta_scratch.get_data(),
                               sequence_delta_scratch.byte_size(),
                               device::get_compute_stream());
        output_delta.dispatch([&]<typename Scalar>()
        {
            if (shape.time_major)
                scatter_time_major_slice_cuda<Scalar>(
                    batch_size, T, H, T - 1,
                    output_delta.as<Scalar>(), sequence_delta_scratch.as<Scalar>());
            else
                scatter_time_slice_cuda<Scalar>(
                    batch_size, T, H, T - 1,
                    output_delta.as<Scalar>(), sequence_delta_scratch.as<Scalar>());
        });
        dy_data = sequence_delta_scratch.get_data();
    }

    const void* x_data = shape.time_major
        ? cudnn_input_sequence.get_data() : input.get_data();
    const void* y_data = shape.time_major
        ? cudnn_output_sequence.get_data() : sequence_output.get_data();
    void* dx_data = shape.time_major || !input_delta.get_data()
        ? input_delta_scratch.get_data() : input_delta.get_data();

    cudnn_rnn_backward_(shape, dims.has_cell_state,
                        x_data, y_data, dy_data, dx_data,
                        forward_state, backward_scratch);

    if (shape.time_major && input_delta.get_data())
    {
        PROFILE_SCOPE("rnn:transpose_input_delta");
        input_delta.dispatch([&]<typename Scalar>()
        {
            time_batch_to_batch_time_cropped_cuda<Scalar>(
                batch_size, T, dims.input_features, shape.input_features,
                input_delta_scratch.as<Scalar>(), input_delta.as<Scalar>());
        });
    }

    cudnn_unpack_gradients_(gradients.count, dims.input_features, dims.output_features,
                            gradients.matrices, gradients.biases, backward_scratch);
}

}

#endif
