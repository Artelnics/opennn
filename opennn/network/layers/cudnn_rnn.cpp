// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/cudnn_rnn.h"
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

        if (rnn_desc.create() != CUDNN_STATUS_SUCCESS)
            return false;

        if (dropout_desc.create() != CUDNN_STATUS_SUCCESS)
            return false;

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
    return persistent ? logical_features : align_up(logical_features, 8);
}

// Which capture state the compute stream is in, asked after a call has already
// failed. cuDNN answers CUDNN_STATUS_INTERNAL_ERROR -- 4000 -- both when it
// declines a configuration and when the driver has torn the capture down under
// it, and those have different fixes: still Active means cuDNN refused on its
// own terms, Invalidated means something in the captured region did what
// capture forbids. Nothing samples the status before the call, so Invalidated
// narrows the cause to the captured region, not to one call inside it.
//
// This query and device::stream_capturing() are asked on the cold paths only
// -- a failed status, a topology change, a shape-slot miss -- so the driver
// query never lands on the steady-state forward. Do not gate them on
// CudaAllocationGrowthGuard: the two training capture sites
// (optimizer.cpp:1521, :2021) open no such guard.
static cudaStreamCaptureStatus stream_capture_status()
{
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
    return device::stream_capturing(device::get_compute_stream());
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
             "call. No amount of pre-warming changes that: this family runs without "
             "a graph. [{}]",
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

// The descriptor a call at this batch runs on: the live one while it can
// serve the batch, else one chosen for the batch. The persistent algorithm
// serves FP32 layers up to width 128, LSTMs only below batch 512, and takes
// the inputs unpadded. Small LSTM batches run on default math, and they, the
// persistent algorithm and large FP32 LSTM batches on the standard one use
// double biases. A live descriptor keeps its bias mode, its math type and the
// standard algorithm for every batch, since they serve any: rebuilding for
// them would rebuild between a training batch and its tail, which a CUDA
// graph capture cannot hold.
CudnnRnnState::DescriptorKey CudnnRnnState::descriptor_key_(const CudnnRnnDims& dims,
                                                             Index batch_size) const
{
    const BackendState& state = backend_state;
    const CudnnRnnConfig& config = dims.config;
    const bool is_lstm = config.cell_mode == CUDNN_LSTM;
    const bool bf16 = config.data_type == Type::BF16;
    const bool persistent = !state.persist_algo_failed
                         && !bf16 && dims.output_features <= 128
                         && (!is_lstm || batch_size < 512);

    const DescriptorKey& live = state.key;
    if (state.rnn_desc
        && live.output_features == dims.output_features
        && live.data_type == config.data_type
        && live.cell_mode == config.cell_mode
        && live.input_features == cudnn_input_features(dims.input_features, live.persistent)
        && (persistent || !live.persistent))
        return live;

    const bool small_lstm = is_lstm && batch_size <= 64;
    const bool large_lstm = is_lstm && batch_size >= 512 && !bf16;

    return {cudnn_input_features(dims.input_features, persistent), dims.output_features,
            config.data_type, config.cell_mode,
            persistent, persistent || small_lstm || large_lstm, persistent || small_lstm};
}

CudnnRnnShapeSlot& CudnnRnnState::cudnn_setup_(const CudnnRnnDims& dims, Index batch_size,
                                               Index time_steps, bool for_training) const
{
    try
    {
        return cudnn_setup_attempt_(dims, batch_size, time_steps, for_training);
    }
    catch (const exception& error)
    {
        // Only a refusal of the persistent algorithm has somewhere to go: the
        // standard one. While capturing there is nowhere to put a rebuild --
        // it drops the RNN descriptor the capture is halfway through using --
        // and under the growth guard a buffer that has to grow throws; both
        // reach their callers, which run this again with the state untouched.
        if (!descriptor_key_(dims, batch_size).persistent
            || stream_is_capturing()
            || device::cuda_allocation_growth_forbidden())
            throw;

        if (env_flag_enabled("OPENNN_RNN_DEBUG", false))
            logging::warning() << "OpenNN cuDNN RNN: persistent algorithm unavailable: "
                 << error.what() << '\n';
        backend_state.persist_algo_failed = true;
    }
    return cudnn_setup_attempt_(dims, batch_size, time_steps, for_training);
}

CudnnRnnShapeSlot& CudnnRnnState::cudnn_setup_attempt_(const CudnnRnnDims& dims, Index batch_size,
                                                       Index time_steps, bool for_training) const
{
    BackendState& state = backend_state;
    const DescriptorKey key = descriptor_key_(dims, batch_size);
    const Index F = key.input_features;
    const Index H = key.output_features;
    const Index T = time_steps;
    const bool is_lstm = key.cell_mode == CUDNN_LSTM;
    const bool bf16 = key.data_type == Type::BF16;
    throw_if(!is_one_of(key.data_type, Type::FP32, Type::BF16),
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

    const bool rebuild = key != state.key || !state.rnn_desc;

    // Reconfiguring inside a stream capture is not an option: the rebuild drops
    // and recreates the RNN descriptor the capture is recording against, and the
    // shape-slot branch below stages the sequence lengths with a pageable H2D
    // copy, which capture forbids outright. Everything here is meant to be warm
    // before cudaStreamBeginCapture; when it is not, say which half was cold.
    throw_if(rebuild && stream_is_capturing(),
             "cuDNN RNN descriptor (F={}, H={}, {}, {}) was not configured before the "
             "CUDA graph capture began, and reconfiguring inside a capture is illegal. "
             "Run one eager forward with this shape, batch size and dtype first.",
             F, H, bf16 ? "BF16" : "FP32",
             key.persistent ? "PERSIST_STATIC_SMALL_H" : "STANDARD");

    if (rebuild)
    {
        // Unkeyed until whole, so a failure part-way leaves nothing that
        // looks usable; the shape slots and the weight space belong to the
        // old descriptor.
        state.key = {};
        for (CudnnRnnShapeSlot& slot : state.shape_slots)
        {
            slot.batch = -1;
            slot.time  = -1;
        }
        state.region_offsets_ready = false;
        forget_weight_space_();

        state.rnn_desc.reset();
        CHECK_CUDNN(state.rnn_desc.create());

        if (!state.dropout_desc)
        {
            CHECK_CUDNN(state.dropout_desc.create());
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
            key.persistent ? CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H
                           : CUDNN_RNN_ALGO_STANDARD,
            key.cell_mode,
            key.double_bias ? CUDNN_RNN_DOUBLE_BIAS
                            : CUDNN_RNN_SINGLE_INP_BIAS,
            CUDNN_UNIDIRECTIONAL,
            CUDNN_LINEAR_INPUT,
            cudnn_data_type,
            CUDNN_DATA_FLOAT,
            key.default_math ? CUDNN_DEFAULT_MATH : CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION,
            int(F),
            int(H),
              int(H),
            1,
            state.dropout_desc,
            CUDNN_RNN_PADDED_IO_ENABLED));

        size_t weight_bytes = 0;
        CHECK_CUDNN(cudnnGetRNNWeightSpaceSize(
            device::get_cudnn_handle(), state.rnn_desc, &weight_bytes));
        state.weight_space_bytes = Index(weight_bytes);
        state.key = key;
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
        // Keyed only once whole, so a failure part-way is not found again.
        slot.batch = -1;
        slot.time  = -1;

        slot.x_desc.reset();
        slot.y_desc.reset();
        CHECK_CUDNN(slot.x_desc.create());
        CHECK_CUDNN(slot.y_desc.create());

        slot.seq_host.grow_to(batch_size * Index(sizeof(int32_t)));
        int32_t* seq_h = slot.seq_host.as<int32_t>();
        for (Index i = 0; i < batch_size; ++i) seq_h[i] = int32_t(T);

        slot.seq_dev.grow_to(batch_size * Index(sizeof(int32_t)));
        device::copy_async(slot.seq_dev.data(), seq_h,
                           batch_size * Index(sizeof(int32_t)),
                           device::CopyKind::HostToDevice,
                           device::get_compute_stream());

        void* const padding_fill = nullptr;
        const cudnnRNNDataLayout_t layout = CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED;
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
        CHECK_CUDNN(slot.h_desc.create());
        if (is_lstm)
        {
            CHECK_CUDNN(slot.c_desc.create());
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

        slot.batch = batch_size;
        slot.time  = T;
        slot.input_features = F;
    }

    state.shape_slots[slot_index].stamp = ++state.shape_stamp;
    return state.shape_slots[slot_index];
}

void CudnnRnnState::forget_weight_space_() const
{
    backend_state.zeroed_weight_space = nullptr;
    backend_state.packed_weight_space = nullptr;
    backend_state.packed_parameters_version = 0;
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
    throw_if(num_linear_layers > RNN_MAX_LINEAR_LAYERS,
             "cuDNN RNN: {} linear layers, more than the weight-region table holds.",
             num_linear_layers);

    char* const packed = static_cast<char*>(packed_weights.data());

    if (!state.region_offsets_ready)
    {
        CudnnDescriptor<cudnnTensorDescriptor_t> matrix_desc;
        CudnnDescriptor<cudnnTensorDescriptor_t> bias_desc;
        CHECK_CUDNN(matrix_desc.create());
        CHECK_CUDNN(bias_desc.create());

        for (int lin = 0; lin < num_linear_layers; ++lin)
        {
            void* matrix = nullptr;
            void* bias = nullptr;
            CHECK_CUDNN(cudnnGetRNNWeightParams(
                device::get_cudnn_handle(), state.rnn_desc, 0,
                size_t(state.weight_space_bytes), packed, lin,
                matrix_desc, &matrix,
                bias_desc, &bias));

            state.matrix_offsets[lin] = matrix ? static_cast<char*>(matrix) - packed : -1;
            state.bias_offsets[lin] = bias ? static_cast<char*>(bias) - packed : -1;
        }
        state.region_offsets_ready = true;
    }

    const int F = int(input_features);
    const int cudnn_F = int(state.key.input_features);
    const int H = int(output_features);
    const int input_layers = num_linear_layers / 2;
    const int packed_bf16 = state.key.data_type == Type::BF16;

    // Ours are input-major, cuDNN's output-major over its padded inputs.
    RnnCopySpec specs[RNN_COPY_MAX_REGIONS];
    int count = 0;
    for (int lin = 0; lin < num_linear_layers; ++lin)
    {
        const int rows = lin < input_layers ? F : H;
        const int cudnn_rows = lin < input_layers ? cudnn_F : H;
        if (state.matrix_offsets[lin] >= 0 && matrices[lin]->get_data())
        {
            void* const ours = matrices[lin]->get_data();
            void* const theirs = packed + state.matrix_offsets[lin];
            const int ours_bf16 = matrices[lin]->get_type() == Type::BF16;
            specs[count++] = to_cudnn
                ? RnnCopySpec{ours, theirs, rows, H, H, cudnn_rows, ours_bf16, packed_bf16}
                : RnnCopySpec{theirs, ours, H, rows, cudnn_rows, H, packed_bf16, ours_bf16};
        }
        if (state.bias_offsets[lin] >= 0 && vectors[lin] && vectors[lin]->get_data())
        {
            void* const ours = vectors[lin]->get_data();
            void* const theirs = packed + state.bias_offsets[lin];
            const int ours_bf16 = vectors[lin]->get_type() == Type::BF16;
            specs[count++] = to_cudnn
                ? RnnCopySpec{ours, theirs, 1, H, H, 1, ours_bf16, packed_bf16}
                : RnnCopySpec{theirs, ours, 1, H, H, 1, packed_bf16, ours_bf16};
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
    BackendState& state = backend_state;

    // A version of 0 means the caller could not tell, so the cache is never
    // trusted then.
    if (parameters_version != 0
        && state.packed_parameters_version == parameters_version
        && state.packed_weight_space == forward_state.data())
        return;

    // The padding rows of the input matrices and the recurrent biases of a
    // double-bias descriptor are no weights of ours, and cuDNN reads them.
    const bool has_holes = state.key.double_bias
                        || state.key.input_features != input_features;

    if (has_holes && state.zeroed_weight_space != forward_state.data())
    {
        device::set_zero_async(forward_state.data(), state.weight_space_bytes,
                               device::get_compute_stream());
        state.zeroed_weight_space = forward_state.data();
    }

    cudnn_copy_weight_regions_(num_linear_layers, input_features, output_features,
                               weights, biases, forward_state, true);

    state.packed_parameters_version = parameters_version;
    state.packed_weight_space = forward_state.data();
}

string CudnnRnnState::cudnn_rnn_configuration_(const CudnnRnnShapeSlot& shape,
                                               const char* mode) const
{
    const DescriptorKey& key = backend_state.key;

    return format("algo={}, dtype={}, layout=SEQ_MAJOR_UNPACKED, bias={}, math={}, mode={}, "
                  "T={}, N={}, F={}, H={}, workspace={} B, reserve={} B, cuDNN {}",
                  key.persistent ? "PERSIST_STATIC_SMALL_H" : "STANDARD",
                  key.data_type == Type::BF16 ? "BFLOAT16" : "FLOAT",
                  key.double_bias ? "DOUBLE" : "SINGLE_INP",
                  key.default_math ? "DEFAULT" : "TENSOR_OP_ALLOW_CONVERSION",
                  mode, shape.time, shape.batch, shape.input_features,
                  key.output_features,
                  shape.workspace_bytes, shape.reserve_space_bytes,
                  cudnnGetVersion());
}

bool CudnnRnnState::cudnn_rnn_forward_(const CudnnRnnShapeSlot& shape,
                                       bool is_training,
                                       const void* x, void* y,
                                       const Buffer& forward_state,
                                       const CudnnRnnCarry& carry) const
{
    PROFILE_SCOPE("rnn:cudnn_forward");
    const BackendState& state = backend_state;
    const bool has_cell_state = state.key.cell_mode == CUDNN_LSTM;
    void* const workspace = shape.workspace_bytes > 0
        ? ensure_shared_scratch(size_t(shape.workspace_bytes))
        : nullptr;
    void* const reserve = is_training && shape.reserve_space_bytes > 0
        ? static_cast<uint8_t*>(forward_state.data()) + get_aligned_bytes(state.weight_space_bytes)
        : nullptr;

    const cudnnStatus_t status = cudnnRNNForward(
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

    // The standard-algorithm fallback rebuilds the descriptor and re-packs the
    // weights, which a capture cannot hold; declining it there leaves the state
    // exactly as the eager path will find it on the fallback pass.
    if (status == CUDNN_STATUS_NOT_SUPPORTED && state.key.persistent && !stream_is_capturing())
        return false;

    if (status != CUDNN_STATUS_SUCCESS)
        throw_cudnn_capture_failure(status, "cudnnRNNForward",
                                    cudnn_rnn_configuration_(shape, is_training ? "TRAINING"
                                                                                : "INFERENCE"));
    CHECK_CUDNN(status);
    return true;
}

void CudnnRnnState::cudnn_rnn_backward_(const CudnnRnnShapeSlot& shape,
                                        const void* x, const void* y, const void* dy,
                                        const void* dhy, void* dx,
                                        const Buffer& forward_state,
                                        Buffer& backward_scratch,
                                        bool weight_gradients) const
{
    PROFILE_SCOPE("rnn:cudnn_backward");
    BackendState& state = backend_state;
    const cudnnTensorDescriptor_t second_state_desc =
        state.key.cell_mode == CUDNN_LSTM ? shape.c_desc.get() : shape.h_desc.get();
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
        shape.h_desc, nullptr, dhy, nullptr,
        second_state_desc, nullptr, nullptr, nullptr,
        size_t(state.weight_space_bytes), forward_state.data(),
        size_t(shape.workspace_bytes), workspace,
        size_t(shape.reserve_space_bytes), reserve);

    if (backward_data_status != CUDNN_STATUS_SUCCESS)
        throw_cudnn_capture_failure(backward_data_status, "cudnnRNNBackwardData_v8",
                                    cudnn_rnn_configuration_(shape, "BACKWARD_DATA"));
    CHECK_CUDNN(backward_data_status);

    if (!weight_gradients) return;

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

void CudnnRnnState::drive_cudnn_forward_(const CudnnRnnDims& dims, WeightLayout weights,
                                         const TensorView& input,
                                         TensorView& output,
                                         TensorView& cudnn_input_sequence,
                                         TensorView& cudnn_output_sequence,
                                         Buffer& forward_state,
                                         bool is_training,
                                         uint64_t parameters_version) const
{
    BackendState& state = backend_state;
    const Index batch_size = input.get_shape()[0];
    const Index T = dims.time_steps;
    const auto backend_lock = lock_backend_state();

    // Without sequences cuDNN writes the last step's hidden state, the final
    // state of the last span, straight into the output.
    void* const final_state = dims.return_sequences ? nullptr : output.get_data();

    // A refusal of the persistent algorithm runs again from the setup on: the
    // descriptor, the packed weights and the input's padding all change with
    // the algorithm. The second pass is on the standard one, which is not
    // refused that way.
    for (;;)
    {
        CudnnRnnShapeSlot& shape = cudnn_setup_(dims, batch_size, T, is_training);
        // Copied: the span setups below may recycle the slot `shape` refers to.
        const Index cudnn_features = shape.input_features;

        // The weight space, then the training reserve. Freshly allocated
        // storage may be another owner's, at the address packed last time.
        const void* const previous_state = forward_state.data();
        forward_state.grow_to(detail::checked_index_add(
            get_aligned_bytes(state.weight_space_bytes),
            is_training ? shape.reserve_space_bytes : 0, "cuDNN RNN forward state"));
        if (forward_state.data() != previous_state) forget_weight_space_();

        cudnn_pack_weights_(weights.count, dims.input_features, dims.output_features,
                            weights.matrices, weights.biases, forward_state, parameters_version);

        {
            PROFILE_SCOPE("rnn:transpose_input");
            input.dispatch([&]<typename Scalar>()
            {
                batch_time_to_time_batch_padded_cuda<Scalar>(
                    batch_size, T, dims.input_features, cudnn_features,
                    input.as<Scalar>(), cudnn_input_sequence.as<Scalar>());
            });
        }
        const void* const x_data = cudnn_input_sequence.get_data();
        void* const y_data = cudnn_output_sequence.get_data();

        const Index span = is_training || state.key.persistent
            ? T : inference_span_steps(shape.workspace_bytes, T);

        if (span == T)
        {
            if (!cudnn_rnn_forward_(shape, is_training, x_data, y_data, forward_state,
                                    {nullptr, final_state, nullptr, nullptr}))
            {
                state.persist_algo_failed = true;
                continue;
            }
        }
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
                CudnnRnnShapeSlot& part = cudnn_setup_(dims, batch_size, steps, false);
                const CudnnRnnCarry span_state{first ? h(k - 1) : nullptr,
                                               last ? final_state : h(k),
                                               first ? c(k - 1) : nullptr,
                                               last ? nullptr : c(k)};
                cudnn_rnn_forward_(part, false,
                                   static_cast<const char*>(x_data)
                                       + size_t(first * batch_size * cudnn_features) * element,
                                   static_cast<char*>(y_data)
                                       + size_t(first * batch_size * dims.output_features) * element,
                                   forward_state, span_state);
            }
        }
        break;
    }

    if (!dims.return_sequences) return;

    PROFILE_SCOPE("rnn:transpose_output");
    output.dispatch([&]<typename Scalar>()
    {
        time_batch_to_batch_time_cropped_cuda<Scalar>(
            batch_size, T, dims.output_features, dims.output_features,
            cudnn_output_sequence.as<Scalar>(), output.as<Scalar>());
    });
}

void CudnnRnnState::drive_cudnn_backward_(const CudnnRnnDims& dims, WeightLayout gradients,
                                          const TensorView& input,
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

    CudnnRnnShapeSlot& shape = cudnn_setup_(dims, batch_size, T, true);

    // Without sequences the output delta is the final state's, and no step
    // of the sequence has one of its own.
    if (dims.return_sequences)
    {
        PROFILE_SCOPE("rnn:transpose_delta");
        output_delta.dispatch([&]<typename Scalar>()
        {
            batch_time_to_time_batch_padded_cuda<Scalar>(
                batch_size, T, H, H,
                output_delta.as<Scalar>(), sequence_delta_scratch.as<Scalar>());
        });
    }
    else
        sequence_delta_scratch.set_zero_async();

    // A frozen layer names no gradient regions: it takes the data delta alone.
    const bool weight_gradients = gradients.count > 0;

    cudnn_rnn_backward_(shape,
                        cudnn_input_sequence.get_data(), cudnn_output_sequence.get_data(),
                        sequence_delta_scratch.get_data(),
                        dims.return_sequences ? nullptr : output_delta.get_data(),
                        input_delta_scratch.get_data(),
                        forward_state, backward_scratch, weight_gradients);

    if (input_delta.get_data())
    {
        PROFILE_SCOPE("rnn:transpose_input_delta");
        input_delta.dispatch([&]<typename Scalar>()
        {
            time_batch_to_batch_time_cropped_cuda<Scalar>(
                batch_size, T, dims.input_features, shape.input_features,
                input_delta_scratch.as<Scalar>(), input_delta.as<Scalar>());
        });
    }

    if (!weight_gradients) return;

    PROFILE_SCOPE("rnn:unpack_gradients");
    cudnn_copy_weight_regions_(gradients.count, dims.input_features, dims.output_features,
                               gradients.matrices, gradients.biases, backward_scratch, false);
}

}

#endif
