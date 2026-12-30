// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"
#include "opennn/core/device_backend.h"

#include <mutex>

namespace opennn
{

// A layer's training shape, and its inference shape with the span and
// remainder that long inference sequences are cut into, stay warm together.
inline constexpr int RNN_SHAPE_SLOTS = 4;

// An LSTM's four gates, each with an input and a recurrent matrix.
inline constexpr int RNN_MAX_LINEAR_LAYERS = 8;

struct CudnnRnnShapeSlot
{
    Index batch = -1;
    Index time  = -1;
    Index input_features = -1;
    int  stamp = 0;
    bool training_ready = false;
    Index workspace_bytes = 0;
    Index reserve_space_bytes = 0;
    CudnnDescriptor<DnnRNNDataDescriptor> x_desc;
    CudnnDescriptor<DnnRNNDataDescriptor> y_desc;
    CudnnDescriptor<DnnTensorDescriptor>  h_desc;
    CudnnDescriptor<DnnTensorDescriptor>  c_desc;
    Buffer seq_host{Device::CPU};
    Buffer seq_dev {Device::CUDA};
};

struct CudnnRnnConfig
{
    DnnRNNMode cell_mode;
    Type data_type = Type::FP32;
};

// The slots a cuDNN RNN layer ends its plans with. Forward: the time-major
// input and output sequence copies cuDNN reads and writes, then the layer's
// output. Backward: the output and input sequence deltas, the same shapes.
// The input copies are padded to eight features, as the standard algorithm
// wants them; the copies are empty when cuDNN does not run the layer.
struct CudnnSequenceSpecs
{
    TensorSpec input_sequence;
    TensorSpec output_sequence;
    TensorSpec output;
};

inline CudnnSequenceSpecs cudnn_sequence_specs(Index batch_size, Index time_steps,
                                               Index input_features, Index output_features,
                                               bool return_sequences, bool runs_on_cudnn,
                                               Type dtype)
{
    const Shape sequence{batch_size, time_steps, output_features};

    return {{runs_on_cudnn ? Shape{batch_size, time_steps, align_up(input_features, 8)} : Shape{}, dtype},
            {runs_on_cudnn ? sequence : Shape{}, dtype},
            {return_sequences ? sequence : Shape{batch_size, output_features}, dtype}};
}

#ifdef OPENNN_HAS_CUDA

// cuDNN's RNN API took BFLOAT16 later than the rest of the library did, and it
// answers NOT_SUPPORTED for every math type and precision when it cannot. The
// answer is a property of the linked runtime, so it is asked once by asking.
bool cudnn_rnn_supports_bf16();

#endif

class CudnnRnnState
{
private:
    // Everything the RNN descriptor is built from, the live one's kept so
    // that nothing recomputes from a later batch what the descriptor runs.
    struct DescriptorKey
    {
        Index input_features = -1;
        Index output_features = -1;
        Type data_type = Type::Auto;
        DnnRNNMode cell_mode{};
        bool persistent = false;
        bool double_bias = false;
        bool default_math = false;

        bool operator==(const DescriptorKey&) const = default;
    };

    struct BackendState
    {
        mutex access_mutex;
        CudnnDescriptor<DnnRNNDescriptor> rnn_desc;
        CudnnDescriptor<DnnDropoutDescriptor> dropout_desc;
        Buffer dropout_states{Device::CUDA};
        CudnnRnnShapeSlot shape_slots[RNN_SHAPE_SLOTS];
        int shape_stamp = 0;
        DescriptorKey key;
        Index weight_space_bytes = 0;
        bool persist_algo_failed = false;

        // Where each linear layer's matrix and bias sit in the weight space,
        // in bytes, -1 where the descriptor has none: asked once per
        // descriptor, not on every pack and unpack.
        Index matrix_offsets[RNN_MAX_LINEAR_LAYERS] = {};
        Index bias_offsets[RNN_MAX_LINEAR_LAYERS] = {};
        bool region_offsets_ready = false;

        // The weight space whose padding and missing recurrent biases are
        // zero, and the one holding the weights of packed_parameters_version.
        // cuDNN wants the weights in its own layout, and copying them there
        // repeats every forward pass even when nothing has moved: measured at
        // 3.4% of the LSTM layer. Both are forgotten when the descriptor is
        // rebuilt and when the forward state is allocated, since a buffer
        // handed back by the allocator may hold another owner's bytes at the
        // same address. Version 0 means nothing has been packed yet.
        const void* zeroed_weight_space = nullptr;
        const void* packed_weight_space = nullptr;
        uint64_t packed_parameters_version = 0;
    };

    unique_lock<mutex> lock_backend_state() const
    {
        return unique_lock(backend_state.access_mutex);
    }

#ifdef OPENNN_HAS_CUDA

    // The state a span starts from and the state it leaves; null is zero in,
    // discarded out. No member initializers: GCC rejects them in a default
    // argument inside the enclosing class, and `{}` already zeroes all four.
    struct CudnnRnnCarry
    {
        const void* hx;
        void* hy;
        const void* cx;
        void* cy;
    };

    // False when cuDNN refused the persistent algorithm outside a capture,
    // which the caller retries on the standard one; other failures throw.
    bool cudnn_rnn_forward_(const CudnnRnnShapeSlot&,
                            bool is_training,
                            const void* x, void* y,
                            const Buffer& forward_state,
                            const CudnnRnnCarry& carry = {}) const;
    // The data delta, then the weight gradients into backward_scratch when
    // weight_gradients is set.
    void cudnn_rnn_backward_(const CudnnRnnShapeSlot&,
                             const void* x, const void* y, const void* dy,
                             const void* dhy, void* dx,
                             const Buffer& forward_state,
                             Buffer& backward_scratch,
                             bool weight_gradients) const;

    void forget_weight_space_() const;
    void cudnn_copy_weight_regions_(int num_linear_layers,
                                    Index input_features,
                                    Index output_features,
                                    const TensorView* const* matrices,
                                    const TensorView* const* vectors,
                                    Buffer& packed_weights,
                                    bool to_cudnn) const;
    void cudnn_pack_weights_(int num_linear_layers,
                             Index input_features, Index output_features,
                             const TensorView* const* weights,
                             const TensorView* const* biases,
                             Buffer& forward_state,
                             uint64_t parameters_version) const;

    // The descriptor set a failing cuDNN call was given, printed with the
    // failure so a capture refusal names a configuration and not just a code.
    string cudnn_rnn_configuration_(const CudnnRnnShapeSlot&,
                                    const char* mode) const;

public:
    struct WeightLayout
    {
        int count;
        const TensorView* const* matrices;
        const TensorView* const* biases;
    };

    struct CudnnRnnDims
    {
        Index input_features  = 0;
        Index output_features = 0;
        Index time_steps      = 0;
        bool  return_sequences = false;
        CudnnRnnConfig config;
    };

    // cuDNN reads and writes time-major copies of the sequences.
    void drive_cudnn_forward_(const CudnnRnnDims&, WeightLayout,
                              const TensorView& input,
                              TensorView& output,
                              TensorView& cudnn_input_sequence,
                              TensorView& cudnn_output_sequence,
                              Buffer& forward_state,
                              bool is_training,
                              uint64_t parameters_version) const;

    void drive_cudnn_backward_(const CudnnRnnDims&, WeightLayout,
                               const TensorView& input,
                               const TensorView& output_delta,
                               const TensorView& cudnn_input_sequence,
                               const TensorView& cudnn_output_sequence,
                               TensorView& input_delta,
                               TensorView& sequence_delta_scratch,
                               TensorView& input_delta_scratch,
                               const Buffer& forward_state,
                               Buffer& backward_scratch) const;

private:
    DescriptorKey descriptor_key_(const CudnnRnnDims&, Index batch_size) const;
    CudnnRnnShapeSlot& cudnn_setup_(const CudnnRnnDims&, Index batch_size,
                                    Index time_steps, bool for_training) const;
    CudnnRnnShapeSlot& cudnn_setup_attempt_(const CudnnRnnDims&, Index batch_size,
                                            Index time_steps, bool for_training) const;
#endif

    mutable BackendState backend_state;
};

}
