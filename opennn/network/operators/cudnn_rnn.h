// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/operators/operator.h"

#include <functional>
#include <mutex>

namespace opennn
{

// A layer's training shape, and its inference shape with the span and
// remainder that long inference sequences are cut into, stay warm together.
inline constexpr int RNN_SHAPE_SLOTS = 4;

struct CudnnRnnShapeSlot
{
    Index batch = -1;
    Index time  = -1;
    Index input_features = -1;
    int  stamp = 0;
    bool training_ready = false;
    bool time_major = true;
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

#ifdef OPENNN_HAS_CUDA

// cuDNN's RNN API took BFLOAT16 later than the rest of the library did, and it
// answers NOT_SUPPORTED for every math type and precision when it cannot. The
// answer is a property of the linked runtime, so it is asked once by asking.
bool cudnn_rnn_supports_bf16();

// cuDNN reads and writes time-major copies of the sequences unless
// OPENNN_RNN_TIME_MAJOR=0; the batch-major output sequence is then unused.
bool cudnn_rnn_time_major();

#endif

struct CudnnRnnState
{
protected:
    struct BackendState
    {
        mutex access_mutex;
        CudnnDescriptor<DnnRNNDescriptor> rnn_desc;
        CudnnDescriptor<DnnDropoutDescriptor> dropout_desc;
        Buffer dropout_states{Device::CUDA};
        CudnnRnnShapeSlot shape_slots[RNN_SHAPE_SLOTS];
        int shape_stamp = 0;
        Index cached_input_features = -1;
        Index cached_output_features = -1;
        Type cached_data_type = Type::Auto;
        Index weight_space_bytes = 0;
        bool persist_algo_failed = false;
        bool persist_algo_active = false;
        bool double_bias = false;
        bool packed_layout = false;

        const void* zeroed_weight_space = nullptr;
        Index zeroed_weight_space_bytes = 0;
        Index zeroed_input_features = -1;
        bool zeroed_double_bias = false;

        // What the packed weight space currently holds. cuDNN wants the weights
        // in its own layout, and copying them there is pure data movement that
        // repeats every forward pass even when nothing has moved: measured at
        // 3.4% of the LSTM layer. Packing is skipped when the destination
        // buffer, the shape and the network's parameter version all still
        // match. Version 0 means nothing has been packed yet.
        const void* packed_weight_space = nullptr;
        uint64_t packed_parameters_version = 0;
        Index packed_input_features = -1;
        Index packed_output_features = -1;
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

    void cudnn_rnn_forward_(const CudnnRnnShapeSlot&,
                            bool is_training, bool has_cell_state,
                            const void* x, void* y,
                            Buffer& forward_state,
                            const function<CudnnRnnShapeSlot&()>& reconfigure,
                            const CudnnRnnCarry& carry = {}) const;
    void cudnn_rnn_backward_(const CudnnRnnShapeSlot&,
                             bool has_cell_state,
                             const void* x, const void* y, const void* dy,
                             void* dx,
                             const Buffer& forward_state,
                             Buffer& backward_scratch) const;

    CudnnRnnShapeSlot& cudnn_setup_(const CudnnRnnConfig&,
                                    Index input_features, Index output_features,
                                    Index time_steps, Index batch_size,
                                    bool for_training) const;
    CudnnRnnShapeSlot& cudnn_setup_attempt_(const CudnnRnnConfig&,
                                            Index input_features, Index output_features,
                                            Index time_steps, Index batch_size,
                                            bool for_training) const;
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
    void cudnn_unpack_gradients_(int num_linear_layers,
                                 Index input_features, Index output_features,
                                 const TensorView* const* weight_gradients,
                                 const TensorView* const* bias_gradients,
                                 Buffer& backward_scratch) const;

    void prepare_cudnn_forward_state_(Buffer&, bool is_training,
                                      const CudnnRnnShapeSlot&) const;

    // The descriptor set a failing cuDNN call was given, printed with the
    // failure so a capture refusal names a configuration and not just a code.
    string cudnn_rnn_configuration_(const CudnnRnnShapeSlot&,
                                    const char* mode) const;

    // What the two recurrent layers do not share: the cell they configure
    // cuDNN with, and how their weights pack into cuDNN's layout.
    virtual CudnnRnnConfig cudnn_config_() const = 0;
    virtual void pack_weights_to_cudnn_(Buffer&, uint64_t parameters_version) const = 0;
    virtual void unpack_gradients_from_cudnn_(Buffer&) const = 0;

    // What they do share. Driving cuDNN is the same sequence either way --
    // configure, pack, transpose into time-major, run, transpose back -- and
    // both layers had written it out, ~150 lines apiece, differing only in the
    // cell state the LSTM carries and the plain RNN does not.
    struct CudnnRnnDims
    {
        Index input_features  = 0;
        Index output_features = 0;
        Index time_steps      = 0;
        bool  return_sequences = false;
        bool  has_cell_state   = false;
    };

    CudnnRnnShapeSlot& ensure_cudnn_setup_(const CudnnRnnDims&, Index batch_size,
                                           Index time_steps, bool for_training) const;

    void drive_cudnn_forward_(const CudnnRnnDims&,
                              const TensorView& input,
                              TensorView& sequence_output,
                              TensorView& output,
                              TensorView& cudnn_input_sequence,
                              TensorView& cudnn_output_sequence,
                              Buffer& forward_state,
                              bool is_training,
                              uint64_t parameters_version) const;

    void drive_cudnn_backward_(const CudnnRnnDims&,
                               const TensorView& input,
                               const TensorView& sequence_output,
                               const TensorView& output_delta,
                               const TensorView& cudnn_input_sequence,
                               const TensorView& cudnn_output_sequence,
                               TensorView& input_delta,
                               TensorView& sequence_delta_scratch,
                               TensorView& input_delta_scratch,
                               const Buffer& forward_state,
                               Buffer& backward_scratch) const;
#endif

    mutable BackendState backend_state;
};

}
