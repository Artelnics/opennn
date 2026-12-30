// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/dropout.h"
#include "opennn/core/json.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_operations.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_activation.cuh"
#endif

namespace opennn
{

#ifdef OPENNN_HAS_CUDA

static unsigned long long* dropout_seed_state()
{
    static Buffer state = []
    {
        Buffer buffer(Device::CUDA);
        buffer.resize_bytes(Index(sizeof(unsigned long long)), Device::CUDA);

        const unsigned long long initial =
            static_cast<unsigned long long>(random_integer(0, 1 << 30));

        device::copy_async(buffer.data(), &initial, Index(sizeof(initial)),
                           device::CopyKind::HostToDevice,
                           device::get_compute_stream());
        device::synchronize(device::get_compute_stream());

        return buffer;
    }();

    return state.as<unsigned long long>();
}

static void dropout_forward_gpu(const TensorView& input, TensorView& output, TensorView& mask, float rate)
{
    const Index element_count = output.size();

    unsigned long long* const seed_state = dropout_seed_state();

    advance_dropout_seed_cuda(seed_state);

    output.dispatch([&]<typename T>()
    {
        dropout_forward_cuda<T>(element_count, input.as<T>(), output.as<T>(), mask.as<uint8_t>(), rate, seed_state);
    });
}

static void dropout_backward_gpu(TensorView& delta, const TensorView& mask, float rate)
{
    delta.dispatch([&]<typename T>()
    {
        dropout_backward_cuda<T>(delta.size(), delta.as<T>(), delta.as<T>(), mask.as<uint8_t>(), rate);
    });
}

#else

OPENNN_CUDA_TEMPLATE_STUB(dropout_forward_gpu)
OPENNN_CUDA_TEMPLATE_STUB(dropout_backward_gpu)

#endif

static void validate_dropout_mask(const TensorView& values,
                                  const TensorView& mask)
{
    throw_if(!mask.is_int8() || mask.get_device() != values.get_device()
             || mask.size() < values.size(),
             "Dropout mask must provide one INT8 value per element on the same device.");
}

// `input` may be `output`.
static void apply_dropout_mask_cpu(const TensorView& input,
                                   TensorView& output,
                                   const TensorView& mask,
                                   float rate)
{
    const Index element_count = output.size();
    const float keep_scale = 1.0f / (1.0f - rate);
    const float* source = input.as<float>();
    float* destination = output.as<float>();
    const uint8_t* mask_values = mask.as<uint8_t>();
    const bool parallel = element_count >= 65536;

    #pragma omp parallel for schedule(static) if(parallel)
    for (Index i = 0; i < element_count; ++i)
        destination[i] = source[i] * (mask_values[i] ? keep_scale : 0.0f);
}

void dropout_forward(const TensorView& input, TensorView& output, TensorView& mask, float rate)
{
    const bool aliased = input.get_data() == output.get_data();

    if (rate <= 0.0f)
    {
        if (!aliased) copy(input, output);
        return;
    }

    throw_if(!aliased && (input.size() != output.size() || input.get_type() != output.get_type()
                          || input.get_device() != output.get_device()),
             "Dropout input and output must have the same size, type and device.");
    validate_dropout_mask(output, mask);
    if (output.is_cuda()) return dropout_forward_gpu(input, output, mask, rate);
    if (output.empty()) return;

    set_random_bernoulli(span<uint8_t>(mask.as<uint8_t>(), size_t(output.size())), 1.0f - rate);
    apply_dropout_mask_cpu(input, output, mask, rate);
}

void dropout_forward(TensorView& values, TensorView& mask, float rate)
{
    dropout_forward(values, values, mask, rate);
}

void dropout_backward(TensorView& delta, const TensorView& mask, float rate)
{
    if (rate <= 0.0f) return;
    validate_dropout_mask(delta, mask);
    if (delta.is_cuda()) return dropout_backward_gpu(delta, mask, rate);
    apply_dropout_mask_cpu(delta, delta, mask, rate);
}

void Dropout::set_rate(float new_rate)
{
    throw_if(new_rate < 0.0f || new_rate >= 1.0f,
             "Dropout rate must be in [0, 1).");

    rate = new_rate;
}

void Dropout::to_JSON(Json& w) const
{
    if (rate > 0.0f)
        w.set("DropoutRate", rate);
}

void Dropout::from_JSON(const Json* parent)
{
    if (parent && parent->has("DropoutRate"))
        set_rate(read_json_float(parent, "DropoutRate"));
}

}
