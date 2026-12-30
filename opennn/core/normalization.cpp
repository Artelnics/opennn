// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/normalization.h"

#include <omp.h>

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_normalization.cuh"
#endif

namespace opennn
{

// The data of an optional input or slot, null when it is absent.
template<typename T>
static T* data_or_null(const TensorView& view)
{
    return view.empty() ? nullptr : view.as<T>();
}

// The output is built from x_hat = (x - mean) * inv_std, x being the input row
// or the expression adding its residual. The backward evaluates the same
// expression from the stored x and statistics, so it recovers this x_hat
// exactly without a copy of it. Keep the two output expressions separate to
// preserve FP32 rounding.
static void normalization_forward_cpu(const TensorView& input, const TensorView& residual,
                                      const TensorView& gamma, const TensorView& beta,
                                      const TensorView& means, const TensorView& inverse_deviations,
                                      const TensorView& sum, const TensorView& output,
                                      float epsilon, NormalizationMethod method)
{
    using ArrayMap = Map<Array<float, Dynamic, 1>>;
    using ConstArrayMap = Map<const Array<float, Dynamic, 1>>;

    const bool centered = method == NormalizationMethod::LayerNorm;

    const Index embedding_dimension = input.flat_columns();
    const Index total_rows = input.flat_rows();
    const float inv_D = 1.0f / to_type(embedding_dimension);

    const float* input_data    = input.as<float>();
    const float* residual_data = data_or_null<float>(residual);
    float* means_data          = centered ? means.as<float>() : nullptr;
    float* inverse_data        = data_or_null<float>(inverse_deviations);
    float* sum_data            = data_or_null<float>(sum);
    float* output_data         = output.as<float>();

    const ConstArrayMap gamma_map(gamma.as<float>(), embedding_dimension);
    const ConstArrayMap beta_map(centered ? beta.as<float>() : nullptr, centered ? embedding_dimension : 0);

    // The statistics are taken before the row is written, so the output may
    // be the input itself.
    const auto normalize_row = [&](const Index row, const auto& x)
    {
        const float mean = centered ? x.sum() * inv_D : 0.0f;

        const float variance = centered
            ? (x - mean).square().sum() * inv_D
            : x.square().sum() * inv_D;

        const float inv_std = 1.0f / sqrt(variance + epsilon);

        if (centered) means_data[row] = mean;
        if (inverse_data) inverse_data[row] = inv_std;

        ArrayMap out_map(output_data + row * embedding_dimension, embedding_dimension);

        if (centered) out_map = gamma_map * ((x - mean) * inv_std) + beta_map;
        else          out_map = gamma_map * (x * inv_std);
    };

    #pragma omp parallel for schedule(static)
    for (Index row = 0; row < total_rows; ++row)
    {
        const Index offset = row * embedding_dimension;
        const ConstArrayMap input_map(input_data + offset, embedding_dimension);

        if (!residual_data)
        {
            normalize_row(row, input_map);
            continue;
        }

        const ConstArrayMap residual_map(residual_data + offset, embedding_dimension);

        if (sum_data)
            ArrayMap(sum_data + offset, embedding_dimension) = input_map + residual_map;

        normalize_row(row, input_map + residual_map);
    }
}

// Each thread sums the parameter gradients of its own rows, and the threads'
// sums are added once at the end, so the batch is read in a single pass.
static void normalization_backward_cpu(const TensorView& output_delta, const TensorView& input,
                                       const TensorView& means, const TensorView& inverse_deviations,
                                       const TensorView& gamma,
                                       const TensorView& gamma_gradient, const TensorView& beta_gradient,
                                       const TensorView& input_delta, const TensorView& residual_delta,
                                       NormalizationMethod method)
{
    using ArrayMap = Map<Array<float, Dynamic, 1>>;
    using ConstArrayMap = Map<const Array<float, Dynamic, 1>>;

    const bool centered = method == NormalizationMethod::LayerNorm;

    const Index embedding_dimension = output_delta.flat_columns();
    const Index total_rows = output_delta.flat_rows();
    const float inv_D = 1.0f / to_type(embedding_dimension);

    const float* output_delta_data = output_delta.as<float>();
    const float* input_data        = input.as<float>();
    const float* means_data        = centered ? means.as<float>() : nullptr;
    const float* inverse_data      = inverse_deviations.as<float>();
    float* input_delta_data        = data_or_null<float>(input_delta);
    float* residual_delta_data     = data_or_null<float>(residual_delta);

    const ConstArrayMap gamma_map(gamma.as<float>(), embedding_dimension);

    // A thread's slice holds its gamma sums, then its beta sums, each starting
    // on an ALIGN_BYTES (64-byte) boundary of the aligned buffer, so no two
    // threads write one 64-byte cache line. Each calling thread keeps its
    // buffer at the largest size it has needed.
    static thread_local Buffer partial_buffer;
    const Index aligned_dimension = get_aligned_size(embedding_dimension);
    const Index partial_size = 2 * aligned_dimension;
    float* const partials = partial_buffer.ensure<float>(omp_get_max_threads() * partial_size);
    Index team = 1;

    #pragma omp parallel
    {
        const Index thread = omp_get_thread_num();
        if (thread == 0) team = omp_get_num_threads();

        float* const partial = partials + thread * partial_size;
        ArrayMap gamma_partial(partial, embedding_dimension);
        ArrayMap beta_partial(partial + aligned_dimension, embedding_dimension);
        gamma_partial.setZero();
        beta_partial.setZero();

        #pragma omp for schedule(static)
        for (Index row = 0; row < total_rows; ++row)
        {
            const Index offset = row * embedding_dimension;
            const float mean = centered ? means_data[row] : 0.0f;
            const float inv_std = inverse_data[row];

            const ConstArrayMap output_delta_map(output_delta_data + offset, embedding_dimension);
            const ConstArrayMap input_map(input_data + offset, embedding_dimension);
            const auto x_hat = (input_map - mean) * inv_std;

            gamma_partial += output_delta_map * x_hat;
            if (centered) beta_partial += output_delta_map;

            if (!input_delta_data) continue;

            ArrayMap input_delta_map(input_delta_data + offset, embedding_dimension);

            input_delta_map = gamma_map * output_delta_map;

            const float sum_scaled_gradient      = centered ? input_delta_map.sum() * inv_D : 0.0f;
            const float sum_scaled_gradient_norm = (input_delta_map * x_hat).sum() * inv_D;

            if (centered)
                input_delta_map = (input_delta_map - sum_scaled_gradient
                                  - x_hat * sum_scaled_gradient_norm) * inv_std;
            else
                input_delta_map = (input_delta_map - x_hat * sum_scaled_gradient_norm) * inv_std;

            if (residual_delta_data)
                ArrayMap(residual_delta_data + offset, embedding_dimension) = input_delta_map;
        }
    }

    // The team's slices only: the others were not written by this call.
    const Map<const MatrixR> thread_partials(partials, team, partial_size);

    gamma_gradient.as_vector().noalias() = thread_partials.leftCols(embedding_dimension).colwise().sum().transpose();

    if (centered)
        beta_gradient.as_vector().noalias() = thread_partials.middleCols(aligned_dimension, embedding_dimension).colwise().sum().transpose();
}

void normalization_forward(const TensorView& input, const TensorView& residual,
                           const TensorView& gamma, const TensorView& beta,
                           const TensorView& means, const TensorView& inverse_deviations,
                           const TensorView& sum, const TensorView& output,
                           float epsilon, NormalizationMethod method)
{
    const bool centered = method == NormalizationMethod::LayerNorm;

    // LayerNorm writes every row's mean; its CUDA kernels write the inverse
    // deviations as well, which the CPU skips when the view is absent.
    throw_if(centered && (means.empty() || (input.is_cuda() && inverse_deviations.empty())),
             "normalization_forward: LayerNorm needs the means view, and on CUDA the inverse deviations view.");

    if (input.is_cuda())
    {
#ifdef OPENNN_HAS_CUDA
        return output.dispatch([&]<typename T>() {
            norm_forward_cuda<T>(to_int(input.flat_rows()), to_int(input.flat_columns()),
                                 input.as<T>(), data_or_null<T>(residual), data_or_null<T>(sum), output.as<T>(),
                                 centered ? means.as<float>() : nullptr, data_or_null<float>(inverse_deviations),
                                 gamma.as<float>(), centered ? beta.as<float>() : nullptr, epsilon);
        });
#else
        throw_cuda_required("normalization_forward");
#endif
    }

    normalization_forward_cpu(input, residual, gamma, beta, means, inverse_deviations,
                              sum, output, epsilon, method);
}

void normalization_backward(const TensorView& output_delta, const TensorView& input,
                            const TensorView& means, const TensorView& inverse_deviations,
                            const TensorView& gamma,
                            const TensorView& gamma_gradient, const TensorView& beta_gradient,
                            const TensorView& input_delta, const TensorView& residual_delta,
                            NormalizationMethod method)
{
    const bool centered = method == NormalizationMethod::LayerNorm;

    // The forward may leave the statistics empty, as the query-key
    // normalization does; the backward reads them for every row and writes
    // both parameter gradients.
    throw_if(inverse_deviations.empty() || gamma_gradient.empty()
             || (centered && (means.empty() || beta_gradient.empty())),
             "normalization_backward: needs the inverse deviations and the gamma gradient, "
             "and for LayerNorm the means and the beta gradient.");

    if (input.is_cuda())
    {
#ifdef OPENNN_HAS_CUDA
        return input.dispatch([&]<typename T>() {
            norm_backward_cuda<T>(to_int(input.flat_rows()), to_int(input.flat_columns()),
                                  output_delta.as<T>(), input.as<T>(),
                                  centered ? means.as<float>() : nullptr,
                                  inverse_deviations.as<float>(), gamma.as<float>(),
                                  data_or_null<T>(input_delta), data_or_null<T>(residual_delta),
                                  gamma_gradient.as<float>(), centered ? beta_gradient.as<float>() : nullptr);
        });
#else
        throw_cuda_required("normalization_backward");
#endif
    }

    normalization_backward_cpu(output_delta, input, means, inverse_deviations, gamma,
                               gamma_gradient, beta_gradient, input_delta, residual_delta, method);
}

void layer_normalization_forward(const TensorView& input, const TensorView& gamma, const TensorView& beta,
                                 TensorView& means, TensorView& inverse_deviations,
                                 TensorView& output, float epsilon)
{
    normalization_forward(input, {}, gamma, beta, means, inverse_deviations, {}, output,
                          epsilon, NormalizationMethod::LayerNorm);
}

void rms_normalization_forward(const TensorView& input, const TensorView& weight,
                               TensorView& inverse_rms, TensorView& output, float epsilon)
{
    normalization_forward(input, {}, weight, {}, {}, inverse_rms, {}, output,
                          epsilon, NormalizationMethod::RMS);
}

}
