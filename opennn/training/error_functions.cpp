// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/error_functions.h"
#include "opennn/core/device_backend.h"
#include "opennn/training/kernel_losses.cuh"

namespace opennn
{

#ifdef OPENNN_HAS_CUDA

static void residuals_cuda(const TensorView& input, const TensorView& target, float* workspace)
{
    input.dispatch([&]<typename TIn>() {
        scaled_diff_cuda_typed<TIn, float>(input.size(), input.as<TIn>(), target.as<float>(), 1.0f, workspace);
    });
}

static void scaled_diff_cuda(const TensorView& input, const TensorView& target, float scale, const TensorView& output,
                             float* residuals = nullptr)
{
    visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), output.get_type(),
                                            [&]<typename TIn, typename TOut>() {
        scaled_diff_cuda_typed<TIn, TOut>(input.size(), input.as<TIn>(), target.as<float>(),
                                          scale, output.as<TOut>(), residuals);
    });
}

// scale sign(d) |d|^(power - 1) for d = input - target, the output in its own type.
static void scaled_minkowski_slope_cuda(const TensorView& input, const TensorView& target, float power, float scale,
                                        const TensorView& output)
{
    visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), output.get_type(),
                                            [&]<typename TIn, typename TOut>() {
        minkowski_error_gradient_cuda<TIn, TOut>(input.size(), output.as<TOut>(), target.as<float>(),
                                                 input.as<TIn>(), power, scale);
    });
}

static float sum_abs_cuda(const float* data, Index size)
{
    float sum = 0.0f;
    CHECK_CUBLAS(cublasSasum(device::get_cublas_handle(), to_int(size), data, 1, &sum));
    return sum;
}

static float squared_norm_cuda(const float* data, Index size)
{
    float dot = 0.0f;
    CHECK_CUBLAS(cublasSdot(device::get_cublas_handle(), to_int(size),
                            data, 1, data, 1, &dot));
    return dot;
}

// The one-block reduction preserves a fixed summation order. Larger batches
// use the extra float after the terms for cuBLAS, keeping the sum on the GPU.
static void accumulate_terms(float* terms, Index size, float scale, float* error_sum, bool squared = false)
{
    if (accumulate_metric_terms_cuda(terms, size, squared, scale, error_sum)) return;

    float* result = terms + size;
    cublasHandle_t handle = device::get_cublas_handle();
    {
        device::CublasPointerModeGuard pointer_mode(handle, CUBLAS_POINTER_MODE_DEVICE);
        if (squared)
            CHECK_CUBLAS(cublasSdot(handle, to_int(size), terms, 1, terms, 1, result));
        else
            CHECK_CUBLAS(cublasSasum(handle, to_int(size), terms, 1, result));
    }
    accumulate_scaled_metric_cuda(result, scale, error_sum);
}

static void token_metrics_cuda(const TensorView& input, const TensorView& target, float* sums)
{
    const Index vocabulary = input.get_shape().back();
    device::set_zero_async(sums, 3 * Index(sizeof(float)), device::get_compute_stream());
    input.dispatch([&]<typename T>() {
        cross_entropy_3d_metrics_cuda<T>(input.size() / vocabulary, to_int(vocabulary),
                                         input.as<T>(), target.as<float>(), sums);
    });
}

#else

#define OPENNN_CUDA_STUBS(X) \
    X(void,  residuals_cuda, (const TensorView&, const TensorView&, float*)) \
    X(void,  scaled_diff_cuda, (const TensorView&, const TensorView&, float, const TensorView&)) \
    X(void,  scaled_minkowski_slope_cuda, (const TensorView&, const TensorView&, float, float, const TensorView&)) \
    X(float, sum_abs_cuda, (const float*, Index)) \
    X(float, squared_norm_cuda, (const float*, Index))

OPENNN_CUDA_STUBS(OPENNN_CUDA_STUB)
#undef OPENNN_CUDA_STUBS

OPENNN_CUDA_TEMPLATE_STUB(weighted_squared_error_cuda)
OPENNN_CUDA_TEMPLATE_STUB(binary_cross_entropy_logits_gradient_cuda)
OPENNN_CUDA_TEMPLATE_STUB(binary_cross_entropy_gradient_cuda)
OPENNN_CUDA_TEMPLATE_STUB(categorical_cross_entropy_gradient_cuda)
OPENNN_CUDA_TEMPLATE_STUB(weighted_cross_entropy_gradient_cuda)
OPENNN_CUDA_TEMPLATE_STUB(cross_entropy_3d_multiple_backward_cuda)

#endif

static float squared_difference(const TensorView& input, const TensorView& target, float* workspace)
{
    if (!input.is_cuda()) return (input.as_vector() - target.as_vector()).squaredNorm();
    residuals_cuda(input, target, workspace);
    return squared_norm_cuda(workspace, input.size());
}

void mean_squared_error(const TensorView& input, const TensorView& target, float& error,
                        float* workspace_device)
{
    error = squared_difference(input, target, workspace_device) / to_type(2 * input.get_shape()[0]);
}

float mean_squared_error_batch(const TensorView& input, const TensorView& target, const TensorView* delta,
                               float* workspace, float* error_sum)
{
#ifdef OPENNN_HAS_CUDA
    if (error_sum)
    {
        const Index samples = input.get_shape()[0];
        if (delta)
            visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), delta->get_type(),
                [&]<typename TIn, typename TOut>() {
                    mean_squared_error_metrics_gradient_cuda<TIn, TOut>(input.size(), samples,
                        input.as<TIn>(), target.as<float>(), delta->as<TOut>(), error_sum);
                });
        else
        {
            residuals_cuda(input, target, workspace);
            accumulate_terms(workspace, input.size(), 1.0f / float(2 * samples), error_sum, true);
        }
        return 0.0f;
    }
#endif
    float error;
    mean_squared_error(input, target, error, workspace);
    if (delta) mean_squared_error_gradient(input, target, *delta);
    return error;
}

void mean_squared_error_gradient(const TensorView& input, const TensorView& target, const TensorView& input_delta)
{
    const Index batch_size = input.get_shape()[0];
    if (input.is_cuda())
        return scaled_diff_cuda(input, target, 1.0f / to_int(batch_size), input_delta);
    input_delta.as_vector().noalias() = (input.as_vector() - target.as_vector()) / to_type(batch_size);
}

void mean_absolute_error(const TensorView& input,
                         const TensorView& target,
                         float& error,
                         float* workspace_device)
{
    throw_if(input.get_shape() != target.get_shape(),
             "mean_absolute_error: input and target shapes must match.");

    if (input.empty())
    {
        error = 0.0f;
        return;
    }

    if (input.is_cuda())
    {
        residuals_cuda(input, target, workspace_device);
        error = sum_abs_cuda(workspace_device, input.size()) / to_type(input.size());
        return;
    }

    error = (input.as_vector() - target.as_vector()).array().abs().mean();
}

float mean_absolute_error_batch(const TensorView& input, const TensorView& target, const TensorView* delta,
                                float* workspace, float* error_sum)
{
    float error = 0.0f;
#ifdef OPENNN_HAS_CUDA
    if (error_sum)
    {
        residuals_cuda(input, target, workspace);
        accumulate_terms(workspace, input.size(), 1.0f / float(input.size()), error_sum);
    }
    else
#endif
        mean_absolute_error(input, target, error, workspace);
    if (delta) mean_absolute_error_gradient(input, target, *delta);
    return error;
}

void mean_absolute_error_gradient(const TensorView& input,
                                  const TensorView& target,
                                  const TensorView& input_delta)
{
    throw_if(input.get_shape() != target.get_shape() || input.get_shape() != input_delta.get_shape(),
             "mean_absolute_error_gradient: input, target and delta shapes must match.");

    if (input.empty()) return;

    const float scale = 1.0f / to_type(input.size());

    // On the GPU this is the Minkowski gradient with power 1, since |d|^0 = 1.
    if (input.is_cuda())
        return scaled_minkowski_slope_cuda(input, target, 1.0f, scale, input_delta);

    input_delta.as_vector().array() = scale * (input.as_vector() - target.as_vector()).array().sign();
}

void normalized_squared_error(const TensorView& input, const TensorView& target, float coefficient, float& error,
                              float* workspace_device)
{
    error = squared_difference(input, target, workspace_device) / (coefficient + EPSILON);
}

float normalized_squared_error_batch(const TensorView& input, const TensorView& target, float normalization,
                                     float batch_scale, const TensorView* delta, float* workspace, float* error_sum)
{
    // Apply epsilon after the batch adjustment only for the gradient.
    const float coefficient = delta ? normalization / batch_scale : normalization;
#ifdef OPENNN_HAS_CUDA
    if (error_sum)
    {
        if (delta) scaled_diff_cuda(input, target, 2.0f / (coefficient + EPSILON), *delta, workspace);
        else residuals_cuda(input, target, workspace);
        accumulate_terms(workspace, input.size(), batch_scale / (normalization + EPSILON), error_sum, true);
        return 0.0f;
    }
#endif
    float error;
    normalized_squared_error(input, target, normalization, error, workspace);
    if (delta) normalized_squared_error_gradient(input, target, coefficient, *delta);
    return error * batch_scale;
}

void normalized_squared_error_gradient(const TensorView& input, const TensorView& target, float coefficient, const TensorView& input_delta)
{
    if (input.is_cuda())
        return scaled_diff_cuda(input, target, 2.0f / (coefficient + EPSILON), input_delta);
    input_delta.as_vector().noalias() = 2.0f * (input.as_vector() - target.as_vector()) / (coefficient + EPSILON);
}

void weighted_squared_error(const TensorView& input, const TensorView& target, float positive, float negative,
                            float& error, float* workspace)
{
    error = weighted_squared_error_batch(input, target, positive, negative, 1.0f, nullptr, workspace, nullptr);
}

float weighted_squared_error_batch(const TensorView& input, const TensorView& target, float positive_weight,
                                   float negative_weight, float coefficient, const TensorView* delta,
                                   float* workspace, float* error_sum)
{
#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        const Type output_type = delta ? delta->get_type() : Type::FP32;
        visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), output_type,
            [&]<typename TIn, typename TOut>() {
                weighted_squared_error_cuda<TIn, TOut>(input.size(), workspace, target.as<float>(), input.as<TIn>(),
                    positive_weight, negative_weight, delta ? delta->as<TOut>() : nullptr, coefficient);
            });
        if (!error_sum) return 0.5f * sum_abs_cuda(workspace, input.size()) * coefficient;
        accumulate_terms(workspace, input.size(), 0.5f * coefficient, error_sum);
        return 0.0f;
    }
#endif
    const auto inputs = input.as_vector().array();
    const auto targets = target.as_vector().array();
    const auto squared_error = (inputs - targets).square();
    const float error = 0.5f * (targets >= 0.5f).select(squared_error * positive_weight, squared_error * negative_weight).sum();
    if (delta) weighted_squared_error_gradient(input, target, positive_weight, negative_weight, coefficient, *delta);
    return error * coefficient;
}

void weighted_squared_error_gradient(const TensorView& input, const TensorView& target, float positive_weight, float negative_weight, float coefficient, const TensorView& input_delta)
{
    if (input.is_cuda()) {
        visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), input_delta.get_type(),
                                                [&]<typename TIn, typename TOut>() {
            weighted_squared_error_cuda<TIn, TOut>(input.size(), nullptr, target.as<float>(), input.as<TIn>(),
                positive_weight, negative_weight, input_delta.as<TOut>(), coefficient);
        });
        return;
    }

    const auto inputs = input.as_vector().array();
    const auto targets = target.as_vector().array();
    const auto difference = inputs - targets;
    input_delta.as_vector().array()
        = (targets >= 0.5f).select(positive_weight * difference, negative_weight * difference) * coefficient;
}

void binary_cross_entropy(const TensorView& input, const TensorView& target, float& error, float* workspace)
{
    error = cross_entropy_batch(input, target, true, {}, nullptr, workspace, nullptr);
}

static float binary_cross_entropy_cpu(const TensorView& input, const TensorView& target)
{
    const Index samples_number = input.get_shape()[0];

    const MatrixMap outputs = input.as_matrix();
    const MatrixMap targets = target.as_matrix();

    return -(targets.array() * (outputs.array() + EPSILON).log()
            + (1.0f - targets.array()) * (1.0f - outputs.array() + EPSILON).log()).sum()
            / to_type(samples_number);
}

void binary_cross_entropy_logits(const TensorView& logits, const TensorView& target,
                                  float& error, float* workspace_device)
{
    error = binary_cross_entropy_logits_batch(logits, target, nullptr, workspace_device, nullptr);
}

float binary_cross_entropy_logits_batch(const TensorView& logits, const TensorView& target, const TensorView* delta,
                                        float* workspace, float* error_sum)
{
#ifdef OPENNN_HAS_CUDA
    if (logits.is_cuda())
    {
        const float scale = 1.0f / float(logits.get_shape()[0]);
        bool accumulated = false;
        if (error_sum)
            visit_type_pair<Type::FP32, Type::BF16>(logits.get_type(), delta ? delta->get_type() : Type::FP32,
                [&]<typename TIn, typename TOut>() {
                    accumulated = accumulate_binary_cross_entropy_logits_cuda<TIn, TOut>(logits.size(),
                        target.as<float>(), logits.as<TIn>(), scale, error_sum, delta ? delta->as<TOut>() : nullptr);
                });
        if (accumulated) return 0.0f;

        logits.dispatch([&]<typename T>() {
            binary_cross_entropy_logits_cuda<T>(logits.size(), workspace, target.as<float>(), logits.as<T>());
        });
        if (delta) binary_cross_entropy_logits_gradient(logits, target, *delta);
        if (!error_sum) return sum_abs_cuda(workspace, logits.size()) / logits.get_shape()[0];
        accumulate_terms(workspace, logits.size(), scale, error_sum);
        return 0.0f;
    }
#endif
    double total = 0.0;
    const float* values = logits.as<float>();
    const float* targets = target.as<float>();
    for (Index i = 0; i < logits.size(); ++i)
    {
        const double x = values[i], y = targets[i];
        total += max(x, 0.0) - x * y + log1p(exp(-abs(x)));
    }
    if (delta) binary_cross_entropy_logits_gradient(logits, target, *delta);
    return float(total / logits.get_shape()[0]);
}

void binary_cross_entropy_logits_gradient(const TensorView& logits, const TensorView& target,
                                           const TensorView& delta)
{
    const float scale = 1.0f / float(logits.get_shape()[0]);
    if (logits.is_cuda())
    {
        visit_type_pair<Type::FP32, Type::BF16>(logits.get_type(), delta.get_type(),
            [&]<typename TIn, typename TOut>() {
                binary_cross_entropy_logits_gradient_cuda<TIn, TOut>(logits.size(),
                    logits.as<TIn>(), target.as<float>(), scale, delta.as<TOut>());
            });
        return;
    }
    const float* values = logits.as<float>();
    const float* targets = target.as<float>();
    float* gradients = delta.as<float>();
    for (Index i = 0; i < logits.size(); ++i)
    {
        const float exponential = exp(-abs(values[i]));
        const float y = targets[i];
        // Preserve small derivatives even when the sigmoid rounds to one.
        const float residual = values[i] >= 0.0f
            ? ((1.0f - y) - y * exponential) / (1.0f + exponential)
            : ((1.0f - y) * exponential - y) / (1.0f + exponential);
        gradients[i] = residual * scale;
    }
}

void categorical_cross_entropy(const TensorView& input, const TensorView& target, float& error, float* workspace)
{
    error = cross_entropy_batch(input, target, false, {}, nullptr, workspace, nullptr);
}

void cross_entropy(const TensorView& input, const TensorView& target, float& error, float* workspace, bool binary)
{
    error = cross_entropy_batch(input, target, binary, {}, nullptr, workspace, nullptr);
}

void weighted_cross_entropy(const TensorView& input, const TensorView& target, const TensorView& weights,
                            float& error, float* workspace)
{
    error = cross_entropy_batch(input, target, false, weights, nullptr, workspace, nullptr);
}

static float categorical_cross_entropy_cpu(const TensorView& input, const TensorView& target,
                                            const TensorView& class_weights)
{
    const MatrixMap outputs = input.as_matrix();
    const MatrixMap targets = target.as_matrix();
    const auto log_probabilities = (outputs.array() + EPSILON).log();
    const float divisor = to_type(-input.get_shape()[0]);
    if (class_weights.empty()) return (targets.array() * log_probabilities).sum() / divisor;

    const VectorMap weights = class_weights.as_vector();
    return (targets.array().rowwise() * weights.transpose().array() * log_probabilities).sum() / divisor;
}

float cross_entropy_batch(const TensorView& input, const TensorView& target, bool binary,
                          const TensorView& class_weights, const TensorView* delta, float* workspace, float* error_sum)
{
    float error = 0.0f;
#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        input.dispatch([&]<typename T>() {
            if (binary)
                binary_cross_entropy_cuda<T>(input.size(), workspace, target.as<float>(), input.as<T>(), EPSILON);
            else
                categorical_cross_entropy_cuda<T>(input.size(), workspace, target.as<float>(), input.as<T>(), EPSILON,
                    class_weights.empty() ? nullptr : class_weights.as<float>(), to_int(class_weights.size()));
        });
        const Index samples = input.get_shape()[0];
        if (error_sum) accumulate_terms(workspace, input.size(), 1.0f / float(samples), error_sum);
        else error = sum_abs_cuda(workspace, input.size()) / samples;
    }
    else
#endif
        error = binary ? binary_cross_entropy_cpu(input, target)
                       : categorical_cross_entropy_cpu(input, target, class_weights);

    if (delta)
    {
        if (class_weights.empty()) cross_entropy_gradient(input, target, *delta, binary);
        else weighted_cross_entropy_gradient(input, target, class_weights, *delta);
    }
    return error;
}

void cross_entropy_gradient(const TensorView& input, const TensorView& target, const TensorView& input_delta,
                            bool binary)
{
    if (input.is_cuda()) {
        const float scale = 1.0f / static_cast<float>(input.get_shape()[0]);

        input.dispatch([&]<typename T>() {
            if (binary)
                binary_cross_entropy_gradient_cuda<T>(input.size(),
                    input_delta.as<T>(), target.as<float>(), input.as<T>(), EPSILON, scale);
            else
                categorical_cross_entropy_gradient_cuda<T>(input.size(),
                    input_delta.as<T>(), target.as<float>(), input.as<T>(), scale);
        });
        return;
    }
    const Index samples_number = input.get_shape()[0];

    const MatrixMap outputs = input.as_matrix();
    const MatrixMap targets = target.as_matrix();
    MatrixMap gradients = input_delta.as_matrix();

    if (binary)
        gradients.array() = (-targets.array() / (outputs.array() + EPSILON)
                             + (1.0f - targets.array()) / (1.0f - outputs.array() + EPSILON))
                            / to_type(samples_number);
    else
        gradients = (outputs - targets) / to_type(samples_number);
}

// Softmax outputs: the derivative with respect to the logits is (sum_k w_k y_k) p - w y.
void weighted_cross_entropy_gradient(const TensorView& input, const TensorView& target, const TensorView& class_weights,
                                     const TensorView& input_delta)
{
    const Index samples_number = input.get_shape()[0];
    const float scale = 1.0f / to_type(samples_number);

    if (input.is_cuda()) {
        input.dispatch([&]<typename T>() {
            weighted_cross_entropy_gradient_cuda<T>(samples_number, input_delta.as<T>(), target.as<float>(), input.as<T>(),
                                                    class_weights.as<float>(), to_int(class_weights.size()), scale);
        });
        return;
    }

    const MatrixMap outputs = input.as_matrix();
    const MatrixMap targets = target.as_matrix();
    const VectorMap weights = class_weights.as_vector();
    const VectorR sample_weights = targets * weights;
    MatrixMap gradients = input_delta.as_matrix();

    gradients.array() = (outputs.array().colwise() * sample_weights.array()
                         - targets.array().rowwise() * weights.transpose().array()) * scale;
}

void minkowski_error(const TensorView& input, const TensorView& target, float power, float& error, float* workspace_device)
{
    error = minkowski_error_batch(input, target, power, nullptr, workspace_device, nullptr);
}

float minkowski_error_batch(const TensorView& input, const TensorView& target, float power, const TensorView* delta,
                            float* workspace, float* error_sum)
{
    const float divisor = power * to_type(input.get_shape()[0]);
    float error = 0.0f;
#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        input.dispatch([&]<typename T>() {
            minkowski_error_cuda<T>(input.size(), workspace, target.as<float>(), input.as<T>(), power);
        });
        if (error_sum) accumulate_terms(workspace, input.size(), 1.0f / divisor, error_sum);
        else error = sum_abs_cuda(workspace, input.size()) / divisor;
    }
    else
#endif
        error = (input.as_vector() - target.as_vector()).array().abs().pow(power).sum() / divisor;

    if (delta) minkowski_error_gradient(input, target, power, *delta);
    return error;
}

// on_gpu is kept for source compatibility: the input's device decides, as in the other errors.
void minkowski_error_gradient(const TensorView& input,
                              const TensorView& target,
                              float power,
                              const TensorView& input_delta,
                              [[maybe_unused]] bool on_gpu)
{
    const Index batch_size = input.get_shape()[0];
    const float scale = 1.0f / to_type(batch_size);

    if (input.is_cuda())
        return scaled_minkowski_slope_cuda(input, target, power, scale, input_delta);

    const VectorR difference_vec = input.as_vector() - target.as_vector();
    const float exponent = power - 1.0f;
    input_delta.as_vector().array() = scale
        * difference_vec.array().sign()
        * difference_vec.array().abs().unaryExpr([exponent](float x) { return pow(x, exponent); });
}

void cross_entropy_3d(const TensorView& input, const TensorView& target, float& error,
                      Index& active_tokens_out, Index& correct_tokens_out,
                      float* reduction_device)
{
    const Index vocabulary_size = input.get_shape().back();

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        token_metrics_cuda(input, target, reduction_device);
        const auto stream = device::get_compute_stream();
        float host_results[3];
        device::copy_async(host_results, reduction_device,
                           3 * Index(sizeof(float)),
                           device::CopyKind::DeviceToHost,
                           stream);
        device::synchronize(stream);

        const float sum_loss      = host_results[0];
        const float active_count  = host_results[1];
        const float correct_count = host_results[2];

        active_tokens_out = static_cast<Index>(active_count);
        correct_tokens_out = static_cast<Index>(correct_count);
        error = active_count > 0 ? sum_loss / active_count : 0.0f;
        return;
    }
#endif

    (void)reduction_device;

    const Index token_count = input.size() / vocabulary_size;
    const MatrixMap outputs_flat = input.as_flat_matrix();
    const VectorMap targets_flat = target.as_vector();

    float total_log_loss = 0;
    Index active_tokens = 0;
    Index correct_tokens = 0;

    // The input is LOGITS, not probabilities: the softmax is fused in here rather than
    // applied by the output layer, which is what torch.nn.CrossEntropyLoss does and what
    // lets inference skip a vocabulary-wide softmax per token entirely.
    //
    //     loss = logsumexp(row) - row[target]
    //
    // The max subtraction is what makes that stable, and it is the same max the accuracy
    // count needs, so it costs nothing extra.
    #pragma omp parallel for reduction(+:total_log_loss, active_tokens, correct_tokens)
    for (Index token_index = 0; token_index < token_count; ++token_index)
    {
        const Index target_index = static_cast<Index>(targets_flat(token_index));

        if (target_index <= 0 || target_index >= vocabulary_size) continue;

        const auto row = outputs_flat.row(token_index);

        Index best_index;
        const float max_logit = row.maxCoeff(&best_index);
        const float sum_exp = (row.array() - max_logit).exp().sum();

        total_log_loss += log(sum_exp) + max_logit - row(target_index);
        ++active_tokens;

        if (best_index == target_index) ++correct_tokens;
    }

    active_tokens_out = active_tokens;
    correct_tokens_out = correct_tokens;
    error = active_tokens > 0 ? total_log_loss / to_type(active_tokens) : 0.0f;
}

#ifdef OPENNN_HAS_CUDA
void cross_entropy_3d_device(const TensorView& input, const TensorView& target, const TensorView* delta,
                              float* workspace, float* error_sum, float* accuracy_sum, double* token_sums)
{
    token_metrics_cuda(input, target, workspace);
    accumulate_cross_entropy_3d_metrics_cuda(workspace, error_sum, accuracy_sum, token_sums);
    if (delta) cross_entropy_3d_gradient_device_count(input, target, *delta, workspace + 1);
}
#endif

float cross_entropy_3d_batch(const TensorView& input, const TensorView& target, Index& active_tokens,
                             float& accuracy, const TensorView* delta, float* workspace,
                             float* error_sum, float* accuracy_sum)
{
#ifdef OPENNN_HAS_CUDA
    if (error_sum)
    {
        cross_entropy_3d_device(input, target, delta, workspace, error_sum, accuracy_sum, nullptr);
        return 0.0f;
    }
#endif
    float error;
    Index correct_tokens = 0;
    cross_entropy_3d(input, target, error, active_tokens, correct_tokens, workspace);
    accuracy = active_tokens > 0 ? float(correct_tokens) / float(active_tokens) : 0.0f;
    if (delta) cross_entropy_3d_gradient(input, target, *delta, active_tokens);
    return error;
}

static void token_gradient_cuda(const TensorView& input, const TensorView& target, const TensorView& delta,
                                float scale, const float* device_count)
{
    input.dispatch([&]<typename T>() {
        cross_entropy_3d_multiple_backward_cuda<T>(static_cast<size_t>(input.size()), to_int(input.get_shape().back()),
            input.as<T>(), target.as<float>(), delta.as<T>(), scale, device_count);
    });
}

void cross_entropy_3d_gradient(const TensorView& input, const TensorView& target, const TensorView& input_delta,
                               Index active_tokens_count)
{
    const Index vocabulary_size = input.get_shape().back();

    const float scale = active_tokens_count > 0 ? 1.0f / to_type(active_tokens_count) : 0.0f;
    if (input.is_cuda()) return token_gradient_cuda(input, target, input_delta, scale, nullptr);

    const Index token_count = input.size() / vocabulary_size;
    MatrixMap gradients_flat = input_delta.as_flat_matrix();
    const MatrixMap outputs_flat = input.as_flat_matrix();
    const VectorMap targets_flat = target.as_vector();

    // d(loss)/d(logits) = softmax(logits) - onehot(target), scaled. The softmax is computed
    // here because the output layer no longer applies one; the delta is the same quantity
    // the probability-input version produced, so nothing downstream changes.
    //
    // Written to tolerate gradients_flat aliasing outputs_flat: every element of a row is
    // read into the exponentials before any of that row is written.
    #pragma omp parallel for
    for (Index token_index = 0; token_index < token_count; ++token_index)
    {
        const Index target_index = static_cast<Index>(targets_flat(token_index));
        if (target_index > 0 && target_index < vocabulary_size)
        {
            const auto row = outputs_flat.row(token_index);
            const float max_logit = row.maxCoeff();
            const ArrayXf exponentials = (row.array() - max_logit).exp();

            gradients_flat.row(token_index) = (scale / exponentials.sum()) * exponentials.matrix();
            gradients_flat(token_index, target_index) -= scale;
        }
        else
            gradients_flat.row(token_index).setZero();
    }
}

void cross_entropy_3d_gradient_device_count(const TensorView& input, const TensorView& target, const TensorView& input_delta,
                                            const float* active_tokens_count_device)
{
    if (input.is_cuda())
        return token_gradient_cuda(input, target, input_delta, 0.0f, active_tokens_count_device);

    const Index vocabulary_size = input.get_shape().back();

    Index active_tokens_count = 0;
    const Index token_count = input.size() / vocabulary_size;
    const VectorMap targets_flat = target.as_vector();
    for (Index token_index = 0; token_index < token_count; ++token_index)
    {
        const Index target_index = static_cast<Index>(targets_flat(token_index));
        if (target_index > 0 && target_index < vocabulary_size) ++active_tokens_count;
    }

    cross_entropy_3d_gradient(input, target, input_delta, active_tokens_count);
}

void l1_regularization(const TensorView& parameters, float lambda, float& penalty)
{
    if (parameters.is_cuda())
    {
        penalty = lambda * sum_abs_cuda(parameters.as<float>(), parameters.size());
        return;
    }
    penalty = lambda * parameters.as_vector().lpNorm<1>();
}

void l1_regularization_gradient(const TensorView& parameters, float lambda, const TensorView& gradient)
{
#ifdef OPENNN_HAS_CUDA
    if (parameters.is_cuda())
    {
        l1_gradient_cuda<float>(parameters.size(), gradient.as<float>(), parameters.as<float>(), lambda);
        return;
    }
#endif
    gradient.as_vector().array() += lambda * parameters.as_vector().array().sign();
}

void l2_regularization(const TensorView& parameters, float lambda, float& penalty)
{
    if (parameters.is_cuda())
    {
        penalty = 0.5f * lambda * squared_norm_cuda(parameters.as<float>(), parameters.size());
        return;
    }
    penalty = 0.5f * lambda * parameters.as_vector().squaredNorm();
}

void l2_regularization_gradient(const TensorView& parameters, float lambda, const TensorView& gradient)
{
#ifdef OPENNN_HAS_CUDA
    if (parameters.is_cuda())
    {
        const int total_size = to_int(parameters.size());
        CHECK_CUBLAS(cublasAxpyEx(device::get_cublas_handle(), total_size,
                                  &lambda,         CUDA_R_32F,
                                  parameters.get_data(), CUDA_R_32F, 1,
                                  gradient.get_data(),   CUDA_R_32F, 1,
                                  CUDA_R_32F));
        return;
    }
#endif
    gradient.as_vector().noalias() += lambda * parameters.as_vector();
}

}
