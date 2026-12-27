// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/training/kernel_losses.cuh"

template<typename T>
__global__ void minkowski_error_kernel(const int n, float* __restrict__ term_results, const float* __restrict__ targets, const T* __restrict__ outputs, const float power)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
        term_results[i] = powf(fabsf(static_cast<float>(outputs[i]) - targets[i]), power);
}

template<typename T>
void minkowski_error_cuda(const Index n, float* term_results, const float* targets, const T* outputs, const float power)
{
    launch_elementwise(n, minkowski_error_kernel<T>, term_results, targets, outputs, power);
}

// Derivative of |d|^p / p: sign(d) |d|^(p-1), and zero at a zero residual.
__device__ __forceinline__ float minkowski_slope(const float difference, const float power)
{
    const float sign = difference > 0.0f ? 1.0f : (difference < 0.0f ? -1.0f : 0.0f);
    return sign * powf(fabsf(difference), power - 1.0f);
}

template<typename T>
__global__ void minkowski_error_gradient_kernel(const int n, T* __restrict__ deltas, const float* __restrict__ targets, const T* __restrict__ outputs, const float power, const float scale)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
        deltas[i] = static_cast<T>(scale * minkowski_slope(static_cast<float>(outputs[i]) - targets[i], power));
}

template<typename T>
void minkowski_error_gradient_cuda(const Index n,
                                   T* deltas,
                                   const float* targets,
                                   const T* outputs,
                                   const float power,
                                   const float scale)
{
    launch_elementwise(n, minkowski_error_gradient_kernel<T>, deltas, targets, outputs, power, scale);
}

template<typename T>
__global__ void binary_cross_entropy_kernel(const int n, float* __restrict__ term_results, const float* __restrict__ targets, const T* __restrict__ outputs, const float epsilon)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float out = static_cast<float>(outputs[i]);
        const float tgt = targets[i];

        const float log_pos = logf(out + epsilon);
        const float log_neg = logf(1.0f - out + epsilon);

        term_results[i] = fmaf(tgt, log_pos - log_neg, log_neg);
    }
}

template<typename T>
void binary_cross_entropy_cuda(const Index n, float* term_results, const float* targets, const T* outputs, const float epsilon)
{
    launch_elementwise(n, binary_cross_entropy_kernel<T>, term_results, targets, outputs, epsilon);
}

template<typename T>
__global__ void binary_cross_entropy_logits_kernel(const int n, float* __restrict__ terms,
                                                   const float* __restrict__ targets,
                                                   const T* __restrict__ logits)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float x = static_cast<float>(logits[i]);
        terms[i] = fmaxf(x, 0.0f) - x * targets[i] + log1pf(expf(-fabsf(x)));
    }
}

template<typename T>
void binary_cross_entropy_logits_cuda(const Index n, float* terms, const float* targets, const T* logits)
{
    launch_elementwise(n, binary_cross_entropy_logits_kernel<T>, terms, targets, logits);
}

template<typename T>
__global__ void binary_cross_entropy_gradient_kernel(
    const int n,
    T* __restrict__ deltas,
    const float* __restrict__ targets,
    const T* __restrict__ outputs,
    const float epsilon, const float scaling_factor)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float out = static_cast<float>(outputs[i]);
        const float tgt = targets[i];
        deltas[i] = static_cast<T>(((1.0f - tgt) / (1.0f - out + epsilon) - tgt / (out + epsilon)) * scaling_factor);
    }
}

template<typename T>
void binary_cross_entropy_gradient_cuda(const Index n, T* deltas, const float* targets, const T* outputs, const float epsilon, const float scaling_factor)
{
    launch_elementwise(n, binary_cross_entropy_gradient_kernel<T>, deltas, targets, outputs, epsilon, scaling_factor);
}

// Without class weights every class weighs one.
template<typename T>
__global__ void categorical_cross_entropy_kernel(const int n, float* __restrict__ term_results, const float* __restrict__ targets, const T* __restrict__ outputs, const float epsilon,
                                                 const float* __restrict__ class_weights, const int classes)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float tgt = class_weights ? class_weights[i % classes] * targets[i] : targets[i];
        term_results[i] = (tgt > 0.0f) ? tgt * logf(static_cast<float>(outputs[i]) + epsilon) : 0.0f;
    }
}

template<typename T>
void categorical_cross_entropy_cuda(const Index n, float* term_results, const float* targets, const T* outputs, const float epsilon,
                                    const float* class_weights, const int classes)
{
    launch_elementwise(n, categorical_cross_entropy_kernel<T>, term_results, targets, outputs, epsilon, class_weights, classes);
}

template<typename T>
__global__ void categorical_cross_entropy_gradient_kernel(
    const int n,
    T* __restrict__ deltas,
    const float* __restrict__ targets,
    const T* __restrict__ outputs,
    const float scaling_factor)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
        deltas[i] = static_cast<T>((static_cast<float>(outputs[i]) - targets[i]) * scaling_factor);
}

template<typename T>
void categorical_cross_entropy_gradient_cuda(const Index n, T* deltas, const float* targets, const T* outputs, const float scaling_factor)
{
    launch_elementwise(n, categorical_cross_entropy_gradient_kernel<T>, deltas, targets, outputs, scaling_factor);
}

// One thread per sample: the row needs its weight sum_k w_k y_k before any delta is written.
template<typename T>
__global__ void weighted_cross_entropy_gradient_kernel(
    const int rows,
    T* __restrict__ deltas,
    const float* __restrict__ targets,
    const T* __restrict__ outputs,
    const float* __restrict__ class_weights,
    const int classes,
    const float scaling_factor)
{
    for (Index row = Index(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += Index(blockDim.x) * gridDim.x)
    {
        const Index offset = row * classes;

        float sample_weight = 0.0f;
        for (int j = 0; j < classes; ++j)
            sample_weight = fmaf(class_weights[j], targets[offset + j], sample_weight);

        for (int j = 0; j < classes; ++j)
            deltas[offset + j] = static_cast<T>((sample_weight * static_cast<float>(outputs[offset + j])
                                                 - class_weights[j] * targets[offset + j]) * scaling_factor);
    }
}

template<typename T>
void weighted_cross_entropy_gradient_cuda(const Index rows, T* deltas, const float* targets, const T* outputs,
                                          const float* class_weights, const int classes, const float scaling_factor)
{
    launch_elementwise(rows, weighted_cross_entropy_gradient_kernel<T>, deltas, targets, outputs, class_weights, classes, scaling_factor);
}

template<typename T>
__global__ void weighted_squared_error_kernel(const int n, float* __restrict__ term_results, const float* __restrict__ targets, const T* __restrict__ outputs, const float positives_weight, const float negatives_weight)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float tgt = targets[i];
        const float diff = static_cast<float>(outputs[i]) - tgt;
        const float weight = (tgt >= 0.5f) ? positives_weight : negatives_weight;

        term_results[i] = diff * diff * weight;
    }
}

template<typename T>
void weighted_squared_error_cuda(const Index n, float* term_results, const float* targets, const T* outputs, const float positives_weight, const float negatives_weight)
{
    launch_elementwise(n, weighted_squared_error_kernel<T>, term_results, targets, outputs, positives_weight, negatives_weight);
}

template<typename T>
__global__ void weighted_squared_error_gradient_kernel(
    const int n,
    T* __restrict__ deltas,
    const float* __restrict__ targets,
    const T* __restrict__ outputs,
    const float positives_weight,
    const float negatives_weight,
    const float scaling_factor)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float tgt = targets[i];
        const float diff = static_cast<float>(outputs[i]) - tgt;
        const float weight = (tgt >= 0.5f) ? positives_weight : negatives_weight;
        deltas[i] = static_cast<T>(diff * weight * scaling_factor);
    }
}

template<typename T>
void weighted_squared_error_gradient_cuda(const Index n, T* deltas, const float* targets, const T* outputs, const float positives_weight, const float negatives_weight, const float scaling_factor)
{
    launch_elementwise(n, weighted_squared_error_gradient_kernel<T>, deltas, targets, outputs, positives_weight, negatives_weight, scaling_factor);
}

template<typename T>
__global__ void cross_entropy_3d_metrics_kernel(const int total_tokens, const int vocab_size,
                                                const T* __restrict__ outputs,
                                                const float* __restrict__ targets,
                                                float* __restrict__ sums)
{
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;

    float loss = 0.0f, active = 0.0f, correct = 0.0f;

    for (int token = blockIdx.x * warps + warp; token < total_tokens; token += gridDim.x * warps)
    {
        const int target_class = static_cast<int>(targets[token]);
        if (target_class <= 0 || target_class >= vocab_size) continue;

        const T* row = outputs + Index(token) * vocab_size;
        float best_value = -INFINITY;
        int best_index = 0;
        for (int k = lane; k < vocab_size; k += 32)
        {
            const float value = static_cast<float>(row[k]);
            if (value > best_value) { best_value = value; best_index = k; }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            const float other_value = __shfl_down_sync(0xffffffffu, best_value, offset);
            const int   other_index = __shfl_down_sync(0xffffffffu, best_index, offset);
            if (other_value > best_value || (other_value == best_value && other_index < best_index))
            {
                best_value = other_value;
                best_index = other_index;
            }
        }
        // The argmax reduction leaves the winner in lane 0 only, so broadcast before use.
        const float row_max = __shfl_sync(0xffffffffu, best_value, 0);
        const int   arg_max = __shfl_sync(0xffffffffu, best_index, 0);

        float sum_exp = 0.0f;
        for (int k = lane; k < vocab_size; k += 32)
            sum_exp += __expf(static_cast<float>(row[k]) - row_max);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum_exp += __shfl_down_sync(0xffffffffu, sum_exp, offset);

        if (lane == 0)
        {
            loss += logf(sum_exp) + row_max - static_cast<float>(row[target_class]);
            active += 1.0f;
            correct += arg_max == target_class ? 1.0f : 0.0f;
        }
    }

    __shared__ float block_loss[32], block_active[32], block_correct[32];
    if (lane == 0)
    {
        block_loss[warp] = loss;
        block_active[warp] = active;
        block_correct[warp] = correct;
    }
    __syncthreads();
    if (warp == 0)
    {
        loss    = lane < warps ? block_loss[lane]    : 0.0f;
        active  = lane < warps ? block_active[lane]  : 0.0f;
        correct = lane < warps ? block_correct[lane] : 0.0f;
        loss = warp_reduce_sum(loss);
        active = warp_reduce_sum(active);
        correct = warp_reduce_sum(correct);
        if (lane == 0)
        {
            atomicAdd(sums + 0, loss);
            atomicAdd(sums + 1, active);
            atomicAdd(sums + 2, correct);
        }
    }
}

template<typename T>
void cross_entropy_3d_metrics_cuda(const Index total_tokens, const int vocab_size,
                                   const T* outputs, const float* targets, float* sums)
{
    if (total_tokens <= 0) return;
    const int warps_per_block = block_size / 32;
    const Index needed = (total_tokens + warps_per_block - 1) / warps_per_block;
    const int blocks = int(needed < 4096 ? needed : 4096);
    OPENNN_CUDA_LAUNCH(cross_entropy_3d_metrics_kernel<T><<<blocks, block_size, 0, opennn::device::get_compute_stream()>>>(
        int(total_tokens), vocab_size, outputs, targets, sums));
}

// One warp per token. The inputs are logits, so the softmax denominator is a per-row
// reduction and this can no longer be a flat elementwise kernel.
//
// Safe when output_deltas aliases outputs, which it does whenever
// Loss::output_delta_overwrites_outputs() is on: the max and sum reductions are complete
// (and broadcast) before any store, and in the final loop each lane writes only the
// element it just read.
template<typename T>
__global__ void cross_entropy_3d_multiple_backward_kernel(const int total_tokens,
                                                          const int vocab_size,
                                                          const T* outputs,
                                                          const float* __restrict__ targets,
                                                          T* output_deltas,
                                                          float scale_factor,
                                                          const float* __restrict__ active_count_device)
{
    if (active_count_device)
    {
        const float active_count = active_count_device[0];
        scale_factor = active_count > 0.0f ? 1.0f / active_count : 0.0f;
    }

    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;

    for (int token = blockIdx.x * warps + warp; token < total_tokens; token += gridDim.x * warps)
    {
        const T* row = outputs + Index(token) * vocab_size;
        T* delta_row = output_deltas + Index(token) * vocab_size;

        const int target_class = static_cast<int>(targets[token]);

        if (target_class <= 0 || target_class >= vocab_size)
        {
            for (int k = lane; k < vocab_size; k += 32)
                delta_row[k] = static_cast<T>(0.0f);
            continue;
        }

        float row_max = -INFINITY;
        for (int k = lane; k < vocab_size; k += 32)
            row_max = fmaxf(row_max, static_cast<float>(row[k]));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            row_max = fmaxf(row_max, __shfl_down_sync(0xffffffffu, row_max, offset));
        row_max = __shfl_sync(0xffffffffu, row_max, 0);

        float sum_exp = 0.0f;
        for (int k = lane; k < vocab_size; k += 32)
            sum_exp += __expf(static_cast<float>(row[k]) - row_max);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum_exp += __shfl_down_sync(0xffffffffu, sum_exp, offset);
        sum_exp = __shfl_sync(0xffffffffu, sum_exp, 0);

        const float normalization = scale_factor / sum_exp;

        for (int k = lane; k < vocab_size; k += 32)
        {
            const float scaled_probability = __expf(static_cast<float>(row[k]) - row_max) * normalization;
            delta_row[k] = static_cast<T>(scaled_probability
                                          - (k == target_class ? scale_factor : 0.0f));
        }
    }
}

template<typename T>
void cross_entropy_3d_multiple_backward_cuda(const Index n,
                                             const int vocab_size,
                                             const T* outputs,
                                             const float* targets,
                                             T* output_deltas,
                                             const float scale_factor,
                                             const float* active_count_device)
{
    if (n <= 0 || vocab_size <= 0) return;

    const Index total_tokens = n / vocab_size;
    const int warps_per_block = block_size / 32;
    const Index needed = (total_tokens + warps_per_block - 1) / warps_per_block;
    const int blocks = int(needed < 4096 ? needed : 4096);

    OPENNN_CUDA_LAUNCH(cross_entropy_3d_multiple_backward_kernel<T><<<blocks, block_size, 0,
        opennn::device::get_compute_stream()>>>(
            int(total_tokens), vocab_size, outputs, targets, output_deltas,
            scale_factor, active_count_device));
}

__global__ void accumulate_scaled_metric_kernel(const float* __restrict__ value,
                                                const float scale,
                                                float* __restrict__ error_sum)
{
    error_sum[0] += value[0] * scale;
}

void accumulate_scaled_metric_cuda(const float* value, float scale, float* error_sum)
{
    launch_single(nullptr, accumulate_scaled_metric_kernel, value, scale, error_sum);
}

constexpr int metric_terms_threads = 1024;

// The terms a metric adds: |x| or x^2 of a stored per-element term, or binary
// cross-entropy straight from the logits, which leaves out the kernel that
// would store its terms. one(i) is element i, four(v) elements 4v to 4v + 3.
template<bool Squared>
struct StoredTerms
{
    const float* terms;

    __device__ static float value(const float x) { return Squared ? x * x : fabsf(x); }
    __device__ float one(const int i) const { return value(terms[i]); }
    __device__ float four(const int v) const
    {
        const float4 x = reinterpret_cast<const float4*>(terms)[v];
        return value(x.x) + value(x.y) + value(x.z) + value(x.w);
    }
};

template<typename T>
struct BinaryLogitTerms
{
    const T* logits;
    const float* targets;

    __device__ static float value(const float x, const float t)
    {
        return fabsf(fmaxf(x, 0.0f) - x * t + log1pf(expf(-fabsf(x))));
    }
    __device__ float one(const int i) const { return value(element_to_float(logits[i]), targets[i]); }
    __device__ float four(const int v) const
    {
        float x[4];
        VecIO<T, 4>::load_float(logits + size_t(v) * 4, x);
        const float4 t = reinterpret_cast<const float4*>(targets)[v];
        return value(x[0], t.x) + value(x[1], t.y) + value(x[2], t.z) + value(x[3], t.w);
    }
};

// One block, four groups of four terms in flight a thread: each thread adds
// its strided terms, the warps fold theirs and the first warp folds the
// warps', a fixed order whatever the stream. error_sum[0] += scale * the sum.
template<typename Terms>
__global__ void accumulate_metric_terms_kernel(const int n, const bool vectorized, const Terms terms,
                                               const float scale, float* __restrict__ error_sum)
{
    constexpr int unroll = 4;
    __shared__ float warp_sums[metric_terms_threads / 32];

    const int vectors = vectorized ? n / 4 : 0;

    float sum = 0.0f;
    for (int base = int(threadIdx.x); base < vectors; base += metric_terms_threads * unroll)
    {
        float part[unroll];
        #pragma unroll
        for (int u = 0; u < unroll; ++u)
        {
            const int v = base + u * metric_terms_threads;
            part[u] = v < vectors ? terms.four(v) : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < unroll; ++u) sum += part[u];
    }
    for (int i = vectors * 4 + int(threadIdx.x); i < n; i += metric_terms_threads)
        sum += terms.one(i);

    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);

    const int lane = int(threadIdx.x & 31);
    const int warp = int(threadIdx.x >> 5);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp != 0) return;

    sum = warp_sums[lane];
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) error_sum[0] += sum * scale;
}

// A batch's terms in one launch instead of cuBLAS's two passes and the
// accumulation after them. One multiprocessor reads half a megabyte in about
// the time those take; past that the grid-wide reduction wins.
template<typename Terms>
static bool launch_metric_terms(const Index n, const bool vectorized, const Terms& terms, const float scale,
                                float* error_sum)
{
    constexpr Index most_terms = Index(1) << 17;
    if (n <= 0 || n > most_terms) return false;

    OPENNN_CUDA_LAUNCH((accumulate_metric_terms_kernel<Terms><<<1, metric_terms_threads, 0,
                        opennn::device::get_compute_stream()>>>(int(n), vectorized, terms, scale, error_sum)));
    return true;
}

bool accumulate_metric_terms_cuda(const float* terms, const Index n, const bool squared, const float scale,
                                  float* error_sum)
{
    const bool vectorized = is_aligned<16>(terms);
    return squared ? launch_metric_terms(n, vectorized, StoredTerms<true>{terms}, scale, error_sum)
                   : launch_metric_terms(n, vectorized, StoredTerms<false>{terms}, scale, error_sum);
}

template<typename T>
bool accumulate_binary_cross_entropy_logits_cuda(const Index n, const float* targets, const T* logits,
                                                 const float scale, float* error_sum)
{
    const bool vectorized = is_aligned<16>(targets) && is_aligned<4 * sizeof(T)>(logits);
    return launch_metric_terms(n, vectorized, BinaryLogitTerms<T>{logits, targets}, scale, error_sum);
}

__global__ void accumulate_cross_entropy_3d_metrics_kernel(const float* __restrict__ values,
                                                           float* __restrict__ error_sum,
                                                           float* __restrict__ accuracy_sum)
{
    const float loss_sum = values[0];
    const float active_count = values[1];
    const float correct_count = values[2];

    if (active_count > 0.0f)
    {
        error_sum[0] += loss_sum / active_count;
        if (accuracy_sum) accuracy_sum[0] += correct_count / active_count;
    }
}

void accumulate_cross_entropy_3d_metrics_cuda(const float* values,
                                              float* error_sum,
                                              float* accuracy_sum)
{
    launch_single(nullptr, accumulate_cross_entropy_3d_metrics_kernel, values, error_sum, accuracy_sum);
}

template<typename T>
__device__ __forceinline__ void l1_gradient_one(T& d, T p, float weight)
{
    const float pf = static_cast<float>(p);
    const float s = (pf > 0.0f) ? 1.0f : ((pf < 0.0f) ? -1.0f : 0.0f);
    d = static_cast<T>(static_cast<float>(d) + weight * s);
}

template<typename T>
__global__ void l1_gradient_kernel(
    const int n_vec, const int n,
    T* __restrict__ deltas,
    const T* __restrict__ parameters,
    const float weight)
{
    constexpr int vec_width = vec16<T>;

    const Index tid = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;

    float4* const       d_v = reinterpret_cast<float4*>(deltas);
    const float4* const p_v = reinterpret_cast<const float4*>(parameters);

    for (Index i = tid; i < n_vec; i += stride)
    {
        float4 d_chunk = d_v[i];
        float4 p_chunk = p_v[i];
        T* d_lanes = reinterpret_cast<T*>(&d_chunk);
        T* p_lanes = reinterpret_cast<T*>(&p_chunk);

        #pragma unroll
        for (int k = 0; k < vec_width; ++k)
            l1_gradient_one(d_lanes[k], p_lanes[k], weight);

        d_v[i] = d_chunk;
    }

    const int tail_start = n_vec * vec_width;
    for (Index i = tail_start + tid; i < n; i += stride)
        l1_gradient_one(deltas[i], parameters[i], weight);
}

template<typename T>
void l1_gradient_cuda(const Index n, T* deltas, const T* parameters, const float weight)
{
    launch_vec_on<vec16<T>>(opennn::device::get_compute_stream(), n, are_aligned<16>(deltas, parameters),
                            l1_gradient_kernel<T>, deltas, parameters, weight);
}

// Slots are [sample][row][column][box]; the sample drops out through the modulo.
__device__ __forceinline__ void yolo_slot_cell(const Index slot, const int boxes_per_cell, const int grid_size,
                                               float& column, float& row)
{
    const int cell = int(slot) / boxes_per_cell;
    column = static_cast<float>(cell % grid_size);
    row    = static_cast<float>((cell / grid_size) % grid_size);
}

__global__ void yolo_loss_forward_kernel(
    const int n_boxes,
    const float* __restrict__ output,
    const float* __restrict__ target,
    float* __restrict__ error_accum,
    const int values_per_box,
    const int classes_number,
    const int sigmoid_classes,
    const int grid_size,
    const int boxes_per_cell,
    const opennn::YoloLambdas lambdas)
{
    float thread_loss = 0.0f;

    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n_boxes; i += Index(blockDim.x) * gridDim.x)
    {
        const float* out = output + i * values_per_box;
        const float* tgt = target + i * values_per_box;

        // Role from the objectness target: a NaN tau fails both tests and is ignored.
        const float tau = tgt[4];

        if (tau >= 0.5f)
        {
            float column, row;
            yolo_slot_cell(i, boxes_per_cell, grid_size, column, row);

            const opennn::YoloObjectLoss loss = opennn::yolo_object_slot_loss(
                out, tgt, column, row, static_cast<float>(grid_size),
                classes_number, sigmoid_classes != 0, lambdas.focal_gamma);

            thread_loss += lambdas.giou * loss.box + loss.objectness + lambdas.cls * loss.classes;
        }
        else if (tau > -0.5f)
            thread_loss -= opennn::yolo_background_log_likelihood(out[4], lambdas.obj_focal_gamma, lambdas.noobj);
    }

    // blockDim.x is uniform across the block, so either every thread reaches the
    // barriers of the warp-shuffle reduction or none does. Partial warps cannot use
    // full-mask shuffles, so such launches fall back to one atomic per thread.
    if (blockDim.x % 32 == 0)
    {
        if (block_reduce_sum(thread_loss))
            atomicAdd(error_accum, thread_loss);
    }
    else
        atomicAdd(error_accum, thread_loss);
}

__global__ void yolo_loss_gradient_kernel(
    const int n_boxes,
    const float* __restrict__ output,
    const float* __restrict__ target,
    float* __restrict__ delta,
    const int values_per_box,
    const int classes_number,
    const int sigmoid_classes,
    const float inv_batch,
    const int grid_size,
    const int boxes_per_cell,
    const opennn::YoloLambdas lambdas)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n_boxes; i += Index(blockDim.x) * gridDim.x)
    {
        const float* out = output + i * values_per_box;
        const float* tgt = target + i * values_per_box;
        float* slot_delta = delta + i * values_per_box;

        // Same roles as the forward pass; ignored slots (NaN tau included) are not written.
        const float tau = tgt[4];

        if (tau >= 0.5f)
        {
            float column, row;
            yolo_slot_cell(i, boxes_per_cell, grid_size, column, row);

            opennn::yolo_object_slot_gradient(out, tgt, column, row, static_cast<float>(grid_size),
                                              classes_number, sigmoid_classes != 0, inv_batch, lambdas,
                                              slot_delta);
        }
        else if (tau > -0.5f)
            slot_delta[4] = opennn::yolo_background_slot_gradient(out[4], inv_batch, lambdas);
    }
}

__global__ void yolo_assemble_head_target_kernel(
    const int n,
    const float* __restrict__ target_flat,
    float* __restrict__ head_target,
    const int per_sample_floats,
    const int head_offset,
    const int head_floats)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const Index sample = i / head_floats;
        const Index j = i - sample * head_floats;
        head_target[i] = target_flat[sample * Index(per_sample_floats) + head_offset + j];
    }
}

void yolo_assemble_head_target_cuda(const float* target_flat, float* head_target,
                                    Index batch, Index per_sample_floats,
                                    Index head_offset, Index head_floats)
{
    launch_elementwise(batch * head_floats, yolo_assemble_head_target_kernel,
                       target_flat, head_target,
                       checked_int(per_sample_floats), checked_int(head_offset),
                       checked_int(head_floats));
}

void yolo_error_cuda(const float* output, const float* target, float* error_accumulator,
                     int batch, int grid, int boxes_per_cell, int values_per_box,
                     int classes_number, int sigmoid_classes, const opennn::YoloLambdas& lambdas)
{
    launch_elementwise(Index(batch) * grid * grid * boxes_per_cell, yolo_loss_forward_kernel,
                       output, target, error_accumulator, values_per_box, classes_number, sigmoid_classes,
                       grid, boxes_per_cell, lambdas);
}

void yolo_gradient_cuda(const float* output, const float* target, float* delta,
                        int batch, int grid, int boxes_per_cell, int values_per_box,
                        int classes_number, int sigmoid_classes, float inv_batch,
                        const opennn::YoloLambdas& lambdas)
{
    const Index n_boxes = Index(batch) * grid * grid * boxes_per_cell;
    if (n_boxes <= 0) return;

    // The kernel writes only the entries its slot roles define, so the rest must read as zero.
    opennn::device::set_zero_async(delta, n_boxes * values_per_box * Index(sizeof(float)),
                                   opennn::device::get_compute_stream());

    launch_elementwise(n_boxes, yolo_loss_gradient_kernel,
                       output, target, delta, values_per_box, classes_number, sigmoid_classes, inv_batch,
                       grid, boxes_per_cell, lambdas);
}

#define INSTANTIATE(T) \
    template void binary_cross_entropy_cuda<T>(const Index, float*, const float*, const T*, const float); \
    template void binary_cross_entropy_logits_cuda<T>(const Index, float*, const float*, const T*); \
    template bool accumulate_binary_cross_entropy_logits_cuda<T>(const Index, const float*, const T*, const float, float*); \
    template void binary_cross_entropy_gradient_cuda<T>(const Index, T*, const float*, const T*, const float, const float); \
    template void categorical_cross_entropy_cuda<T>(const Index, float*, const float*, const T*, const float, const float*, const int); \
    template void categorical_cross_entropy_gradient_cuda<T>(const Index, T*, const float*, const T*, const float); \
    template void weighted_cross_entropy_gradient_cuda<T>(const Index, T*, const float*, const T*, const float*, const int, const float); \
    template void weighted_squared_error_cuda<T>(const Index, float*, const float*, const T*, const float, const float); \
    template void weighted_squared_error_gradient_cuda<T>(const Index, T*, const float*, const T*, const float, const float, const float); \
    template void cross_entropy_3d_metrics_cuda<T>(const Index, const int, const T*, const float*, float*); \
    template void cross_entropy_3d_multiple_backward_cuda<T>(const Index, const int, const T*, const float*, T*, const float, const float*); \
    template void minkowski_error_cuda<T>(const Index, float*, const float*, const T*, const float); \
    template void minkowski_error_gradient_cuda<T>(const Index, T*, const float*, const T*, const float, const float);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE

template void l1_gradient_cuda<float>(const Index, float*, const float*, const float);

template<typename TIn, typename TOut>
__global__ void scaled_diff_kernel(const int n,
                                   const TIn* __restrict__ input,
                                   const float* __restrict__ target,
                                   const float scale,
                                   TOut* __restrict__ output)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float d = static_cast<float>(input[i]) - target[i];
        output[i] = static_cast<TOut>(scale * d);
    }
}

template<typename TIn, typename TOut>
__global__ void binary_cross_entropy_logits_gradient_kernel(const int n,
                                                            const TIn* __restrict__ logits,
                                                            const float* __restrict__ targets,
                                                            const float scale,
                                                            TOut* __restrict__ delta)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const float x = static_cast<float>(logits[i]);
        const float exponential = expf(-fabsf(x));
        const float y = targets[i];
        // Preserve small derivatives even when the sigmoid rounds to one.
        const float residual = x >= 0.0f
            ? ((1.0f - y) - y * exponential) / (1.0f + exponential)
            : ((1.0f - y) * exponential - y) / (1.0f + exponential);
        delta[i] = static_cast<TOut>(residual * scale);
    }
}

template<typename TIn, typename TOut>
void binary_cross_entropy_logits_gradient_cuda(const Index n, const TIn* logits,
                                                const float* targets, float scale, TOut* delta)
{
    launch_elementwise_strided(n, binary_cross_entropy_logits_gradient_kernel<TIn, TOut>,
                              logits, targets, scale, delta);
}

template<typename TIn, typename TOut>
void scaled_diff_cuda_typed(const Index n, const TIn* input, const float* target,
                            const float scale, TOut* output)
{
    launch_elementwise_strided(n, scaled_diff_kernel<TIn, TOut>, input, target, scale, output);
}

template<typename TIn, typename TOut>
__global__ void mean_squared_error_metrics_gradient_kernel(
    const int n, const int batch,
    const TIn* __restrict__ input,
    const float* __restrict__ target,
    TOut* __restrict__ delta,
    float* __restrict__ error_sum)
{
    const float inverse_batch = 1.0f / float(batch);
    float squared_sum = 0.0f;

    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += Index(blockDim.x) * gridDim.x)
    {
        const float difference = static_cast<float>(input[i]) - target[i];
        delta[i] = static_cast<TOut>(difference * inverse_batch);
        squared_sum = fmaf(difference, difference, squared_sum);
    }

    if (block_reduce_sum(squared_sum))
        atomicAdd(error_sum, squared_sum * (0.5f * inverse_batch));
}

template<typename TIn, typename TOut>
void mean_squared_error_metrics_gradient_cuda(
    const Index n, const Index batch,
    const TIn* input, const float* target,
    TOut* delta, float* error_sum)
{
    if (n == 0 || batch == 0) return;
    const int total = checked_int(n);
    OPENNN_CUDA_LAUNCH((mean_squared_error_metrics_gradient_kernel<TIn, TOut>
        <<<grid_size_strided_for(total), block_size, 0,
           opennn::device::get_compute_stream()>>>(
            total, checked_int(batch), input, target, delta, error_sum)));
}

#define INSTANTIATE2(TIn, TOut) \
    template void binary_cross_entropy_logits_gradient_cuda<TIn, TOut>(const Index, const TIn*, const float*, float, TOut*); \
    template void scaled_diff_cuda_typed<TIn, TOut>(const Index, const TIn*, const float*, float, TOut*); \
    template void mean_squared_error_metrics_gradient_cuda<TIn, TOut>(const Index, const Index, const TIn*, const float*, TOut*, float*);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE2)
#undef INSTANTIATE2
