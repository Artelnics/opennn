// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include <algorithm>
#include <utility>

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/kernel_normalization.cuh"

template<typename T, bool FuseResidual, bool HasMean>
__global__ void norm_forward_kernel(const int N, const int D, const T* __restrict__ X, const T* __restrict__ R, T* __restrict__ sum, T* __restrict__ Y, float* __restrict__ means, float* __restrict__ inv_vars, const float* __restrict__ gamma, const float* __restrict__ beta, const float eps)
{
    const int idx = blockIdx.x;

    const Index row_base = Index(idx) * Index(D);

    const T* x_row = X + row_base;
    T* y_row = Y + row_base;
    // sum is absent in inference: only the backward reads x + residual, so the
    // second pass recomputes it rather than reading a tensor nobody stored.
    T* s_row = (FuseResidual && sum) ? sum + row_base : nullptr;
    const T* r_row = FuseResidual ? R + row_base : nullptr;

    // LayerNorm accumulates each value less the row's first, because
    // E[x^2] - mean^2 in float cancels on rows far from zero. The variance's
    // relative error is then the float rounding times
    // 1 + (x[0] - mean)^2 / variance: about twice the rounding where the first
    // value is typical of its row, and at most D times it where that value is
    // the row's one outlier. The shift costs a thread one load; centring on
    // the mean, as the CPU and the warp kernel do, would cost a second pass
    // over the row.
    float shift = 0.0f;
    if constexpr (HasMean)
    {
        shift = static_cast<float>(x_row[0]);
        if constexpr (FuseResidual) shift += static_cast<float>(r_row[0]);
    }

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
    {
        float x;
        if constexpr (FuseResidual)
        {
            x = static_cast<float>(x_row[i]) + static_cast<float>(r_row[i]);
            if (s_row) s_row[i] = static_cast<T>(x);
        }
        else
            x = static_cast<float>(x_row[i]);

        if constexpr (HasMean)
        {
            x -= shift;
            local_sum += x;
        }
        local_sum_sq += x * x;
    }

    __shared__ float s_mean;
    __shared__ float s_inv_var;

    if (block_reduce_sum2(local_sum, local_sum_sq))
    {
        const float inv_D = 1.0f / static_cast<float>(D);
        if constexpr (HasMean)
        {
            const float shifted_mean = local_sum * inv_D;
            const float mean = shift + shifted_mean;

            const float variance = fmaxf(local_sum_sq * inv_D - shifted_mean * shifted_mean, 0.0f);
            const float inv_var = rsqrtf(variance + eps);
            s_mean    = mean;
            s_inv_var = inv_var;
            means[idx]    = mean;
            inv_vars[idx] = inv_var;
        }
        else
        {
            const float inv_var = rsqrtf(local_sum_sq * inv_D + eps);
            s_inv_var = inv_var;
            if (inv_vars) inv_vars[idx] = inv_var;
        }
    }
    __syncthreads();

    const float inv_var = s_inv_var;
    float mean = 0.0f;
    if constexpr (HasMean) mean = s_mean;

    const T* src_row = FuseResidual ? s_row : x_row;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
    {
        const float src = src_row
            ? static_cast<float>(src_row[i])
            : static_cast<float>(x_row[i]) + static_cast<float>(r_row[i]);

        if constexpr (HasMean)
        {
            const float x_hat = (src - mean) * inv_var;
            y_row[i] = static_cast<T>(fmaf(gamma[i], x_hat, beta[i]));
        }
        else
        {
            const float x_hat = src * inv_var;
            y_row[i] = static_cast<T>(gamma[i] * x_hat);
        }
    }
}

// Batch norm at inference is a per-channel affine map, so gamma, beta, mean
// and variance are loop invariants: the arithmetic that turns them into a
// scale and a shift does not depend on the element. Computing it per element
// cost an rsqrt and four loads on every one of the ~100M elements a
// ResNet-50 layer touches, on a kernel whose whole job is streaming bytes.
// Channels is a layer width -- 2048 at the widest here -- so one pass fills
// shared memory and the stream that follows reads two floats per element
// from it.
//
// The modulo is the other half. `Index` is 64-bit and the launcher already
// bounds the element count to int, so `i % channels` was asking for a 64-bit
// division per element to answer a question that fits in 32 bits.
constexpr int BN_MAX_SHARED_CHANNELS = 4096;

template<typename T>
// Dense inference normalizes the projection in place. Each thread owns its element.
__global__ void batchnorm_inference_kernel(const Index total, const int channels,
                                           const T* x,
                                           const T* __restrict__ residual,
                                           const float* __restrict__ gamma,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ mean,
                                           const float* __restrict__ variance,
                                           const float epsilon,
                                           const int apply_relu,
                                           T* y)
{
    extern __shared__ float bn_cache[];
    const bool cached = channels <= BN_MAX_SHARED_CHANNELS;
    float* const scale_cache = bn_cache;
    float* const shift_cache = bn_cache + channels;

    if (cached)
    {
        for (int c = int(threadIdx.x); c < channels; c += int(blockDim.x))
        {
            const float scale = gamma[c] * rsqrtf(variance[c] + epsilon);
            scale_cache[c] = scale;
            shift_cache[c] = beta[c] - mean[c] * scale;
        }
        __syncthreads();
    }

    const unsigned int channel_count = static_cast<unsigned int>(channels);

    for (const Index i : grid_stride(total))
    {
        const int c = int(static_cast<unsigned int>(i) % channel_count);

        float scale;
        float shift;
        if (cached)
        {
            scale = scale_cache[c];
            shift = shift_cache[c];
        }
        else
        {
            scale = gamma[c] * rsqrtf(variance[c] + epsilon);
            shift = beta[c] - mean[c] * scale;
        }

        float value = static_cast<float>(x[i]) * scale + shift;
        if (residual) value += static_cast<float>(residual[i]);
        if (apply_relu) value = fmaxf(value, 0.0f);
        y[i] = static_cast<T>(value);
    }
}

template<typename T>
void batchnorm_inference_cuda(const Index total, const Index channels,
                              const T* x, const T* residual,
                              const float* gamma, const float* beta,
                              const float* mean, const float* variance,
                              const float epsilon, const bool apply_relu, T* y)
{
    if (channels == 0 || total == 0) return;

    const int channel_count = checked_int(channels);
    const int element_count = checked_int(total);
    const size_t shared_bytes = channel_count <= BN_MAX_SHARED_CHANNELS
        ? size_t(2) * size_t(channel_count) * sizeof(float)
        : size_t(0);


    OPENNN_CUDA_LAUNCH(batchnorm_inference_kernel<T>
        <<<grid_size_strided_for(element_count), block_size, shared_bytes,
           opennn::device::get_compute_stream()>>>(
            element_count, channel_count, x, residual, gamma, beta, mean, variance,
            epsilon, apply_relu ? 1 : 0, y));
}

constexpr int BN_THREADS = 256;
constexpr Index BN_MAX_ROW_BLOCKS = 128;

// On the vec16 paths a reduce block reads lanes * 16 B out of every row it
// visits, so eight lanes is the narrowest channel split that still asks each row
// for a whole 128 B line instead of part of one. The channels % 8 != 0 fallbacks
// run VEC 2 or 1 and read less than that per row whatever the split.
constexpr Index BN_MIN_REDUCE_LANES = 8;

// Blocks the reduce wants per multiprocessor: batchnorm_store_partials' 16 KB of
// shared memory at VEC = 8 leaves room for six on a 100 KB SM, and four leave a
// wave of slack.
constexpr Index BN_REDUCE_BLOCKS_PER_SM = 4;

// Queried once: the count is a property of the card, so the geometry below --
// and with it the order the partial sums are added in -- is the same on every
// step of every run, which a gradient depends on.
static Index batchnorm_target_blocks()
{
    return multiprocessor_count() > 0 ? Index(multiprocessor_count()) * BN_REDUCE_BLOCKS_PER_SM
                                      : BN_MAX_ROW_BLOCKS;
}

// Blocks the backward reduce is compiled to fit per multiprocessor: a register
// cap, 65536 / (BN_THREADS * 4) = 64 a thread, and so a literal that retuning
// the grid leaves alone. Shared memory does not bind: four blocks' 16 KB fit a
// 100 KB SM. A spill in the reduce's row loop would cost more than the wave the
// cap buys, the bits exact either way; `nvcc -Xptxas -v` shows whether it spills.
constexpr int BN_REDUCE_MIN_BLOCKS = 4;
static_assert(BN_REDUCE_MIN_BLOCKS <= int(BN_REDUCE_BLOCKS_PER_SM),
              "The register cap must not ask for more resident blocks than the grid is sized to supply.");

// Which source the fused ReLU's backward consults to decide whether an element
// was clamped. This was a pair of runtime pointers -- `mask ? bit : (y && ...)`
// -- tested once per element, which is a branch the compiler cannot hoist and
// which forces the y vector to stay live on every path even when y is null.
// In this network mask is always set and y is always null (the wrapper nulls y
// as soon as a mask exists), so every launch paid for a branch it never took
// and for VEC registers it never read. As a template parameter the unused arm
// disappears at compile time; the three cases below reproduce the runtime
// ternary exactly, so the arithmetic is unchanged bit for bit.
enum BnReluSource { BN_RELU_NONE = 0, BN_RELU_MASK = 1, BN_RELU_Y = 2 };

__device__ static inline unsigned batchnorm_mask_bits(const uint8_t* mask, const Index i, const int c0)
{
    return mask ? unsigned(mask[i / 8]) >> (c0 & 4) : 0xFFu;
}

// The rows, capped at the blocks the card wants or BN_MAX_ROW_BLOCKS, whichever
// is more: a narrow-channel layer fits its channels in one column of blocks, so
// the rows are the only axis that fills the card.
Index batchnorm_partial_rows(const Index rows)
{
    return std::clamp(rows, Index(1), std::max(BN_MAX_ROW_BLOCKS, batchnorm_target_blocks()));
}

static Index batchnorm_block_rows(const Index lanes)
{
    return Index(BN_THREADS) / lanes;
}

static Index batchnorm_row_blocks(const Index rows, const Index block_rows)
{
    return std::clamp(rows / (block_rows * 4), Index(1), batchnorm_partial_rows(rows));
}

constexpr int BN_FINALIZE_LANES = 8;

__device__ static bool batchnorm_sum_partials(const int channels, const int row_blocks,
                                              const float* __restrict__ partials,
                                              int& c, float& s1, float& s2)
{
    __shared__ float sh1[BN_FINALIZE_LANES][32];
    __shared__ float sh2[BN_FINALIZE_LANES][32];
    c = blockIdx.x * 32 + threadIdx.x;
    float t1 = 0.0f, t2 = 0.0f;
    if (c < channels)
        for (int b = threadIdx.y; b < row_blocks; b += BN_FINALIZE_LANES)
        {
            const Index slot = (Index(b) * channels + c) * 2;
            t1 += partials[slot];
            t2 += partials[slot + 1];
        }
    sh1[threadIdx.y][threadIdx.x] = t1;
    sh2[threadIdx.y][threadIdx.x] = t2;
    __syncthreads();
    if (threadIdx.y != 0 || c >= channels) return false;
    s1 = s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < BN_FINALIZE_LANES; ++j)
    {
        s1 += sh1[j][threadIdx.x];
        s2 += sh2[j][threadIdx.x];
    }
    return true;
}

template<int VEC>
__device__ static void batchnorm_store_partials(const int channels, const int c0,
                                                const float* s1, const float* s2,
                                                float* __restrict__ partials)
{
    __shared__ float sh1[BN_THREADS * VEC];
    __shared__ float sh2[BN_THREADS * VEC];
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) * VEC;
    #pragma unroll
    for (int k = 0; k < VEC; ++k)
    {
        sh1[lane + k] = s1[k];
        sh2[lane + k] = s2[k];
    }
    __syncthreads();

    // The cross-row sum used to run on row 0 of the block alone -- blockDim.x
    // threads walking VEC * blockDim.y shared slots each -- while the other
    // seven eighths of the block waited. The block covers blockDim.x * VEC
    // channels and has at least that many threads, so give each thread one
    // channel: same addends, same order, bit-for-bit the same partial, but the
    // tail shortens from VEC * blockDim.y iterations to blockDim.y, which is
    // what lets the grid below afford four times as many blocks.
    const int width = int(blockDim.x) * VEC;
    const int threads = int(blockDim.x * blockDim.y);
    const int c_base = c0 - int(threadIdx.x) * VEC;

    for (int j = int(threadIdx.y * blockDim.x + threadIdx.x); j < width; j += threads)
    {
        const int c = c_base + j;
        if (c >= channels) continue;
        float t1 = 0.0f, t2 = 0.0f;
        for (unsigned y = 0; y < blockDim.y; ++y)
        {
            const int idx = int(y) * width + j;
            t1 += sh1[idx];
            t2 += sh2[idx];
        }
        const Index slot = (Index(blockIdx.y) * channels + c) * 2;
        partials[slot] = t1;
        partials[slot + 1] = t2;
    }
}

struct BnReduceLaunch
{
    dim3 reduce_grid, reduce_block;
    Index row_blocks, rows_per_block;
    dim3 finalize_grid, finalize_block;
};

// Rows and channels are both grid axes here, but they do not cost the same. A
// second block along x reduces channels no other block touches; a second block
// along y writes another 2 * channels floats that the finalize pass then has to
// read back, and widens the partial buffer the caller allocates. So the machine
// is filled along x first, down to a 128 B sector per row, and only what x
// cannot reach is asked of y -- which leaves batchnorm_partial_rows, and every
// workspace sized from it, untouched.
static BnReduceLaunch batchnorm_reduce_launch(const Index rows, const Index channels, const int vec)
{
    const Index channel_groups = channels / vec;
    const Index target = batchnorm_target_blocks();

    Index lanes = channel_groups < 32 ? channel_groups : 32;
    Index row_blocks = batchnorm_row_blocks(rows, batchnorm_block_rows(lanes));
    Index blocks = ceil_div(channel_groups, lanes) * row_blocks;

    while (lanes >= 2 * BN_MIN_REDUCE_LANES && blocks < target)
    {
        // Halving the lanes doubles the rows a block walks, so on a shape whose
        // row count already limits the y axis the split only trades y for x.
        const Index split_row_blocks = batchnorm_row_blocks(rows, batchnorm_block_rows(lanes / 2));
        const Index split_blocks = ceil_div(channel_groups, lanes / 2) * split_row_blocks;
        if (split_blocks <= blocks) break;

        lanes = lanes / 2;
        row_blocks = split_row_blocks;
        blocks = split_blocks;
    }

    BnReduceLaunch launch;
    launch.reduce_block = dim3(unsigned(lanes), unsigned(batchnorm_block_rows(lanes)));
    launch.row_blocks = row_blocks;
    launch.rows_per_block = ceil_div(rows, row_blocks);
    launch.reduce_grid = dim3(unsigned(ceil_div(channel_groups, lanes)), unsigned(row_blocks));
    launch.finalize_grid = dim3(unsigned(ceil_div(channels, Index(32))));
    launch.finalize_block = dim3(32, BN_FINALIZE_LANES);
    return launch;
}

template<typename T, int VEC>
__global__ void batchnorm_forward_reduce_kernel(const Index rows, const int channels,
                                                const Index rows_per_block,
                                                const T* __restrict__ x,
                                                float* __restrict__ partials)
{
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    const Index row_begin = Index(blockIdx.y) * rows_per_block;
    const Index row_end = min(rows, row_begin + rows_per_block);

    float s1[VEC], s2[VEC];
    #pragma unroll
    for (int k = 0; k < VEC; ++k) s1[k] = s2[k] = 0.0f;

    if (c0 < channels)
    {
        float v[VEC];
        for (Index r = row_begin + threadIdx.y; r < row_end; r += blockDim.y)
        {
            VecIO<T, VEC>::load_float(x + r * channels + c0, v);
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                s1[k] += v[k];
                s2[k] += v[k] * v[k];
            }
        }
    }

    batchnorm_store_partials<VEC>(channels, c0, s1, s2, partials);
}

__global__ void batchnorm_forward_finalize_kernel(const int channels, const int row_blocks,
                                                  const float inv_rows, const float unbias,
                                                  const float epsilon, const float momentum,
                                                  const float* __restrict__ partials,
                                                  const float* __restrict__ gamma,
                                                  const float* __restrict__ beta,
                                                  float* __restrict__ mean,
                                                  float* __restrict__ inv_var,
                                                  float* __restrict__ running_mean,
                                                  float* __restrict__ running_var,
                                                  float* __restrict__ scale_shift)
{
    int c;
    float s1, s2;
    if (!batchnorm_sum_partials(channels, row_blocks, partials, c, s1, s2)) return;
    const float m = s1 * inv_rows;
    const float var = fmaxf(s2 * inv_rows - m * m, 0.0f);
    const float iv = 1.0f / sqrtf(var + epsilon);
    mean[c] = m;
    inv_var[c] = iv;
    running_mean[c] = running_mean[c] * (1.0f - momentum) + m * momentum;
    running_var[c]  = running_var[c]  * (1.0f - momentum) + var * unbias * momentum;
    const float scale = gamma[c] * iv;
    scale_shift[c] = scale;
    scale_shift[channels + c] = beta[c] - m * scale;
}

template<typename T, int VEC, bool RELU, bool ADD>
__global__ void batchnorm_forward_apply_kernel(const Index groups, const int channels,
                                               const T* __restrict__ x,
                                               const T* __restrict__ residual,
                                               const float* __restrict__ scale_shift,
                                               T* __restrict__ y,
                                               uint8_t* __restrict__ mask)
{
    static_assert(VEC == 8 || VEC == 4, "mask packing needs 8 or 4 channels per lane");
    const int channel_groups = channels / VEC;
    for (Index base = Index(blockIdx.x) * blockDim.x; base < groups;
         base += Index(gridDim.x) * blockDim.x)
    {
        const Index gi = base + threadIdx.x;
        const bool valid = gi < groups;
        unsigned bits = 0;
        if (valid)
        {
            const int c0 = int(gi % channel_groups) * VEC;
            const Index i = (gi / channel_groups) * channels + c0;
            float vx[VEC], vr[VEC], out[VEC];
            VecIO<T, VEC>::load_float(x + i, vx);
            if constexpr (ADD) VecIO<T, VEC>::load_float(residual + i, vr);
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                const int c = c0 + k;
                float v = vx[k] * scale_shift[c] + scale_shift[channels + c];
                if constexpr (ADD) v += vr[k];
                if constexpr (RELU)
                {
                    v = fmaxf(v, 0.0f);
                    bits |= (v > 0.0f ? 1u : 0u) << k;
                }
                out[k] = v;
            }
            VecIO<T, VEC>::store_float(y + i, out);
        }
        if (RELU && mask)
        {
            if constexpr (VEC == 8) { if (valid) mask[gi] = uint8_t(bits); }
            else
            {
                const unsigned high = __shfl_down_sync(0xffffffffu, bits, 1);
                if (valid && (gi & 1) == 0) mask[gi >> 1] = uint8_t(bits | (high << 4));
            }
        }
    }
}

template<typename T>
void batchnorm_forward_fused_cuda(const Index rows, const Index channels,
                                  const T* x, const T* residual,
                                  const float* gamma, const float* beta,
                                  const float epsilon, const float momentum,
                                  T* y, float* mean, float* inv_var,
                                  float* running_mean, float* running_var,
                                  const bool relu, uint8_t* mask,
                                  float* partials)
{
    if (rows == 0 || channels == 0) return;
    checked_host_condition(channels % 8 != 0, "batchnorm_forward_fused_cuda: channels must be a multiple of 8.");
    constexpr int VEC = vec16<T>;
    cudaStream_t stream = opennn::device::get_compute_stream();

    const BnReduceLaunch g = batchnorm_reduce_launch(rows, channels, VEC);
    OPENNN_CUDA_LAUNCH((batchnorm_forward_reduce_kernel<T, VEC><<<g.reduce_grid, g.reduce_block, 0, stream>>>(
        rows, checked_int(channels), g.rows_per_block, x, partials)));

    float* scale_shift = partials + 2 * batchnorm_partial_rows(rows) * channels;
    const float unbias = rows > 1 ? float(rows) / float(rows - 1) : 1.0f;
    OPENNN_CUDA_LAUNCH((batchnorm_forward_finalize_kernel<<<g.finalize_grid, g.finalize_block, 0, stream>>>(
        checked_int(channels), checked_int(g.row_blocks), 1.0f / static_cast<float>(rows), unbias,
        epsilon, momentum, partials, gamma, beta, mean, inv_var, running_mean, running_var, scale_shift)));

    const bool add = residual != nullptr;
    const Index groups = rows * (channels / VEC);
    if (relu && add)       launch_elementwise_strided(groups, batchnorm_forward_apply_kernel<T, VEC, true,  true >, checked_int(channels), x, residual, scale_shift, y, mask);
    else if (relu)         launch_elementwise_strided(groups, batchnorm_forward_apply_kernel<T, VEC, true,  false>, checked_int(channels), x, residual, scale_shift, y, mask);
    else if (add)          launch_elementwise_strided(groups, batchnorm_forward_apply_kernel<T, VEC, false, true >, checked_int(channels), x, residual, scale_shift, y, mask);
    else                   launch_elementwise_strided(groups, batchnorm_forward_apply_kernel<T, VEC, false, false>, checked_int(channels), x, residual, scale_shift, y, mask);
}

template<typename T, int VEC, int RELU_SRC>
__global__ void __launch_bounds__(BN_THREADS, BN_REDUCE_MIN_BLOCKS)
batchnorm_backward_reduce_kernel(const Index rows, const int channels, const Index rows_per_block,
                                 const T* __restrict__ x, const T* __restrict__ dy,
                                 const T* __restrict__ y, const uint8_t* __restrict__ mask,
                                 const float* __restrict__ gamma, const float* __restrict__ beta,
                                 const float* __restrict__ mean, const float* __restrict__ inv_var,
                                 float* __restrict__ partials)
{
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    const Index row_begin = Index(blockIdx.y) * rows_per_block;
    const Index row_end = min(rows, row_begin + rows_per_block);

    // With no residual, an active fp32 ReLU already gives us gamma * x_hat + beta.
    // Reuse that load unless undoing the shift could lose half the mantissa
    // for a unit x_hat, or gamma is too small to invert. Decide once per vector.
    bool from_y = RELU_SRC == BN_RELU_Y && std::is_same_v<T, float> && beta && c0 < channels;
    if (from_y)
    {
        #pragma unroll
        for (int k = 0; k < VEC; ++k)
            from_y &= fabsf(gamma[c0 + k]) > fmaxf(1e-30f, 0x1p-12f * fabsf(beta[c0 + k]));
    }

    float s1[VEC], s2[VEC], m[VEC], iv[VEC];
    #pragma unroll
    for (int k = 0; k < VEC; ++k)
    {
        s1[k] = s2[k] = 0.0f;
        const int c = c0 + k;
        const bool ok = c < channels;
        m[k]  = from_y ? beta[c] : (ok ? mean[c] : 0.0f);
        iv[k] = from_y ? 1.0f / gamma[c] : (ok ? inv_var[c] : 0.0f);
    }

    if (c0 < channels)
    {
        float vdy[VEC], vx[VEC];
        [[maybe_unused]] float vy[VEC];
        for (Index r = row_begin + threadIdx.y; r < row_end; r += blockDim.y)
        {
            const Index i = r * channels + c0;
            VecIO<T, VEC>::load_float(dy + i, vdy);
            if constexpr (RELU_SRC == BN_RELU_Y) VecIO<T, VEC>::load_float(y + i, vy);
            if (!from_y) VecIO<T, VEC>::load_float(x + i, vx);
            unsigned bits = 0xFFu;
            if constexpr (RELU_SRC == BN_RELU_MASK) bits = batchnorm_mask_bits(mask, i, c0);
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                float g = vdy[k];
                if constexpr (RELU_SRC == BN_RELU_MASK) { if (!((bits >> k) & 1u)) g = 0.0f; }
                else if constexpr (RELU_SRC == BN_RELU_Y) { if (vy[k] <= 0.0f) g = 0.0f; }
                const float x_hat = ((from_y ? vy[k] : vx[k]) - m[k]) * iv[k];
                s1[k] += g;
                s2[k] += g * x_hat;
            }
        }
    }

    batchnorm_store_partials<VEC>(channels, c0, s1, s2, partials);
}

__global__ void batchnorm_backward_finalize_kernel(const int channels, const int row_blocks,
                                                   const float* __restrict__ partials,
                                                   float* __restrict__ dgamma,
                                                   float* __restrict__ dbeta)
{
    int c;
    float s1, s2;
    if (!batchnorm_sum_partials(channels, row_blocks, partials, c, s1, s2)) return;
    dbeta[c] = s1;
    dgamma[c] = s2;
}

template<typename T, int VEC, int RELU_SRC, bool HAS_DPRE>
__global__ void batchnorm_backward_apply_kernel(const Index groups, const int channels,
                                                const float inv_rows,
                                                const T* __restrict__ x,
                                                T* __restrict__ dy_dx,
                                                const T* __restrict__ y,
                                                const uint8_t* __restrict__ mask,
                                                const float* __restrict__ gamma,
                                                const float* __restrict__ mean,
                                                const float* __restrict__ inv_var,
                                                const float* __restrict__ dgamma,
                                                const float* __restrict__ dbeta,
                                                T* __restrict__ dpre)
{
    const int channel_groups = channels / VEC;
    for (const Index gi : grid_stride(groups))
    {
        const int c0 = int(gi % channel_groups) * VEC;
        const Index i = (gi / channel_groups) * channels + c0;

        // dpre is the residual branch's gradient and exists on 16 of this
        // network's 49 fused normalisations. It was a runtime pointer, so the
        // other 33 still carried pre[VEC] live to a store they never made.
        float vdy[VEC], vx[VEC], out[VEC];
        [[maybe_unused]] float vy[VEC];
        [[maybe_unused]] float pre[VEC];
        VecIO<T, VEC>::load_float(dy_dx + i, vdy);
        if constexpr (RELU_SRC == BN_RELU_Y) VecIO<T, VEC>::load_float(y + i, vy);
        VecIO<T, VEC>::load_float(x + i, vx);
        unsigned bits = 0xFFu;
        if constexpr (RELU_SRC == BN_RELU_MASK) bits = batchnorm_mask_bits(mask, i, c0);

        #pragma unroll
        for (int k = 0; k < VEC; ++k)
        {
            const int c = c0 + k;
            float g = vdy[k];
            if constexpr (RELU_SRC == BN_RELU_MASK) { if (!((bits >> k) & 1u)) g = 0.0f; }
            else if constexpr (RELU_SRC == BN_RELU_Y) { if (vy[k] <= 0.0f) g = 0.0f; }
            if constexpr (HAS_DPRE) pre[k] = g;
            const float gm = gamma[c], iv = inv_var[c];
            const float x_hat = (vx[k] - mean[c]) * iv;
            out[k] = gm * iv * (g - dbeta[c] * inv_rows - x_hat * dgamma[c] * inv_rows);
        }
        if constexpr (HAS_DPRE) VecIO<T, VEC>::store_float(dpre + i, pre);
        VecIO<T, VEC>::store_float(dy_dx + i, out);
    }
}

template<typename T, int VEC, int RELU_SRC>
static void batchnorm_backward_launch(const Index rows, const Index channels,
                                      const T* x, T* dy_dx, const T* y, const uint8_t* mask,
                                      const float* gamma, const float* beta, const float* mean, const float* inv_var,
                                      T* dpre, float* dgamma, float* dbeta,
                                      float* partials, cudaStream_t stream)
{
    const BnReduceLaunch g = batchnorm_reduce_launch(rows, channels, VEC);
    OPENNN_CUDA_LAUNCH((batchnorm_backward_reduce_kernel<T, VEC, RELU_SRC><<<g.reduce_grid, g.reduce_block, 0, stream>>>(
        rows, checked_int(channels), g.rows_per_block, x, dy_dx, y, mask, gamma, beta, mean, inv_var, partials)));

    OPENNN_CUDA_LAUNCH((batchnorm_backward_finalize_kernel<<<g.finalize_grid, g.finalize_block, 0, stream>>>(
        checked_int(channels), checked_int(g.row_blocks), partials, dgamma, dbeta)));

    // The geometry, and with it the order the partials are summed in, does not
    // depend on RELU_SRC or on whether dpre is written: both only select which
    // arms of the same expression survive compilation, so every instantiation
    // reduces the same addends in the same order.
    const Index groups = rows * (channels / VEC);
    if (dpre)
        launch_elementwise_strided(groups, batchnorm_backward_apply_kernel<T, VEC, RELU_SRC, true>,
                                   checked_int(channels), 1.0f / static_cast<float>(rows),
                                   x, dy_dx, y, mask, gamma, mean, inv_var, dgamma, dbeta, dpre);
    else
        launch_elementwise_strided(groups, batchnorm_backward_apply_kernel<T, VEC, RELU_SRC, false>,
                                   checked_int(channels), 1.0f / static_cast<float>(rows),
                                   x, dy_dx, y, mask, gamma, mean, inv_var, dgamma, dbeta, dpre);
}

template<typename T>
void batchnorm_backward_fused_cuda(const Index rows, const Index channels,
                                   const T* x, T* dy_dx, const T* y, const uint8_t* mask,
                                   const float* gamma, const float* beta_without_residual,
                                   const float* mean, const float* inv_var,
                                   T* dpre, float* dgamma, float* dbeta,
                                   float* partials)
{
    if (rows == 0 || channels == 0) return;
    cudaStream_t stream = opennn::device::get_compute_stream();

    const bool wide = channels % 8 == 0;
    const bool vec2 = channels % 2 == 0;
    if (!wide) mask = nullptr;

    const auto launch = [&]<int VEC>()
    {
        const auto run = [&]<int RELU_SRC>()
        {
            batchnorm_backward_launch<T, VEC, RELU_SRC>(rows, channels, x, dy_dx, y, mask, gamma,
                                                         beta_without_residual, mean, inv_var,
                                                         dpre, dgamma, dbeta, partials, stream);
        };
        if (mask)   run.template operator()<BN_RELU_MASK>();
        else if (y) run.template operator()<BN_RELU_Y>();
        else        run.template operator()<BN_RELU_NONE>();
    };
    if (wide)      launch.template operator()<vec16<T>>();
    else if (vec2) launch.template operator()<2>();
    else           launch.template operator()<1>();
}

// Batch normalization at inference reduced to one fp32 scale and shift per
// channel. The folded convolution multiplies its output by the scale inside the
// cuDNN graph rather than baking it into a rescaled copy of the weights: that
// copy was a second set of convolution weights held for as long as the network
// served inference, 90 MiB on ResNet-50 in fp32. pairs, when given, receives
// the same two numbers interleaved, scale first, for the CUTLASS convolution's
// epilogue, which reads both through one per-channel vector.
__global__ void batchnorm_scale_shift_kernel(const int channels,
                                             const float* gamma, const float* beta,
                                             const float* mean, const float* variance,
                                             const float epsilon,
                                             float* scale, float* shift, float2* pairs)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= channels) return;

    const float channel_scale = gamma[k] * rsqrtf(variance[k] + epsilon);
    const float channel_shift = beta[k] - mean[k] * channel_scale;

    scale[k] = channel_scale;
    shift[k] = channel_shift;
    if (pairs) pairs[k] = make_float2(channel_scale, channel_shift);
}

void batchnorm_scale_shift_cuda(const Index channels,
                                const float* gamma, const float* beta,
                                const float* mean, const float* variance,
                                const float epsilon,
                                float* scale, float* shift, float* pairs)
{
    launch_elementwise(channels, batchnorm_scale_shift_kernel,
                       gamma, beta, mean, variance, epsilon, scale, shift,
                       reinterpret_cast<float2*>(pairs));
}

// Weights deployed for bf16 inference take the scale in place: they are the
// only copy, the fp32 master having been released. The forward graph is then
// convolution, shift and activation, which cuDNN runs on its precompiled bf16
// engines; with the scale as a pointwise of its own it offers only
// runtime-fused kernels, and ResNet-50 at batch 1 runs 16% slower.
__global__ void batchnorm_scale_weights_kernel(const Index total, const int kernel_size,
                                               const float* __restrict__ scale,
                                               __nv_bfloat16* __restrict__ weights)
{
    for (const Index i : grid_stride(total))
        weights[i] = static_cast<__nv_bfloat16>(static_cast<float>(weights[i]) * scale[i / kernel_size]);
}

void batchnorm_scale_weights_cuda(const Index kernels, const Index kernel_size,
                                  const float* scale, __nv_bfloat16* weights)
{
    launch_elementwise_strided(kernels * kernel_size, batchnorm_scale_weights_kernel,
                               checked_int(kernel_size), scale, weights);
}

template<typename T>
static __global__ void add_kernel(const Index total,
                                  const T* __restrict__ a,
                                  const T* __restrict__ b,
                                  T* __restrict__ y)
{
    for (const Index i : grid_stride(total))
        y[i] = static_cast<T>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
}

template<typename T>
void add_cuda(const Index total, const T* a, const T* b, T* y)
{
    launch_elementwise_strided(total, add_kernel<T>, a, b, y);
}

template void add_cuda<float>(const Index, const float*, const float*, float*);
template void add_cuda<__nv_bfloat16>(const Index, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*);

static constexpr int norm_warp_rows_per_block = 8;

// A lane keeps ITER vectors of its row in registers. BF16 reaches 32 values a
// lane at ITER 4 and FP32, with half the values per vector, at ITER 8: the
// same register budget, and the 1024 columns the backward's shared
// accumulators hold.
template<typename T, typename Launch>
static bool try_norm_warp_shape(const int D, Launch launch)
{
    constexpr int width = 32 * vec16<T>;
    constexpr int max_iter = 32 / vec16<T>;
    const int iter = D / width;
    if (D % width != 0 || iter < 1 || iter > max_iter) return false;

    [&]<int... I>(std::integer_sequence<int, I...>)
    {
        ((iter == I + 1 ? launch.template operator()<I + 1>() : void()), ...);
    }(std::make_integer_sequence<int, max_iter>{});
    return true;
}

template<typename T, bool FuseResidual, bool HasMean, int ITER>
__global__ void __launch_bounds__(256)
norm_forward_warp_kernel(const int N, const int D, const T* __restrict__ X, const T* __restrict__ R,
                         T* __restrict__ sum, T* __restrict__ Y, float* __restrict__ means,
                         float* __restrict__ inv_vars, const float* __restrict__ gamma,
                         const float* __restrict__ beta, const float eps)
{
    constexpr int VEC = vec16<T>;
    const int lane = threadIdx.x & 31;
    const int warps = gridDim.x * norm_warp_rows_per_block;
    const float inv_D = 1.0f / static_cast<float>(D);

    for (int row = blockIdx.x * norm_warp_rows_per_block + (threadIdx.x >> 5); row < N; row += warps)
    {
        const Index base = Index(row) * D;
        float x[ITER][VEC];
        float local_sum = 0.0f, local_sum_sq = 0.0f;

        #pragma unroll
        for (int it = 0; it < ITER; ++it)
        {
            const int col = (it * 32 + lane) * VEC;
            VecIO<T, VEC>::load_float(X + base + col, x[it]);
            if constexpr (FuseResidual)
            {
                float r[VEC];
                VecIO<T, VEC>::load_float(R + base + col, r);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) x[it][k] += r[k];

                // The row is already in registers, so the sum store buys the
                // backward its input and nothing else. Inference does not plan
                // the slot, and this branch is warp-uniform.
                if (sum) VecIO<T, VEC>::store_float(sum + base + col, x[it]);
            }
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                if constexpr (HasMean) local_sum += x[it][k];
                else                   local_sum_sq += x[it][k] * x[it][k];
            }
        }

        // The variance takes a second pass over the registers, around the
        // mean, as on the CPU: E[x^2] - mean^2 cancels on rows far from zero.
        // The butterfly reductions leave each sum in every lane, and every
        // lane normalizes its own vectors.
        float mean = 0.0f;
        if constexpr (HasMean)
        {
            mean = warp_reduce_sum(local_sum) * inv_D;
            #pragma unroll
            for (int it = 0; it < ITER; ++it)
                #pragma unroll
                for (int k = 0; k < VEC; ++k)
                {
                    const float centered = x[it][k] - mean;
                    local_sum_sq += centered * centered;
                }
        }
        const float inv_var = rsqrtf(warp_reduce_sum(local_sum_sq) * inv_D + eps);

        if constexpr (HasMean)
        {
            if (lane == 0) { means[row] = mean; inv_vars[row] = inv_var; }
        }
        else if (lane == 0 && inv_vars) inv_vars[row] = inv_var;

        #pragma unroll
        for (int it = 0; it < ITER; ++it)
        {
            const int col = (it * 32 + lane) * VEC;
            float g[VEC], b[VEC], y[VEC];
            VecIO<float, 4>::load(gamma + col, g);
            if constexpr (VEC == 8) VecIO<float, 4>::load(gamma + col + 4, g + 4);
            if constexpr (HasMean)
            {
                VecIO<float, 4>::load(beta + col, b);
                if constexpr (VEC == 8) VecIO<float, 4>::load(beta + col + 4, b + 4);
            }
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                if constexpr (HasMean) y[k] = fmaf(g[k], (x[it][k] - mean) * inv_var, b[k]);
                else                   y[k] = g[k] * x[it][k] * inv_var;
            }
            VecIO<T, VEC>::store_float(Y + base + col, y);
        }
    }
}

template<typename T, bool HasMean, int ITER>
__global__ void __launch_bounds__(256)
norm_backward_warp_kernel(const int N, const int D, const T* __restrict__ dY, const T* __restrict__ X,
                          const float* __restrict__ means, const float* __restrict__ inv_vars,
                          const float* __restrict__ gamma, T* __restrict__ dX,
                          T* __restrict__ dX2, float* __restrict__ partials)
{
    constexpr int VEC = vec16<T>;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = gridDim.x * norm_warp_rows_per_block;
    const float inv_D = 1.0f / static_cast<float>(D);

    float g[ITER][VEC];
    float pg[ITER][VEC], pb[ITER][VEC];
    #pragma unroll
    for (int it = 0; it < ITER; ++it)
    {
        const int col = (it * 32 + lane) * VEC;
        VecIO<float, 4>::load(gamma + col, g[it]);
        if constexpr (VEC == 8) VecIO<float, 4>::load(gamma + col + 4, g[it] + 4);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) { pg[it][k] = 0.0f; pb[it][k] = 0.0f; }
    }

    for (int row = blockIdx.x * norm_warp_rows_per_block + warp; row < N; row += warps)
    {
        const Index base = Index(row) * D;
        const float mean = HasMean ? means[row] : 0.0f;
        const float inv_var = inv_vars[row];

        float dy[ITER][VEC], xhat[ITER][VEC];
        float local_sum_d = 0.0f, local_sum_dx = 0.0f;
        #pragma unroll
        for (int it = 0; it < ITER; ++it)
        {
            const int col = (it * 32 + lane) * VEC;
            VecIO<T, VEC>::load_float(dY + base + col, dy[it]);
            VecIO<T, VEC>::load_float(X + base + col, xhat[it]);
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                xhat[it][k] = (xhat[it][k] - mean) * inv_var;
                const float d = dy[it][k] * g[it][k];
                if constexpr (HasMean) { local_sum_d += d; pb[it][k] += dy[it][k]; }
                local_sum_dx += d * xhat[it][k];
                pg[it][k] += dy[it][k] * xhat[it][k];
            }
        }

        if constexpr (HasMean)
        {
            // The input gradient is written by every lane, not just lane 0.
            warp_reduce_sum2(local_sum_d, local_sum_dx);
            local_sum_d = __shfl_sync(0xffffffff, local_sum_d, 0);
            local_sum_dx = __shfl_sync(0xffffffff, local_sum_dx, 0);
        }
        else local_sum_dx = warp_reduce_sum(local_sum_dx);
        const float mean_d = local_sum_d * inv_D;
        const float mean_dx = local_sum_dx * inv_D;

        if (dX)
        {
            #pragma unroll
            for (int it = 0; it < ITER; ++it)
            {
                const int col = (it * 32 + lane) * VEC;
                float dx[VEC];
                #pragma unroll
                for (int k = 0; k < VEC; ++k)
                    dx[k] = (dy[it][k] * g[it][k] - mean_d - xhat[it][k] * mean_dx) * inv_var;
                VecIO<T, VEC>::store_float(dX + base + col, dx);
                if (dX2) VecIO<T, VEC>::store_float(dX2 + base + col, dx);
            }
        }
    }

    __shared__ float block_gamma[32 * 8 * 4];
    __shared__ float block_beta [32 * 8 * 4];
    for (int i = threadIdx.x; i < D; i += blockDim.x) { block_gamma[i] = 0.0f; block_beta[i] = 0.0f; }
    __syncthreads();
    for (int w = 0; w < norm_warp_rows_per_block; ++w)
    {
        if (w == warp)
        {
            #pragma unroll
            for (int it = 0; it < ITER; ++it)
            {
                const int col = (it * 32 + lane) * VEC;
                #pragma unroll
                for (int k = 0; k < VEC; ++k)
                {
                    block_gamma[col + k] += pg[it][k];
                    if constexpr (HasMean) block_beta[col + k] += pb[it][k];
                }
            }
        }
        __syncthreads();
    }
    float* out = partials + Index(blockIdx.x) * 2 * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
    {
        out[i] = block_gamma[i];
        if constexpr (HasMean) out[D + i] = block_beta[i];
    }
}

template<bool HasMean>
__global__ void norm_weight_gradient_finalize_kernel(const int blocks, const int D,
                                                     const float* __restrict__ partials,
                                                     float* __restrict__ dGamma, float* __restrict__ dBeta)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float g = 0.0f, b = 0.0f;
    for (int i = 0; i < blocks; ++i)
    {
        g += partials[Index(i) * 2 * D + d];
        if constexpr (HasMean) b += partials[Index(i) * 2 * D + D + d];
    }
    dGamma[d] = g;
    if constexpr (HasMean) dBeta[d] = b;
}

// The finalize kernel reads every block's partial row serially, so the grid stops at 240 blocks.
static inline int norm_warp_blocks(const int N)
{
    return std::min(ceil_div(N, norm_warp_rows_per_block), 240);
}

template<typename T, bool FuseResidual, bool HasMean>
static void norm_forward_launch(const int N, const int D, const T* X, const T* R, T* sum, T* Y,
                                float* means, float* inv_vars, const float* gamma, const float* beta, const float eps)
{
    if (N == 0 || D == 0) return;

    if (are_aligned<16>(X, R, sum, Y, gamma, beta) && try_norm_warp_shape<T>(D, [&]<int ITER>()
    {
        OPENNN_CUDA_LAUNCH((norm_forward_warp_kernel<T, FuseResidual, HasMean, ITER>
            <<<ceil_div(N, norm_warp_rows_per_block), 256, 0, opennn::device::get_compute_stream()>>>(
                N, D, X, R, sum, Y, means, inv_vars, gamma, beta, eps)));
    }))
        return;

    OPENNN_CUDA_LAUNCH((norm_forward_kernel<T, FuseResidual, HasMean><<<N, threads_for_width(D), 0, opennn::device::get_compute_stream()>>>(
        N, D, X, R, sum, Y, means, inv_vars, gamma, beta, eps)));
}

template<typename T>
void norm_forward_cuda(const int N, const int D, const T* X, const T* R, T* sum, T* Y,
                       float* means, float* inv_vars, const float* gamma, const float* beta, const float eps)
{
    checked_host_condition(R && !means, "norm_forward_cuda: a residual is supported with LayerNorm only.");

    if (R)          norm_forward_launch<T, true, true>(N, D, X, R, sum, Y, means, inv_vars, gamma, beta, eps);
    else if (means) norm_forward_launch<T, false, true>(N, D, X, nullptr, nullptr, Y, means, inv_vars, gamma, beta, eps);
    else            norm_forward_launch<T, false, false>(N, D, X, nullptr, nullptr, Y, nullptr, inv_vars, gamma, nullptr, eps);
}

template<typename T, bool HasMean>
__global__ void norm_backward_kernel(const int N, const int D, const T* __restrict__ dY, const T* __restrict__ X, const float* __restrict__ means, const float* __restrict__ inv_vars, const float* __restrict__ gamma, T* __restrict__ dX, T* __restrict__ dX2)
{
    const int idx = blockIdx.x;

    const Index row_base = Index(idx) * Index(D);

    const T* dy_row = dY + row_base;
    const T* x_row = X + row_base;
    T* dx_row = dX + row_base;
    T* dx2_row = dX2 ? dX2 + row_base : nullptr;

    float mean = 0.0f;
    if constexpr (HasMean) mean = means[idx];
    const float inv_var = inv_vars[idx];

    float local_sum_D      = 0.0f;
    float local_sum_D_xhat = 0.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x)
    {
        const float d     = static_cast<float>(dy_row[i]) * gamma[i];
        float x_hat;
        if constexpr (HasMean) x_hat = (static_cast<float>(x_row[i]) - mean) * inv_var;
        else                   x_hat = static_cast<float>(x_row[i]) * inv_var;
        if constexpr (HasMean) local_sum_D += d;
        local_sum_D_xhat += d * x_hat;
    }

    __shared__ float s_mean_D;
    __shared__ float s_mean_D_xhat;

    if (block_reduce_sum2(local_sum_D, local_sum_D_xhat))
    {
        const float inv_D = 1.0f / static_cast<float>(D);
        if constexpr (HasMean) s_mean_D = local_sum_D * inv_D;
        s_mean_D_xhat = local_sum_D_xhat * inv_D;
    }
    __syncthreads();

    float mean_D = 0.0f;
    if constexpr (HasMean) mean_D = s_mean_D;
    const float mean_D_xhat = s_mean_D_xhat;

    for (int i = threadIdx.x; i < D; i += blockDim.x)
    {
        const float d     = static_cast<float>(dy_row[i]) * gamma[i];
        float x_hat;
        if constexpr (HasMean) x_hat = (static_cast<float>(x_row[i]) - mean) * inv_var;
        else                   x_hat = static_cast<float>(x_row[i]) * inv_var;
        T dx;
        if constexpr (HasMean)
            dx = static_cast<T>((d - mean_D - x_hat * mean_D_xhat) * inv_var);
        else
            dx = static_cast<T>((d - x_hat * mean_D_xhat) * inv_var);
        dx_row[i] = dx;
        if (dx2_row) dx2_row[i] = dx;
    }
}

template<typename T, int NUM_WARPS, bool HasMean>
__global__ void norm_weight_gradient_coalesced_kernel(const int N, const int D,
                                                      const int chunk,
                                                      const T* __restrict__ dY,
                                                      const T* __restrict__ X,
                                                      const float* __restrict__ means,
                                                      const float* __restrict__ inv_vars,
                                                      float* __restrict__ dGamma,
                                                      float* __restrict__ dBeta)
{
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int d       = blockIdx.x * 32 + lane;
    const bool active = (d < D);
    const int n0      = blockIdx.y * chunk;
    const int n1      = min(N, n0 + chunk);

    float local_gamma = 0.0f;
    float local_beta  = 0.0f;

    if (active)
    {
        for (int n = n0 + warp_id; n < n1; n += NUM_WARPS)
        {
            const Index element = Index(n) * Index(D) + Index(d);
            const float dy    = static_cast<float>(dY[element]);
            float x_hat;
            if constexpr (HasMean) x_hat = (static_cast<float>(X[element]) - means[n]) * inv_vars[n];
            else                   x_hat = static_cast<float>(X[element]) * inv_vars[n];
            local_gamma += dy * x_hat;
            if constexpr (HasMean) local_beta += dy;
        }
    }

    __shared__ float partial_gamma[NUM_WARPS][32];
    __shared__ float partial_beta [HasMean ? NUM_WARPS : 1][32];

    partial_gamma[warp_id][lane] = local_gamma;
    if constexpr (HasMean) partial_beta[warp_id][lane] = local_beta;
    __syncthreads();

    if (warp_id == 0 && active)
    {
        float g = 0.0f;
        float b = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w)
        {
            g += partial_gamma[w][lane];
            if constexpr (HasMean) b += partial_beta[w][lane];
        }
        if (gridDim.y == 1)
        {
            dGamma[d] = g;
            if constexpr (HasMean) dBeta[d] = b;
        }
        else
        {
            atomicAdd(dGamma + d, g);
            if constexpr (HasMean) atomicAdd(dBeta + d, b);
        }
    }
}

template<typename T, bool HasMean>
static void norm_backward_launch(const int N, const int D, const T* dY, const T* X, const float* means, const float* inv_vars, const float* gamma, T* dX, T* dX2, float* dGamma, float* dBeta)
{
    if (are_aligned<16>(dY, X, dX, dX2, gamma) && try_norm_warp_shape<T>(D, [&]<int ITER>()
    {
        const int blocks = norm_warp_blocks(N);
        float* partials = opennn::ensure_workspace<float>(opennn::device::GraphWorkspaceKind::NormPartials,
                                                          Index(blocks) * 2 * D);
        const cudaStream_t stream = opennn::device::get_compute_stream();
        OPENNN_CUDA_LAUNCH((norm_backward_warp_kernel<T, HasMean, ITER><<<blocks, 256, 0, stream>>>(
            N, D, dY, X, means, inv_vars, gamma, dX, dX2, partials)));
        OPENNN_CUDA_LAUNCH((norm_weight_gradient_finalize_kernel<HasMean><<<ceil_div(D, 256), 256, 0, stream>>>(
            blocks, D, partials, dGamma, dBeta)));
    }))
        return;

    if (dX)
        OPENNN_CUDA_LAUNCH((norm_backward_kernel<T, HasMean><<<N, threads_for_width(D), 0, opennn::device::get_compute_stream()>>>(N, D, dY, X, means, inv_vars, gamma, dX, dX2)));

    constexpr int NUM_WARPS = 8;
    const dim3 block(32, NUM_WARPS);
    const int grid_x = ceil_div(D, 32);

    const int desired_chunks = grid_x < 192 ? 192 / grid_x : 1;
    int chunk = ceil_div(N, desired_chunks);
    if (chunk < NUM_WARPS * 8) chunk = NUM_WARPS * 8;
    const int grid_y = ceil_div(N, chunk);
    if (grid_y > 1)
    {
        const cudaStream_t stream = opennn::device::get_compute_stream();
        const Index bytes = Index(D) * Index(sizeof(float));
        opennn::device::set_zero_async(dGamma, bytes, stream);
        if constexpr (HasMean) opennn::device::set_zero_async(dBeta, bytes, stream);
    }
    OPENNN_CUDA_LAUNCH((norm_weight_gradient_coalesced_kernel<T, NUM_WARPS, HasMean><<<dim3(grid_x, grid_y), block, 0,
        opennn::device::get_compute_stream()>>>(N, D, chunk, dY, X, means, inv_vars, dGamma, dBeta)));
}

template<typename T>
void norm_backward_cuda(const int N, const int D, const T* dY, const T* X,
                        const float* means, const float* inv_vars, const float* gamma,
                        T* dX, T* dX2, float* dGamma, float* dBeta)
{
    if (N == 0 || D == 0) return;

    if (means) norm_backward_launch<T, true>(N, D, dY, X, means, inv_vars, gamma, dX, dX2, dGamma, dBeta);
    else       norm_backward_launch<T, false>(N, D, dY, X, nullptr, inv_vars, gamma, dX, dX2, dGamma, nullptr);
}

#define INSTANTIATE(T) \
    template void batchnorm_inference_cuda<T>(const Index, const Index, const T*, const T*, const float*, const float*, const float*, const float*, const float, const bool, T*); \
    template void batchnorm_forward_fused_cuda<T>(const Index, const Index, const T*, const T*, const float*, const float*, const float, const float, T*, float*, float*, float*, float*, const bool, uint8_t*, float*); \
    template void batchnorm_backward_fused_cuda<T>(const Index, const Index, const T*, T*, const T*, const uint8_t*, const float*, const float*, const float*, const float*, T*, float*, float*, float*); \
    template void norm_forward_cuda<T>(const int, const int, const T*, const T*, T*, T*, float*, float*, const float*, const float*, const float); \
    template void norm_backward_cuda<T>(const int, const int, const T*, const T*, const float*, const float*, const float*, T*, T*, float*, float*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
