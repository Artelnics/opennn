// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include <algorithm>

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/kernel_linear.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"

constexpr int bias_grad_lanes = 8;

// bias_grad += the column sums of a rows x features delta, by atomics, so it
// must start zeroed. With RELU the delta is first masked in place where the
// layer's output is not positive: its ReLU backward in the same pass. With
// MASK that test reads the layer's ReLU bitmask instead of its output, one
// byte per eight features rather than sixteen. A block is 32 column vectors
// by bias_grad_lanes row lanes, which add up in shared memory, so each column
// takes one atomic per block. With STORE a block stores its sums instead, in
// row blockIdx.y of a row chunks x features array.
template<typename T, int VEC, bool RELU, bool MASK = false, bool STORE = false>
__global__ void bias_grad_kernel(const int rows, const int vectors, const int chunk,
                                 const T* output, const uint8_t* __restrict__ mask,
                                 T* delta, float* __restrict__ bias_grad)
{
    static_assert(!MASK || (RELU && VEC == 8), "a mask byte covers one eight-wide vector");

    __shared__ float lane_sums[bias_grad_lanes][VEC][32];

    const int v = int(blockIdx.x) * 32 + int(threadIdx.x);
    const size_t features = size_t(vectors) * VEC;
    const int first = int(blockIdx.y) * chunk;
    const int last = min(rows, first + chunk);

    float sum[VEC] = {};
    if (v < vectors)
        for (int row = first + int(threadIdx.y); row < last; row += bias_grad_lanes)
        {
            const size_t at = size_t(row) * features + size_t(v) * VEC;
            float d[VEC];
            VecIO<T, VEC>::load_float(delta + at, d);
            if constexpr (MASK)
            {
                const unsigned bits = mask[size_t(row) * vectors + v];
                #pragma unroll
                for (int k = 0; k < VEC; ++k) d[k] = (bits >> k) & 1u ? d[k] : 0.0f;
                VecIO<T, VEC>::store_float(delta + at, d);
            }
            else if constexpr (RELU)
            {
                float y[VEC];
                VecIO<T, VEC>::load_float(output + at, y);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) d[k] = y[k] > 0.0f ? d[k] : 0.0f;
                VecIO<T, VEC>::store_float(delta + at, d);
            }
            #pragma unroll
            for (int k = 0; k < VEC; ++k) sum[k] += d[k];
        }

    #pragma unroll
    for (int k = 0; k < VEC; ++k) lane_sums[threadIdx.y][k][threadIdx.x] = sum[k];
    __syncthreads();

    if (threadIdx.y != 0 || v >= vectors) return;

    #pragma unroll
    for (int k = 0; k < VEC; ++k)
    {
        float total = 0.0f;
        for (int lane = 0; lane < bias_grad_lanes; ++lane) total += lane_sums[lane][k][threadIdx.x];
        if constexpr (STORE) bias_grad[size_t(blockIdx.y) * features + size_t(v) * VEC + k] = total;
        else atomicAdd(bias_grad + size_t(v) * VEC + k, total);
    }
}

// 16-byte loads when the rows allow them, and enough row chunks for about four
// blocks per multiprocessor, each lane walking at least eight rows. A fixed
// 256 chunks left a 1024-wide delta at 128 blocks, half their threads idle: a
// third of the bandwidth on a 132-SM H100, where this pass was 20% of a step.
// Deterministic runs keep the chunks but store their sums, which sum_slices
// then adds in chunk order: a single chunk per column took 18 ms over a
// 32 x 224 x 224 x 32 bf16 delta on an RTX 3060 laptop, the two passes 0.34 ms.
// MASK needs the 16-byte loads: false without them, the delta untouched.
template<typename T, bool RELU, bool MASK = false>
static bool launch_bias_grad(const Index rows, const Index features,
                             const T* output, const uint8_t* mask, T* delta, float* bias_grad)
{
    constexpr int WIDE = int(sizeof(uint4) / sizeof(T));
    const bool wide = features % WIDE == 0 && are_aligned<16>(output, delta);
    if constexpr (MASK) if (!wide) return false;
    if (rows == 0 || features == 0) return true;

    const int vectors = checked_int(features / (wide ? WIDE : 1));
    const int column_blocks = ceil_div(vectors, 32);
    const int wanted_chunks = std::max(1, 4 * std::max(multiprocessor_count(), 1) / column_blocks);
    const int chunk = std::max(checked_int(ceil_div(rows, Index(wanted_chunks))), 8 * bias_grad_lanes);
    const dim3 grid(column_blocks, checked_int(ceil_div(rows, Index(chunk))));
    const dim3 block(32, bias_grad_lanes);
    const bool store = opennn::device::deterministic_algorithms() && grid.y > 1;
    float* const sums = store ? opennn::ensure_workspace<float>(opennn::device::GraphWorkspaceKind::GradientPartials,
                                                                Index(grid.y) * features)
                              : bias_grad;
    const auto launch = [&](const auto kernel)
    {
        OPENNN_CUDA_LAUNCH((kernel<<<grid, block, 0, opennn::device::get_compute_stream()>>>(
            checked_int(rows), vectors, chunk, output, mask, delta, sums)));
    };
    if (wide) launch(store ? bias_grad_kernel<T, WIDE, RELU, MASK, true> : bias_grad_kernel<T, WIDE, RELU, MASK>);
    else if constexpr (!MASK) launch(store ? bias_grad_kernel<T, 1, RELU, false, true> : bias_grad_kernel<T, 1, RELU>);
    if (store) sum_slices_cuda(int(grid.y), features, sums, bias_grad);
    return true;
}

template<typename T>
void bias_grad_sum_cuda(const Index rows, const Index features, const T* delta, float* bias_grad)
{
    launch_bias_grad<T, false>(rows, features, nullptr, nullptr, const_cast<T*>(delta), bias_grad);
}

template<typename T>
void relu_backward_bias_grad_cuda(const Index rows, const Index features,
                                  const T* output, T* delta, float* bias_grad)
{
    launch_bias_grad<T, true>(rows, features, output, nullptr, delta, bias_grad);
}

bool relu_mask_backward_bias_grad_cuda(const Index rows, const Index features,
                                       const uint8_t* mask, __nv_bfloat16* delta, float* bias_grad)
{
    return launch_bias_grad<__nv_bfloat16, true, true>(rows, features, nullptr, mask, delta, bias_grad);
}

template<typename T>
__global__ void linear_forward_single_output_kernel(const int rows,
                                                    const int features,
                                                    const T* __restrict__ input,
                                                    const T* __restrict__ weights,
                                                    const T* __restrict__ bias,
                                                    const int activation,
                                                    T* __restrict__ output)
{
    constexpr int VEC = int(sizeof(uint4) / sizeof(T));

    const int row = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (row >= rows) return;

    const int lane = int(threadIdx.x & 31);
    const T* row_data = input + size_t(row) * size_t(features);

    float sum = 0.0f;
    for (int base = lane * VEC; base < features; base += 32 * VEC)
    {
        float a[VEC];
        float w[VEC];
        VecIO<T, VEC>::load_float(row_data + base, a);
        VecIO<T, VEC>::load_float(weights + base, w);

        #pragma unroll
        for (int k = 0; k < VEC; ++k) sum += a[k] * w[k];
    }

    sum = warp_reduce_sum(sum);
    if (lane != 0) return;

    if (bias) sum += element_to_float(bias[0]);
    element_from_float(opennn_activation_value(sum, activation), output[row]);
}

template<typename T>
void linear_forward_single_output_cuda(const Index rows,
                                       const Index features,
                                       const T* input,
                                       const T* weights,
                                       const T* bias,
                                       const int activation,
                                       T* output)
{
    launch_warp_rows(nullptr, rows, linear_forward_single_output_kernel<T>,
                     checked_int(features), input, weights, bias, activation, output);
}

template<typename T>
__global__ void relu_head_finish_kernel(const int rows,
                                        const int tiles,
                                        const int row_stride,
                                        const int tile_stride,
                                        const float* __restrict__ partials,
                                        const void* __restrict__ bias,
                                        const int bias_fp32,
                                        const int activation,
                                        T* __restrict__ output)
{
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;

    const float* row_partials = partials + size_t(row) * size_t(row_stride);

    float sum = 0.0f;
    for (int tile = 0; tile < tiles; ++tile) sum += row_partials[size_t(tile) * size_t(tile_stride)];

    if (bias) sum += bias_fp32 ? *static_cast<const float*>(bias)
                               : element_to_float(*static_cast<const T*>(bias));
    element_from_float(opennn_activation_value(sum, activation), output[row]);
}

template<typename T>
void relu_head_finish_cuda(const Index rows, const int tiles, const int row_stride, const int tile_stride,
                           const float* partials, const void* bias, const bool bias_fp32, const int activation,
                           T* output)
{
    launch_elementwise(rows, relu_head_finish_kernel<T>, tiles, row_stride, tile_stride, partials, bias,
                       int(bias_fp32), activation, output);
}

// The block's column sums, one warp at a time into shared memory so the order
// is fixed, written as the block's row of partials. Lane 0's lane_sum goes to
// lane_partials, when given.
template<int CHUNKS, int VEC>
__device__ static void store_block_column_sums(const float (&sums)[CHUNKS][VEC],
                                               const float lane_sum,
                                               float* block_sums,
                                               const int features,
                                               float* partials,
                                               float* lane_partials)
{
    const int lane  = int(threadIdx.x & 31);
    const int warp  = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);

    __syncthreads();
    for (int i = int(threadIdx.x); i <= features; i += int(blockDim.x)) block_sums[i] = 0.0f;
    __syncthreads();

    for (int owner = 0; owner < warps; ++owner)
    {
        if (owner == warp)
        {
            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS; ++chunk)
            {
                #pragma unroll
                for (int k = 0; k < VEC; ++k) block_sums[(chunk * 32 + lane) * VEC + k] += sums[chunk][k];
            }
            if (lane == 0) block_sums[features] += lane_sum;
        }
        __syncthreads();
    }

    partials += size_t(blockIdx.x) * size_t(features);
    for (int i = int(threadIdx.x); i < features; i += int(blockDim.x)) partials[i] = block_sums[i];
    if (threadIdx.x == 0 && lane_partials) lane_partials[blockIdx.x] = block_sums[features];
}

template<typename T, int CHUNKS, bool INPUT_BIAS>
__global__ void linear_backward_single_output_kernel(const int rows,
                                                     const int features,
                                                     const T* __restrict__ output_delta,
                                                     const T* __restrict__ input,
                                                     const T* __restrict__ weights,
                                                     T* __restrict__ input_delta,
                                                     const bool fuse_input_relu,
                                                     float* __restrict__ weight_gradient_partials,
                                                     float* __restrict__ bias_gradient_partials,
                                                     float* __restrict__ input_bias_partials)
{
    constexpr int VEC = int(sizeof(uint4) / sizeof(T));

    const int lane  = int(threadIdx.x & 31);
    const int warp  = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);

    // INPUT_BIAS also sums the input delta's columns: the bias gradient of
    // the ReLU layer feeding this one, which then skips its own reduction.
    float weight[CHUNKS][VEC];
    float weight_gradient[CHUNKS][VEC];
    float input_bias[INPUT_BIAS ? CHUNKS : 1][VEC];
    #pragma unroll
    for (int chunk = 0; chunk < CHUNKS; ++chunk)
    {
        VecIO<T, VEC>::load_float(weights + (chunk * 32 + lane) * VEC, weight[chunk]);
        #pragma unroll
        for (int k = 0; k < VEC; ++k)
        {
            weight_gradient[chunk][k] = 0.0f;
            if constexpr (INPUT_BIAS) input_bias[chunk][k] = 0.0f;
        }
    }
    float bias_gradient = 0.0f;

    // Two rows a warp at a time, both rows' loads issued before either is
    // used: the register file holds one block per SM, eight warps, and one
    // row's loads in flight left the pass a third under the bandwidth.
    // Wider layers keep one row: their values would not fit the registers twice.
    constexpr int ROWS = CHUNKS <= 4 ? 2 : 1;
    const int stride = int(gridDim.x) * warps;
    for (int row = int(blockIdx.x) * warps + warp; row < rows; row += ROWS * stride)
    {
        const int rows_here = min(ROWS, (rows - 1 - row) / stride + 1);

        float delta[ROWS];
        float values[ROWS][CHUNKS][VEC];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            if (r == rows_here) break;
            const int current = row + r * stride;
            delta[r] = element_to_float(output_delta[current]);
            const T* input_row = input + size_t(current) * size_t(features);
            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS; ++chunk)
                VecIO<T, VEC>::load_float(input_row + (chunk * 32 + lane) * VEC, values[r][chunk]);
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            if (r == rows_here) break;
            const int current = row + r * stride;
            if (lane == 0) bias_gradient += delta[r];
            T* input_delta_row = input_delta ? input_delta + size_t(current) * size_t(features) : nullptr;

            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS; ++chunk)
            {
                float deltas[VEC];
                #pragma unroll
                for (int k = 0; k < VEC; ++k)
                {
                    weight_gradient[chunk][k] += values[r][chunk][k] * delta[r];
                    deltas[k] = (fuse_input_relu && !(values[r][chunk][k] > 0.0f))
                        ? 0.0f
                        : delta[r] * weight[chunk][k];
                    if constexpr (INPUT_BIAS) input_bias[chunk][k] += deltas[k];
                }
                if (input_delta_row)
                    VecIO<T, VEC>::store_float(input_delta_row + (chunk * 32 + lane) * VEC, deltas);
            }
        }
    }

    extern __shared__ float block_sums[];
    store_block_column_sums(weight_gradient, bias_gradient, block_sums, features,
                            weight_gradient_partials, bias_gradient_partials);
    if constexpr (INPUT_BIAS)
        store_block_column_sums(input_bias, 0.0f, block_sums, features,
                                input_bias_partials, nullptr);
}

constexpr int finalize_lanes = 8;

// The partials' column sums: a block per 32 features, whose finalize_lanes
// warps each add every finalize_lanes-th block's row before the first warp adds
// the lanes, in a fixed order. One thread per feature walking every row left
// four blocks on the card, as long as the backward pass itself on an H100.
// Block 0's second warp sums the output's bias.
__global__ void single_output_gradient_finalize_kernel(const int features,
                                                       const int blocks,
                                                       const float* __restrict__ weight_partials,
                                                       const float* __restrict__ bias_partials,
                                                       const float* __restrict__ input_bias_partials,
                                                       float* __restrict__ weight_gradient,
                                                       float* __restrict__ bias_gradient,
                                                       float* __restrict__ input_bias_gradient)
{
    __shared__ float lane_sums[2][finalize_lanes][32];

    const int lane = int(threadIdx.x & 31);
    const int warp = int(threadIdx.x >> 5);
    const int feature = int(blockIdx.x) * 32 + lane;

    float weight_sum = 0.0f;
    float input_sum = 0.0f;
    if (feature < features)
        for (int block = warp; block < blocks; block += finalize_lanes)
        {
            const size_t at = size_t(block) * size_t(features) + size_t(feature);
            weight_sum += weight_partials[at];
            if (input_bias_gradient) input_sum += input_bias_partials[at];
        }
    lane_sums[0][warp][lane] = weight_sum;
    lane_sums[1][warp][lane] = input_sum;
    __syncthreads();

    if (warp == 0 && feature < features)
    {
        float weight_total = 0.0f;
        float input_total = 0.0f;
        for (int w = 0; w < finalize_lanes; ++w)
        {
            weight_total += lane_sums[0][w][lane];
            input_total += lane_sums[1][w][lane];
        }
        weight_gradient[feature] = weight_total;
        if (input_bias_gradient) input_bias_gradient[feature] = input_total;
    }

    if (blockIdx.x == 0 && warp == 1 && bias_gradient)
    {
        float sum = 0.0f;
        for (int block = lane; block < blocks; block += 32) sum += bias_partials[block];
        sum = warp_reduce_sum(sum);
        if (lane == 0) bias_gradient[0] = sum;
    }
}

template<typename T>
bool linear_backward_single_output_cuda(const Index rows,
                                        const Index features,
                                        const T* output_delta,
                                        const T* input,
                                        const T* weights,
                                        T* input_delta,
                                        bool fuse_input_relu,
                                        float* weight_gradient,
                                        float* bias_gradient,
                                        float* input_bias_gradient)
{
    constexpr int VEC = int(sizeof(uint4) / sizeof(T));
    constexpr int warps = block_size / 32;

    const int feature_count = checked_int(features);
    const int chunks = feature_count / (32 * VEC);
    if (chunks * 32 * VEC != feature_count) return false;

    const int row_count = checked_int(rows);
    const int needed = ceil_div(row_count, warps);
    if (needed <= 0) return false;

    const bool input_bias = input_bias_gradient && input_delta && fuse_input_relu;
    const cudaStream_t stream = opennn::device::get_compute_stream();
    const size_t shared_bytes = size_t(feature_count + 1) * sizeof(float);

    // One full wave: the blocks the card holds at once, each warp walking its
    // rows. A fixed 240 made two uneven waves on a 132-SM H100, whose register
    // file holds one of these blocks per SM.
    const auto launch = [&]<int CHUNKS, bool INPUT_BIAS>()
    {
        const auto kernel = linear_backward_single_output_kernel<T, CHUNKS, INPUT_BIAS>;
        static const int resident = resident_per_multiprocessor(kernel, block_size, shared_bytes);
        const int blocks = std::min(needed, resident * std::max(multiprocessor_count(), 1));

        float* const partials = opennn::ensure_workspace<float>(
            opennn::device::GraphWorkspaceKind::GradientPartials,
            Index(blocks) * ((INPUT_BIAS ? 2 : 1) * features + 1));
        float* const bias_partials = partials + size_t(blocks) * size_t(feature_count);
        float* const input_bias_partials = bias_partials + blocks;

        OPENNN_CUDA_LAUNCH((kernel<<<blocks, block_size, shared_bytes, stream>>>(
            row_count, feature_count, output_delta, input, weights, input_delta, fuse_input_relu,
            partials, bias_gradient ? bias_partials : nullptr,
            INPUT_BIAS ? input_bias_partials : nullptr)));

        OPENNN_CUDA_LAUNCH((single_output_gradient_finalize_kernel
                            <<<ceil_div(feature_count, 32), 32 * finalize_lanes, 0, stream>>>(
            feature_count, blocks, partials, bias_partials, input_bias_partials,
            weight_gradient, bias_gradient, INPUT_BIAS ? input_bias_gradient : nullptr)));
    };
    const auto launch_chunks = [&]<int CHUNKS>()
    {
        if (input_bias) launch.template operator()<CHUNKS, true>();
        else            launch.template operator()<CHUNKS, false>();
    };

    switch (chunks)
    {
    case 1: launch_chunks.template operator()<1>(); break;
    case 2: launch_chunks.template operator()<2>(); break;
    case 4: launch_chunks.template operator()<4>(); break;
    case 8: launch_chunks.template operator()<8>(); break;
    default: return false;
    }

    return true;
}

// A first layer over tabular data contracts a handful of features into
// hundreds or thousands of outputs: 8192 x 28 -> 1024 in bf16 does 0.5
// GFLOP and writes 16.8 MB. The kernel is the output write, and what
// matters is keeping every store a full sector while the tensor cores idle.
// cuBLASLt cannot promise better than two-element alignment on a 28-wide
// input and picks an `align2` kernel that reads it in pieces: 22 us for that
// shape on an RTX 5070 Ti, against a 10 us memset of the output. This kernel
// runs it in 13 us.
//
// Each warp owns 16 rows of a 64-row by 64-column tile and runs the
// contraction, padded to 32, as sixteen mma.sync m16n8k16 instructions.
// The A fragments come straight from global memory as 4-byte loads: the
// fragment layout wants pairs of consecutive k for one row, which is what a
// row-major input holds, so the 28-wide rows never touch shared memory.
// The weights tile is loaded once per block and held in registers. The
// accumulators are packed to bf16 and staged through shared memory so that
// every store instruction writes four whole 128-byte rows.
//
// In training the kernel can also write a bit per output, set where the
// pre-activation was positive, for the layer's ReLU backward to read instead
// of the 16-bit output. Rows are row-major, eight features a byte, lowest bit
// first: the layout of cuBLASLt's RELU_AUX epilogue, which writes the same
// mask when the product runs there. A thread holds 16 of a tile row's 64 bits; four lanes
// OR them into one 8-byte word per row.

static constexpr int tile_rows = 64;
static constexpr int tile_columns = 64;
static constexpr int padded_contraction = 32;
static constexpr int threads = 128;
static constexpr int warps = threads / 32;

// Weights tile row stride: 144 bytes keeps the uint4 fills aligned and the
// fragment gathers (k = 2t, n = g) conflict-free.
static constexpr int weights_stride = tile_columns + 8;

// Staged output row stride in 32-bit words: 36 spreads the scattered
// fragment stores over all 32 banks and keeps the row reads 16-byte aligned.
static constexpr int stage_stride = 36;

static __device__ __forceinline__ uint32_t pack_bf16x2(float low, float high)
{
    const __nv_bfloat162 pair = __floats2bfloat162_rn(low, high);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

static __device__ __forceinline__ void mma_bf16_16x8x16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// Weights tile: contraction x 64, rows past the contraction zero; the bias
// tile beside it, zero without a bias.
template<typename BiasT>
static __device__ __forceinline__ void load_weights_tile(const int thread, const int contraction,
                                                         const int columns, const int column_0,
                                                         const __nv_bfloat16* __restrict__ weights,
                                                         const BiasT* __restrict__ bias,
                                                         __nv_bfloat16* weights_tile, float* bias_tile)
{
    const int k = thread >> 2;
    const int c = (thread & 3) * 16;
    uint4 values[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    if (k < contraction)
    {
        const uint4* source = reinterpret_cast<const uint4*>(weights + size_t(k) * columns + column_0 + c);
        values[0] = source[0];
        values[1] = source[1];
    }
    *reinterpret_cast<uint4*>(&weights_tile[k * weights_stride + c]) = values[0];
    *reinterpret_cast<uint4*>(&weights_tile[k * weights_stride + c + 8]) = values[1];

    if (thread < tile_columns)
        bias_tile[thread] = bias ? float(bias[column_0 + thread]) : 0.0f;
}

// B fragments for 8 column groups x 2 contraction steps: {k, k+1} at
// column g, and {k+8, k+9}, with k = 16 step + 2 member.
static __device__ __forceinline__ void load_b_fragments(const __nv_bfloat16* weights_tile,
                                                        const int group, const int member,
                                                        uint32_t (&b)[2][8][2])
{
    const uint16_t* tile = reinterpret_cast<const uint16_t*>(weights_tile);
    #pragma unroll
    for (int step = 0; step < 2; ++step)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int k = step * 16 + 2 * member;
            const int n = j * 8 + group;
            b[step][j][0] = uint32_t(tile[k * weights_stride + n])
                          | (uint32_t(tile[(k + 1) * weights_stride + n]) << 16);
            b[step][j][1] = uint32_t(tile[(k + 8) * weights_stride + n])
                          | (uint32_t(tile[(k + 9) * weights_stride + n]) << 16);
        }
}

// A fragments straight from global memory: row g and row g+8 of the warp's
// 16 rows, consecutive k pairs, zero past the contraction.
static __device__ __forceinline__ void load_a_fragments(const __nv_bfloat16* __restrict__ input,
                                                        const int rows, const int contraction,
                                                        const int row_g, const int member,
                                                        uint32_t (&a)[2][4])
{
    const int row_h = row_g + 8;
    const __nv_bfloat16* a_g = input + size_t(row_g) * contraction;
    const __nv_bfloat16* a_h = input + size_t(row_h) * contraction;
    #pragma unroll
    for (int step = 0; step < 2; ++step)
    {
        const int k0 = step * 16 + 2 * member;
        const int k1 = k0 + 8;
        a[step][0] = (row_g < rows && k0 < contraction) ? *reinterpret_cast<const uint32_t*>(a_g + k0) : 0u;
        a[step][1] = (row_h < rows && k0 < contraction) ? *reinterpret_cast<const uint32_t*>(a_h + k0) : 0u;
        a[step][2] = (row_g < rows && k1 < contraction) ? *reinterpret_cast<const uint32_t*>(a_g + k1) : 0u;
        a[step][3] = (row_h < rows && k1 < contraction) ? *reinterpret_cast<const uint32_t*>(a_h + k1) : 0u;
    }
}

// Adds the bias, takes the ReLU and stages the tile as bf16; c[j] holds
// (row g, columns 8j+2m, +1) and (row g+8, the same columns). With Mask it
// also gathers this lane's ReLU bits of rows g and g+8.
template<bool Relu, bool Mask>
static __device__ __forceinline__ void stage_epilogue(const float (&c)[8][4], const float (&bias_pair)[8][2],
                                                      const int group, const int member, uint32_t* warp_stage,
                                                      unsigned long long& bits_g, unsigned long long& bits_h)
{
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        float y0 = c[j][0] + bias_pair[j][0];
        float y1 = c[j][1] + bias_pair[j][1];
        float y2 = c[j][2] + bias_pair[j][0];
        float y3 = c[j][3] + bias_pair[j][1];
        if (Mask)
        {
            const int bit = 8 * j + 2 * member;
            bits_g |= (unsigned long long)(y0 > 0.0f) << bit | (unsigned long long)(y1 > 0.0f) << (bit + 1);
            bits_h |= (unsigned long long)(y2 > 0.0f) << bit | (unsigned long long)(y3 > 0.0f) << (bit + 1);
        }
        if (Relu)
        {
            y0 = fmaxf(y0, 0.0f);
            y1 = fmaxf(y1, 0.0f);
            y2 = fmaxf(y2, 0.0f);
            y3 = fmaxf(y3, 0.0f);
        }
        warp_stage[group * stage_stride + 4 * j + member] = pack_bf16x2(y0, y1);
        warp_stage[(group + 8) * stage_stride + 4 * j + member] = pack_bf16x2(y2, y3);
    }
}

// The four lanes of a fragment row hold disjoint bits of its 64-bit mask
// word: they merge them, and lanes 0 and 1 write rows g and g+8.
static __device__ __forceinline__ void store_relu_mask(unsigned long long bits_g, unsigned long long bits_h,
                                                       const int member, const int row_g, const int rows,
                                                       const int columns, const int column_0,
                                                       uint8_t* __restrict__ relu_mask)
{
    #pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1)
    {
        bits_g |= __shfl_xor_sync(0xffffffffu, bits_g, offset);
        bits_h |= __shfl_xor_sync(0xffffffffu, bits_h, offset);
    }
    const int row = row_g + 8 * member;
    if (member < 2 && row < rows)
        *reinterpret_cast<unsigned long long*>(relu_mask + size_t(row) * (columns / 8) + column_0 / 8)
            = member == 0 ? bits_g : bits_h;
}

// Read back by rows: eight lanes per 128-byte row, four rows per store.
static __device__ __forceinline__ void store_staged_rows(const uint32_t* warp_stage, const int lane,
                                                         const int tile_row_0, const int rows,
                                                         const int columns, const int column_0,
                                                         __nv_bfloat16* __restrict__ output)
{
    const int stage_row = lane >> 3;
    const int stage_word = (lane & 7) * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int r = 4 * i + stage_row;
        const int row = tile_row_0 + r;
        const uint4 values = *reinterpret_cast<const uint4*>(warp_stage + r * stage_stride + stage_word);
        if (row < rows)
            *reinterpret_cast<uint4*>(output + size_t(row) * columns + column_0 + 2 * stage_word) = values;
    }
}

template<typename BiasT, bool Relu, bool Mask>
static __global__ void __launch_bounds__(threads)
small_k_linear_kernel(const int rows, const int contraction, const int columns, const int row_tiles,
                      const __nv_bfloat16* __restrict__ input,
                      const __nv_bfloat16* __restrict__ weights,
                      const BiasT* __restrict__ bias,
                      __nv_bfloat16* __restrict__ output,
                      uint8_t* __restrict__ relu_mask)
{
    __shared__ __align__(16) __nv_bfloat16 weights_tile[padded_contraction * weights_stride];
    __shared__ __align__(16) uint32_t stage[warps * 16 * stage_stride];
    __shared__ float bias_tile[tile_columns];

    const int column_tiles = columns / tile_columns;
    const int column_0 = int(blockIdx.x % column_tiles) * tile_columns;
    const int row_tile_stride = int(gridDim.x) / column_tiles;

    const int thread = int(threadIdx.x);
    const int warp = thread >> 5;
    const int lane = thread & 31;
    const int group = lane >> 2;      // mma fragment row (and n) index
    const int member = lane & 3;      // mma fragment k (and n pair) index

    load_weights_tile(thread, contraction, columns, column_0, weights, bias, weights_tile, bias_tile);
    __syncthreads();

    uint32_t b[2][8][2];
    load_b_fragments(weights_tile, group, member, b);

    float bias_pair[8][2];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        bias_pair[j][0] = bias_tile[8 * j + 2 * member];
        bias_pair[j][1] = bias_tile[8 * j + 2 * member + 1];
    }

    const int warp_row = warp * 16 + group;
    int row_tile = int(blockIdx.x) / column_tiles;
    uint32_t a_current[2][4];
    int row_g = 0;
    if (row_tile < row_tiles)
    {
        row_g = row_tile * tile_rows + warp_row;
        load_a_fragments(input, rows, contraction, row_g, member, a_current);
    }

    uint32_t* warp_stage = stage + warp * (16 * stage_stride);

    for (; row_tile < row_tiles; row_tile += row_tile_stride)
    {
        // The next tile's loads overlap this tile's epilogue.
        uint32_t a_next[2][4];
        int row_g_next = 0;
        if (row_tile + row_tile_stride < row_tiles)
        {
            row_g_next = (row_tile + row_tile_stride) * tile_rows + warp_row;
            load_a_fragments(input, rows, contraction, row_g_next, member, a_next);
        }

        float c[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.0f;

        #pragma unroll
        for (int step = 0; step < 2; ++step)
            #pragma unroll
            for (int j = 0; j < 8; ++j) mma_bf16_16x8x16(c[j], a_current[step], b[step][j][0], b[step][j][1]);

        unsigned long long bits_g = 0ull;
        unsigned long long bits_h = 0ull;
        stage_epilogue<Relu, Mask>(c, bias_pair, group, member, warp_stage, bits_g, bits_h);
        __syncwarp();

        if (Mask)
            store_relu_mask(bits_g, bits_h, member, row_g, rows, columns, column_0, relu_mask);

        store_staged_rows(warp_stage, lane, row_g - group, rows, columns, column_0, output);
        __syncwarp();

        #pragma unroll
        for (int step = 0; step < 2; ++step)
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_current[step][i] = a_next[step][i];
        row_g = row_g_next;
    }
}

template<typename BiasT, bool Relu, bool Mask>
static int resident_blocks()
{
    static const int blocks = []
    {
        int per_multiprocessor = 0;
        if (multiprocessor_count() == 0
            || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor,
                                                             small_k_linear_kernel<BiasT, Relu, Mask>,
                                                             threads, 0) != cudaSuccess)
        {
            cudaGetLastError();
            return 0;
        }
        return multiprocessor_count() * std::max(per_multiprocessor, 1);
    }();
    return blocks;
}

// Whole columns of tiles per block, so a block's weights tile is loaded once,
// and as few blocks as keep every SM full, so the tiles split evenly.
static int grid_size(int row_tiles, int column_tiles, int resident)
{
    const long long tiles = (long long)row_tiles * column_tiles;
    const long long per_block = std::max(1LL, (tiles + resident - 1) / resident);
    long long blocks = (tiles + per_block - 1) / per_block;
    blocks = ((blocks + column_tiles - 1) / column_tiles) * column_tiles;
    return int(std::min(blocks, tiles));
}

template<typename BiasT, bool Relu, bool Mask = false>
static bool launch(int rows, int contraction, int columns,
                   const __nv_bfloat16* input, const __nv_bfloat16* weights, const BiasT* bias,
                   __nv_bfloat16* output, uint8_t* relu_mask, cudaStream_t stream)
{
    const int resident = resident_blocks<BiasT, Relu, Mask>();
    if (resident == 0) return false;

    const int row_tiles = (rows + tile_rows - 1) / tile_rows;
    const int column_tiles = columns / tile_columns;
    const int grid = grid_size(row_tiles, column_tiles, resident);

    OPENNN_CUDA_LAUNCH((small_k_linear_kernel<BiasT, Relu, Mask><<<grid, threads, 0, stream>>>(
        rows, contraction, columns, row_tiles, input, weights, bias, output, relu_mask)));
    return true;
}

// The 4-byte A loads need an even contraction; the 16-byte weight and output
// vectors need 64-column tiles.
bool small_k_linear_covers(Index contraction, Index out_features)
{
    return opennn::device::has_tensor_core_tiles()
        && contraction >= 2 && contraction <= padded_contraction && contraction % 2 == 0
        && out_features > 0 && out_features % tile_columns == 0;
}

bool small_k_linear_forward_cuda(Index rows, Index contraction, Index out_features,
                                 const void* input, const void* weights,
                                 const void* bias, bool bias_fp32,
                                 void* output, bool relu, void* relu_mask, cudaStream_t stream)
{
    if (!small_k_linear_covers(contraction, out_features)) return false;
    if (rows <= 0 || rows > Index(std::numeric_limits<int>::max())) return false;
    if (!is_aligned<4>(input) || !are_aligned<16>(weights, output)) return false;
    if (!(bias_fp32 ? is_aligned<4>(bias) : is_aligned<2>(bias))) return false;
    if (relu_mask && (!relu || !is_aligned<8>(relu_mask))) return false;

    const int rows_int = int(rows);
    const int contraction_int = int(contraction);
    const int columns = int(out_features);
    const __nv_bfloat16* a = static_cast<const __nv_bfloat16*>(input);
    const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(weights);
    __nv_bfloat16* y = static_cast<__nv_bfloat16*>(output);
    uint8_t* mask = static_cast<uint8_t*>(relu_mask);

    const auto run = [&]<typename BiasT>(const BiasT* b)
    {
        if (mask) return launch<BiasT, true, true>(rows_int, contraction_int, columns, a, w, b, y, mask, stream);
        return relu ? launch<BiasT, true>(rows_int, contraction_int, columns, a, w, b, y, nullptr, stream)
                    : launch<BiasT, false>(rows_int, contraction_int, columns, a, w, b, y, nullptr, stream);
    };

    return bias_fp32 ? run(static_cast<const float*>(bias))
                     : run(static_cast<const __nv_bfloat16*>(bias));
}

#define INSTANTIATE(T) \
    template void bias_grad_sum_cuda<T>(const Index, const Index, const T*, float*); \
    template void relu_backward_bias_grad_cuda<T>(const Index, const Index, const T*, T*, float*); \
    template void linear_forward_single_output_cuda<T>(const Index, const Index, \
                                                       const T*, const T*, const T*, const int, T*); \
    template void relu_head_finish_cuda<T>(const Index, const int, const int, const int, const float*, \
                                           const void*, const bool, const int, T*); \
    template bool linear_backward_single_output_cuda<T>(const Index, const Index, \
                                                        const T*, const T*, const T*, T*, bool, \
                                                        float*, float*, float*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
