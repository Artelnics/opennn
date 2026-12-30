// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_grouped_query_attention.cuh"

template<typename T>
__global__ void rope_apply_kernel(const int seq, const int model_dim, const int head_dim, const int rotary_dim, const int offset, const T* __restrict__ in, T* __restrict__ out, const float* __restrict__ cos, const float* __restrict__ sin)
{
    const int row = blockIdx.x;

    const int pos  = (row % seq) + offset;
    const int half = rotary_dim >> 1;
    const float* cr = cos + pos * rotary_dim;
    const float* sr = sin + pos * rotary_dim;

    const Index row_base = Index(row) * Index(model_dim);

    for (int e = threadIdx.x; e < model_dim; e += blockDim.x)
    {
        const int d = e % head_dim;
        const Index base_e = row_base + Index(e);

        if (d < rotary_dim)
        {
            const float partner = (d < half)
                ? -static_cast<float>(in[base_e + half])
                :  static_cast<float>(in[base_e - half]);
            out[base_e] = static_cast<T>(static_cast<float>(in[base_e]) * cr[d] + partner * sr[d]);
        }
        else
            out[base_e] = in[base_e];
    }
}

template<typename T>
void rope_forward_cuda(const int rows, const int seq, const int model_dim, const int head_dim, const int rotary_dim, const int offset, const T* in, T* out, const float* cos, const float* sin)
{
    if (rows == 0 || model_dim == 0) return;
    OPENNN_CUDA_LAUNCH((rope_apply_kernel<T><<<rows, threads_for_width(model_dim), 0, opennn::device::get_compute_stream()>>>(seq, model_dim, head_dim, rotary_dim, offset, in, out, cos, sin)));
}

template<typename T>
__global__ void qk_rope_cache_append_kernel(const int n_q_heads, const int n_kv_heads, const int head_dim,
                                            const float eps, const int* __restrict__ position,
                                            const T* __restrict__ qkv,
                                            const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                                            const float* __restrict__ cos_table, const float* __restrict__ sin_table,
                                            T* __restrict__ q_out, T* __restrict__ k_cache, T* __restrict__ v_cache)
{
    const int h      = blockIdx.x;
    const int pos    = *position;
    const int kv_dim = n_kv_heads * head_dim;
    const T* src     = qkv + size_t(h) * head_dim;

    if (h >= n_q_heads + n_kv_heads)
    {
        T* dst = v_cache + size_t(pos) * kv_dim + size_t(h - n_q_heads - n_kv_heads) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = src[d];
        return;
    }

    const bool is_q = h < n_q_heads;
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    T* dst = is_q ? q_out + size_t(h) * head_dim
                  : k_cache + size_t(pos) * kv_dim + size_t(h - n_q_heads) * head_dim;

    extern __shared__ float vals[];

    float local_sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    {
        const float x = static_cast<float>(src[d]);
        local_sum_sq += x * x;
    }

    __shared__ float s_inv_rms;
    if (block_reduce_sum(local_sum_sq))
        s_inv_rms = rsqrtf(local_sum_sq / static_cast<float>(head_dim) + eps);
    __syncthreads();

    const float inv = s_inv_rms;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        vals[d] = static_cast<float>(src[d]) * inv * (norm_w ? norm_w[d] : 1.0f);
    __syncthreads();

    const int half   = head_dim >> 1;
    const float* cr  = cos_table + size_t(pos) * head_dim;
    const float* sr  = sin_table + size_t(pos) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    {
        const float partner = d < half ? -vals[d + half] : vals[d - half];
        dst[d] = static_cast<T>(vals[d] * cr[d] + partner * sr[d]);
    }
}

template<typename T>
void qk_rope_cache_append_cuda(const int n_q_heads, const int n_kv_heads, const int head_dim,
                               const float eps, const int* position,
                               const T* qkv, const float* q_norm_w, const float* k_norm_w,
                               const float* cos_table, const float* sin_table,
                               T* q_out, T* k_cache, T* v_cache)
{
    const int blocks = n_q_heads + 2 * n_kv_heads;
    const int threads = threads_for_width(head_dim);
    const int smem = head_dim * int(sizeof(float));
    OPENNN_CUDA_LAUNCH((qk_rope_cache_append_kernel<T><<<blocks, threads, smem, opennn::device::get_compute_stream()>>>(
        n_q_heads, n_kv_heads, head_dim, eps, position, qkv, q_norm_w, k_norm_w,
        cos_table, sin_table, q_out, k_cache, v_cache)));
}

template<typename T>
__global__ void grouped_attention_kernel(const int total_queries, const int query_seq, const int key_seq,
                                          const int n_query_heads, const int n_kv_heads, const int head_dim,
                                          const int group, const float scale, const int qoffset, const int causal,
                                          const T* __restrict__ Q, const T* __restrict__ K,
                                          const T* __restrict__ V, T* __restrict__ O)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_queries) return;

    const int i   = idx % query_seq;
    const int hq  = (idx / query_seq) % n_query_heads;
    const int b   = idx / (query_seq * n_query_heads);
    const int hkv = hq / group;
    const int valid = causal ? min(qoffset + i + 1, key_seq) : key_seq;

    const T* q_vec = Q + ((size_t(b) * query_seq + i) * n_query_heads + hq) * head_dim;
    T*       o_vec = O + ((size_t(b) * query_seq + i) * n_query_heads + hq) * head_dim;

    float acc[256];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;
    float m = -1e30f, l = 0.0f;

    for (int j = 0; j < valid; ++j) {
        const T* k_vec = K + ((size_t(b) * key_seq + j) * n_kv_heads + hkv) * head_dim;
        float s = 0.0f;
        for (int d = 0; d < head_dim; ++d) s += static_cast<float>(q_vec[d]) * static_cast<float>(k_vec[d]);
        s *= scale;

        const float m_new = fmaxf(m, s);
        const float corr  = __expf(m - m_new);
        const float p     = __expf(s - m_new);
        l = l * corr + p;

        const T* v_vec = V + ((size_t(b) * key_seq + j) * n_kv_heads + hkv) * head_dim;
        for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * corr + p * static_cast<float>(v_vec[d]);
        m = m_new;
    }

    const float inv_l = 1.0f / l;
    for (int d = 0; d < head_dim; ++d) o_vec[d] = static_cast<T>(acc[d] * inv_l);
}

template<typename T>
__global__ void grouped_attention_softmax_kernel(const int rows, const int query_seq, const int key_seq,
                                                 const int qoffset, const int causal,
                                                 const float* __restrict__ scores, T* __restrict__ probs)
{
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + (int(threadIdx.x) >> 5);
    if (row >= rows) return;

    const int lane = threadIdx.x & 31;
    const int i = row % query_seq;
    const int valid = causal ? min(qoffset + i + 1, key_seq) : key_seq;

    const float* s_row = scores + size_t(row) * key_seq;
    T* p_row = probs + size_t(row) * key_seq;

    float m = -1e30f;
    for (int j = lane; j < valid; j += 32) m = fmaxf(m, s_row[j]);
    m = warp_reduce_max(m);

    float l = 0.0f;
    for (int j = lane; j < valid; j += 32) l += __expf(s_row[j] - m);
    l = warp_reduce_sum(l);

    const float inv_l = 1.0f / l;
    for (int j = lane; j < key_seq; j += 32)
        p_row[j] = static_cast<T>(j < valid ? __expf(s_row[j] - m) * inv_l : 0.0f);
}

template<typename T>
void grouped_attention_softmax_cuda(const int rows, const int query_seq, const int key_seq,
                                    const int query_position_offset, const bool causal,
                                    const float* scores, T* probs)
{
    if (rows <= 0 || key_seq <= 0) return;

    constexpr int threads = 128;
    const int blocks = (rows + (threads / 32) - 1) / (threads / 32);
    OPENNN_CUDA_LAUNCH((grouped_attention_softmax_kernel<T><<<blocks, threads, 0, opennn::device::get_compute_stream()>>>(
        rows, query_seq, key_seq, query_position_offset, causal ? 1 : 0, scores, probs)));
}

template<typename T, int N>
__device__ __forceinline__ void load_head_fragment(const T* __restrict__ p, float* out)
{
    if constexpr (std::is_same_v<T, __nv_bfloat16> && N % 2 == 0)
    {
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(p);
        #pragma unroll
        for (int i = 0; i < N / 2; ++i)
        {
            const float2 f = __bfloat1622float2(p2[i]);
            out[2 * i] = f.x; out[2 * i + 1] = f.y;
        }
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < N; ++i) out[i] = static_cast<float>(p[i]);
    }
}

template<typename T, int HEAD_DIM, int GROUP>
__global__ void grouped_attention_decode_kernel(const int n_kv_heads, const float scale,
                                                const int* __restrict__ position_device, const int kv_length_host,
                                                const T* __restrict__ Q, const T* __restrict__ K,
                                                const T* __restrict__ V, float* __restrict__ partials)
{
    constexpr int FRAG = HEAD_DIM / 32;

    const int hkv      = blockIdx.x;
    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int warps    = blockDim.x >> 5;
    const int split    = blockIdx.y * warps + warp;
    const int n_splits = gridDim.y * warps;
    const int valid    = position_device ? *position_device + 1 : kv_length_host;

    float q[GROUP][FRAG];
    #pragma unroll
    for (int g = 0; g < GROUP; ++g)
        load_head_fragment<T, FRAG>(Q + (size_t(hkv) * GROUP + g) * HEAD_DIM + lane * FRAG, q[g]);

    float m[GROUP], l[GROUP], acc[GROUP][FRAG];
    #pragma unroll
    for (int g = 0; g < GROUP; ++g)
    {
        m[g] = -1e30f; l[g] = 0.0f;
        #pragma unroll
        for (int f = 0; f < FRAG; ++f) acc[g][f] = 0.0f;
    }

    for (int j = split; j < valid; j += n_splits)
    {
        const size_t row = (size_t(j) * n_kv_heads + hkv) * HEAD_DIM + size_t(lane) * FRAG;

        float k_frag[FRAG];
        load_head_fragment<T, FRAG>(K + row, k_frag);

        float s[GROUP];
        #pragma unroll
        for (int g = 0; g < GROUP; ++g)
        {
            float dot = 0.0f;
            #pragma unroll
            for (int f = 0; f < FRAG; ++f) dot += q[g][f] * k_frag[f];
            s[g] = warp_reduce_sum(dot) * scale;
        }

        float v_frag[FRAG];
        load_head_fragment<T, FRAG>(V + row, v_frag);

        #pragma unroll
        for (int g = 0; g < GROUP; ++g)
        {
            const float m_new = fmaxf(m[g], s[g]);
            const float corr  = __expf(m[g] - m_new);
            const float p     = __expf(s[g] - m_new);
            l[g] = l[g] * corr + p;
            m[g] = m_new;
            #pragma unroll
            for (int f = 0; f < FRAG; ++f) acc[g][f] = acc[g][f] * corr + p * v_frag[f];
        }
    }

    #pragma unroll
    for (int g = 0; g < GROUP; ++g)
    {
        float* slot = partials + ((size_t(hkv) * n_splits + split) * GROUP + g) * (HEAD_DIM + 2);
        #pragma unroll
        for (int f = 0; f < FRAG; ++f) slot[lane * FRAG + f] = acc[g][f];
        if (lane == 0) { slot[HEAD_DIM] = m[g]; slot[HEAD_DIM + 1] = l[g]; }
    }
}

template<typename T>
__global__ void grouped_attention_decode_combine_kernel(const int group, const int head_dim, const int n_splits,
                                                        const float* __restrict__ partials, T* __restrict__ O)
{
    const int hq  = blockIdx.x;
    const int hkv = hq / group;
    const int g   = hq % group;
    const int d   = threadIdx.x;

    extern __shared__ float sm[];
    float* sm_m = sm;
    float* sm_l = sm + n_splits;

    const float* base = partials + (size_t(hkv) * n_splits * group + g) * (head_dim + 2);
    const size_t stride = size_t(group) * (head_dim + 2);

    for (int s = threadIdx.x; s < n_splits; s += blockDim.x)
    {
        sm_m[s] = base[s * stride + head_dim];
        sm_l[s] = base[s * stride + head_dim + 1];
    }
    __syncthreads();

    float M = -1e30f;
    for (int s = 0; s < n_splits; ++s) if (sm_l[s] > 0.0f) M = fmaxf(M, sm_m[s]);

    float L = 0.0f, out = 0.0f;
    for (int s = 0; s < n_splits; ++s)
    {
        if (sm_l[s] <= 0.0f) continue;
        const float e = __expf(sm_m[s] - M);
        L += sm_l[s] * e;
        out += e * base[s * stride + d];
    }

    O[size_t(hq) * head_dim + d] = static_cast<T>(out / L);
}

template<typename T>
void grouped_attention_cuda(const int batch, const int query_seq, const int key_seq,
                            const int n_query_heads, const int n_kv_heads, const int head_dim,
                            const float scale, const int query_position_offset, const bool causal,
                            const int* position_device, float* decode_partials,
                            const T* Q, const T* K, const T* V, T* O)
{
    const int total = batch * n_query_heads * query_seq;
    if (total == 0) return;
    const int group = n_query_heads / n_kv_heads;
    cudaStream_t stream = opennn::device::get_compute_stream();

    if (decode_partials)
    {
        constexpr int warps = 8;
        const dim3 grid(n_kv_heads, GROUPED_ATTENTION_DECODE_SPLITS / warps);
        const int valid = std::min(query_position_offset + 1, key_seq);

        #define OPENNN_DECODE_ATTENTION_CASE(HD, G) \
            else if (head_dim == HD && group == G) \
                OPENNN_CUDA_LAUNCH((grouped_attention_decode_kernel<T, HD, G><<<grid, warps * 32, 0, stream>>>( \
                    n_kv_heads, scale, position_device, valid, Q, K, V, decode_partials)));

        if (false) {}
        OPENNN_DECODE_ATTENTION_CASE(64, 1)  OPENNN_DECODE_ATTENTION_CASE(64, 2)
        OPENNN_DECODE_ATTENTION_CASE(64, 4)  OPENNN_DECODE_ATTENTION_CASE(64, 8)
        OPENNN_DECODE_ATTENTION_CASE(128, 1) OPENNN_DECODE_ATTENTION_CASE(128, 2)
        OPENNN_DECODE_ATTENTION_CASE(128, 4) OPENNN_DECODE_ATTENTION_CASE(128, 8)
        OPENNN_DECODE_ATTENTION_CASE(256, 1) OPENNN_DECODE_ATTENTION_CASE(256, 2)
        OPENNN_DECODE_ATTENTION_CASE(256, 4)
        else throw std::runtime_error("grouped_attention_cuda: decode kernel ladder does not cover a supported (head_dim, group).");
        #undef OPENNN_DECODE_ATTENTION_CASE

        const int smem = 2 * GROUPED_ATTENTION_DECODE_SPLITS * int(sizeof(float));
        OPENNN_CUDA_LAUNCH((grouped_attention_decode_combine_kernel<T><<<n_query_heads, head_dim, smem, stream>>>(
            group, head_dim, GROUPED_ATTENTION_DECODE_SPLITS, decode_partials, O)));
        return;
    }

    checked_host_condition(head_dim > 256, "grouped_attention_cuda: head_dim above 256 is not supported.");
    const int block = 128;
    const int grid = ceil_div(total, block);
    OPENNN_CUDA_LAUNCH((grouped_attention_kernel<T><<<grid, block, 0, stream>>>(
        total, query_seq, key_seq, n_query_heads, n_kv_heads, head_dim, group, scale,
        query_position_offset, causal ? 1 : 0, Q, K, V, O)));
}

#define INSTANTIATE(T) \
    template void rope_forward_cuda<T>(const int, const int, const int, const int, const int, const int, const T*, T*, const float*, const float*); \
    template void qk_rope_cache_append_cuda<T>(const int, const int, const int, const float, const int*, const T*, const float*, const float*, const float*, const float*, T*, T*, T*); \
    template void grouped_attention_cuda<T>(const int, const int, const int, const int, const int, const int, const float, const int, const bool, const int*, float*, const T*, const T*, const T*, T*); \
    template void grouped_attention_softmax_cuda<T>(const int, const int, const int, const int, const bool, const float*, T*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
