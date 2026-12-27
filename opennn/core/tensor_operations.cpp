// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/tensor_operations.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/cutlass_linear.cuh"
#include "opennn/core/cuda/cutlass_narrow_gemm.cuh"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/cuda/kernel_activation.cuh"
#include "opennn/core/cuda/kernel_normalization.cuh"
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_quantization.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/core/cuda/kernel_small_k_linear.cuh"

#include <atomic>
#include <omp.h>

#ifdef EIGEN_USE_MKL_ALL
#include <mkl_cblas.h>
#include <mkl_service.h>
#include <mkl_vml.h>
#endif

namespace opennn
{

template<bool FuseRelu>
static void add_bias_span(float* const __restrict y, const float* const __restrict b,
                          Index first, Index last, Index columns)
{
    for (Index i = first; i < last; ++i)
    {
        float* const row = y + i * columns;

        for (Index j = 0; j < columns; ++j)
        {
            const float value = row[j] + b[j];
            if constexpr (FuseRelu) row[j] = value > 0.0f ? value : 0.0f;
            else                    row[j] = value;
        }
    }
}

// Rows [first, last) of y plus the bias b, through a ReLU when relu is set.
static void add_bias_rows(float* y, const float* b, Index first, Index last, Index columns, bool relu)
{
    if (relu) add_bias_span<true>(y, b, first, last, columns);
    else      add_bias_span<false>(y, b, first, last, columns);
}

static Index gemm_block_rows(Index rows, Index threads)
{
    // What matters is the block *count*, not the block height. Sweeping both
    // across batch 1024 to 8192, the optimum sits at two blocks per thread
    // every time -- 32 rows at batch 1024, 64 at 2048, 128 at 4096. Fixing the
    // height instead costs 42% at batch 1024 and 36% at 2048, which is what
    // tuning the constant against a single batch size buys you.
    //
    // Powers of two on purpose. Batch sizes are powers of two, so these divide
    // the batch evenly, and a ragged final block costs far more than the
    // imbalance it saves: 192 rows on a 4096-row batch loses 20% against 128.
    const Index wanted = max<Index>(8, rows / max<Index>(1, threads * 2));

    Index height = 8;

    while (height * 2 <= wanted) height *= 2;

    return max<Index>(8, min(height, rows));
}

#ifdef EIGEN_USE_MKL_ALL

// Eigen unless the application asked for MKL. A plain build has no MKL paths
// to reach, and a build that does have them still waits to be told.
static bool mkl_dispatch_enabled()
{
    return Configuration::instance().get_blas() == Blas::Mkl;
}

static bool try_activation_forward(TensorView& output, ActivationFunction function)
{
    if (!mkl_dispatch_enabled()) return false;

    if (function != ActivationFunction::Tanh || !output.is_fp32()) return false;

    float* values = output.as<float>();
    const int size = to_int(output.size());

    vsTanh(size, values, values);

    return true;
}

// Products of fewer flops, or with fewer outputs, run on the calling thread.
constexpr double gemm_min_flops = 64.0 * 1024.0 * 1024.0;
constexpr Index gemm_min_output = Index(256) * 1024;

// The row blocks of a GEMM go to libgomp's threads, not to Eigen's pool. The
// process has both -- Eigen's, for tensor expressions, and libgomp's, for
// `#pragma omp`, MKL's threaded calls and oneDNN -- and they share the cores,
// and libgomp's workers spin at a barrier after every region (300,000
// iterations by default, several milliseconds). With the GEMM on Eigen's pool
// the last dense layer's MKL `sgemv`, the one OpenMP region in a dense
// inference batch, woke fifteen workers that then spun through the next
// batch's GEMM on the same logical CPUs: 62% of the process's samples were
// `do_spin`, and the cell read 117k samples/s against 222k with the spin
// disabled. On libgomp's pool the spinners and the workers are the same
// threads, so the GEMM reads 221k spinning and 217k not spinning, and training
// 70.0k against 69.2k -- while the Eigen pool would have read 55.9k spinning.
//
// Measured against it and dropped: MKL threading the whole product itself,
// 25-30% slower at batch 1024 (one thread per core WSL2 shows it, waiting on
// the slowest slice); Eigen's contraction with the bias in its output kernel,
// 116.6k samples/s against 220.7k; and packing the weights once per call for
// `cblas_sgemm_compute`, 4.9% slower at 64 rows than letting each block call
// `sgemm_rows` on them unpacked.
//
// Runs `body` on `workers` threads of a full-size team. Asking for a smaller
// team (`num_threads(workers)`) would make libgomp shrink its pool to that size
// and grow it back with `pthread_create` at the next full region -- see
// Backend::set_threads_number. The threads left over go straight to the
// barrier.
template<typename Body>
static void parallel_workers(Index workers, Body&& body)
{
    #pragma omp parallel
    {
        if (Index(omp_get_thread_num()) < workers) body();
    }
}

// `count` items shared out among `workers` threads, each taking the next until
// none is left, on single-threaded MKL: more than one MKL thread per worker
// measured slower.
template<typename Work>
static void share_items(Index workers, Index count, const Work& work)
{
    atomic<Index> next{0};

    parallel_workers(workers, [&]
    {
        mkl_set_num_threads_local(1);

        for (Index item = next++; item < count; item = next++)
            work(item);
    });

    mkl_set_num_threads_local(0);
}

static void sgemm_rows(int m, int n, int k, const float* a, const float* b, float* c)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, 1.0f, a, k, b, n, 0.0f, c, n);
}

template<typename Work>
static bool blocked_rows(Index rows, double work_flops, Work&& work)
{
    const Index threads = get_threads_number();
    const Index block_rows = gemm_block_rows(rows, threads);
    const Index blocks = (rows + block_rows - 1) / block_rows;

    const Index workers = max<Index>(1, min<Index>(threads, blocks / 2));

    if (workers < 2 || omp_in_parallel() || work_flops < gemm_min_flops) return false;

    share_items(workers, blocks, [&](Index block)
    {
        const Index first = block * block_rows;

        work(first, min<Index>(block_rows, rows - first));
    });

    return true;
}

static bool backward_input_delta(int rows, int in_features, int out_features,
                                 const float* delta, const float* weights, float* input_delta,
                                 float beta)
{
    PROFILE_SCOPE_HOST("cpu:bwd_input_delta");

    const auto slice = [&](Index first, Index count)
    {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    to_int(count), in_features, out_features, 1.0f,
                    delta + first * Index(out_features), out_features,
                    weights, out_features,
                    beta, input_delta + first * Index(in_features), in_features);
    };

    const double flops = double(rows) * double(in_features) * double(out_features);

    if (blocked_rows(Index(rows), flops, slice)) return true;

    slice(0, Index(rows));

    return true;
}

static bool backward_weight_gradient(int rows, int in_features, int out_features,
                                     const float* input, const float* delta, float* weight_gradient)
{
    PROFILE_SCOPE_HOST("cpu:bwd_weight_gradient");

    const auto tile = [&](Index m_first, Index m_count, Index n_first, Index n_count)
    {
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    to_int(m_count), to_int(n_count), rows, 1.0f,
                    input + m_first, in_features,
                    delta + n_first, out_features,
                    0.0f, weight_gradient + m_first * Index(out_features) + n_first, out_features);
    };

    const double flops = double(rows) * double(in_features) * double(out_features);
    const Index workers = max<Index>(1, get_threads_number());

    // The batch is this product's reduction axis, so unlike the forward GEMM
    // it cannot be the axis we split. Splitting only `in_features` -- what this
    // did before -- hands every block the whole delta as B, so the work grows
    // with the block count instead of dividing by it. Splitting both output
    // axes keeps the tile count while shrinking what each tile reads: for a
    // 1024x1024 gradient over a 4096-row batch, an 8x4 grid touches 201 MiB
    // where 32x1 touched 554 MiB.
    constexpr Index smallest_tile = 32;
    const Index tiles_wanted = max<Index>(1, workers * 2);

    Index m_blocks = 1;
    Index n_blocks = 1;

    while (m_blocks * n_blocks < tiles_wanted)
    {
        const bool m_has_room = Index(in_features) / (m_blocks * 2) >= smallest_tile;
        const bool n_has_room = Index(out_features) / (n_blocks * 2) >= smallest_tile;

        if (m_has_room && (m_blocks <= n_blocks || !n_has_room)) m_blocks *= 2;
        else if (n_has_room)                                     n_blocks *= 2;
        else break;
    }

    const Index tiles = m_blocks * n_blocks;

    if (omp_in_parallel() || tiles < 2 || flops < gemm_min_flops)
    {
        tile(0, Index(in_features), 0, Index(out_features));

        return true;
    }

    const Index m_block = (Index(in_features) + m_blocks - 1) / m_blocks;
    const Index n_block = (Index(out_features) + n_blocks - 1) / n_blocks;

    share_items(min<Index>(workers, tiles), tiles, [&](Index index)
    {
        const Index m_first = (index / n_blocks) * m_block;
        const Index n_first = (index % n_blocks) * n_block;

        if (m_first >= Index(in_features) || n_first >= Index(out_features)) return;

        tile(m_first, min<Index>(m_block, Index(in_features) - m_first),
             n_first, min<Index>(n_block, Index(out_features) - n_first));
    });

    return true;
}

// a * b plus the bias, through a ReLU with fuse_relu. try_linear_forward hands
// over only products with a bias. Each worker takes a share of the rows still
// left as it frees up -- a guided schedule -- rather than blocks of fixed size.
static void blocked_linear_forward(int m, int n, int k, const float* a, const float* b, float* c,
                                   const float* bias, bool fuse_relu)
{
    const Index threads = get_threads_number();
    const Index block_rows = gemm_block_rows(Index(m), threads);
    const Index blocks = (Index(m) + block_rows - 1) / block_rows;

    const Index workers = max<Index>(1, min<Index>(threads, blocks / 2));

    const auto run_rows = [&](Index first, Index rows)
    {
        sgemm_rows(to_int(rows), n, k, a + first * Index(k), b, c + first * Index(n));
        add_bias_rows(c, bias, first, first + rows, n, fuse_relu);
    };

    if (workers < 2 || omp_in_parallel() || Index(m) * Index(n) < gemm_min_output)
        return run_rows(0, Index(m));

    atomic<Index> next_row{0};

    parallel_workers(workers, [&]
    {
        mkl_set_num_threads_local(1);

        for (;;)
        {
            Index first = next_row.load(memory_order_relaxed);
            Index rows = 0;

            do
            {
                if (first >= Index(m)) return;
                rows = max<Index>(8, (Index(m) - first) / (2 * workers));
                rows = min<Index>(rows, Index(m) - first);
            }
            while (!next_row.compare_exchange_weak(first, first + rows));

            run_rows(first, rows);
        }
    });

    mkl_set_num_threads_local(0);
}

static bool try_linear_forward(const TensorView& input, const TensorView& weights,
                               const TensorView& bias, TensorView& output, bool fuse_relu)
{
    if (!mkl_dispatch_enabled() || input.empty() || bias.empty()) return false;

    const int m = to_int(input.flat_rows());
    const int n = to_int(output.flat_columns());
    const int k = to_int(input.flat_columns());

    PROFILE_SCOPE_HOST(n >= 1024 && k >= 1024 ? "cpu:sgemm_wide"
                     : k < 64 ? "cpu:sgemm_thin_k" : "cpu:sgemm_thin_n");

    blocked_linear_forward(m, n, k, input.as<float>(), weights.as<float>(),
                           output.as<float>(), bias.as<float>(), fuse_relu);

    return true;
}

static bool try_linear_backward(const TensorView& output_delta, const TensorView& input,
                                const TensorView& weights, const TensorView& weight_gradient,
                                TensorView& input_delta, bool accumulate, const TensorView* addend)
{
    if (!mkl_dispatch_enabled() || addend || input.empty()) return false;

    const int rows = to_int(input.flat_rows());
    const int in_features = to_int(input.flat_columns());
    const int out_features = to_int(output_delta.flat_columns());

    const float* delta = output_delta.as<float>();

    backward_weight_gradient(rows, in_features, out_features,
                             input.as<float>(), delta, weight_gradient.as<float>());

    if (!input_delta.empty())
        backward_input_delta(rows, in_features, out_features,
                             delta, weights.as<float>(), input_delta.as<float>(),
                             accumulate ? 1.0f : 0.0f);

    return true;
}

#else

static bool try_activation_forward(TensorView&, ActivationFunction)  { return false; }
static bool try_linear_forward(const TensorView&, const TensorView&,
                               const TensorView&, TensorView&, bool) { return false; }
static bool try_linear_backward(const TensorView&, const TensorView&, const TensorView&,
                                const TensorView&, TensorView&, bool, const TensorView*) { return false; }

#endif

bool blas_mkl_available()
{
#ifdef EIGEN_USE_MKL_ALL
    return true;
#else
    return false;
#endif
}

const EnumMap<ActivationFunction>& activation_function_map()
{
    static const EnumMap<ActivationFunction> map{
        {ActivationFunction::Identity,  "Identity"},
        {ActivationFunction::Sigmoid,   "Sigmoid"},
        {ActivationFunction::Tanh,      "Tanh"},
        {ActivationFunction::ReLU,      "ReLU"},
        {ActivationFunction::Softmax,   "Softmax"},
        {ActivationFunction::LeakyReLU, "LeakyReLU"},
        {ActivationFunction::GELU,      "GELU"},
        {ActivationFunction::GELUTanh,  "GELUTanh"},
        {ActivationFunction::SiLU,      "SiLU"},
        {ActivationFunction::SiLU,      "Swish"},

        {ActivationFunction::Identity,  "Linear"},
        {ActivationFunction::Sigmoid,   "Logistic"},
        {ActivationFunction::Tanh,      "HyperbolicTangent"},
        {ActivationFunction::ReLU,      "RectifiedLinear"}
    };
    return map;
}

bool activation_needs_input(ActivationFunction function)
{
    return is_one_of(function, ActivationFunction::GELU,
                     ActivationFunction::GELUTanh, ActivationFunction::SiLU);
}

const string& activation_function_to_string(ActivationFunction function)
{
    return activation_function_map().to_string(function);
}

ActivationFunction activation_function_from_string(const string& name)
{
    return activation_function_map().from_string(name);
}

#define OPENNN_GPU_OPS(X) \
    X(copy_gpu, (const TensorView&, TensorView&)) \
    X(add_gpu, (const TensorView&, const TensorView&, TensorView&)) \
    X(multiply_gpu, (const TensorView&, bool, const TensorView&, bool, TensorView&, float, float)) \
    X(softmax_gpu, (TensorView&)) \
    X(softmax_backward_gpu, (const TensorView&, TensorView&, float)) \
    X(activation_forward_gpu, (TensorView&, ActivationFunction)) \
    X(activation_forward_into_gpu, (const TensorView&, TensorView&, ActivationFunction)) \
    X(activation_backward_gpu, (const TensorView&, TensorView&, ActivationFunction)) \
    X(linear_forward_gpu, (const TensorView&, const TensorView&, const TensorView&, TensorView&, LinearEpilogue, TensorView*, const TensorView&, ActivationFunction)) \
    X(linear_forward_transposed_gpu, (const TensorView&, const TensorView&, const TensorView&, TensorView&, LinearEpilogue)) \
    X(linear_backward_gpu, (const TensorView&, const TensorView&, const TensorView&, const TensorView&, const TensorView&, TensorView&, bool, const LinearBackwardOptions&))

#define OPENNN_DECLARE_GPU_OP(name, sig) static void name sig;
OPENNN_GPU_OPS(OPENNN_DECLARE_GPU_OP)
#undef OPENNN_DECLARE_GPU_OP

static void require_tensor(const TensorView& tensor, string_view operation, string_view role)
{
    const Shape& shape = tensor.get_shape();
    throw_if(shape.empty(), "{}: {} must have a shape.", operation, role);
    throw_if(any_of(shape.begin(), shape.end(), [](Index dim) { return dim < 0; }),
             "{}: {} has a negative dimension.", operation, role);
    throw_if(tensor.get_device() == Device::Auto, "{}: {} has unresolved device metadata.", operation, role);
    throw_if(tensor.get_type() == Type::Auto, "{}: {} has unresolved dtype metadata.", operation, role);
    throw_if(tensor.size() > 0 && !tensor.get_data(), "{}: {} has no storage.", operation, role);
}

static void require_same_device(const TensorView& reference, const TensorView& tensor,
                                string_view operation)
{
    throw_if(reference.get_device() != tensor.get_device(),
             "{}: all tensors must be on the same device.", operation);
}

static void require_same_type(const TensorView& reference, const TensorView& tensor,
                              string_view operation)
{
    throw_if(reference.get_type() != tensor.get_type(),
             "{}: tensor dtypes are incompatible.", operation);
}

static void require_same_shape(const TensorView& reference, const TensorView& tensor,
                               string_view operation)
{
    throw_if(reference.get_shape() != tensor.get_shape(),
             "{}: tensor shapes are incompatible.", operation);
}

// The same shape, device and dtype as the reference.
static void require_like(const TensorView& reference, const TensorView& tensor, string_view operation)
{
    require_same_shape(reference, tensor, operation);
    require_same_device(reference, tensor, operation);
    require_same_type(reference, tensor, operation);
}

static void require_optional_tensor(const TensorView& reference, const TensorView& tensor,
                                    string_view operation, string_view role)
{
    if (tensor.empty()) return;
    require_tensor(tensor, operation, role);
    require_same_device(reference, tensor, operation);
}

static void require_fp32_or_bf16(const TensorView& tensor, string_view operation, string_view role)
{
    throw_if(!tensor.is_fp32() && !tensor.is_bf16(),
             "{}: {} must use FP32 or BF16 storage.", operation, role);
}

// The optional per-output-feature scale, which INT8 weights must have.
static void validate_weight_scale(const TensorView& input, const TensorView& weights, const TensorView& output,
                                  const TensorView& weight_scale, string_view operation)
{
    require_optional_tensor(input, weight_scale, operation, "weight scale");
    if (!weights.is_int8()) return;

    throw_if(!input.is_cuda() || !input.is_bf16() || !output.is_bf16(),
             "{}: INT8 weights require CUDA BF16 activations.", operation);
    throw_if(weight_scale.empty() || !weight_scale.is_fp32()
             || weight_scale.get_shape().get_rank() != 1
             || weight_scale.size() != output.get_shape().back(),
             "{}: INT8 weights require one FP32 scale per output feature.", operation);
}

static void require_cpu_fp32(const TensorView& tensor, string_view operation, string_view role)
{
    throw_if(tensor.get_device() != Device::CPU || !tensor.is_fp32(),
             "{}: CPU {} must use FP32 storage.", operation, role);
}

static Index matrix_count(const TensorView& tensor)
{
    const Shape& shape = tensor.get_shape();
    const size_t rank = shape.get_rank();
    return tensor.size() / (shape[rank - 2] * shape[rank - 1]);
}

static void require_matching_linear_prefix(const TensorView& input, const TensorView& output,
                                           string_view operation)
{
    const Shape& input_shape = input.get_shape();
    const Shape& output_shape = output.get_shape();

    throw_if(input_shape.get_rank() != output_shape.get_rank(),
             "{}: input and output ranks do not match.", operation);
    for (size_t i = 0; i + 1 < input_shape.get_rank(); ++i)
        throw_if(input_shape[i] != output_shape[i],
                 "{}: input and output leading dimensions do not match.", operation);
}

static void validate_linear_io(const TensorView& input, const TensorView& weights,
                               const TensorView& output, bool transposed_weights,
                               string_view operation)
{
    require_tensor(input, operation, "input");
    require_tensor(weights, operation, "weights");
    require_tensor(output, operation, "output");
    require_same_device(input, weights, operation);
    require_same_device(input, output, operation);

    const Shape& input_shape = input.get_shape();
    const Shape& weights_shape = weights.get_shape();
    const Shape& output_shape = output.get_shape();

    throw_if(input_shape.get_rank() < 1, "{}: input rank must be at least one.", operation);
    throw_if(weights_shape.get_rank() != 2, "{}: weights must be a matrix.", operation);
    throw_if(output_shape.get_rank() < 1, "{}: output rank must be at least one.", operation);

    const Index input_features  = input_shape.back();
    const Index weight_inputs   = transposed_weights ? weights_shape[1] : weights_shape[0];
    const Index output_features = transposed_weights ? weights_shape[0] : weights_shape[1];
    throw_if(input_features <= 0 || output_features <= 0,
             "{}: feature dimensions must be positive.", operation);
    throw_if(weight_inputs != input_features,
             "{}: input and weight feature dimensions do not match.", operation);
    throw_if(output_shape.back() != output_features,
             "{}: output feature dimension does not match the weights.", operation);
    require_matching_linear_prefix(input, output, operation);
}

static void validate_linear_types(const TensorView& input, const TensorView& weights,
                                  const TensorView& output, string_view operation)
{
    if (!input.is_cuda())
    {
        require_cpu_fp32(input, operation, "input");
        require_cpu_fp32(weights, operation, "weights");
        return require_cpu_fp32(output, operation, "output");
    }

    require_fp32_or_bf16(input, operation, "input");
    require_fp32_or_bf16(output, operation, "output");
    throw_if(!weights.is_int8() && weights.get_type() != output.get_type(),
             "{}: non-quantized weights and output must use the same dtype.", operation);
}

void copy(const TensorView& source, TensorView& destination)
{
    require_tensor(source, "copy", "source");
    require_tensor(destination, "copy", "destination");
    require_like(source, destination, "copy");

    if (source.is_cuda()) return copy_gpu(source, destination);
    memcpy(destination.get_data(), source.get_data(), source.byte_size());
}

void add(const TensorView& input_1,
         const TensorView& input_2,
         TensorView& output)
{
    require_tensor(input_1, "add", "first input");
    require_tensor(input_2, "add", "second input");
    require_tensor(output, "add", "output");
    require_like(input_1, input_2, "add");
    require_like(input_1, output, "add");
    if (input_1.is_cuda()) return add_gpu(input_1, input_2, output);

    require_cpu_fp32(input_1, "add", "input");
    output.as_vector().noalias() = input_1.as_vector() + input_2.as_vector();
}

static void multiply_cpu(const TensorView& input_a, bool transpose_a,
                  const TensorView& input_b, bool transpose_b,
                  TensorView& output,
                  float alpha, float beta)
{
    const Index batch_count = matrix_count(input_a);

    const bool parallel = output.size() >= 65536;

    #pragma omp parallel for schedule(static) if(parallel)
    for (Index batch_index = 0; batch_index < batch_count; ++batch_index)
    {
        const MatrixMap matrix_a = input_a.as_matrix(batch_index);
        const MatrixMap matrix_b = input_b.as_matrix(batch_index);
        MatrixMap matrix_output = output.as_matrix(batch_index);

        auto gemm_like = [&](auto A, auto B)
        {
            if (beta == 0.0f)
                matrix_output.noalias() = alpha * (A * B);
            else
                matrix_output.noalias() = alpha * (A * B) + beta * matrix_output;
        };

        if (!transpose_a && !transpose_b)       gemm_like(matrix_a,             matrix_b);
        else if (transpose_a && !transpose_b)   gemm_like(matrix_a.transpose(), matrix_b);
        else if (!transpose_a && transpose_b)   gemm_like(matrix_a,             matrix_b.transpose());
        else                                    gemm_like(matrix_a.transpose(), matrix_b.transpose());
    }
}

void multiply(const TensorView& input_a, Transpose transpose_a,
              const TensorView& input_b, Transpose transpose_b,
              TensorView& output, float alpha, float beta)
{
    constexpr string_view operation = "multiply";

    const bool ta = transpose_a == Transpose::Yes;
    const bool tb = transpose_b == Transpose::Yes;

    const auto validate_matrix = [&](const TensorView& tensor, string_view role, bool transpose = false)
    {
        require_tensor(tensor, operation, role);

        if (tensor.is_cuda()) require_fp32_or_bf16(tensor, operation, role);
        else                  require_cpu_fp32(tensor, operation, role);

        const Shape& shape = tensor.get_shape();

        throw_if(shape.get_rank() < 2, "multiply: all tensors must have rank two or greater.");

        const Index rows = shape[shape.get_rank() - 2];
        const Index cols = shape.back();

        throw_if(rows <= 0 || cols <= 0, "multiply: matrix dimensions must be positive.");

        return transpose ? pair{cols, rows} : pair{rows, cols};
    };

    const auto [m, k_a] = validate_matrix(input_a, "first input", ta);
    const auto [k_b, n] = validate_matrix(input_b, "second input", tb);
    const auto [rows, cols] = validate_matrix(output, "output");

    require_same_device(input_a, input_b, operation);
    require_same_device(input_a, output, operation);

    throw_if(k_a != k_b, "multiply: inner matrix dimensions do not match.");

    const Index rank = input_a.get_rank();

    if (input_a.is_cuda() && rank > 2 && input_b.get_rank() == 2)
    {
        throw_if(ta, "multiply: a flattened CUDA left operand cannot be transposed.");
        throw_if(cols != n || output.size() != input_a.flat_rows() * n,
                 "multiply: output shape does not match the flattened matrix product.");
    }
    else
    {
        throw_if(rank != input_b.get_rank() || rank != output.get_rank(),
                 "multiply: batched operands and output must have matching ranks.");

        for (Index i = 0; i < rank - 2; ++i)
            throw_if(input_a.get_shape()[i] != input_b.get_shape()[i]
                     || input_a.get_shape()[i] != output.get_shape()[i],
                     "multiply: batch dimensions do not match.");

        const Index batches = matrix_count(input_a);

        throw_if(batches != matrix_count(input_b) || batches != matrix_count(output),
                 "multiply: matrix batch counts do not match.");

        throw_if(rows != m || cols != n,
                 "multiply: output matrix dimensions do not match the product.");
    }

    if (input_a.is_cuda()) return multiply_gpu(input_a, ta, input_b, tb, output, alpha, beta);

    multiply_cpu(input_a, ta, input_b, tb, output, alpha, beta);
}


static void softmax_cpu(TensorView& output)
{
    MatrixMap output_matrix = output.as_flat_matrix();
    const Index rows = output_matrix.rows();

    const bool parallel = output_matrix.size() >= 65536;

    #pragma omp parallel for schedule(static) if(parallel)
    for (Index i = 0; i < rows; ++i)
    {
        const float max_val = output_matrix.row(i).maxCoeff();
        output_matrix.row(i).array() = (output_matrix.row(i).array() - max_val).exp();
        output_matrix.row(i) /= output_matrix.row(i).sum();
    }
}

void softmax(TensorView& output)
{
    if (output.empty()) return;

    require_tensor(output, "softmax", "output");
    throw_if(output.get_shape().back() <= 0, "softmax: the channel dimension must be positive.");
    require_fp32_or_bf16(output, "softmax", "output");
    if (output.is_cuda()) return softmax_gpu(output);

    require_cpu_fp32(output, "softmax", "output");
    softmax_cpu(output);
}

static void softmax_backward_cpu(const TensorView& outputs, TensorView& delta, float alpha)
{
    const MatrixMap output_matrix = outputs.as_flat_matrix();
    MatrixMap delta_matrix = delta.as_flat_matrix();
    const Index rows = delta_matrix.rows();

    const bool parallel = delta_matrix.size() >= 65536;

    #pragma omp parallel for schedule(static) if(parallel)
    for (Index i = 0; i < rows; ++i)
    {
        const float dot = output_matrix.row(i).dot(delta_matrix.row(i));
        delta_matrix.row(i).array() =
            alpha * output_matrix.row(i).array() * (delta_matrix.row(i).array() - dot);
    }
}

void softmax_backward(const TensorView& outputs, TensorView& delta, float alpha)
{
    if (delta.empty()) return;

    require_tensor(outputs, "softmax_backward", "outputs");
    require_tensor(delta, "softmax_backward", "delta");
    require_same_device(outputs, delta, "softmax_backward");
    throw_if(outputs.size() != delta.size()
             || outputs.get_shape().back() != delta.get_shape().back(),
             "softmax_backward: outputs and delta must have the same shape.");
    require_fp32_or_bf16(delta, "softmax_backward", "delta");
    if (delta.is_cuda()) return softmax_backward_gpu(outputs, delta, alpha);

    require_cpu_fp32(outputs, "softmax_backward", "outputs");
    require_cpu_fp32(delta, "softmax_backward", "delta");
    softmax_backward_cpu(outputs, delta, alpha);
}

template <typename Apply>
static void for_each_activation_chunk(Index size, Apply apply)
{
    constexpr Index chunk_size = 16384;
    constexpr Index parallel_threshold = 65536;

    if (size < parallel_threshold)
    {
        apply(Index(0), size);
        return;
    }

    const Index chunks = (size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for schedule(static)
    for (Index chunk = 0; chunk < chunks; ++chunk)
    {
        const Index begin = chunk * chunk_size;
        apply(begin, min(chunk_size, size - begin));
    }
}

static void activation_forward_cpu(TensorView& output, ActivationFunction function)
{
    if (try_activation_forward(output, function)) return;

    using enum ActivationFunction;

    if (function == Identity || function == Softmax) return;

    VectorMap flat = output.as_vector();
    float* const data = flat.data();

    for_each_activation_chunk(flat.size(), [data, function](Index begin, Index count)
    {
        auto a = Map<ArrayXf>(data + begin, count);

        switch (function)
        {
        case Identity:
        case Softmax:
            return;
        case Sigmoid:
            a = (1.0f + (-a).exp()).inverse();
            return;
        case Tanh:
            a = a.tanh();
            return;
        case ReLU:
            a = a.cwiseMax(0.0f);
            return;
        case LeakyReLU:
            a = (a >= 0.0f).select(a, a * LEAKY_RELU_SLOPE);
            return;
        case GELU:
            a = a.unaryExpr([](float x) { return gelu_value(x); });
            return;
        case GELUTanh:
            a = 0.5f * a * (1.0f + (SQRT_2_OVER_PI * (a + GELU_TANH_CUBIC * a * a * a)).tanh());
            return;
        case SiLU:
            a = a / (1.0f + (-a).exp());
            return;
        }
    });
}

static void activation_backward_cpu(const TensorView& outputs, TensorView& delta, ActivationFunction function)
{
    using enum ActivationFunction;

    if (function == Identity || function == Softmax) return;

    auto outputs_flat = outputs.as_vector();
    VectorMap delta_flat = delta.as_vector();

    const float* const outputs_data = outputs_flat.data();
    float* const delta_data = delta_flat.data();

    for_each_activation_chunk(delta_flat.size(), [outputs_data, delta_data, function](Index begin, Index count)
    {
        const auto y = Map<const ArrayXf>(outputs_data + begin, count);
        auto d = Map<ArrayXf>(delta_data + begin, count);

        switch (function)
        {
        case Identity:
        case Softmax:
            return;
        case Sigmoid:
            d *= y * (1.0f - y);
            return;
        case Tanh:
            d *= (1.0f - y.square());
            return;
        case ReLU:
            d = (y > 0.0f).select(d, 0.0f);
            return;
        case LeakyReLU:
            d = (y >= 0.0f).select(d, d * LEAKY_RELU_SLOPE);
            return;
        case GELU:
            d *= y.unaryExpr([](float x) { return gelu_derivative(x); });
            return;
        case GELUTanh:
            d *= y.unaryExpr([](float x) { return gelu_tanh_derivative(x); });
            return;
        case SiLU:
            d *= y.unaryExpr([](float x) { return silu_derivative(x); });
            return;
        }
    });
}

void activation_forward(TensorView& output, ActivationFunction function)
{
    if (function == ActivationFunction::Identity || output.empty()) return;
    if (function == ActivationFunction::Softmax) return softmax(output);

    require_tensor(output, "activation_forward", "output");
    require_fp32_or_bf16(output, "activation_forward", "output");
    if (output.is_cuda()) return activation_forward_gpu(output, function);

    require_cpu_fp32(output, "activation_forward", "output");
    activation_forward_cpu(output, function);
}

void activation_forward(const TensorView& input, TensorView& output, ActivationFunction function)
{
    const bool one_pass = input.get_data() != output.get_data() && output.is_cuda() && input.is_cuda()
        && input.get_type() == output.get_type() && input.size() == output.size()
        && !is_one_of(function, ActivationFunction::Identity, ActivationFunction::Softmax);

    if (!one_pass)
    {
        if (input.get_data() != output.get_data()) copy(input, output);
        return activation_forward(output, function);
    }

    require_fp32_or_bf16(output, "activation_forward", "output");
    activation_forward_into_gpu(input, output, function);
}

void activation_backward(const TensorView& outputs, TensorView& delta, ActivationFunction function)
{
    if (is_one_of(function, ActivationFunction::Identity, ActivationFunction::Softmax)
        || outputs.empty()) return;

    require_tensor(outputs, "activation_backward", "outputs");
    require_tensor(delta, "activation_backward", "delta");
    require_like(outputs, delta, "activation_backward");
    require_fp32_or_bf16(outputs, "activation_backward", "outputs");
    if (outputs.is_cuda()) return activation_backward_gpu(outputs, delta, function);

    require_cpu_fp32(outputs, "activation_backward", "outputs");
    activation_backward_cpu(outputs, delta, function);
}

static bool epilogue_applies_relu(LinearEpilogue epilogue)
{
    return epilogue == LinearEpilogue::Relu || epilogue == LinearEpilogue::ReluBias;
}

static bool epilogue_adds_bias(LinearEpilogue epilogue)
{
    return epilogue == LinearEpilogue::Bias || epilogue == LinearEpilogue::ReluBias;
}

static void linear_forward_cpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                        TensorView& output, LinearEpilogue epilogue)
{
    PROFILE_SCOPE_HOST("cpu:linear_fwd");

    const bool fuse_relu = epilogue_applies_relu(epilogue);

    if (try_linear_forward(input, weights, bias, output, fuse_relu)) return;

    auto output_matrix = output.as_flat_matrix();

    {
        PROFILE_SCOPE_HOST("cpu:eigen_gemm");
        output_matrix.noalias() = input.as_flat_matrix() * weights.as_matrix();
    }

    const bool has_bias = !bias.empty();

    if (!has_bias && !fuse_relu) return;

    PROFILE_SCOPE_HOST("cpu:eigen_epilogue");

    if (!has_bias)
    {
        output.as_vector().array() = output.as_vector().array().cwiseMax(0.0f);
        return;
    }

    add_bias_rows(output.as<float>(), bias.as<float>(), 0, output_matrix.rows(), output_matrix.cols(),
                  fuse_relu);
}


static void linear_backward_cpu(const TensorView& output_delta, const TensorView& input,
                                const TensorView& weights, const TensorView& weight_gradient,
                                const TensorView& bias_gradient, TensorView& input_delta,
                                bool accumulate, const TensorView* addend)
{
    const auto delta = output_delta.as_flat_matrix();

    if (!bias_gradient.empty())
    {
        PROFILE_SCOPE_HOST("cpu:bwd_bias");

        auto gradient = bias_gradient.as_vector();
        const Index rows = delta.rows();
        const Index block_rows = gemm_block_rows(rows, get_threads_number());
        const Index blocks = (rows + block_rows - 1) / block_rows;

        if (blocks < 2 || omp_in_parallel())
            gradient = delta.colwise().sum();
        else
        {
            MatrixR partials(blocks, delta.cols());

            #pragma omp parallel for schedule(static)
            for (Index b = 0; b < blocks; ++b)
            {
                const Index first = b * block_rows;
                const Index last = min(rows, first + block_rows);

                auto sum = partials.row(b);
                sum.setZero();

                for (Index i = first; i < last; ++i)
                    sum += delta.row(i);
            }

            gradient = partials.row(0).transpose();

            for (Index b = 1; b < blocks; ++b)
                gradient += partials.row(b).transpose();
        }
    }

    PROFILE_SCOPE_HOST("cpu:bwd_gemms");

    if (try_linear_backward(output_delta, input, weights, weight_gradient,
                            input_delta, accumulate, addend))
        return;

    weight_gradient.as_matrix().noalias() = input.as_flat_matrix().transpose() * delta;

    if (!input_delta.get_data() || input_delta.empty()) return;

    auto dx = input_delta.as_flat_matrix();
    const auto product = delta * weights.as_matrix().transpose();

    if (accumulate)  dx.noalias() += product;
    else if (addend) dx.noalias() = product + addend->as_flat_matrix();
    else             dx.noalias() = product;
}

bool linear_writes_free_relu_mask(Index inputs, Index outputs, Type type)
{
#ifdef OPENNN_HAS_CUDA
    return type == Type::BF16 && small_k_linear_covers(inputs, outputs);
#else
    (void)inputs; (void)outputs; (void)type;
    return false;
#endif
}

void linear_forward(const TensorView& input,
                    const TensorView& weights, const TensorView& bias,
                    TensorView& output, LinearEpilogue epilogue, TensorView* pre_activation,
                    const TensorView& weight_scale, ActivationFunction fused_activation)
{
    constexpr string_view operation = "linear_forward";
    validate_linear_io(input, weights, output, false, operation);
    validate_linear_types(input, weights, output, operation);

    require_optional_tensor(input, bias, operation, "bias");
    if (!bias.empty())
    {
        throw_if(bias.get_shape().get_rank() != 1 || bias.size() != output.get_shape().back(),
                 "linear_forward: bias shape does not match the output features.");
        throw_if(bias.get_type() != output.get_type() && !(output.is_bf16() && bias.is_fp32()),
                 "linear_forward: bias dtype is incompatible with the output.");
    }

    if (pre_activation)
    {
        require_tensor(*pre_activation, operation, "pre-activation output");
        require_same_device(input, *pre_activation, operation);
        if (epilogue == LinearEpilogue::GeluAuxBias)
            require_like(output, *pre_activation, operation);
        else if (epilogue == LinearEpilogue::ReluAuxBias)
        {
            const Index rows = output.size() / output.get_shape().back();
            throw_if(!pre_activation->is_int8() || pre_activation->get_shape().get_rank() != 2
                     || pre_activation->get_shape()[0] != rows
                     || pre_activation->get_shape()[1] * 8 != output.get_shape().back(),
                     "linear_forward: ReLU mask shape or dtype is incompatible with the output.");
        }
        else
            throw runtime_error("linear_forward: auxiliary output requires an auxiliary epilogue.");
    }

    validate_weight_scale(input, weights, output, weight_scale, operation);

    if (input.is_cuda())
        return linear_forward_gpu(input, weights, bias, output, epilogue, pre_activation, weight_scale,
                                  fused_activation);

    throw_if(epilogue == LinearEpilogue::GeluAuxBias,
             "linear_forward: the GELU_AUX_BIAS epilogue is CUDA-only.");

    linear_forward_cpu(input, weights, bias, output, epilogue);

    if (fused_activation != ActivationFunction::Identity)
        activation_forward(output, fused_activation);
}

// The element distance from each view to the next, when it is one positive
// distance for all of them; 0 otherwise.
static long long uniform_element_stride(span<const TensorView> views, Type type)
{
    const auto address = [&](size_t index) {
        return reinterpret_cast<intptr_t>(views[index].get_data());
    };
    const intptr_t distance = address(1) - address(0);
    const intptr_t element_bytes = intptr_t(type_bytes(type));
    if (distance <= 0 || distance % element_bytes != 0) return 0;

    for (size_t index = 2; index < views.size(); ++index)
        if (address(index) - address(index - 1) != distance) return 0;

    return (long long)(distance / element_bytes);
}

bool linear_forward_batched(const TensorView& input,
                            span<const TensorView> weights,
                            span<const TensorView> biases,
                            span<const TensorView> outputs)
{
    static const bool enabled = env_flag_enabled("OPENNN_BATCHED_LINEAR", true);
    const size_t count = weights.size();
    if (!enabled || !input.is_cuda() || count < 2
        || biases.size() != count || outputs.size() != count)
        return false;

    const Type type = input.get_type();
    if (type != Type::FP32 && type != Type::BF16) return false;

    const Index rows = input.flat_rows();
    const Index input_features = input.flat_columns();
    const Index output_features = weights[0].flat_columns();
    constexpr Index int_limit = numeric_limits<int>::max();
    if (rows <= 0 || rows > int_limit || input_features > int_limit || output_features > int_limit)
        return false;

    const auto serve = [&](span<const TensorView> views, Index elements) {
        return all_of(views.begin(), views.end(), [&](const TensorView& view) {
            return view.is_cuda() && view.get_type() == type && view.size() == elements
                && reinterpret_cast<uintptr_t>(view.get_data()) % 16 == 0;
        });
    };
    const bool matrices = all_of(weights.begin(), weights.end(), [&](const TensorView& view) {
        return view.get_rank() == 2 && view.get_shape()[0] == input_features;
    });
    if (!matrices || !serve(span<const TensorView>(&input, 1), rows * input_features)
        || !serve(weights, input_features * output_features) || !serve(biases, output_features)
        || !serve(outputs, rows * output_features))
        return false;

    const long long weight_stride = uniform_element_stride(weights, type);
    const long long bias_stride = uniform_element_stride(biases, type);
    const long long output_stride = uniform_element_stride(outputs, type);
    if (weight_stride == 0 || bias_stride == 0 || output_stride < rows * output_features)
        return false;

    PROFILE_SCOPE("op:linear_fwd_batched " + to_string(count) + "x" + to_string(output_features)
                  + "x" + to_string(input_features) + "x" + to_string(rows));
    return gemm_strided_batched_bias_cuda(int(output_features), int(rows), int(input_features),
                                          weights[0].get_data(), weight_stride,
                                          input.get_data(),
                                          outputs[0].get_data(), output_stride,
                                          biases[0].get_data(), bias_stride,
                                          input.cuda_dtype(), int(count));
}

#ifdef OPENNN_HAS_CUDA
// The operand in target_type: itself, or converted into a thread workspace. A bias
// converted for a GEMM uses its own workspace, so the input conversion stays live.
static const void* data_for_gemm_dtype(const TensorView& input, Type target_type,
                                       device::GraphWorkspaceKind bf16_kind = device::GraphWorkspaceKind::Bf16Input)
{
    if (input.get_type() == target_type) return input.get_data();

    if (input.is_fp32() && target_type == Type::BF16)
    {
        bfloat16* dst = ensure_workspace<bfloat16>(bf16_kind, input.size());
        cast_fp32_to_bf16(input.size(), input.as<float>(), dst);
        return dst;
    }

    if (input.is_bf16() && target_type == Type::FP32)
    {
        float* dst = ensure_bf16_to_fp32_workspace(input.size());
        cast_bf16_to_fp32(input.size(), input.as<bfloat16>(), dst);
        return dst;
    }

    throw runtime_error("data_for_gemm_dtype: unsupported type pair");
}

// Whether the operands have the shapes, types and placement the fused kernel reads.
static bool relu_head_operands_serve(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                     const TensorView& head_weights, const TensorView& head_bias,
                                     const TensorView& output)
{
    const Type type = input.get_type();
    const Index rows = input.flat_rows();
    const Index inputs = input.flat_columns();
    const Index hidden = weights.flat_columns();
    constexpr Index int_limit = numeric_limits<int>::max();
    if (rows <= 0 || rows > int_limit || inputs > int_limit || hidden > int_limit) return false;

    const auto typed = [&](const TensorView& view, Index elements) {
        return view.is_cuda() && view.get_type() == type && view.size() == elements;
    };
    // A bias may be missing, and in bf16 it may be kept in fp32 like the layers'.
    const auto bias_serves = [&](const TensorView& view, Index elements) {
        return view.empty() || (view.is_cuda() && view.size() == elements
                                && (view.get_type() == type || view.is_fp32()));
    };
    return weights.get_rank() == 2 && weights.get_shape()[0] == inputs
        && typed(weights, inputs * hidden) && typed(head_weights, hidden) && typed(output, rows)
        && bias_serves(bias, hidden) && bias_serves(head_bias, 1);
}

// Whether layers of this type are fused at all.
static bool relu_head_fuses(Type type)
{
    static const bool enabled = env_flag_enabled("OPENNN_RELU_HEAD_FUSION", true);
    return enabled && (type == Type::BF16 || (type == Type::FP32 && device::allow_tf32()));
}

// The partial sums: one float per row and 128 hidden units, the rows padded
// to the tallest tile.
static Index relu_head_partial_bytes(Index rows, Index hidden)
{
    return Index(cutlass_relu_head_partial_floats(int(rows), int(hidden))) * Index(sizeof(float));
}

static int relu_head_variants(const TensorView& input, const TensorView& weights, const TensorView& bias,
                              const TensorView& head_weights, const TensorView& head_bias,
                              const TensorView& scratch, const TensorView& output, bool weights_transposed)
{
    if (!input.is_cuda() || !relu_head_fuses(input.get_type())
        || !relu_head_operands_serve(input, weights, bias, head_weights, head_bias, output))
        return 0;

    const Index partial_bytes = relu_head_partial_bytes(input.flat_rows(), weights.flat_columns());
    if (!scratch.is_cuda() || scratch.size() * type_bytes(scratch.get_type()) < partial_bytes
        || reinterpret_cast<uintptr_t>(scratch.get_data()) % 16 != 0)
        return 0;

    return cutlass_relu_head_variant_count(input.is_bf16(), weights_transposed);
}
#endif

bool fp32_inference_weights_transposed()
{
#ifdef OPENNN_HAS_CUDA
    return device::cuda_compute_capability() >= 90 && device::allow_tf32();
#else
    return false;
#endif
}

bool relu_head_reads_transposed_weights(Type type)
{
#ifdef OPENNN_HAS_CUDA
    return relu_head_fuses(type) && cutlass_relu_head_variant_count(type == Type::BF16, true) > 0;
#else
    (void)type;
    return false;
#endif
}

string relu_head_choice_name(Index rows, Index inputs, Index hidden, Type type, bool weights_transposed)
{
    const bool bf16 = type == Type::BF16;
#ifdef OPENNN_HAS_CUDA
    const int variants = cutlass_relu_head_variant_count(bf16, weights_transposed);
#else
    const int variants = 0;
#endif
    // "device-timed": choices timed before device::time_on_device are not reused.
    return format("relu_head {}x{}x{} {}{} variants {} device-timed", rows, inputs, hidden,
                  bf16 ? "bf16" : "fp32", weights_transposed ? " transposed" : "", variants);
}

Index relu_head_remembered_scratch_bytes(Index rows, Index inputs, Index hidden, Type type,
                                         bool weights_transposed)
{
#ifdef OPENNN_HAS_CUDA
    // Without a fused kernel to run there are no partials to make room for.
    if (rows <= 0 || hidden <= 0 || !relu_head_fuses(type)
        || cutlass_relu_head_variant_count(type == Type::BF16, weights_transposed) == 0)
        return 0;

    const optional<int> verdict =
        device::remembered_choice(relu_head_choice_name(rows, inputs, hidden, type, weights_transposed));
    return verdict && *verdict >= 0 ? relu_head_partial_bytes(rows, hidden) : 0;
#else
    (void)rows; (void)inputs; (void)hidden; (void)type; (void)weights_transposed;
    return 0;
#endif
}

bool relu_head_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                       const TensorView& head_weights, const TensorView& head_bias,
                       ActivationFunction head_activation, TensorView& scratch, TensorView& output,
                       const function<void()>& run_in_turn, bool weights_transposed)
{
#ifdef OPENNN_HAS_CUDA
    const int variants = relu_head_variants(input, weights, bias, head_weights, head_bias, scratch, output,
                                            weights_transposed);
    if (variants == 0) return false;

    const int rows = to_int(input.flat_rows());
    const int inputs = to_int(input.flat_columns());
    const int hidden = to_int(weights.flat_columns());
    const bool bf16 = input.is_bf16();
    const void* hidden_bias = (bf16 && bias.is_fp32())
        ? data_for_gemm_dtype(bias, Type::BF16, device::GraphWorkspaceKind::Bf16Gradient)
        : bias.get_data();
    float* const partials = static_cast<float*>(scratch.get_data());

    const auto run_fused = [&](int variant)
    {
        PROFILE_SCOPE("op:relu_head_fwd " + to_string(hidden) + "x" + to_string(inputs) + "x" + to_string(rows));
        const ReluHeadPartials sums = cutlass_relu_head_forward(variant, bf16, weights_transposed, rows, inputs,
                                                                hidden, input.get_data(), weights.get_data(),
                                                                hidden_bias,
                                                                head_weights.get_data(), partials,
                                                                device::get_compute_stream());
        if (sums.tiles == 0) return false;

        output.dispatch([&]<typename T>() {
            relu_head_finish_cuda<T>(rows, sums.tiles, sums.row_stride, sums.tile_stride, partials,
                                     head_bias.get_data(), head_bias.is_fp32(), int(head_activation),
                                     output.as<T>());
        });
        return true;
    };

    // The fused kernel trades the hidden layer's store and reload for a slower
    // GEMM epilogue, so it must save a little more than the timing noise.
    // Whether it does outlives the process, so that a later plan can leave the
    // hidden layer only the room the partials need; with only that room the
    // fused variants are timed among themselves. The variant is timed afresh in
    // every process, so that one noisy timing does not outlive it.
    static thread_local vector<pair<tuple<int, int, int, bool, bool>, int>> choices;
    const int variant = device::kept_choice(choices, tuple{rows, inputs, hidden, bf16, weights_transposed},
                                            run_in_turn ? -1 : 0, [&]
    {
        if (!run_in_turn)
            return device::fastest_variant([&] { run_fused(0); }, run_fused, variants, numeric_limits<float>::max());

        constexpr float margin = 0.97f;
        const int verdict = device::fastest_variant(run_in_turn, run_fused, variants, margin);
        device::remember_choice(relu_head_choice_name(rows, inputs, hidden, input.get_type(), weights_transposed),
                                verdict);
        return verdict;
    });
    return variant >= 0 && run_fused(variant);
#else
    (void)input; (void)weights; (void)bias; (void)head_weights; (void)head_bias;
    (void)head_activation; (void)scratch; (void)output; (void)run_in_turn; (void)weights_transposed;
    return false;
#endif
}

void linear_backward(const TensorView& output_delta, const TensorView& input, const TensorView& weights,
                     const TensorView& weight_gradient, const TensorView& bias_gradient,
                     TensorView& input_delta, bool accumulate_input_delta,
                     const LinearBackwardOptions& options)
{
    constexpr string_view operation = "linear_backward";
    const TensorView* drelu_mask = options.drelu_mask;
    const TensorView* addend = options.addend && !options.addend->empty() ? options.addend : nullptr;
    bool* const fused_input_relu = options.fused_input_relu;
    const TensorView* input_bias_gradient =
        fused_input_relu && options.input_bias_gradient && !options.input_bias_gradient->empty()
            ? options.input_bias_gradient : nullptr;
    validate_linear_io(input, weights, output_delta, false, operation);
    require_fp32_or_bf16(output_delta, operation, "output delta");
    require_fp32_or_bf16(input, operation, "input");
    throw_if(weights.get_type() != output_delta.get_type(),
             "linear_backward: weights and output delta must use the same dtype.");
    throw_if(weights.is_int8(), "linear_backward: INT8 weights are inference-only.");

    require_tensor(weight_gradient, operation, "weight gradient");
    require_same_device(input, weight_gradient, operation);
    require_same_shape(weights, weight_gradient, operation);
    throw_if(!weight_gradient.is_fp32(), "linear_backward: weight gradient must use FP32 storage.");

    require_optional_tensor(input, bias_gradient, operation, "bias gradient");
    if (!bias_gradient.empty())
        throw_if(!bias_gradient.is_fp32() || bias_gradient.get_shape().get_rank() != 1
                 || bias_gradient.size() != output_delta.get_shape().back(),
                 "linear_backward: bias gradient must be an FP32 output-feature vector.");

    require_optional_tensor(input, input_delta, operation, "input delta");
    if (!input_delta.empty())
        require_like(input, input_delta, operation);

    if (!output_delta.is_cuda())
    {
        require_cpu_fp32(output_delta, operation, "output delta");
        require_cpu_fp32(input, operation, "input");
        require_cpu_fp32(weights, operation, "weights");
    }

    if (drelu_mask)
    {
        require_tensor(*drelu_mask, operation, "DReLU mask");
        require_same_device(output_delta, *drelu_mask, operation);
        const Index rows = input.size() / input.get_shape().back();
        throw_if(!drelu_mask->is_int8() || drelu_mask->get_shape().get_rank() != 2
                 || drelu_mask->get_shape()[0] != rows
                 || drelu_mask->get_shape()[1] * 8 != input.get_shape().back(),
                 "linear_backward: DReLU mask shape or dtype is incompatible with the input.");
    }

    throw_if(drelu_mask && (!output_delta.is_cuda() || accumulate_input_delta),
             "linear_backward: the DRELU fused input-delta path is CUDA, non-accumulating only.");

    if (addend)
    {
        require_tensor(*addend, operation, "input delta addend");
        require_like(input_delta, *addend, operation);
        throw_if(accumulate_input_delta || input_delta.empty(),
                 "linear_backward: the input delta addend needs a non-accumulating input delta.");
    }

    if (input_bias_gradient)
        throw_if(!input_bias_gradient->is_fp32()
                 || input_bias_gradient->size() != input.get_shape().back(),
                 "linear_backward: input bias gradient must be an FP32 input-feature vector.");

    if (output_delta.is_cuda())
        return linear_backward_gpu(output_delta, input, weights, weight_gradient, bias_gradient,
                                   input_delta, accumulate_input_delta,
                                   {drelu_mask, addend, fused_input_relu, input_bias_gradient});
    if (fused_input_relu) *fused_input_relu = false;
    linear_backward_cpu(output_delta, input, weights, weight_gradient, bias_gradient,
                        input_delta, accumulate_input_delta, addend);
}

#ifdef OPENNN_HAS_CUDA

constexpr Index int8_dequant_budget_bytes = Index(32) * 1024 * 1024;

static void w8a16_linear_rows(Index rows, Index in_features, Index out_features,
                              bool weights_out_major,
                              const bfloat16* x, const int8_t* weights, const float* scales,
                              const bfloat16* bias, bfloat16* y)
{
    for (Index row = 0; row < rows; row += W8A16_MAX_M)
        w8a16_linear_cuda<bfloat16>(to_int(min(Index(W8A16_MAX_M), rows - row)),
                                    to_int(in_features), to_int(out_features), weights_out_major,
                                    x + row * in_features, weights, scales, bias,
                                    y + row * out_features);
}

#endif

void linear_forward_transposed(const TensorView& input, const TensorView& embed_weight, TensorView& output,
                          const TensorView& weight_scale, const TensorView& bias, LinearEpilogue epilogue)
{
    constexpr string_view operation = "linear_forward_transposed";
    validate_linear_io(input, embed_weight, output, true, operation);
    validate_linear_types(input, embed_weight, output, operation);
    validate_weight_scale(input, embed_weight, output, weight_scale, operation);

    require_optional_tensor(input, bias, operation, "bias");
    throw_if(!bias.empty() && (bias.get_shape().get_rank() != 1 || bias.size() != output.get_shape().back()),
             "linear_forward_transposed: bias shape does not match the output features.");
    throw_if(epilogue != LinearEpilogue::Default && epilogue != LinearEpilogue::Relu
             && epilogue != LinearEpilogue::Bias && epilogue != LinearEpilogue::ReluBias,
             "linear_forward_transposed: only bias and ReLU epilogues are supported.");
    throw_if(epilogue_adds_bias(epilogue) && bias.empty(),
             "linear_forward_transposed: a bias epilogue needs a bias.");

    // A bias or a ReLU goes in the GEMM's epilogue, as linear_forward's do.
    if (epilogue != LinearEpilogue::Default)
    {
        throw_if(embed_weight.is_int8(), "linear_forward_transposed: INT8 weights take no epilogue.");

        if (input.is_cuda()) return linear_forward_transposed_gpu(input, embed_weight, bias, output, epilogue);

        output.as_flat_matrix().noalias() = input.as_flat_matrix() * embed_weight.as_matrix().transpose();
        if (epilogue_adds_bias(epilogue))
            add_bias_rows(output.as<float>(), bias.as<float>(), 0, output.flat_rows(), output.flat_columns(),
                          epilogue_applies_relu(epilogue));
        else
            output.as_vector().array() = output.as_vector().array().cwiseMax(0.0f);
        return;
    }

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda() && embed_weight.is_int8())
    {
        const Index in_features  = embed_weight.get_shape().back();
        const Index out_features = embed_weight.size() / in_features;
        const Index rows = input.size() / in_features;

        if (rows <= W8A16_MAX_M)
            return w8a16_linear_rows(rows, in_features, out_features, true,
                                     input.as<bfloat16>(), embed_weight.as<int8_t>(),
                                     weight_scale.as<float>(), nullptr, output.as<bfloat16>());

        const Index tile_rows = min(out_features,
            max(Index(1), int8_dequant_budget_bytes / (in_features * Index(sizeof(bfloat16)))));
        bfloat16* dequantized = ensure_int8_dequant_workspace(tile_rows * in_features);

        for (Index j0 = 0; j0 < out_features; j0 += tile_rows)
        {
            const Index tile = min(tile_rows, out_features - j0);
            w8_dequant_cuda<bfloat16>(tile, in_features, true,
                                      embed_weight.as<int8_t>() + j0 * in_features,
                                      weight_scale.as<float>() + j0, dequantized);
            gemm_strided_batched_cuda(CUBLAS_OP_T, CUBLAS_OP_N,
                                      to_int(tile), to_int(rows), to_int(in_features),
                                      dequantized, CUDA_R_16BF, to_int(in_features), 0,
                                      input.get_data(), CUDA_R_16BF, to_int(in_features), 0,
                                      output.as<bfloat16>() + j0, CUDA_R_16BF, to_int(out_features), 0,
                                      1);
        }
        return;
    }
#endif

    if (input.is_cuda()) return multiply(input, Transpose::No, embed_weight, Transpose::Yes, output);
    output.as_flat_matrix().noalias() =
        input.as_flat_matrix() * embed_weight.as_matrix().transpose();
}

#ifdef OPENNN_HAS_CUDA

static void copy_gpu(const TensorView& source, TensorView& destination)
{
    device::copy_async(destination.get_data(), source.get_data(), source.byte_size(),
                       device::CopyKind::DeviceToDevice,
                       device::get_compute_stream());
}

static void add_gpu(const TensorView& input_1,
             const TensorView& input_2,
             TensorView& output)
{

    if (input_1.is_fp32() && input_2.is_fp32() && output.is_fp32())
        return add_relu_cuda(output.size(), input_1.as<float>(), input_2.as<float>(),
                              false, output.as<float>());

    CHECK_CUDNN(cudnnOpTensor(device::get_cudnn_handle(),
                              device::get_op_tensor_add_descriptor(),
                              &one, input_1.get_descriptor(), input_1.get_data(),
                              &one, input_2.get_descriptor(), input_2.get_data(),
                              &zero, output.get_descriptor(), output.get_data()));
}

static void multiply_gpu(const TensorView& input_a, bool transpose_a,
                  const TensorView& input_b, bool transpose_b,
                  TensorView& output,
                  float alpha, float beta)
{
    const size_t rank_a = input_a.get_rank();
    const size_t rank_b = input_b.get_rank();

    int rows_a = to_int(input_a.get_shape()[rank_a - 2]);
    const int cols_a = to_int(input_a.get_shape()[rank_a - 1]);
    const int rows_b = to_int(input_b.get_shape()[rank_b - 2]);
    const int cols_b = to_int(input_b.get_shape()[rank_b - 1]);

    if (rank_b == 2 && rank_a > 2)
        rows_a = to_int(input_a.size() / cols_a);

    const int cols_out = transpose_b ? rows_b : cols_b;
    const int rows_out = transpose_a ? cols_a : rows_a;
    const int inner_dim = transpose_a ? rows_a : cols_a;

    const cublasOperation_t operation_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t operation_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    const long long stride_a = 1LL * rows_a * cols_a;
    const long long stride_b = 1LL * rows_b * cols_b;
    const int batch_count = to_int(input_a.size() / stride_a);
    const long long stride_output = output.get_shape()[output.get_rank() - 2]
                                  * output.get_shape()[output.get_rank() - 1];

    gemm_strided_batched_cuda(operation_b, operation_a,
                              cols_out, rows_out, inner_dim,
                              input_b.get_data(), input_b.cuda_dtype(), cols_b, stride_b,
                              input_a.get_data(), input_a.cuda_dtype(), cols_a, stride_a,
                              output.get_data(), output.cuda_dtype(), cols_out, stride_output,
                              batch_count,
                              alpha, beta);
}

template<typename Apply>
static void for_each_softmax_chunk(const TensorView& reference, Apply apply)
{
    const Index channels = reference.get_shape().back();
    const Index rows = reference.size() / channels;
    const Index max_rows = Index(numeric_limits<int>::max()) / channels;

    for (Index row = 0; row < rows; row += max_rows)
        apply(row, min(max_rows, rows - row));
}

static TensorView softmax_chunk(const TensorView& view, Index first, Index count)
{
    const Index channels = view.get_shape().back();

    if (first == 0 && count * channels == view.size()) return view;

    return TensorView(static_cast<char*>(view.get_data()) + first * channels * type_bytes(view.get_type()),
                      Shape{count, channels},
                      view.get_type(), view.get_device());
}

static void softmax_gpu(TensorView& output)
{
    for_each_softmax_chunk(output, [&](Index first, Index count)
    {
        const TensorView chunk = softmax_chunk(output, first, count);

        CHECK_CUDNN(cudnnSoftmaxForward(device::get_cudnn_handle(),
                                        CUDNN_SOFTMAX_ACCURATE,
                                        CUDNN_SOFTMAX_MODE_CHANNEL,
                                        &one,
                                        chunk.get_descriptor(), chunk.get_data(),
                                        &zero,
                                        chunk.get_descriptor(), chunk.get_data()));
    });
}

static void softmax_backward_gpu(const TensorView& outputs, TensorView& delta, float alpha)
{
    for_each_softmax_chunk(delta, [&](Index first, Index count)
    {
        const TensorView output_chunk = softmax_chunk(outputs, first, count);
        const TensorView delta_chunk = softmax_chunk(delta, first, count);

        CHECK_CUDNN(cudnnSoftmaxBackward(device::get_cudnn_handle(),
                                         CUDNN_SOFTMAX_ACCURATE,
                                         CUDNN_SOFTMAX_MODE_CHANNEL,
                                         &alpha,
                                         output_chunk.get_descriptor(), output_chunk.get_data(),
                                         delta_chunk.get_descriptor(), delta_chunk.get_data(),
                                         &zero,
                                         delta_chunk.get_descriptor(), delta_chunk.get_data()));
    });
}

static void activation_forward_gpu(TensorView& output, ActivationFunction function)
{
    output.dispatch([&]<typename T>()
    {
        activation_forward_cuda<T>(output.size(), output.as<T>(), static_cast<int>(function));
    });
    device::check_last_error();
}

static void activation_forward_into_gpu(const TensorView& input, TensorView& output, ActivationFunction function)
{
    output.dispatch([&]<typename T>()
    {
        activation_forward_cuda<T>(output.size(), input.as<T>(), output.as<T>(), static_cast<int>(function));
    });
    device::check_last_error();
}

static void activation_backward_gpu(const TensorView& outputs, TensorView& delta, ActivationFunction function)
{
    delta.dispatch([&]<typename T>()
    {
        activation_backward_cuda<T>(delta.size(), outputs.as<T>(), delta.as<T>(), static_cast<int>(function));
    });

    device::check_last_error();
}

constexpr Index gemm_row_chunk = 16384;

// Splitting a tall product into gemm_row_chunk rows came out of a sweep on the
// desktop's card, and whether it pays depends on the card as much as on the
// shape: on an RTX 3060 Laptop the HIGGS benchmark's 65,536 x 1,024 x 1,024
// fp32 layer ran 9.8% faster whole. Each shape is therefore timed once both
// ways, outside capture, and kept; until then it is chunked, as it always was,
// and so is a shape the library refuses whole. Chunking, more launches and
// more tails, must win by a margin.
using ProductKey = tuple<int, int, int, int, int>;

// An fp32 product may also run on CUTLASS's TF32 tiles (cutlass_linear.cu),
// timed once per shape against the cuBLASLt plan. A short timing lead need not
// survive a power-limited card, whose clock falls with the tile that draws
// more, so a tile must save a tenth of the time. False leaves it to cuBLASLt.
static bool cutlass_linear_forward_timed(int rows, int inputs, int outputs, const void* input, void* output,
                                         const TensorView& weights, const TensorView& bias,
                                         LinearEpilogue epilogue, const function<void()>& run_lt)
{
    const bool bias_epilogue = epilogue_adds_bias(epilogue);
    const bool relu_epilogue = epilogue_applies_relu(epilogue);

    if ((epilogue != LinearEpilogue::Default && !bias_epilogue && !relu_epilogue)
        || (bias_epilogue && !bias.is_fp32()) || !device::allow_tf32())
        return false;

    const auto run = [&](int variant)
    {
        return cutlass_linear_forward(variant, rows, inputs, outputs, static_cast<const float*>(input),
                                      weights.as<float>(), bias_epilogue ? bias.as<float>() : nullptr,
                                      static_cast<float*>(output), relu_epilogue, device::get_compute_stream());
    };

    static thread_local vector<pair<ProductKey, int>> choices;
    const int variant = device::kept_choice(choices, {rows, inputs, outputs, int(epilogue), int(CUDA_R_32F)}, -1, [&]
    {
        constexpr float margin = 0.9f;
        return device::fastest_variant(run_lt, run, cutlass_linear_variant_count(), margin);
    });
    return variant >= 0 && run(variant);
}

static bool chunk_tall_product(const ProductKey& key, const function<void()>& chunked,
                               const function<void()>& whole)
{
    static thread_local vector<pair<ProductKey, int>> choices;
    return device::kept_choice(choices, key, 1, [&]
    {
        try
        {
            whole();
        }
        catch (const runtime_error&)
        {
            device::reset_last_error();
            return 1;
        }

        constexpr float margin = 0.97f;
        return device::fastest_variant(whole, [&](int) { chunked(); return true; }, 1, margin) == 0 ? 1 : 0;
    }) != 0;
}

// A bf16 contraction of at most 32 is an output write, not a GEMM; the
// small-K kernel keeps it at the write floor where cuBLASLt's align2 kernel
// for a 28-wide input does not (kernel_small_k_linear.cu). In training it
// also writes the ReLU bitmask the layer's backward reads. Returns false when
// the product is not one it runs.
static bool small_k_linear_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                   TensorView& output, LinearEpilogue epilogue, TensorView* pre_activation,
                                   const void* input_for_gemm)
{
    const bool relu_mask_epilogue = epilogue == LinearEpilogue::ReluAuxBias && pre_activation;
    const bool bias_epilogue = epilogue_adds_bias(epilogue) || relu_mask_epilogue;
    const bool relu_epilogue = epilogue_applies_relu(epilogue) || relu_mask_epilogue;

    if (pre_activation && !relu_mask_epilogue) return false;
    if (epilogue != LinearEpilogue::Default && !bias_epilogue && !relu_epilogue) return false;
    if (!input.is_bf16() || !weights.is_bf16() || !output.is_bf16()) return false;
    if (bias_epilogue && !(bias.get_data() && (bias.is_bf16() || bias.is_fp32()))) return false;

    return small_k_linear_forward_cuda(to_int(input.flat_rows()), to_int(input.flat_columns()),
                                       to_int(output.get_shape().back()),
                                       input_for_gemm, weights.get_data(),
                                       bias_epilogue ? bias.get_data() : nullptr,
                                       bias_epilogue && bias.is_fp32(),
                                       output.get_data(), relu_epilogue,
                                       relu_mask_epilogue ? pre_activation->get_data() : nullptr,
                                       device::get_compute_stream());
}

// weights_transposed: the weights are held [outputs, inputs], and cuBLASLt
// reads them transposed; the kernels of OpenNN's own read only [inputs, outputs].
static void linear_forward_lt_gpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                  TensorView& output, LinearEpilogue epilogue,
                                  TensorView* pre_activation, bool weights_transposed = false)
{
    const int input_columns  = to_int(input.flat_columns());
    const int output_columns = to_int(output.get_shape().back());
    const int total_rows     = to_int(input.flat_rows());

    const void* input_for_gemm = data_for_gemm_dtype(input, weights.get_type());
    const cudaDataType_t io_type = output.cuda_dtype();

    if (!weights_transposed
        && small_k_linear_forward(input, weights, bias, output, epilogue, pre_activation, input_for_gemm))
        return;

    const void* bias_for_gemm = (bias.get_data() && output.is_bf16() && bias.is_fp32())
        ? data_for_gemm_dtype(bias, Type::BF16, device::GraphWorkspaceKind::Bf16Gradient)
        : bias.get_data();

    // Everything below reaches the GPU through run_lt_matmul_cached, and that
    // is now a choice between two kernel libraries rather than one: a large
    // bf16 GEMM with a bias and ReLU epilogue also gets cuDNN's matmul engine
    // set offered to it, timed against cuBLASLt's and verified against
    // cuBLASLt's answer before it can be selected. Nothing about this function
    // changes -- the operands, the epilogue and the layouts are the same
    // either way, and cuDNN is declined for every shape it was not measured
    // on. See matmul_backend.cpp's autotune_matmul_plan for the selection rule and
    // core/cuda/matmul_cudnn.cpp for the graph.
    const Index chunk = pre_activation ? Index(0) : gemm_row_chunk;

    const bool narrow_k_applies = !weights_transposed && !pre_activation && epilogue_adds_bias(epilogue)
        && input.is_bf16() && weights.is_bf16() && output.is_bf16()
        && bias.get_data() && bias.is_bf16();

    // The input is cast to the weights' type, so fp32 weights and output make
    // an fp32 product.
    const bool fp32_product = !weights_transposed && !pre_activation && weights.is_fp32() && output.is_fp32();

    const auto run_rows = [&](int rows, const char* row_input, char* row_output)
    {
        if (narrow_k_applies
            && narrow_k_linear_forward_cutlass(rows, input_columns, output_columns,
                                               row_input, weights.get_data(), bias_for_gemm, row_output,
                                               epilogue == LinearEpilogue::ReluBias,
                                               device::get_compute_stream()))
            return;

        const auto run_lt = [&]
        {
            run_lt_matmul_cached(
                output_columns, rows, input_columns,
                weights_transposed ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, epilogue,
                weights.get_data(), row_input, row_output, bias_for_gemm,
                io_type, io_type, io_type,
                pre_activation ? pre_activation->get_data() : nullptr);
        };

        if (!fp32_product
            || !cutlass_linear_forward_timed(rows, input_columns, output_columns, row_input, row_output,
                                             weights, bias, epilogue, run_lt))
            run_lt();
    };

    const char* const input_base = static_cast<const char*>(input_for_gemm);
    char* const output_base = static_cast<char*>(output.get_data());

    const auto run_whole = [&] { run_rows(total_rows, input_base, output_base); };

    const auto run_chunked = [&]
    {
        const Index input_row_bytes  = Index(input_columns) * type_bytes(weights.get_type());
        const Index output_row_bytes = Index(output_columns) * type_bytes(output.get_type());

        for (Index start = 0; start < Index(total_rows); start += chunk)
            run_rows(to_int(min(chunk, Index(total_rows) - start)),
                     input_base + start * input_row_bytes, output_base + start * output_row_bytes);
    };

    try
    {
        if (chunk > 0 && Index(total_rows) > chunk
            && chunk_tall_product({total_rows, input_columns, output_columns,
                                   int(epilogue) + (weights_transposed ? 16 : 0), int(io_type)},
                                  run_chunked, run_whole))
            run_chunked();
        else
            run_whole();
    }
    catch (const runtime_error& e)
    {
        if (epilogue == LinearEpilogue::GeluAuxBias && pre_activation)
        {
            linear_forward_lt_gpu(input, weights, bias, *pre_activation,
                                  LinearEpilogue::Bias, nullptr, weights_transposed);
            copy_gpu(*pre_activation, output);
            return activation_forward_gpu(output, ActivationFunction::GELUTanh);
        }

        throw runtime_error(format("cuBLASLt GEMM {}x{}x{} ({}) failed: {}",
                                   output_columns, total_rows, input_columns,
                                   output.is_bf16() ? "bf16" : "fp32", e.what()));
    }
}

static bool aligned_for_vectors(const void* pointer)
{
    return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

static bool single_output_layer_shape(const TensorView& input, const TensorView& weights, Index lanes)
{
    if (weights.get_shape().back() != 1) return false;
    if (input.get_type() != weights.get_type()) return false;
    if (!input.is_bf16() && !input.is_fp32()) return false;

    const Index per_vector = Index(16) / Index(type_bytes(input.get_type()));
    if (input.flat_columns() % (lanes * per_vector) != 0) return false;

    return aligned_for_vectors(input.get_data()) && aligned_for_vectors(weights.get_data());
}

static bool single_output_reduction_applies(const TensorView& input, const TensorView& weights,
                                            const TensorView& bias, const TensorView& output,
                                            LinearEpilogue epilogue, const TensorView* pre_activation)
{
    static const bool enabled = env_flag_enabled("OPENNN_LINEAR_SINGLE_OUTPUT", true);
    if (!enabled || pre_activation) return false;

    if (epilogue != LinearEpilogue::Default && epilogue != LinearEpilogue::Bias) return false;
    if (input.get_type() != output.get_type()) return false;
    if (bias.get_data() && bias.get_type() != input.get_type()) return false;

    return single_output_layer_shape(input, weights, 1);
}

static void linear_forward_gpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                               TensorView& output, LinearEpilogue epilogue,
                               TensorView* pre_activation, const TensorView& weight_scale,
                               ActivationFunction fused_activation)
{
    PROFILE_SCOPE("op:linear_fwd " + to_string(weights.flat_columns()) + "x"
                  + to_string(input.flat_columns()) + "x" + to_string(input.flat_rows()));
    if (!weights.is_int8()
        && single_output_reduction_applies(input, weights, bias, output, epilogue, pre_activation))
    {
        const Index features = input.get_shape().back();
        const Index rows = input.size() / features;
        const void* bias_data = (epilogue == LinearEpilogue::Bias) ? bias.get_data() : nullptr;

        input.dispatch([&]<typename T>() {
            linear_forward_single_output_cuda<T>(rows, features,
                                                 input.as<T>(), weights.as<T>(),
                                                 static_cast<const T*>(bias_data),
                                                 int(fused_activation),
                                                 output.as<T>());
        });
        return;
    }

    const auto run_fused_activation = [&]
    {
        if (fused_activation != ActivationFunction::Identity)
            activation_forward_gpu(output, fused_activation);
    };

    if (!weights.is_int8())
    {
        linear_forward_lt_gpu(input, weights, bias, output, epilogue, pre_activation);
        run_fused_activation();
        return;
    }

    const int input_columns  = to_int(input.flat_columns());
    const int output_columns = to_int(weights.flat_columns());
    const int total_rows     = to_int(input.flat_rows());

    const bool gemv_path = (total_rows <= W8A16_MAX_M
                            || weights.byte_size() > int8_dequant_budget_bytes)
        && (epilogue == LinearEpilogue::Default || epilogue == LinearEpilogue::Bias)
        && (!bias.get_data() || bias.is_bf16());

    if (gemv_path)
    {
        w8a16_linear_rows(total_rows, input_columns, output_columns, false,
                          input.as<bfloat16>(), weights.as<int8_t>(), weight_scale.as<float>(),
                          epilogue == LinearEpilogue::Bias && bias.get_data()
                              ? bias.as<bfloat16>() : nullptr,
                          output.as<bfloat16>());
        return run_fused_activation();
    }

    bfloat16* dequantized = ensure_int8_dequant_workspace(weights.size());
    w8_dequant_cuda<bfloat16>(input_columns, output_columns, false, weights.as<int8_t>(),
                              weight_scale.as<float>(), dequantized);
    const TensorView dequantized_weights(dequantized, weights.get_shape(),
                                         Type::BF16, Device::CUDA);
    linear_forward_lt_gpu(input, dequantized_weights, bias, output, epilogue, pre_activation);
    run_fused_activation();
}

static void linear_forward_transposed_gpu(const TensorView& input, const TensorView& weights,
                                          const TensorView& bias, TensorView& output, LinearEpilogue epilogue)
{
    PROFILE_SCOPE("op:linear_fwd_t " + to_string(output.flat_columns()) + "x"
                  + to_string(input.flat_columns()) + "x" + to_string(input.flat_rows()));
    linear_forward_lt_gpu(input, weights, bias, output, epilogue, nullptr, true);
}

static bool single_output_backward_applies(const TensorView& output_delta, const TensorView& input,
                                           const TensorView& weights, const TensorView& weight_gradient,
                                           const TensorView& bias_gradient, const TensorView& input_delta,
                                           bool accumulate_input_delta,
                                           const LinearBackwardOptions& options)
{
    static const bool enabled = env_flag_enabled("OPENNN_SINGLE_OUTPUT_KERNEL", true);

    if (!enabled || options.drelu_mask || options.addend || accumulate_input_delta) return false;
    if (input.get_type() != output_delta.get_type()) return false;
    if (!weight_gradient.is_fp32()) return false;
    if (!bias_gradient.empty() && (!bias_gradient.is_fp32() || bias_gradient.size() != 1)) return false;
    if (!input_delta.empty()
        && (input_delta.get_type() != input.get_type() || !aligned_for_vectors(input_delta.get_data())))
        return false;

    return single_output_layer_shape(input, weights, 32);
}

// A declined BF16-in/FP32-out weight gradient is specific to its shape,
// epilogue and operand type. Keep declines thread-local, like the plan cache,
// so one unsupported product does not disable direct FP32 stores for others.
static bool& wgrad_direct_store_declined(const ProductKey& key)
{
    struct Hash
    {
        size_t operator()(const ProductKey& key) const noexcept
        {
            return apply([](const auto&... values) { return hash_combine(values...); }, key);
        }
    };

    thread_local unordered_map<ProductKey, bool, Hash> declined;
    return declined[key];
}

// Whether a BF16 weight gradient is stored in BF16 and cast, rather than
// written in FP32 through the BGRADA epilogue. cuBLASLt's FP32-store BGRADA
// kernels need 16-byte rows; when either feature count is not a multiple of
// eight BF16 values it falls back to a SIMT GEMM and a separate bias
// reduction, while the BF16 store keeps tensor cores. On an RTX 4080 a
// 14,730-word vocabulary projection took 6.6 ms per step that way and 1.9 ms
// staged. Compact gradients with a long reduction also stage; compare the
// reduction with both feature counts so a wide, shallow layer is not treated
// as square.
static bool stage_bf16_weight_gradient(int output_columns, int input_columns, int total_rows)
{
    constexpr int bf16_per_vector = 8;

    if (output_columns % bf16_per_vector != 0 || input_columns % bf16_per_vector != 0)
        return true;

    return Index(output_columns) * Index(input_columns) <= Index(64) * 1024
        && Index(total_rows) >= 2 * (Index(output_columns) + Index(input_columns));
}

// The atomic bias reduction needs a zeroed destination: a kernel node on the
// compute stream under capture. cuDNN's fill launched 1,024 blocks for a
// 1,024-value vector, 1.7 us of an H100 dense step.
static void zero_bias_gradient_async(const TensorView& bias_gradient)
{
    zero_floats_cuda(bias_gradient.size(), bias_gradient.as<float>());
}


// A staged weight gradient with a long contraction and few output tiles -- a
// first layer over a handful of features, whose rows are not 16-byte
// multiples -- leaves cuBLAS a narrow kernel on a few blocks: four on an H100
// for 28 x 1024 over 8192 rows, a twentieth of the training step. Split along
// the rows, the slices' products run side by side in FP32 and one pass adds
// them in slice order, storing the FP32 gradient the cast would have. Timed
// once per shape against the staged product, the untimed choice.
static bool split_weight_gradient(int outputs, int inputs, int rows, DeviceDataType dtype,
                                  const void* output_delta, const void* input, float* weight_gradient,
                                  const function<void()>& staged_product)
{
    constexpr Index most_partial_bytes = Index(16) * 1024 * 1024;
    constexpr int variants = 5;

    const Index gradient_size = Index(outputs) * Index(inputs);
    if (gradient_size > Index(64) * 1024 || Index(rows) < 4 * (Index(outputs) + Index(inputs)))
        return false;

    const auto run_split = [&](int variant)
    {
        const int slices = 4 << variant;
        const int slice_rows = rows / slices;
        if (rows % slices != 0 || slice_rows % 8 != 0 || slice_rows < 128
            || Index(slices) * gradient_size * Index(sizeof(float)) > most_partial_bytes)
            return false;

        float* const partials = ensure_workspace<float>(device::GraphWorkspaceKind::GradientPartials,
                                                        Index(slices) * gradient_size);
        gemm_strided_batched_cuda(CUBLAS_OP_N, CUBLAS_OP_T, outputs, inputs, slice_rows,
                                  output_delta, dtype, outputs, (long long)slice_rows * outputs,
                                  input, dtype, inputs, (long long)slice_rows * inputs,
                                  partials, CUDA_R_32F, outputs, (long long)gradient_size,
                                  slices);
        sum_slices_cuda(slices, gradient_size, partials, weight_gradient);
        return true;
    };

    static thread_local vector<pair<ProductKey, int>> choices;
    const int variant = device::kept_choice(choices, {outputs, inputs, rows, int(LinearEpilogue::Default), int(dtype)}, -1, [&]
    {
        constexpr float margin = 0.9f;
        return device::fastest_variant(staged_product, run_split, variants, margin);
    });
    return variant >= 0 && run_split(variant);
}

// The one-output layer's backward as one reduction kernel; it also applies
// the input's ReLU derivative when the options ask for it. Returns false
// when the kernel declines the shape.
static bool single_output_linear_backward(const TensorView& output_delta, const TensorView& input,
                                          const TensorView& weights, const TensorView& weight_gradient,
                                          float* bias_gradient, TensorView* input_delta,
                                          const LinearBackwardOptions& options)
{
    PROFILE_SCOPE("op:linear_bwd_single_output");

    const bool fuse_relu = options.fused_input_relu && input_delta;
    bool done = false;

    input.dispatch([&]<typename T>() {
        done = linear_backward_single_output_cuda<T>(
            input.flat_rows(), input.flat_columns(), output_delta.as<T>(),
            input.as<T>(), weights.as<T>(), input_delta ? input_delta->as<T>() : nullptr,
            fuse_relu, weight_gradient.as<float>(), bias_gradient,
            options.input_bias_gradient ? options.input_bias_gradient->as<float>() : nullptr);
    });

    if (done && options.fused_input_relu) *options.fused_input_relu = fuse_relu;
    return done;
}

static void linear_backward_gpu(const TensorView& output_delta, const TensorView& input,
                                const TensorView& weights, const TensorView& weight_gradient,
                                const TensorView& bias_gradient, TensorView& input_delta,
                                bool accumulate, const LinearBackwardOptions& options)
{
    const bool has_dx = !input_delta.empty() && input_delta.get_data();
    float* const db = bias_gradient.empty() ? nullptr : bias_gradient.as<float>();

    if (single_output_backward_applies(output_delta, input, weights, weight_gradient,
                                       bias_gradient, input_delta, accumulate, options)
        && single_output_linear_backward(output_delta, input, weights, weight_gradient, db,
                                         has_dx ? &input_delta : nullptr, options))
        return;

    const int rows = to_int(input.flat_rows());
    const int inputs = to_int(input.flat_columns());
    const int outputs = to_int(output_delta.flat_columns());

    const auto dtype = output_delta.cuda_dtype();
    const void* x = data_for_gemm_dtype(input, weights.get_type());

    const auto shape = [&] { return format("{}x{}x{}", outputs, inputs, rows); };

    if (options.fused_input_relu) *options.fused_input_relu = false;

    const auto compute_parameter_gradients = [&]
    {
        static const bool force_staged = env_flag_enabled("OPENNN_WGRAD_STAGED", false);

        const auto epilogue = db ? LinearEpilogue::BiasGradient : LinearEpilogue::Default;

        bool& declined = wgrad_direct_store_declined({outputs, inputs, rows, int(epilogue), int(dtype)});

        const bool staged = output_delta.is_bf16()
            && (declined || force_staged || stage_bf16_weight_gradient(outputs, inputs, rows));

        PROFILE_SCOPE("op:linear_bwd_wgrad " + shape());

        if (!staged)
        {
            try
            {
                return run_lt_matmul_cached(
                    outputs, inputs, rows, CUBLAS_OP_N, CUBLAS_OP_T, epilogue,
                    output_delta.get_data(), x, weight_gradient.get_data(), db,
                    dtype, dtype, CUDA_R_32F);
            }
            catch (const exception&)
            {
                if (!output_delta.is_bf16()) throw;

                declined = true;

                logging::warning() << "linear_backward: FP32 store failed for " << shape()
                                   << ". Using BF16 storage and casting to FP32.\n";

                device::reset_last_error();
            }
        }

        const auto staged_product = [&]
        {
            auto* dw = ensure_bf16_gradient_workspace(weight_gradient.size());

            run_lt_matmul_cached(outputs, inputs, rows, CUBLAS_OP_N, CUBLAS_OP_T,
                                 LinearEpilogue::Default, output_delta.get_data(), x, dw,
                                 nullptr, dtype, dtype, CUDA_R_16BF);

            cast_bf16_to_fp32(weight_gradient.size(), dw, weight_gradient.as<float>());
        };

        if (!split_weight_gradient(outputs, inputs, rows, dtype, output_delta.get_data(), x,
                                   weight_gradient.as<float>(), staged_product))
            staged_product();

        if (!db) return;

        zero_bias_gradient_async(bias_gradient);
        bias_grad_sum_cuda<bfloat16>(rows, outputs, output_delta.as<bfloat16>(), db);
    };

    compute_parameter_gradients();

    if (!has_dx) return;

    PROFILE_SCOPE("op:linear_bwd_dx " + shape());

    if (accumulate)
        return multiply(output_delta, Transpose::No, weights, Transpose::Yes,
                        input_delta, 1.0f, 1.0f);

    const auto* mask = options.drelu_mask;
    const auto* addend = options.addend;

    run_lt_matmul_cached(inputs, rows, outputs, CUBLAS_OP_T, CUBLAS_OP_N,
                         mask ? LinearEpilogue::DRelu : LinearEpilogue::Default,
                         weights.get_data(), output_delta.get_data(), input_delta.get_data(),
                         nullptr, dtype, dtype, input_delta.cuda_dtype(),
                         mask ? mask->get_data() : nullptr,
                         addend ? addend->get_data() : nullptr,
                         1.0f, addend ? 1.0f : 0.0f);
}

#else

#define OPENNN_STUB_GPU_OP(name, sig) OPENNN_CUDA_STUB(void, name, sig)
OPENNN_GPU_OPS(OPENNN_STUB_GPU_OP)
#undef OPENNN_STUB_GPU_OP

#endif

bool relu_backward_bias_gradient(const TensorView& outputs, TensorView& delta,
                                 const TensorView& bias_gradient)
{
#ifdef OPENNN_HAS_CUDA
    if (!delta.is_cuda() || outputs.empty() || bias_gradient.empty()) return false;

    constexpr string_view operation = "relu_backward_bias_gradient";
    require_like(outputs, delta, operation);
    require_fp32_or_bf16(delta, operation, "delta");
    const Index features = delta.get_shape().back();
    throw_if(!bias_gradient.is_fp32() || bias_gradient.size() != features,
             "relu_backward_bias_gradient: bias gradient must be an FP32 feature vector.");

    zero_bias_gradient_async(bias_gradient);
    delta.dispatch([&]<typename T>() {
        relu_backward_bias_grad_cuda<T>(delta.size() / features, features,
                                        outputs.as<T>(), delta.as<T>(), bias_gradient.as<float>());
    });
    return true;
#else
    (void)outputs; (void)delta; (void)bias_gradient;
    return false;
#endif
}

bool relu_mask_backward_bias_gradient(const TensorView& mask, TensorView& delta,
                                      const TensorView& bias_gradient)
{
#ifdef OPENNN_HAS_CUDA
    if (!delta.is_cuda() || !delta.is_bf16() || mask.empty() || bias_gradient.empty()) return false;

    constexpr string_view operation = "relu_mask_backward_bias_gradient";
    require_same_device(delta, mask, operation);
    const Index features = delta.get_shape().back();
    const Index rows = delta.size() / features;
    throw_if(!mask.is_int8() || mask.size() * 8 != delta.size() || mask.get_shape()[0] != rows,
             "relu_mask_backward_bias_gradient: the mask must hold a bit per delta value.");
    throw_if(!bias_gradient.is_fp32() || bias_gradient.size() != features,
             "relu_mask_backward_bias_gradient: bias gradient must be an FP32 feature vector.");

    zero_bias_gradient_async(bias_gradient);
    return relu_mask_backward_bias_grad_cuda(rows, features, static_cast<const uint8_t*>(mask.get_data()),
                                             delta.as<bfloat16>(), bias_gradient.as<float>());
#else
    (void)mask; (void)delta; (void)bias_gradient;
    return false;
#endif
}


MatrixR append_rows(const MatrixR& a, const MatrixR& b)
{
    if (a.size() == 0) return b;
    if (b.size() == 0) return a;

    throw_if(a.cols() != b.cols(), "append_rows: Column mismatch ({} vs {})", a.cols(), b.cols());

    MatrixR result(a.rows() + b.rows(), a.cols());
    result << a, b;

    return result;
}


MatrixR append_columns(const MatrixR& first_matrix, const MatrixR& second_matrix)
{
    MatrixR result(first_matrix.rows(), first_matrix.cols() + second_matrix.cols());
    result.leftCols(first_matrix.cols()) = first_matrix;
    result.rightCols(second_matrix.cols()) = second_matrix;
    return result;
}


VectorR slice_rows(const VectorR& values, const vector<Index>& indices)
{
    return values(indices);
}

MatrixR slice_rows(const MatrixR& matrix, const vector<Index>& indices)
{
    MatrixR result(ssize(indices), matrix.cols());
    for (Index row = 0; row < result.rows(); ++row)
        result.row(row) = matrix.row(indices[size_t(row)]);
    return result;
}


pair<MatrixR, MatrixR> slice_rows(const pair<MatrixR, MatrixR>& matrices, const vector<Index>& indices)
{
    return {slice_rows(matrices.first, indices), slice_rows(matrices.second, indices)};
}


pair<MatrixR, MatrixR> append_rows(const pair<MatrixR, MatrixR>& matrices, const pair<MatrixR, MatrixR>& blocks)
{
    return {append_rows(matrices.first, blocks.first), append_rows(matrices.second, blocks.second)};
}


MatrixR append_columns(const pair<MatrixR, MatrixR>& matrices)
{
    return append_columns(matrices.first, matrices.second);
}


MatrixR calculate_distances(const MatrixR& points)
{
    const VectorR squared_norms = points.rowwise().squaredNorm();

    MatrixR squared_distances = -2.0f * points * points.transpose();
    squared_distances.colwise() += squared_norms;
    squared_distances.rowwise() += squared_norms.transpose();

    return squared_distances.cwiseMax(0.0f).cwiseSqrt();
}


VectorI get_nearest_points(const MatrixR& matrix, const VectorR& point, Index neighbors_number)
{
    const Index k = clamp<Index>(neighbors_number, 0, matrix.rows());

    const VectorR distances = (matrix.rowwise() - point.transpose()).rowwise().squaredNorm();

    VectorI indices(matrix.rows());
    iota(indices.begin(), indices.end(), 0);

    partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                 [&](Index a, Index b) { return distances(a) < distances(b); });

    return indices.head(k);
}


bool row_dominates(const MatrixR& values, const Index a, const Index b)
{
    const auto x = values.row(a).array();
    const auto y = values.row(b).array();

    return (x >= y).all() && (x > y).any();
}

}
