// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/tensor_operations.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/cutlass_linear.cuh"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/cuda/kernel_activation.cuh"
#include "opennn/core/cuda/kernel_normalization.cuh"
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_quantization.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/core/cuda/kernel_linear.cuh"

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

static auto gemm_row_blocks(Index rows)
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
    const Index threads = get_threads_number();
    const Index wanted = rows / max<Index>(1, threads * 2);
    Index height = 8;
    while (height * 2 <= wanted) height *= 2;

    const Index blocks = (rows + height - 1) / height;
    const Index workers = max<Index>(1, min<Index>(threads, blocks / 2));
    return tuple{height, blocks, workers};
}

#ifdef EIGEN_USE_MKL_ALL

// Eigen unless the application asked for MKL. A plain build has no MKL paths
// to reach, and a build that does have them still waits to be told.
static bool mkl_dispatch_enabled()
{
    return Configuration::instance().get_blas() == Blas::Mkl;
}

static bool try_activation_forward(const TensorView& input, TensorView& output, ActivationFunction function)
{
    if (function != ActivationFunction::Tanh || !mkl_dispatch_enabled()) return false;
    vsTanh(to_int(output.size()), input.as<float>(), output.as<float>());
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
        if (Index(omp_get_thread_num()) < workers)
        {
            const int previous = mkl_set_num_threads_local(1);
            body();
            mkl_set_num_threads_local(previous);
        }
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
        for (Index item = next++; item < count; item = next++)
            work(item);
    });
}

static void sgemm_rows(int m, int n, int k, const float* a, const float* b, float* c)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, 1.0f, a, k, b, n, 0.0f, c, n);
}

static void backward_input_delta(int rows, int in_features, int out_features,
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

    if (flops < gemm_min_flops || omp_in_parallel()) return slice(0, rows);

    const auto row_blocks = gemm_row_blocks(rows);
    const Index height = get<0>(row_blocks), blocks = get<1>(row_blocks), workers = get<2>(row_blocks);
    if (workers < 2) return slice(0, rows);

    share_items(workers, blocks, [&](Index block)
    {
        const Index first = block * height;
        slice(first, min<Index>(height, rows - first));
    });
}

static void backward_weight_gradient(int rows, int in_features, int out_features,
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
    if (flops < gemm_min_flops || omp_in_parallel()) return tile(0, in_features, 0, out_features);

    const Index workers = max<Index>(1, get_threads_number());

    // The batch is this product's reduction axis, so unlike the forward GEMM
    // it cannot be the axis we split. Splitting only `in_features` -- what this
    // did before -- hands every block the whole delta as B, so the work grows
    // with the block count instead of dividing by it. Splitting both output
    // axes keeps the tile count while shrinking what each tile reads: for a
    // 1024x1024 gradient over a 4096-row batch, an 8x4 grid touches 201 MiB
    // where 32x1 touched 554 MiB.
    constexpr Index smallest_tile = 32;
    const Index tiles_wanted = workers * 2;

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

    if (tiles < 2) return tile(0, in_features, 0, out_features);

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
}

// a * b plus the bias, through a ReLU with fuse_relu. try_linear_forward hands
// over only products with a bias. Each worker takes a share of the rows still
// left as it frees up -- a guided schedule -- rather than blocks of fixed size.
static void blocked_linear_forward(int m, int n, int k, const float* a, const float* b, float* c,
                                   const float* bias, bool fuse_relu)
{
    const auto run_rows = [&](Index first, Index rows)
    {
        sgemm_rows(to_int(rows), n, k, a + first * Index(k), b, c + first * Index(n));
        add_bias_rows(c, bias, first, first + rows, n, fuse_relu);
    };

    if (Index(m) * Index(n) < gemm_min_output || omp_in_parallel()) return run_rows(0, m);

    const Index workers = get<2>(gemm_row_blocks(m));
    if (workers < 2) return run_rows(0, m);

    atomic<Index> next_row{0};

    parallel_workers(workers, [&]
    {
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

    if (!weight_gradient.empty())
        backward_weight_gradient(rows, in_features, out_features,
                                 input.as<float>(), delta, weight_gradient.as<float>());

    if (!input_delta.empty())
        backward_input_delta(rows, in_features, out_features,
                             delta, weights.as<float>(), input_delta.as<float>(),
                             accumulate ? 1.0f : 0.0f);

    return true;
}

#else

static bool try_activation_forward(const TensorView&, TensorView&, ActivationFunction) { return false; }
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

namespace
{
struct ProductShape
{
    Index rows, columns, inner, batches;
};
}

#define OPENNN_GPU_OPS(X) \
    X(copy_gpu, (const TensorView&, TensorView&)) \
    X(add_gpu, (const TensorView&, const TensorView&, TensorView&)) \
    X(multiply_gpu, (const TensorView&, bool, const TensorView&, bool, TensorView&, ProductShape, float, float)) \
    X(softmax_gpu, (const TensorView&, TensorView&)) \
    X(softmax_backward_gpu, (const TensorView&, const TensorView&, TensorView&, float)) \
    X(activation_forward_gpu, (const TensorView*, TensorView&, ActivationFunction)) \
    X(activation_backward_gpu, (const TensorView&, const TensorView*, TensorView&, ActivationFunction)) \
    X(linear_forward_gpu, (const TensorView&, const TensorView&, const TensorView&, TensorView&, LinearEpilogue, TensorView*, const TensorView&, ActivationFunction, bool)) \
    X(linear_backward_gpu, (const TensorView&, const TensorView&, const TensorView&, const TensorView&, const TensorView&, TensorView&, bool, const LinearBackwardOptions&))

#define OPENNN_DECLARE_GPU_OP(name, sig) static void name sig;
OPENNN_GPU_OPS(OPENNN_DECLARE_GPU_OP)
#undef OPENNN_DECLARE_GPU_OP

static void require_tensor(const TensorView& tensor, string_view operation, string_view role)
{
    const Shape& shape = tensor.get_shape();
    throw_if(shape.empty(), "{}: {} must have a shape.", operation, role);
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

static void require_cpu_fp32(const TensorView& tensor, string_view operation, string_view role)
{
    throw_if(tensor.get_device() != Device::CPU || !tensor.is_fp32(),
             "{}: CPU {} must use FP32 storage.", operation, role);
}

static void require_float_storage(const TensorView& tensor, string_view operation, string_view role)
{
    if (tensor.is_cuda()) require_fp32_or_bf16(tensor, operation, role);
    else                  require_cpu_fp32(tensor, operation, role);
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

    require_float_storage(input, operation, "input");
    require_float_storage(output, operation, "output");
    if (!weights.is_int8()) require_same_type(weights, output, operation);

    const Shape& x = input.get_shape();
    const Shape& w = weights.get_shape();
    const Shape& y = output.get_shape();
    throw_if(w.get_rank() != 2, "{}: weights must be a matrix.", operation);
    throw_if(x.back() <= 0 || y.back() <= 0, "{}: feature dimensions must be positive.", operation);
    throw_if(w[transposed_weights ? 1 : 0] != x.back(),
             "{}: input and weight feature dimensions do not match.", operation);
    throw_if(w[transposed_weights ? 0 : 1] != y.back(),
             "{}: output feature dimension does not match the weights.", operation);
    throw_if(x.get_rank() != y.get_rank() || !equal(x.begin(), x.end() - 1, y.begin()),
             "{}: input and output leading dimensions do not match.", operation);
}

static bool epilogue_adds_bias(LinearEpilogue epilogue)
{
    using enum LinearEpilogue;
    return is_one_of(epilogue, Bias, ReluBias, ReluAuxBias, GeluAuxBias);
}

static bool epilogue_applies_relu(LinearEpilogue epilogue)
{
    return is_one_of(epilogue, LinearEpilogue::Relu, LinearEpilogue::ReluBias, LinearEpilogue::ReluAuxBias);
}

static void require_relu_mask(const TensorView& output, const TensorView& mask, string_view operation)
{
    require_tensor(mask, operation, "ReLU mask");
    require_same_device(output, mask, operation);
    const Shape& shape = mask.get_shape();
    throw_if(!mask.is_int8() || shape.get_rank() != 2 || shape[0] != output.flat_rows()
             || shape[1] * 8 != output.flat_columns(),
             "{}: ReLU mask shape or dtype is incompatible with the output.", operation);
}

static void validate_linear_epilogue(LinearEpilogue epilogue, const TensorView& bias,
                                     const TensorView& output, const TensorView* auxiliary, string_view operation)
{
    // CPU adds any bias it receives. CUDA reads it only for a bias epilogue.
    throw_if(epilogue == LinearEpilogue::BiasGradient, "{}: BiasGradient is a backward epilogue.", operation);
    const bool needs_auxiliary = is_one_of(epilogue, LinearEpilogue::ReluAuxBias, LinearEpilogue::GeluAuxBias);
    const bool needs_bias = epilogue_adds_bias(epilogue);
    throw_if(needs_bias && bias.empty(), "{}: a bias epilogue needs a bias.", operation);
    throw_if(!needs_bias && !bias.empty(), "{}: a bias needs a bias epilogue.", operation);
    throw_if(needs_auxiliary && !output.is_cuda(), "{}: the auxiliary epilogues are CUDA-only.", operation);
    throw_if(needs_auxiliary && !auxiliary, "{}: an auxiliary epilogue needs an auxiliary output.", operation);
    throw_if(!needs_auxiliary && auxiliary, "{}: auxiliary output requires an auxiliary epilogue.", operation);

    if (bias.empty()) return;
    require_tensor(bias, operation, "bias");
    require_same_device(output, bias, operation);
    throw_if(bias.get_rank() != 1 || bias.size() != output.flat_columns(),
             "{}: bias shape does not match the output features.", operation);
    throw_if(bias.get_type() != output.get_type() && !(output.is_bf16() && bias.is_fp32()),
             "{}: bias dtype is incompatible with the output.", operation);

    if (!auxiliary) return;
    if (epilogue == LinearEpilogue::ReluAuxBias) return require_relu_mask(output, *auxiliary, operation);
    require_tensor(*auxiliary, operation, "GELU input");
    require_like(output, *auxiliary, operation);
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

// Whether the batches run one by one, each product threaded by Eigen across
// the team, rather than one per thread. That takes at most a quarter of the
// team in batches and products giving every thread `batches` times Eigen's
// least share, 50,000 multiply-adds. Eigen gives each thread at least four
// rows of a row-major result, so the result needs four rows per thread too:
// a smaller team would shrink libgomp's pool. Eigen threads no product inside
// an active parallel region, and under an inactive one libgomp starts new
// threads for every product it threads, so these run outside any region.
static bool thread_each_product(Index batches, Index rows, Index multiply_adds)
{
    const Index threads = get_threads_number();
    return 4 * batches <= threads && rows >= 4 * threads && multiply_adds >= batches * threads * 50000;
}

static void multiply_cpu(const TensorView& input_a, bool transpose_a,
                         const TensorView& input_b, bool transpose_b,
                         TensorView& output, ProductShape shape, float alpha, float beta)
{
    const Index m = shape.rows, n = shape.columns, k = shape.inner, batches = shape.batches;
    const auto product = [&](Index batch)
    {
        // Only the start of the buffer is guaranteed to be aligned.
        const Map<const MatrixR> a(input_a.as<float>() + batch * m * k, transpose_a ? k : m, transpose_a ? m : k);
        const Map<const MatrixR> b(input_b.as<float>() + batch * k * n, transpose_b ? n : k, transpose_b ? k : n);
        Map<MatrixR> result(output.as<float>() + batch * m * n, m, n);
        // Scaling the result and accumulating into it needs no temporary; Eigen
        // would build one for `alpha * (left * right) + beta * result`.
        const auto gemm = [&](const auto& left, const auto& right)
        {
            if (beta == 0.0f) result.noalias() = alpha * (left * right);
            else
            {
                if (beta != 1.0f) result *= beta;
                result.noalias() += alpha * (left * right);
            }
        };

        if (transpose_a && transpose_b) gemm(a.transpose(), b.transpose());
        else if (transpose_a)           gemm(a.transpose(), b);
        else if (transpose_b)           gemm(a, b.transpose());
        else                            gemm(a, b);
    };

    if (batches == 1) return product(0);

    if (output.size() < 65536 || thread_each_product(batches, m, m * n * k))
    {
        for (Index batch = 0; batch < batches; ++batch) product(batch);
        return;
    }

    #pragma omp parallel for schedule(static)
    for (Index batch = 0; batch < batches; ++batch) product(batch);
}

void multiply(const TensorView& input_a, Transpose transpose_a,
              const TensorView& input_b, Transpose transpose_b,
              TensorView& output, float alpha, float beta)
{
    const bool ta = transpose_a == Transpose::Yes;
    const bool tb = transpose_b == Transpose::Yes;
    const auto dimensions = [](const TensorView& tensor, string_view role, bool transpose)
    {
        require_tensor(tensor, "multiply", role);
        require_float_storage(tensor, "multiply", role);
        throw_if(tensor.get_rank() < 2, "multiply: all tensors must have rank two or greater.");
        const Index rows = tensor.get_shape()[tensor.get_rank() - 2];
        const Index cols = tensor.flat_columns();
        throw_if(rows <= 0 || cols <= 0, "multiply: matrix dimensions must be positive.");
        return transpose ? pair{cols, rows} : pair{rows, cols};
    };

    const auto [m, k] = dimensions(input_a, "first input", ta);
    const auto [inner, n] = dimensions(input_b, "second input", tb);
    const auto [rows, cols] = dimensions(output, "output", false);
    require_same_device(input_a, input_b, "multiply");
    require_same_device(input_a, output, "multiply");
    throw_if(k != inner, "multiply: inner matrix dimensions do not match.");

    const Index rank = input_a.get_rank();
    ProductShape shape{m, n, k, 1};
    if (input_a.is_cuda() && rank > 2 && input_b.get_rank() == 2)
    {
        throw_if(ta, "multiply: a flattened CUDA left operand cannot be transposed.");
        shape.rows = input_a.flat_rows();
        throw_if(cols != n || output.flat_rows() != shape.rows,
                 "multiply: output shape does not match the flattened matrix product.");
    }
    else
    {
        throw_if(rank != input_b.get_rank() || rank != output.get_rank(),
                 "multiply: batched operands and output must have matching ranks.");
        for (Index i = 0; i < rank - 2; ++i)
        {
            const Index extent = input_a.get_shape()[i];
            throw_if(extent != input_b.get_shape()[i] || extent != output.get_shape()[i],
                     "multiply: batch dimensions do not match.");
            shape.batches *= extent;
        }
        throw_if(rows != m || cols != n,
                 "multiply: output matrix dimensions do not match the product.");
    }

    if (shape.batches == 0 || shape.rows == 0) return;
    if (input_a.is_cuda()) return multiply_gpu(input_a, ta, input_b, tb, output, shape, alpha, beta);
    multiply_cpu(input_a, ta, input_b, tb, output, shape, alpha, beta);
}

static void softmax_cpu(const TensorView& input, TensorView& output)
{
    const Index rows = output.flat_rows(), columns = output.flat_columns();
    if (rows == 0) return;
    const Map<const MatrixR> source(input.as<float>(), rows, columns);
    Map<MatrixR> output_matrix(output.as<float>(), rows, columns);
    const bool parallel = output_matrix.size() >= 65536;

    #pragma omp parallel for schedule(static) if(parallel)
    for (Index i = 0; i < rows; ++i)
    {
        const float max_val = source.row(i).maxCoeff();
        output_matrix.row(i).array() = (source.row(i).array() - max_val).exp();
        output_matrix.row(i) /= output_matrix.row(i).sum();
    }
}

static void softmax_forward(const TensorView& input, TensorView& output)
{
    throw_if(output.flat_columns() <= 0, "softmax: the channel dimension must be positive.");
    if (output.is_cuda()) return softmax_gpu(input, output);
    softmax_cpu(input, output);
}

void softmax(TensorView& output)
{
    if (output.empty()) return;
    require_tensor(output, "softmax", "output");
    require_float_storage(output, "softmax", "output");
    softmax_forward(output, output);
}

static void run_softmax_backward(const TensorView& outputs, const TensorView& output_delta,
                                 TensorView& input_delta, float alpha)
{
    const Index rows = input_delta.flat_rows(), columns = input_delta.flat_columns();
    throw_if(columns <= 0, "softmax_backward: the channel dimension must be positive.");
    if (rows == 0) return;
    if (input_delta.is_cuda()) return softmax_backward_gpu(outputs, output_delta, input_delta, alpha);

    const Map<const MatrixR> y(outputs.as<float>(), rows, columns);
    const Map<const MatrixR> dy(output_delta.as<float>(), rows, columns);
    Map<MatrixR> dx(input_delta.as<float>(), rows, columns);

    #pragma omp parallel for schedule(static) if(dx.size() >= 65536)
    for (Index i = 0; i < rows; ++i)
    {
        const auto p = y.row(i), g = dy.row(i);
        const float dot = p.dot(g);
        const auto centered = g.array() - dot;
        if (alpha == 1.0f) dx.row(i).array() = p.array() * centered;
        else dx.row(i).array() = alpha * p.array() * centered;
    }
}

void softmax_backward(const TensorView& outputs, TensorView& delta, float alpha)
{
    if (delta.empty()) return;
    constexpr string_view operation = "softmax_backward";
    require_tensor(outputs, operation, "outputs");
    require_tensor(delta, operation, "delta");
    require_same_device(outputs, delta, operation);
    throw_if(outputs.size() != delta.size() || outputs.flat_columns() != delta.flat_columns(),
             "softmax_backward: outputs and delta must have the same shape.");
    require_float_storage(outputs, operation, "outputs");
    require_float_storage(delta, operation, "delta");
    run_softmax_backward(outputs, delta, delta, alpha);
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

static void activation_forward_cpu(const TensorView& input, TensorView& output, ActivationFunction function)
{
    const Index size = output.size();
    if (size == 0 || try_activation_forward(input, output, function)) return;
    using enum ActivationFunction;
    for_each_activation_chunk(size, [&](Index begin, Index count)
    {
        const Map<const ArrayXf> a(input.as<float>() + begin, count);
        Map<ArrayXf> result(output.as<float>() + begin, count);

        switch (function)
        {
        case Identity:
        case Softmax:
            return;
        case Sigmoid:
            result = (1.0f + (-a).exp()).inverse();
            return;
        case Tanh:
            result = a.tanh();
            return;
        case ReLU:
            result = a.cwiseMax(0.0f);
            return;
        case LeakyReLU:
            result = (a >= 0.0f).select(a, a * LEAKY_RELU_SLOPE);
            return;
        case GELU:
            result = a.unaryExpr([](float x) { return gelu_value(x); });
            return;
        case GELUTanh:
            result = 0.5f * a * (1.0f + (SQRT_2_OVER_PI * (a + GELU_TANH_CUBIC * a * a * a)).tanh());
            return;
        case SiLU:
            result = a / (1.0f + (-a).exp());
            return;
        }
    });
}

// Element by element, so the two deltas may be one buffer.
static void activation_backward_cpu(const TensorView& outputs, const TensorView& output_delta,
                                    TensorView& input_delta, ActivationFunction function)
{
    using enum ActivationFunction;

    const float* const outputs_data = outputs.as<float>();
    const float* const output_delta_data = output_delta.as<float>();
    float* const input_delta_data = input_delta.as<float>();

    for_each_activation_chunk(input_delta.size(), [=](Index begin, Index count)
    {
        const Map<const ArrayXf> y(outputs_data + begin, count);
        const Map<const ArrayXf> d(output_delta_data + begin, count);
        Map<ArrayXf> result(input_delta_data + begin, count);

        switch (function)
        {
        case Identity:
        case Softmax:
            return;
        case Sigmoid:
            result = d * (y * (1.0f - y));
            return;
        case Tanh:
            result = d * (1.0f - y.square());
            return;
        case ReLU:
            result = (y > 0.0f).select(d, 0.0f);
            return;
        case LeakyReLU:
            result = (y >= 0.0f).select(d, d * LEAKY_RELU_SLOPE);
            return;
        case GELU:
            result = d * y.unaryExpr([](float x) { return gelu_derivative(x); });
            return;
        case GELUTanh:
            result = d * y.unaryExpr([](float x) { return gelu_tanh_derivative(x); });
            return;
        case SiLU:
            result = d * y.unaryExpr([](float x) { return silu_derivative(x); });
            return;
        }
    });
}

void activation_forward(TensorView& output, ActivationFunction function)
{
    activation_forward(output, output, function);
}

void activation_forward(const TensorView& input, TensorView& output, ActivationFunction function)
{
    const bool separate = input.get_data() != output.get_data();
    if (!separate && (function == ActivationFunction::Identity || output.empty())) return;

    PROFILE_SCOPE_NAMED(timer, "op:activation_fwd");
    if (profiler::is_enabled()) timer.set_bytes(2.0 * double(output.byte_size()));
    if (function == ActivationFunction::Identity) return copy(input, output);

    constexpr string_view operation = "activation_forward";
    if (separate)
    {
        require_tensor(input, operation, "input");
        require_like(input, output, operation);
    }
    require_tensor(output, operation, "output");
    require_float_storage(output, operation, "output");

    const TensorView& source = separate ? input : output;
    if (function == ActivationFunction::Softmax) return softmax_forward(source, output);
    if (output.is_cuda()) return activation_forward_gpu(separate ? &input : nullptr, output, function);
    activation_forward_cpu(source, output, function);
}

void activation_backward(const TensorView& outputs, TensorView& delta, ActivationFunction function)
{
    activation_backward(outputs, delta, delta, function);
}

void activation_backward(const TensorView& outputs, const TensorView& output_delta,
                         TensorView& input_delta, ActivationFunction function)
{
    const bool separate = output_delta.get_data() != input_delta.get_data();

    if (function == ActivationFunction::Identity)
    {
        if (separate) copy(output_delta, input_delta);
        return;
    }

    PROFILE_SCOPE("op:activation_bwd");
    constexpr string_view operation = "activation_backward";
    require_tensor(outputs, operation, "outputs");
    require_tensor(input_delta, operation, "delta");
    require_like(outputs, input_delta, operation);
    if (separate)
    {
        require_tensor(output_delta, operation, "output delta");
        require_like(outputs, output_delta, operation);
    }
    require_float_storage(outputs, operation, "outputs");
    if (function == ActivationFunction::Softmax)
        return run_softmax_backward(outputs, separate ? output_delta : input_delta, input_delta, 1.0f);
    if (outputs.is_cuda())
        return activation_backward_gpu(outputs, separate ? &output_delta : nullptr, input_delta, function);

    activation_backward_cpu(outputs, output_delta, input_delta, function);
}

static void linear_forward_cpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                               TensorView& output, LinearEpilogue epilogue, bool transposed)
{
    PROFILE_SCOPE_HOST("cpu:linear_fwd");
    const bool relu = epilogue_applies_relu(epilogue);
    if (!transposed && try_linear_forward(input, weights, bias, output, relu)) return;

    auto result = output.as_flat_matrix();
    {
        PROFILE_SCOPE_HOST("cpu:eigen_gemm");
        const auto x = input.as_flat_matrix();
        const auto w = weights.as_matrix();
        if (transposed) result.noalias() = x * w.transpose();
        else            result.noalias() = x * w;
    }
    if (bias.empty() && !relu) return;

    PROFILE_SCOPE_HOST("cpu:eigen_epilogue");
    if (bias.empty()) result.array() = result.array().cwiseMax(0.0f);
    else add_bias_rows(result.data(), bias.as<float>(), 0, result.rows(), result.cols(), relu);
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
        const auto row_blocks = gemm_row_blocks(rows);
        const Index block_rows = get<0>(row_blocks), blocks = get<1>(row_blocks);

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

    if (!weight_gradient.empty())
        weight_gradient.as_matrix().noalias() = input.as_flat_matrix().transpose() * delta;

    if (!input_delta.get_data() || input_delta.empty()) return;

    auto dx = input_delta.as_flat_matrix();
    const auto product = delta * weights.as_matrix().transpose();

    // Eigen evaluates product + addend through a temporary the size of dx;
    // copying the addend first and accumulating onto it does not.
    if (addend) dx = addend->as_flat_matrix();

    if (accumulate || addend) dx.noalias() += product;
    else                      dx.noalias() = product;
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

template<Transpose WeightLayout>
static void run_linear_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                               TensorView& output, LinearEpilogue epilogue,
                               const TensorView& weight_scale, TensorView* auxiliary = nullptr,
                               ActivationFunction activation = ActivationFunction::Identity)
{
    using enum LinearEpilogue;
    constexpr bool transposed = WeightLayout == Transpose::Yes;
    constexpr string_view operation = transposed ? "linear_forward_transposed" : "linear_forward";
    throw_if(transposed && !is_one_of(epilogue, Default, Relu, Bias, ReluBias),
             "linear_forward_transposed: only bias and ReLU epilogues are supported.");

    validate_linear_io(input, weights, output, transposed, operation);
    validate_linear_epilogue(epilogue, bias, output, auxiliary, operation);
    require_optional_tensor(input, weight_scale, operation, "weight scale");
    if (weights.is_int8())
    {
        throw_if(!input.is_cuda() || !input.is_bf16() || !output.is_bf16(),
                 "{}: INT8 weights require CUDA BF16 activations.", operation);
        throw_if(!weight_scale.is_fp32() || weight_scale.get_rank() != 1
                 || weight_scale.size() != output.flat_columns(),
                 "{}: INT8 weights require one FP32 scale per output feature.", operation);
        throw_if(transposed && epilogue != Default, "linear_forward_transposed: INT8 weights take no epilogue.");
    }

    if (input.is_cuda())
        return linear_forward_gpu(input, weights, bias, output, epilogue, auxiliary, weight_scale, activation, transposed);

    linear_forward_cpu(input, weights, bias, output, epilogue, transposed);
    if (activation != ActivationFunction::Identity) activation_forward(output, activation);
}

void linear_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                    TensorView& output, LinearEpilogue epilogue, TensorView* auxiliary,
                    const TensorView& weight_scale, ActivationFunction activation)
{
    run_linear_forward<Transpose::No>(input, weights, bias, output, epilogue, weight_scale, auxiliary, activation);
}

void linear_forward_transposed(const TensorView& input, const TensorView& weights, TensorView& output,
                               const TensorView& weight_scale, const TensorView& bias, LinearEpilogue epilogue)
{
    run_linear_forward<Transpose::Yes>(input, weights, bias, output, epilogue, weight_scale);
}

// "device-timed": choices timed before device::time_on_device are not reused.
string relu_head_choice_name(Index rows, Index inputs, Index hidden, Type type, bool weights_transposed)
{
    const bool bf16 = type == Type::BF16;
#ifdef OPENNN_HAS_CUDA
    const int variants = cutlass_relu_head_variant_count(bf16, weights_transposed);
#else
    const int variants = 0;
#endif
    return format("relu_head {}x{}x{} {}{} variants {} device-timed", rows, inputs, hidden,
                  bf16 ? "bf16" : "fp32", weights_transposed ? " transposed" : "", variants);
}

#ifdef OPENNN_HAS_CUDA

static bool aligned_for_vectors(const void* pointer)
{
    return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

static bool cuda_typed(const TensorView& view, Type type, Index elements)
{
    return view.is_cuda() && view.get_data() && view.get_type() == type && view.size() == elements;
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
    const size_t count = weights.size();
    if (!input.is_cuda() || count < 2 || biases.size() != count || outputs.size() != count)
        return false;

    const Type type = input.get_type();
    if (type != Type::FP32 && type != Type::BF16) return false;

    const Index rows = input.flat_rows();
    const Index input_features = input.flat_columns();
    const Index output_features = weights[0].flat_columns();
    constexpr Index int_limit = numeric_limits<int>::max();
    if (rows <= 0 || rows > int_limit || input_features > int_limit || output_features <= 0 || output_features > int_limit)
        return false;

    const auto aligned = [type](const TensorView& view, Index elements)
    {
        return cuda_typed(view, type, elements) && aligned_for_vectors(view.get_data());
    };
    if (!aligned(input, rows * input_features)) return false;
    for (size_t i = 0; i < count; ++i)
        if (weights[i].get_rank() != 2 || weights[i].get_shape()[0] != input_features
            || !aligned(weights[i], input_features * output_features)
            || !aligned(biases[i], output_features) || !aligned(outputs[i], rows * output_features))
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

// The bias a product's epilogue reads: in a bf16 product an fp32 bias is converted.
static const void* gemm_bias(const TensorView& bias, bool bf16_product)
{
    return bf16_product && bias.get_data() && bias.is_fp32()
        ? data_for_gemm_dtype(bias, Type::BF16, device::GraphWorkspaceKind::Bf16Gradient)
        : bias.get_data();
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

    // A bias may be missing, and in bf16 it may be kept in fp32 like the layers'.
    const auto bias_serves = [&](const TensorView& view, Index elements) {
        return view.empty() || (view.is_cuda() && view.size() == elements
                                && (view.get_type() == type || view.is_fp32()));
    };
    return weights.get_rank() == 2 && weights.get_shape()[0] == inputs
        && cuda_typed(weights, type, inputs * hidden) && cuda_typed(head_weights, type, hidden)
        && cuda_typed(output, type, rows) && bias_serves(bias, hidden) && bias_serves(head_bias, 1);
}

// Whether layers of this type are fused at all.
static bool relu_head_fuses(Type type)
{
    return type == Type::BF16 || (type == Type::FP32 && device::allow_tf32());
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
        || !aligned_for_vectors(scratch.get_data()))
        return 0;

    return cutlass_relu_head_variant_count(input.is_bf16(), weights_transposed);
}

bool fp32_inference_weights_transposed()
{
    return device::cuda_compute_capability() >= 90 && device::allow_tf32();
}

bool relu_head_reads_transposed_weights(Type type)
{
    return relu_head_fuses(type) && cutlass_relu_head_variant_count(type == Type::BF16, true) > 0;
}

Index relu_head_remembered_scratch_bytes(Index rows, Index inputs, Index hidden, Type type,
                                         bool weights_transposed)
{
    // Without a fused kernel to run there are no partials to make room for.
    if (rows <= 0 || hidden <= 0 || !relu_head_fuses(type)
        || cutlass_relu_head_variant_count(type == Type::BF16, weights_transposed) == 0)
        return 0;

    const optional<int> verdict =
        device::remembered_choice(relu_head_choice_name(rows, inputs, hidden, type, weights_transposed));
    return verdict && *verdict >= 0 ? relu_head_partial_bytes(rows, hidden) : 0;
}

bool relu_head_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                       const TensorView& head_weights, const TensorView& head_bias,
                       ActivationFunction head_activation, TensorView& scratch, TensorView& output,
                       const function<void()>& run_in_turn, bool weights_transposed)
{
    const int variants = relu_head_variants(input, weights, bias, head_weights, head_bias, scratch, output,
                                            weights_transposed);
    if (variants == 0) return false;

    const int rows = to_int(input.flat_rows());
    const int inputs = to_int(input.flat_columns());
    const int hidden = to_int(weights.flat_columns());
    const bool bf16 = input.is_bf16();
    const void* const hidden_bias = gemm_bias(bias, bf16);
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
    //
    // The trace's times are each fused variant's, Ampere's tiles and then
    // Hopper's, and last the unfused layers'. A remembered fused verdict times
    // the tiles against tile 0 alone: the unfused layers do not run, so their
    // time is inf.
    static thread_local vector<pair<tuple<int, int, int, bool, bool>, int>> choices;
    const int variant = device::kept_choice(choices, tuple{rows, inputs, hidden, bf16, weights_transposed},
                                            run_in_turn ? -1 : 0, [&]
    {
        const string problem = format("rows={} inputs={} hidden={} {}{}{}", rows, inputs, hidden,
                                      bf16 ? "bf16" : "tf32", weights_transposed ? " transposed weights" : "",
                                      run_in_turn ? "" : " remembered fused");
        vector<float> milliseconds;
        constexpr float margin = 0.97f;
        const int verdict = run_in_turn
            ? device::fastest_variant(run_in_turn, run_fused, variants, margin, &milliseconds)
            : device::fastest_variant([&] { run_fused(0); }, run_fused, variants, numeric_limits<float>::max(),
                                      &milliseconds);
        if (run_in_turn)
            device::remember_choice(relu_head_choice_name(rows, inputs, hidden, input.get_type(), weights_transposed),
                                    verdict);
        else
            milliseconds.back() = numeric_limits<float>::infinity();
        device::log_kernel_choice("ReLU head", problem,
                                  verdict >= 0 ? cutlass_relu_head_variant_name(verdict, weights_transposed)
                                               : "unfused layers",
                                  milliseconds);
        return verdict;
    });
    return variant >= 0 && run_fused(variant);
}

#else

bool linear_forward_batched(const TensorView&, span<const TensorView>, span<const TensorView>,
                            span<const TensorView>) { return false; }
bool fp32_inference_weights_transposed() { return false; }
bool relu_head_reads_transposed_weights(Type) { return false; }
Index relu_head_remembered_scratch_bytes(Index, Index, Index, Type, bool) { return 0; }
bool relu_head_forward(const TensorView&, const TensorView&, const TensorView&, const TensorView&,
                       const TensorView&, ActivationFunction, TensorView&, TensorView&,
                       const function<void()>&, bool) { return false; }

#endif

static void require_bias_gradient(const TensorView& delta, const TensorView& gradient, string_view operation)
{
    require_tensor(gradient, operation, "bias gradient");
    require_same_device(delta, gradient, operation);
    throw_if(!gradient.is_fp32() || gradient.get_rank() != 1 || gradient.size() != delta.flat_columns(),
             "{}: bias gradient must be an FP32 feature vector.", operation);
}

void linear_backward(const TensorView& output_delta, const TensorView& input, const TensorView& weights,
                     const TensorView& weight_gradient, const TensorView& bias_gradient,
                     TensorView& input_delta, bool accumulate_input_delta,
                     const LinearBackwardOptions& options)
{
    constexpr string_view operation = "linear_backward";
    const TensorView* addend = options.addend && !options.addend->empty() ? options.addend : nullptr;
    bool* const fused_input_relu = options.fused_input_relu;
    if (fused_input_relu) *fused_input_relu = false;
    const TensorView* input_bias_gradient =
        fused_input_relu && options.input_bias_gradient && !options.input_bias_gradient->empty()
            ? options.input_bias_gradient : nullptr;
    validate_linear_io(input, weights, output_delta, false, operation);
    throw_if(weights.is_int8(), "linear_backward: INT8 weights are inference-only.");

    if (!weight_gradient.empty() || !bias_gradient.empty())
    {
        require_tensor(weight_gradient, operation, "weight gradient");
        require_same_device(input, weight_gradient, operation);
        require_same_shape(weights, weight_gradient, operation);
        throw_if(!weight_gradient.is_fp32(), "linear_backward: weight gradient must use FP32 storage.");
        if (!bias_gradient.empty()) require_bias_gradient(output_delta, bias_gradient, operation);
    }

    if (!input_delta.empty())
    {
        require_tensor(input_delta, operation, "input delta");
        require_like(input, input_delta, operation);
    }

    if (addend)
    {
        require_tensor(*addend, operation, "input delta addend");
        require_like(input_delta, *addend, operation);
        throw_if(accumulate_input_delta || input_delta.empty(),
                 "linear_backward: the input delta addend needs a non-accumulating input delta.");
    }

    if (input_bias_gradient) require_bias_gradient(input, *input_bias_gradient, operation);

    if (output_delta.is_cuda())
        return linear_backward_gpu(output_delta, input, weights, weight_gradient, bias_gradient,
                                   input_delta, accumulate_input_delta,
                                   {addend, fused_input_relu, input_bias_gradient});
    linear_backward_cpu(output_delta, input, weights, weight_gradient, bias_gradient,
                        input_delta, accumulate_input_delta, addend);
}

#ifdef OPENNN_HAS_CUDA

constexpr Index int8_dequant_budget_bytes = Index(32) * 1024 * 1024;

TensorView dequantize_int8_weights(const TensorView& weights, const TensorView& scale,
                                   Index rows, bool scale_by_row)
{
    throw_if(scale.empty(), "dequantize_int8_weights: INT8 weights need a scale vector.");

    bfloat16* const dequantized = ensure_int8_dequant_workspace(weights.size());
    w8_dequant_cuda<bfloat16>(rows, weights.size() / rows, scale_by_row,
                              weights.as<int8_t>(), scale.as<float>(), dequantized);
    return TensorView(dequantized, weights.get_shape(), Type::BF16, Device::CUDA);
}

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

static void copy_gpu(const TensorView& source, TensorView& destination)
{
    device::copy_async(destination.get_data(), source.get_data(), source.byte_size(),
                       device::CopyKind::DeviceToDevice,
                       device::get_compute_stream());
}

static void add_gpu(const TensorView& input_1, const TensorView& input_2, TensorView& output)
{
    output.dispatch([&]<typename T>()
    {
        add_cuda(output.size(), input_1.as<T>(), input_2.as<T>(), output.as<T>());
    });
}

static void multiply_gpu(const TensorView& input_a, bool transpose_a,
                         const TensorView& input_b, bool transpose_b,
                         TensorView& output, ProductShape shape, float alpha, float beta)
{
    const auto [m, n, k, batches] = shape;
    // cuBLAS reads the row-major product as its column-major transpose.
    gemm_strided_batched_cuda(transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                              transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                              to_int(n), to_int(m), to_int(k),
                              input_b.get_data(), input_b.cuda_dtype(), to_int(input_b.flat_columns()), k * n,
                              input_a.get_data(), input_a.cuda_dtype(), to_int(input_a.flat_columns()), m * k,
                              output.get_data(), output.cuda_dtype(), to_int(n), m * n,
                              to_int(batches), alpha, beta);
}

template<typename Apply>
static void for_each_softmax_chunk(const TensorView& reference, Apply apply)
{
    const Index channels = reference.get_shape().back();
    const Index rows = reference.size() / channels;
    constexpr Index limit = numeric_limits<int>::max();
    throw_if(channels > limit, "softmax: one row exceeds the cuDNN descriptor limit.");
    const Index max_rows = limit / channels;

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

static void softmax_gpu(const TensorView& input, TensorView& output)
{
    for_each_softmax_chunk(output, [&](Index first, Index count)
    {
        const TensorView chunk = softmax_chunk(output, first, count);
        const auto descriptor = chunk.get_descriptor();
        CHECK_CUDNN(cudnnSoftmaxForward(device::get_cudnn_handle(),
                                        CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL,
                                        &one, descriptor, softmax_chunk(input, first, count).get_data(),
                                        &zero, descriptor, chunk.get_data()));
    });
}

static void softmax_backward_gpu(const TensorView& outputs, const TensorView& output_delta,
                                 TensorView& input_delta, float alpha)
{
    for_each_softmax_chunk(input_delta, [&](Index first, Index count)
    {
        const TensorView y = softmax_chunk(outputs, first, count);
        const TensorView dx = softmax_chunk(input_delta, first, count);
        const auto descriptor = dx.get_descriptor();
        CHECK_CUDNN(cudnnSoftmaxBackward(device::get_cudnn_handle(),
                                         CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL,
                                         &alpha, y.get_descriptor(), y.get_data(),
                                         descriptor, softmax_chunk(output_delta, first, count).get_data(),
                                         &zero, descriptor, dx.get_data()));
    });
}

// output = activation(input), or in place when there is no input.
static void activation_forward_gpu(const TensorView* input, TensorView& output, ActivationFunction function)
{
    output.dispatch([&]<typename T>()
    {
        const T* const source = input ? input->as<T>() : nullptr;
        activation_forward_cuda<T>(output.size(), source, output.as<T>(), static_cast<int>(function));
    });
    device::check_last_error();
}

// A null output_delta works in place on input_delta.
static void activation_backward_gpu(const TensorView& outputs, const TensorView* output_delta,
                                    TensorView& input_delta, ActivationFunction function)
{
    input_delta.dispatch([&]<typename T>()
    {
        activation_backward_cuda<T>(input_delta.size(), outputs.as<T>(),
                                    output_delta ? output_delta->as<T>() : nullptr,
                                    input_delta.as<T>(), static_cast<int>(function));
    });

    device::check_last_error();
}

constexpr Index gemm_row_chunk = 16384;

using ProductKey = tuple<int, int, int, LinearEpilogue>;
using ChunkKey = tuple<int, int, int, LinearEpilogue, DeviceDataType, bool>;

// What a kernel-choice trace says of each LinearEpilogue, in its order.
constexpr string_view epilogue_flags[] = {"", " relu", " bias", " bias relu", " bias relu mask",
                                          " bias gelu aux", " bias gradient"};
static_assert(std::size(epilogue_flags) == size_t(LinearEpilogue::BiasGradient) + 1);

// An fp32 product may also run on CUTLASS's TF32 tiles (cutlass_linear.cu),
// timed once per shape against the cuBLASLt plan. A short timing lead need not
// survive a power-limited card, whose clock falls with the tile that draws
// more, so a tile must save a tenth of the time. False leaves it to cuBLASLt.
static bool cutlass_linear_forward_timed(int rows, int inputs, int outputs, const void* input, void* output,
                                         const TensorView& weights, const TensorView& bias,
                                         LinearEpilogue epilogue, const auto& run_lt)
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

    const int variants = cutlass_linear_variant_count();
    if (variants == 0) return false;

    // The trace's times are each tile's, in cutlass_linear.cu's order, and
    // then the cuBLASLt plan's.
    static thread_local vector<pair<ProductKey, int>> choices;
    const int variant = device::kept_choice(choices, {rows, inputs, outputs, epilogue}, -1, [&]
    {
        constexpr float margin = 0.9f;
        vector<float> milliseconds;
        const int chosen = device::fastest_variant(run_lt, run, variants, margin, &milliseconds);
        device::log_kernel_choice("TF32 linear",
                                  format("rows={} inputs={} outputs={} fp32{}", rows, inputs, outputs,
                                         epilogue_flags[size_t(epilogue)]),
                                  chosen >= 0 ? format("CUTLASS TF32 tile {}", chosen) : "cuBLASLt", milliseconds);
        return chosen;
    });
    return variant >= 0 && run(variant);
}

// Splitting a tall product into gemm_row_chunk rows came out of a sweep on the
// desktop's card, and whether it pays depends on the card as much as on the
// shape: on an RTX 3060 Laptop the HIGGS benchmark's 65,536 x 1,024 x 1,024
// fp32 layer ran 9.8% faster whole. Each shape is therefore timed once both
// ways, outside capture, and kept; until then it is chunked, as it always was,
// and so is a shape the library refuses whole. Chunking, more launches and
// more tails, must win by a margin.
static bool chunk_tall_product(const ChunkKey& key, const auto& chunked, const auto& whole)
{
    // The trace's times are the chunked product's and then the whole one's;
    // a shape the library refuses whole is chunked, with no times.
    const auto trace = [&key](int chunk, span<const float> milliseconds)
    {
        const auto [rows, inputs, outputs, epilogue, type, transposed] = key;
        device::log_kernel_choice("row chunking",
                                  format("rows={} inputs={} outputs={} {}{}{}", rows, inputs, outputs,
                                         type == CUDA_R_16BF ? "bf16" : "fp32",
                                         epilogue_flags[size_t(epilogue)],
                                         transposed ? " transposed weights" : ""),
                                  chunk ? format("{}-row chunks", gemm_row_chunk) : "whole product",
                                  milliseconds);
        return chunk;
    };

    static thread_local vector<pair<ChunkKey, int>> choices;
    return device::kept_choice(choices, key, 1, [&]
    {
        try
        {
            whole();
        }
        catch (const runtime_error&)
        {
            device::reset_last_error();
            return trace(1, {});
        }

        constexpr float margin = 0.97f;
        vector<float> milliseconds;
        const bool chunk = device::fastest_variant(whole, [&](int) { chunked(); return true; }, 1, margin,
                                                   &milliseconds) == 0;
        return trace(chunk ? 1 : 0, milliseconds);
    }) != 0;
}

// A bf16 contraction of at most 32 is an output write, not a GEMM; the
// small-K kernel keeps it at the write floor where cuBLASLt's align2 kernel
// for a 28-wide input does not (kernel_linear.cu). In training it
// also writes the ReLU bitmask the layer's backward reads. Returns false when
// the product is not one it runs.
static bool small_k_linear_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                   TensorView& output, LinearEpilogue epilogue, TensorView* auxiliary)
{
    if (epilogue == LinearEpilogue::GeluAuxBias) return false;

    return small_k_linear_forward_cuda(to_int(input.flat_rows()), to_int(input.flat_columns()),
                                       to_int(output.flat_columns()), input.get_data(), weights.get_data(),
                                       bias.empty() ? nullptr : bias.get_data(), !bias.empty() && bias.is_fp32(),
                                       output.get_data(), epilogue_applies_relu(epilogue),
                                       auxiliary ? auxiliary->get_data() : nullptr,
                                       device::get_compute_stream());
}

// weights_transposed: the weights are held [outputs, inputs], and cuBLASLt
// reads them transposed; the kernels of OpenNN's own read only [inputs, outputs].
static void linear_forward_lt_gpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                  TensorView& output, LinearEpilogue epilogue,
                                  TensorView* auxiliary, bool weights_transposed = false)
{
    const int input_columns  = to_int(input.flat_columns());
    const int output_columns = to_int(output.get_shape().back());
    const int total_rows     = to_int(input.flat_rows());

    // The small-K kernel consumes BF16 directly, including an optional ReLU mask.
    const bool native_bf16 = !weights_transposed && input.is_bf16() && weights.is_bf16();
    if (native_bf16 && small_k_linear_forward(input, weights, bias, output, epilogue, auxiliary))
        return;

    const void* input_for_gemm = data_for_gemm_dtype(input, weights.get_type());
    const void* bias_for_gemm = gemm_bias(bias, output.is_bf16());
    const cudaDataType_t io_type = output.cuda_dtype();
    const bool narrow_k_applies = native_bf16 && !auxiliary && epilogue_adds_bias(epilogue) && bias.is_bf16();
    const bool fp32_product = !weights_transposed && !auxiliary && weights.is_fp32();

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
                auxiliary ? auxiliary->get_data() : nullptr);
        };

        if (!fp32_product
            || !cutlass_linear_forward_timed(rows, input_columns, output_columns, row_input, row_output,
                                             weights, bias, epilogue, run_lt))
            run_lt();
    };

    const char* const input_base = static_cast<const char*>(input_for_gemm);
    char* const output_base = static_cast<char*>(output.get_data());

    const auto run_whole = [&] { run_rows(total_rows, input_base, output_base); };

    constexpr Index chunk = gemm_row_chunk;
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
        if (!auxiliary && total_rows > chunk
            && chunk_tall_product({total_rows, input_columns, output_columns,
                                   epilogue, io_type, weights_transposed},
                                  run_chunked, run_whole))
            run_chunked();
        else
            run_whole();
    }
    catch (const runtime_error& e)
    {
        if (epilogue == LinearEpilogue::GeluAuxBias)
        {
            linear_forward_lt_gpu(input, weights, bias, *auxiliary,
                                  LinearEpilogue::Bias, nullptr, weights_transposed);
            return activation_forward_gpu(auxiliary, output, ActivationFunction::GELUTanh);
        }

        throw runtime_error(format("cuBLASLt GEMM {}x{}x{} ({}) failed: {}",
                                   output_columns, total_rows, input_columns,
                                   output.is_bf16() ? "bf16" : "fp32", e.what()));
    }
}

static bool single_output_layer_shape(const TensorView& input, const TensorView& weights, Index lanes)
{
    if (weights.get_shape().back() != 1) return false;
    if (input.get_type() != weights.get_type()) return false;

    const Index per_vector = Index(16) / Index(type_bytes(input.get_type()));
    if (input.flat_columns() % (lanes * per_vector) != 0) return false;

    return aligned_for_vectors(input.get_data()) && aligned_for_vectors(weights.get_data());
}

static void linear_forward_int8_gpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                    TensorView& output, LinearEpilogue epilogue, TensorView* auxiliary,
                                    const TensorView& weight_scale, bool transposed)
{
    const Index rows = input.flat_rows();
    const Index in_features = input.flat_columns();
    const Index out_features = output.flat_columns();

    // GEMV reads a BF16 bias or none. Large ordinary weights also use it
    // to stay within the workspace budget. Transposed weights can be tiled.
    const bool fp32_bias = bias.get_data() && !bias.is_bf16();
    const bool direct = (rows <= W8A16_MAX_M || (!transposed && weights.byte_size() > int8_dequant_budget_bytes))
                     && is_one_of(epilogue, LinearEpilogue::Default, LinearEpilogue::Bias) && !fp32_bias;

    // Trace the first 64 shapes per layout and thread.
    if (logging::enabled(logging::Level::Debug))
    {
        static thread_local std::set<tuple<Index, Index, Index, int, bool>> traced[2];
        auto& seen = traced[transposed];
        if (seen.size() < 64 && seen.emplace(rows, in_features, out_features, int(epilogue), fp32_bias).second)
            device::log_kernel_choice("INT8 linear",
                                      format("rows={} inputs={} outputs={} int8{} weights{}{}", rows, in_features,
                                             out_features, transposed ? " transposed" : "",
                                             epilogue_flags[size_t(epilogue)], fp32_bias ? " fp32 bias" : ""),
                                      direct ? "W8A16 GEMV" : transposed ? "dequantized tiles and GEMM"
                                                                          : "dequantize and GEMM");
    }

    if (direct)
        return w8a16_linear_rows(rows, in_features, out_features, transposed,
                                 input.as<bfloat16>(), weights.as<int8_t>(), weight_scale.as<float>(),
                                 epilogue == LinearEpilogue::Bias ? bias.as<bfloat16>() : nullptr,
                                 output.as<bfloat16>());

    if (!transposed)
        return linear_forward_lt_gpu(input, dequantize_int8_weights(weights, weight_scale, in_features, false),
                                     bias, output, epilogue, auxiliary);

    const Index tile_rows = min(out_features,
        max(Index(1), int8_dequant_budget_bytes / (in_features * Index(sizeof(bfloat16)))));
    bfloat16* dequantized = ensure_int8_dequant_workspace(tile_rows * in_features);

    for (Index j0 = 0; j0 < out_features; j0 += tile_rows)
    {
        const Index tile = min(tile_rows, out_features - j0);
        w8_dequant_cuda<bfloat16>(tile, in_features, true,
                                  weights.as<int8_t>() + j0 * in_features,
                                  weight_scale.as<float>() + j0, dequantized);
        gemm_strided_batched_cuda(CUBLAS_OP_T, CUBLAS_OP_N,
                                  to_int(tile), to_int(rows), to_int(in_features),
                                  dequantized, CUDA_R_16BF, to_int(in_features), 0,
                                  input.get_data(), CUDA_R_16BF, to_int(in_features), 0,
                                  output.as<bfloat16>() + j0, CUDA_R_16BF, to_int(out_features), 0,
                                  1);
    }
}

static void linear_forward_gpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                               TensorView& output, LinearEpilogue epilogue,
                               TensorView* auxiliary, const TensorView& weight_scale,
                               ActivationFunction fused_activation, bool transposed)
{
    PROFILE_SCOPE((transposed ? "op:linear_fwd_t " : "op:linear_fwd ") + to_string(output.flat_columns()) + "x"
                  + to_string(input.flat_columns()) + "x" + to_string(input.flat_rows()));

    if (!transposed && is_one_of(epilogue, LinearEpilogue::Default, LinearEpilogue::Bias)
        && (!bias.get_data() || bias.get_type() == input.get_type()) && single_output_layer_shape(input, weights, 1))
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

    if (weights.is_int8())
        linear_forward_int8_gpu(input, weights, bias, output, epilogue, auxiliary, weight_scale, transposed);
    else if (transposed && epilogue == LinearEpilogue::Default)
        return multiply_gpu(input, false, weights, true, output,
                            {input.flat_rows(), output.flat_columns(), input.flat_columns(), 1}, 1.0f, 0.0f);
    else
        linear_forward_lt_gpu(input, weights, bias, output, epilogue, auxiliary, transposed);

    if (fused_activation != ActivationFunction::Identity)
        activation_forward_gpu(nullptr, output, fused_activation);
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

// A staged weight gradient with a long contraction and few output tiles -- a
// first layer over a handful of features, whose rows are not 16-byte
// multiples -- leaves cuBLAS a narrow kernel on a few blocks: four on an H100
// for 28 x 1024 over 8192 rows, a twentieth of the training step. Split along
// the rows, the slices' products run side by side in FP32 and one pass adds
// them in slice order, storing the FP32 gradient the cast would have. Timed
// once per shape against the staged product, the untimed choice.
static bool split_weight_gradient(int outputs, int inputs, int rows, DeviceDataType dtype,
                                  const void* output_delta, const void* input, float* weight_gradient,
                                  const auto& staged_product)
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

    // The trace's times are each split's, into 4, 8, 16, 32 and 64 slices, and
    // then the staged product's.
    static thread_local vector<pair<tuple<int, int, int, DeviceDataType>, int>> choices;
    const int variant = device::kept_choice(choices, {outputs, inputs, rows, dtype}, -1, [&]
    {
        constexpr float margin = 0.9f;
        vector<float> milliseconds;
        const int chosen = device::fastest_variant(staged_product, run_split, variants, margin, &milliseconds);
        device::log_kernel_choice("split weight gradient",
                                  format("outputs={} inputs={} rows={} {}", outputs, inputs, rows,
                                         dtype == CUDA_R_16BF ? "bf16" : "fp32"),
                                  chosen >= 0 ? format("{} row slices", 4 << chosen) : "staged product", milliseconds);
        return chosen;
    });
    return variant >= 0 && run_split(variant);
}

// The one-output layer's backward as one reduction kernel; it also applies
// the input's ReLU derivative when the options ask for it. Returns false
// when the kernel declines the shape.
static bool single_output_linear_backward(const TensorView& output_delta, const TensorView& input,
                                          const TensorView& weights, const TensorView& weight_gradient,
                                          float* bias_gradient, TensorView* input_delta, bool accumulate,
                                          const LinearBackwardOptions& options)
{
    if (accumulate || options.addend || !single_output_layer_shape(input, weights, 32)
        || (input_delta && !aligned_for_vectors(input_delta->get_data())))
        return false;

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
    const bool has_dw = !weight_gradient.empty();
    float* const db = bias_gradient.empty() ? nullptr : bias_gradient.as<float>();

    if (has_dw && single_output_linear_backward(output_delta, input, weights, weight_gradient, db,
                                                has_dx ? &input_delta : nullptr, accumulate, options))
        return;

    const int rows = to_int(input.flat_rows());
    const int inputs = to_int(input.flat_columns());
    const int outputs = to_int(output_delta.flat_columns());

    const auto dtype = output_delta.cuda_dtype();
    const auto shape = [&] { return format("{}x{}x{}", outputs, inputs, rows); };

    const auto compute_parameter_gradients = [&]
    {
        const void* x = data_for_gemm_dtype(input, weights.get_type());
        const auto epilogue = db ? LinearEpilogue::BiasGradient : LinearEpilogue::Default;

        PROFILE_SCOPE("op:linear_bwd_wgrad " + shape());
        const auto direct_product = [&]
        {
            run_lt_matmul_cached(outputs, inputs, rows, CUBLAS_OP_N, CUBLAS_OP_T, epilogue,
                                 output_delta.get_data(), x, weight_gradient.get_data(), db,
                                 dtype, dtype, CUDA_R_32F);
        };
        if (!output_delta.is_bf16()) return direct_product();

        // Remember only BF16 products whose direct FP32 store actually failed.
        static thread_local set<ProductKey> declined;
        const ProductKey key{outputs, inputs, rows, epilogue};
        if (!stage_bf16_weight_gradient(outputs, inputs, rows) && !declined.contains(key))
        {
            try
            {
                return direct_product();
            }
            catch (const exception&)
            {
                declined.insert(key);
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

        // The atomic bias reductions here and below need a zeroed destination:
        // a kernel node on the compute stream under capture. cuDNN's fill
        // launched 1,024 blocks for a 1,024-value vector, 1.7 us of an H100 dense step.
        zero_floats_cuda(bias_gradient.size(), db);
        bias_grad_sum_cuda<bfloat16>(rows, outputs, output_delta.as<bfloat16>(), db);
    };

    if (has_dw) compute_parameter_gradients();

    if (!has_dx) return;

    PROFILE_SCOPE("op:linear_bwd_dx " + shape());

    // Accumulating adds the product to input_delta in place, C read from D;
    // the plan is tuned into a destination of its own (autotune_matmul_plan).
    // Otherwise an addend, when there is one, is C.
    const void* const addend = accumulate ? input_delta.get_data()
                             : options.addend ? options.addend->get_data() : nullptr;

    run_lt_matmul_cached(inputs, rows, outputs, CUBLAS_OP_T, CUBLAS_OP_N, LinearEpilogue::Default,
                         weights.get_data(), output_delta.get_data(), input_delta.get_data(),
                         nullptr, dtype, dtype, input_delta.cuda_dtype(), nullptr,
                         addend, 1.0f, addend ? 1.0f : 0.0f);
}

#else

#define OPENNN_STUB_GPU_OP(name, sig) OPENNN_CUDA_STUB(void, name, sig)
OPENNN_GPU_OPS(OPENNN_STUB_GPU_OP)
#undef OPENNN_STUB_GPU_OP

#endif

bool relu_backward_bias_gradient(const TensorView& outputs, TensorView& delta,
                                 const TensorView& bias_gradient, const TensorView* mask)
{
#ifdef OPENNN_HAS_CUDA
    if (!delta.is_cuda() || outputs.empty() || bias_gradient.empty()) return false;

    constexpr string_view operation = "relu_backward_bias_gradient";
    require_tensor(delta, operation, "delta");
    require_tensor(outputs, operation, "outputs");
    require_like(outputs, delta, operation);
    require_fp32_or_bf16(delta, operation, "delta");
    require_bias_gradient(delta, bias_gradient, operation);
    const bool use_mask = mask && !mask->empty() && delta.is_bf16();
    if (use_mask) require_relu_mask(delta, *mask, operation);

    const Index rows = delta.flat_rows(), features = delta.flat_columns();
    float* const db = bias_gradient.as<float>();
    zero_floats_cuda(features, db);
    if (use_mask && relu_mask_backward_bias_grad_cuda(rows, features, mask->as<uint8_t>(), delta.as<bfloat16>(), db))
        return true;

    delta.dispatch([&]<typename T>() {
        relu_backward_bias_grad_cuda<T>(rows, features, outputs.as<T>(), delta.as<T>(), db);
    });
    return true;
#else
    (void)outputs; (void)delta; (void)bias_gradient; (void)mask;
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
