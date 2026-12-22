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
#include <mutex>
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

// Column sums, threaded. The serial `colwise().sum()` Eigen gives you reads
// the whole delta -- 16 MiB at batch 4096 by 1024 -- at one core's bandwidth,
// about 6.7 GB/s here, which made the bias gradient 9.5% of a training step
// for arithmetic that is pure streaming. Each block reduces into its own
// scratch row and one serial pass adds those up: `columns` is a layer width,
// so both the scratch and the final reduction are negligible beside the read
// they parallelise.
static void column_sums(const float* const __restrict values, float* const __restrict sums,
                        Index rows, Index columns, Index first, Index last)
{
    for (Index j = 0; j < columns; j++) sums[j] = 0.0f;

    for (Index i = first; i < last; i++)
    {
        const float* const row = values + i * columns;

        for (Index j = 0; j < columns; j++) sums[j] += row[j];
    }
}

// Eigen unless the application asked for MKL. A plain build has no MKL paths
// to reach, and a build that does have them still waits to be told.
static bool mkl_dispatch_enabled()
{
    return Configuration::instance().get_blas() == Blas::Mkl;
}

static Index gemm_block_rows(Index rows, Index threads)
{
    static const Index requested_rows = []
    {
        const char* const requested = getenv("OPENNN_GEMM_BLOCK");

        return requested ? Index(atoll(requested)) : 0;
    }();

    if (requested_rows > 0) return requested_rows;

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


static bool try_activation_forward(TensorView& output, ActivationFunction function)
{
    if (!mkl_dispatch_enabled()) return false;

    if (function != ActivationFunction::Tanh || !output.is_fp32()) return false;

    float* values = output.as<float>();
    const int size = to_int(output.size());

    vsTanh(size, values, values);

    return true;
}

static atomic<long long> mkl_linear_calls{0};
static atomic<long long> mkl_linear_refusals{0};

struct MklLinearReport
{
    ~MklLinearReport()
    {
        if (getenv("OPENNN_MKL_REPORT"))
            logging::info() << "mkl_linear_forward_calls=" << mkl_linear_calls.load()
                            << " refusals=" << mkl_linear_refusals.load() << '\n';
    }
};

static MklLinearReport mkl_linear_report;

enum class GemmParallelism { Mkl, Pool, Omp, Contract };

// Which threads run the row blocks of a GEMM. The process has two pools --
// Eigen's, for tensor expressions, and libgomp's, for `#pragma omp`, MKL's
// threaded calls and oneDNN -- and the blocks go to libgomp's on purpose.
//
// The two pools share the cores, and libgomp's workers spin at a barrier
// after every region (300,000 iterations by default, several milliseconds).
// With the GEMM on Eigen's pool the last dense layer's MKL `sgemv`, the one
// OpenMP region in a dense inference batch, wakes fifteen workers that then
// spin through the next batch's GEMM on the same logical CPUs: 62% of the
// process's samples were `do_spin`, and the cell read 117k samples/s
// against 222k with the spin disabled. On libgomp's pool the spinners and
// the workers are the same threads, so the GEMM reads 221k spinning and
// 217k not spinning, and training 70.0k against 69.2k -- while the Eigen
// pool would have read 55.9k spinning. `OPENNN_GEMM_MODE=contract` (Eigen
// contraction, fused bias) and `pool` (Eigen pool, MKL blocks) remain for
// measuring against.
static GemmParallelism gemm_parallelism()
{
    static const GemmParallelism mode = []
    {
        const char* const requested = getenv("OPENNN_GEMM_MODE");
        if (!requested) return GemmParallelism::Omp;
        if (string(requested) == "pool") return GemmParallelism::Pool;
        if (string(requested) == "mkl") return GemmParallelism::Mkl;
        if (string(requested) == "contract") return GemmParallelism::Contract;
        return GemmParallelism::Omp;
    }();

    return mode;
}

struct BiasRelu
{
    const float* bias = nullptr;
    bool relu = true;

    template<typename Index, typename Scalar>
    void operator()(const Eigen::internal::blas_data_mapper<Scalar, Index, Eigen::ColMajor>& output,
                    const Eigen::TensorContractionParams& params,
                    Index i, Index j, Index rows, Index columns) const
    {
        EIGEN_UNUSED_VARIABLE(params);
        EIGEN_UNUSED_VARIABLE(j);

        for (Index column = 0; column < columns; ++column)
            for (Index row = 0; row < rows; ++row)
            {
                const float value = output(row, column) + bias[i + row];
                output(row, column) = relu && value < 0.0f ? 0.0f : value;
            }
    }
};

class ContractionScratch final : public Eigen::Allocator
{
public:

    ~ContractionScratch() override
    {
        for (const auto& block : blocks)
            Eigen::internal::aligned_free(block.first);
    }

    void* allocate(size_t bytes) const override
    {
        const lock_guard<mutex> lock(guard);

        for (size_t i = 0; i < free_list.size(); ++i)
            if (blocks.at(free_list[i]) >= bytes)
            {
                void* const reused = free_list[i];
                free_list[i] = free_list.back();
                free_list.pop_back();

                return reused;
            }

        void* const fresh = Eigen::internal::aligned_malloc(bytes);
        if (fresh) blocks.emplace(fresh, bytes);

        return fresh;
    }

    void deallocate(void* buffer) const override
    {
        if (!buffer) return;

        const lock_guard<mutex> lock(guard);

        if (blocks.count(buffer)) free_list.push_back(buffer);
        else                      Eigen::internal::aligned_free(buffer);
    }

private:

    mutable mutex guard;
    mutable unordered_map<void*, size_t> blocks;
    mutable vector<void*> free_list;
};

static Eigen::ThreadPoolDevice contraction_device()
{
    static ContractionScratch scratch;
    return Eigen::ThreadPoolDevice(get_device().getPool(),
                                   get_device().numThreads(),
                                   &scratch);
}

static void contract_linear_forward(int m, int n, int k, const float* a, const float* b, float* c,
                                    const float* bias, bool fuse_relu)
{
    using RowTensor = Eigen::Tensor<float, 2, Eigen::RowMajor>;

    const Eigen::TensorMap<const RowTensor> left(a, m, k);
    const Eigen::TensorMap<const RowTensor> right(b, k, n);
    Eigen::TensorMap<RowTensor> out(c, m, n);

    const Eigen::array<Eigen::IndexPair<int>, 1> dimensions = {Eigen::IndexPair<int>(1, 0)};

    out.device(contraction_device()) = left.contract(right, dimensions, BiasRelu{bias, fuse_relu});
}


static double gemm_contract_flops()
{
    static const double flops = []
    {
        const char* const requested = getenv("OPENNN_GEMM_CONTRACT_FLOPS");
        const double requested_flops = requested ? atof(requested) : -1.0;

        return requested_flops >= 0.0 ? requested_flops : 8.0e9;
    }();

    return flops;
}

static double gemm_min_flops()
{
    static const double flops = []
    {
        const char* const requested = getenv("OPENNN_GEMM_MIN_FLOPS");
        const double requested_flops = requested ? atof(requested) : -1.0;

        return requested_flops >= 0.0 ? requested_flops : 64.0 * 1024.0 * 1024.0;
    }();

    return flops;
}

static Index gemm_min_output()
{
    static const Index elements = []
    {
        const char* const requested = getenv("OPENNN_GEMM_MIN_OUTPUT");
        const Index requested_elements = requested ? Index(atoll(requested)) : -1;

        return requested_elements >= 0 ? requested_elements : Index(256) * 1024;
    }();

    return elements;
}

static int gemm_guided_setting()
{
    static const int setting = []
    {
        const char* const requested = getenv("OPENNN_GEMM_GUIDED");

        return requested ? atoi(requested) : -1;
    }();

    return setting;
}

static Index gemm_mkl_threads()
{
    static const Index threads = []
    {
        const char* const requested = getenv("OPENNN_GEMM_MKL_THREADS");
        const Index requested_threads = requested ? Index(atoll(requested)) : 0;

        return requested_threads > 0 ? requested_threads : 1;
    }();

    return threads;
}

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

static void sgemm_rows(int m, int n, int k, const float* a, const float* b, float* c)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, 1.0f, a, k, b, n, 0.0f, c, n);
}

struct PackedWeights
{
    float* data = nullptr;
    size_t bytes = 0;

    ~PackedWeights() { if (data) mkl_free(data); }

    float* reserve(size_t wanted)
    {
        if (wanted <= bytes) return data;

        if (data) mkl_free(data);
        data = static_cast<float*>(mkl_malloc(wanted, 64));
        bytes = data ? wanted : 0;

        return data;
    }
};

static bool gemm_pack_weights(Index)
{
    static const int requested = []
    {
        const char* const setting = getenv("OPENNN_GEMM_PACK");

        return setting ? atoi(setting) : -1;
    }();

    if (requested >= 0) return requested != 0;

    // Off. Packing B once per call and running `cblas_sgemm_compute` per block
    // measures slower than letting each block call `sgemm_rows` on the
    // unpacked weights, at every block height tried -- 4.9% slower at 64 rows.
    // The weights here are small enough that MKL's own copy costs less than
    // the pack it would replace. `OPENNN_GEMM_PACK=1` brings it back.
    return false;
}

template<typename Work>
static bool blocked_rows(Index rows, double work_flops, Work&& work)
{
    const Index threads = get_device().numThreads();
    const Index block_rows = gemm_block_rows(rows, threads);
    const Index blocks = (rows + block_rows - 1) / block_rows;

    const Index workers = max<Index>(1, min<Index>(threads / gemm_mkl_threads(), blocks / 2));

    if (gemm_parallelism() == GemmParallelism::Mkl
        || workers < 2
        || omp_in_parallel()
        || work_flops < gemm_min_flops())
        return false;

    atomic<Index> next_block{0};

    parallel_workers(workers, [&]
    {
        mkl_set_num_threads_local(to_int(gemm_mkl_threads()));

        for (Index block = next_block++; block < blocks; block = next_block++)
        {
            const Index first = block * block_rows;

            work(first, min<Index>(block_rows, rows - first));
        }
    });

    mkl_set_num_threads_local(0);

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
    const Index threads = get_device().numThreads();
    const Index workers = max<Index>(1, threads / gemm_mkl_threads());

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

    if (gemm_parallelism() == GemmParallelism::Mkl
        || omp_in_parallel()
        || tiles < 2
        || flops < gemm_min_flops())
    {
        tile(0, Index(in_features), 0, Index(out_features));

        return true;
    }

    const Index m_block = (Index(in_features) + m_blocks - 1) / m_blocks;
    const Index n_block = (Index(out_features) + n_blocks - 1) / n_blocks;

    atomic<Index> next_tile{0};

    parallel_workers(min<Index>(workers, tiles), [&]
    {
        mkl_set_num_threads_local(to_int(gemm_mkl_threads()));

        for (Index index = next_tile++; index < tiles; index = next_tile++)
        {
            const Index m_first = (index / n_blocks) * m_block;
            const Index n_first = (index % n_blocks) * n_block;

            if (m_first >= Index(in_features) || n_first >= Index(out_features)) continue;

            tile(m_first, min<Index>(m_block, Index(in_features) - m_first),
                 n_first, min<Index>(n_block, Index(out_features) - n_first));
        }
    });

    mkl_set_num_threads_local(0);

    return true;
}

static void blocked_linear_forward(int m, int n, int k, const float* a, const float* b, float* c,
                                   const float* bias, bool fuse_relu)
{
    const bool has_bias = bias != nullptr;

    if (gemm_parallelism() == GemmParallelism::Contract
        && has_bias
        && Index(k) >= 64
        && double(m) * double(n) * double(k) >= gemm_contract_flops()
        && Index(m) * Index(n) >= gemm_min_output())
        return contract_linear_forward(m, n, k, a, b, c, bias, fuse_relu);

    const Index threads = get_device().numThreads();
    const Index block_rows = gemm_block_rows(Index(m), threads);
    const Index blocks = (Index(m) + block_rows - 1) / block_rows;

    const Index workers = max<Index>(1, min<Index>(threads / gemm_mkl_threads(), blocks / 2));

    const auto epilogue = [&](Index first, Index last)
    {
        if (!bias) return;

        if (fuse_relu) add_bias_span<true>(c, bias, first, last, n);
        else           add_bias_span<false>(c, bias, first, last, n);
    };

    if (gemm_parallelism() == GemmParallelism::Mkl
        || workers < 2
        || omp_in_parallel()
        || Index(m) * Index(n) < gemm_min_output())
    {
        sgemm_rows(m, n, k, a, b, c);
        return epilogue(0, m);
    }

    atomic<Index> next_block{0};

    thread_local PackedWeights panel;
    const float* packed = nullptr;

    if (gemm_pack_weights(block_rows) && blocks > 1)
    {
        const int packed_rows = to_int(block_rows);
        float* const buffer = panel.reserve(cblas_sgemm_pack_get_size(CblasBMatrix, packed_rows, n, k));

        if (buffer)
        {
            cblas_sgemm_pack(CblasRowMajor, CblasBMatrix, CblasNoTrans,
                             packed_rows, n, k, 1.0f, b, n, buffer);
            packed = buffer;
        }
    }

    const auto take_blocks = [&]
    {
        mkl_set_num_threads_local(to_int(gemm_mkl_threads()));

        for (Index block = next_block++; block < blocks; block = next_block++)
        {
            const Index first = block * block_rows;
            const int rows = to_int(min<Index>(block_rows, Index(m) - first));

            if (packed && Index(rows) == block_rows)
                cblas_sgemm_compute(CblasRowMajor, CblasNoTrans, CblasPacked,
                                    rows, n, k, a + first * Index(k), k, packed, n,
                                    0.0f, c + first * Index(n), n);
            else
                sgemm_rows(rows, n, k, a + first * Index(k), b, c + first * Index(n));

            epilogue(first, first + rows);
        }
    };

    atomic<Index> next_row{0};

    const auto take_share = [&]
    {
        mkl_set_num_threads_local(to_int(gemm_mkl_threads()));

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

            sgemm_rows(to_int(rows), n, k, a + first * Index(k), b, c + first * Index(n));
            epilogue(first, first + rows);
        }
    };

    const bool guided = gemm_guided_setting() >= 0 ? gemm_guided_setting() == 1
                                                   : packed == nullptr;

    if (gemm_parallelism() == GemmParallelism::Omp)
    {
        if (guided) parallel_workers(workers, take_share);
        else        parallel_workers(workers, take_blocks);
    }
    else
    {
        const Eigen::TensorOpCost cost(0.0, 0.0, double(block_rows) * double(n) * double(k));

        get_device().parallelFor(workers, cost, [&](Index, Index) { take_blocks(); });
    }

    mkl_set_num_threads_local(0);
}

static bool try_linear_forward(const TensorView& input,
                                const TensorView& weights,
                                const TensorView& bias,
                                TensorView& output,
                                bool fuse_relu)
{
    if (!mkl_dispatch_enabled()) return false;

    ++mkl_linear_refusals;
    if (!input.is_fp32()
        || !weights.is_fp32()
        || !bias.is_fp32()
        || !output.is_fp32()
        || input.get_shape().get_rank() == 0
        || weights.get_shape().get_rank() != 2
        || bias.get_shape().get_rank() != 1)
        return false;

    const Index input_columns = input.get_shape().back();
    const Index output_columns = weights.get_shape().back();

    if (input_columns <= 0
        || output_columns <= 0
        || input.size() % input_columns != 0
        || weights.get_shape()[0] != input_columns
        || bias.size() != output_columns)
        return false;

    const Index rows = input.size() / input_columns;

    if (rows <= 0 || output.size() != rows * output_columns)
        return false;

    const int m = to_int(rows);
    const int n = to_int(output_columns);
    const int k = to_int(input_columns);

    {
    PROFILE_SCOPE_HOST(n >= 1024 && k >= 1024 ? "cpu:sgemm_wide"
                     : (k < 64 ? "cpu:sgemm_thin_k" : "cpu:sgemm_thin_n"));
    blocked_linear_forward(m, n, k, input.as<float>(), weights.as<float>(),
                           output.as<float>(), bias.as<float>(), fuse_relu);
    }
    --mkl_linear_refusals;
    ++mkl_linear_calls;
    return true;
}

static bool try_linear_backward(const TensorView& output_delta, const TensorView& input,
                                const TensorView& weights, const TensorView& weight_gradient,
                                TensorView& input_delta, bool accumulate, const TensorView* addend)
{
    if (!mkl_dispatch_enabled()) return false;

    static const bool eigen_backward = []
    {
        const char* const requested = getenv("OPENNN_BACKWARD");

        return requested && string(requested) == "eigen";
    }();

    if (eigen_backward
        || addend
        || !output_delta.is_fp32() || !input.is_fp32() || !weights.is_fp32()
        || !weight_gradient.is_fp32()
        || weights.get_shape().get_rank() != 2)
        return false;

    const Index out_features = weights.get_shape().back();
    const Index in_features = weights.get_shape()[0];

    if (in_features <= 0 || out_features <= 0
        || output_delta.size() % out_features != 0
        || input.size() % in_features != 0
        || weight_gradient.size() != in_features * out_features)
        return false;

    const Index rows = output_delta.size() / out_features;

    if (rows <= 0 || input.size() != rows * in_features) return false;

    const bool wants_input_delta = input_delta.get_data() && !input_delta.empty();

    if (wants_input_delta
        && (!input_delta.is_fp32() || input_delta.size() != rows * in_features))
        return false;

    backward_weight_gradient(to_int(rows), to_int(in_features), to_int(out_features),
                             input.as<float>(), output_delta.as<float>(), weight_gradient.as<float>());

    if (wants_input_delta)
        backward_input_delta(to_int(rows), to_int(in_features), to_int(out_features),
                             output_delta.as<float>(), weights.as<float>(), input_delta.as<float>(),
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
        {ActivationFunction::ReLU,      "RectifiedLinear"},
        {ActivationFunction::ReLU,      "ScaledExponentialLinear"}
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
    X(activation_backward_gpu, (const TensorView&, TensorView&, ActivationFunction)) \
    X(linear_forward_gpu, (const TensorView&, const TensorView&, const TensorView&, TensorView&, LinearEpilogue, TensorView*, const TensorView&, ActivationFunction)) \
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

static void require_int8_linear(const TensorView& input, const TensorView& output,
                                const TensorView& weight_scale, string_view operation)
{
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
    require_same_shape(source, destination, "copy");
    require_same_device(source, destination, "copy");
    require_same_type(source, destination, "copy");

    if (source.is_cuda()) { copy_gpu(source, destination); return; }
    memcpy(destination.get_data(), source.get_data(), source.byte_size());
}

void add(const TensorView& input_1,
         const TensorView& input_2,
         TensorView& output)
{
    require_tensor(input_1, "add", "first input");
    require_tensor(input_2, "add", "second input");
    require_tensor(output, "add", "output");
    require_same_shape(input_1, input_2, "add");
    require_same_shape(input_1, output, "add");
    require_same_device(input_1, input_2, "add");
    require_same_device(input_1, output, "add");
    require_same_type(input_1, input_2, "add");
    require_same_type(input_1, output, "add");
    if (input_1.is_cuda()) { add_gpu(input_1, input_2, output); return; }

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
              TensorView& output,
              float alpha, float beta)
{
    require_tensor(input_a, "multiply", "first input");
    require_tensor(input_b, "multiply", "second input");
    require_tensor(output, "multiply", "output");
    require_same_device(input_a, input_b, "multiply");
    require_same_device(input_a, output, "multiply");

    const Shape& shape_a = input_a.get_shape();
    const Shape& shape_b = input_b.get_shape();
    const Shape& output_shape = output.get_shape();

    throw_if(shape_a.get_rank() < 2 || shape_b.get_rank() < 2 || output_shape.get_rank() < 2,
             "multiply: all tensors must have rank two or greater.");
    require_fp32_or_bf16(input_a, "multiply", "first input");
    require_fp32_or_bf16(input_b, "multiply", "second input");
    require_fp32_or_bf16(output, "multiply", "output");
    if (!input_a.is_cuda())
    {
        require_cpu_fp32(input_a, "multiply", "first input");
        require_same_type(input_a, input_b, "multiply");
        require_same_type(input_a, output, "multiply");
    }

    const size_t rank_a = shape_a.get_rank();
    const size_t rank_b = shape_b.get_rank();
    const Index rows_a = shape_a[rank_a - 2];
    const Index cols_a = shape_a[rank_a - 1];
    const Index rows_b = shape_b[rank_b - 2];
    const Index cols_b = shape_b[rank_b - 1];
    const Index rows_output = output_shape[output_shape.get_rank() - 2];
    const Index cols_output = output_shape.back();
    throw_if(rows_a <= 0 || cols_a <= 0 || rows_b <= 0 || cols_b <= 0
             || rows_output <= 0 || cols_output <= 0,
             "multiply: matrix dimensions must be positive.");

    const bool transpose_first = transpose_a == Transpose::Yes;
    const bool transpose_second = transpose_b == Transpose::Yes;
    const Index inner_a = transpose_first ? rows_a : cols_a;
    const Index inner_b = transpose_second ? cols_b : rows_b;
    const Index result_rows = transpose_first ? cols_a : rows_a;
    const Index result_columns = transpose_second ? rows_b : cols_b;
    throw_if(inner_a != inner_b, "multiply: inner matrix dimensions do not match.");

    const bool flattened_cuda_rhs = input_a.is_cuda() && rank_a > 2 && rank_b == 2;
    if (flattened_cuda_rhs)
    {
        throw_if(transpose_first, "multiply: a flattened CUDA left operand cannot be transposed.");
        const Index flat_rows = input_a.size() / cols_a;
        throw_if(output_shape.back() != result_columns
                 || output.size() != flat_rows * result_columns,
                 "multiply: output shape does not match the flattened matrix product.");
    }
    else
    {
        throw_if(rank_a != rank_b || rank_a != output_shape.get_rank(),
                 "multiply: batched operands and output must have matching ranks.");
        for (size_t i = 0; i + 2 < rank_a; ++i)
            throw_if(shape_a[i] != shape_b[i] || shape_a[i] != output_shape[i],
                     "multiply: batch dimensions do not match.");
        throw_if(matrix_count(input_a) != matrix_count(input_b)
                 || matrix_count(input_a) != matrix_count(output),
                 "multiply: matrix batch counts do not match.");
        throw_if(output_shape[output_shape.get_rank() - 2] != result_rows
                 || output_shape.back() != result_columns,
                 "multiply: output matrix dimensions do not match the product.");
    }

    if (input_a.is_cuda()) { multiply_gpu(input_a, transpose_first, input_b, transpose_second, output, alpha, beta); return; }
    multiply_cpu(input_a, transpose_first, input_b, transpose_second, output, alpha, beta);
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
    if (output.is_cuda()) { softmax_gpu(output); return; }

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
    if (delta.is_cuda()) { softmax_backward_gpu(outputs, delta, alpha); return; }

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
    if (function == ActivationFunction::Softmax) { softmax(output); return; }

    require_tensor(output, "activation_forward", "output");
    require_fp32_or_bf16(output, "activation_forward", "output");
    if (output.is_cuda()) { activation_forward_gpu(output, function); return; }

    require_cpu_fp32(output, "activation_forward", "output");
    activation_forward_cpu(output, function);
}

void activation_backward(const TensorView& outputs, TensorView& delta, ActivationFunction function)
{
    if (is_one_of(function, ActivationFunction::Identity, ActivationFunction::Softmax)
        || outputs.empty()) return;

    require_tensor(outputs, "activation_backward", "outputs");
    require_tensor(delta, "activation_backward", "delta");
    require_same_shape(outputs, delta, "activation_backward");
    require_same_device(outputs, delta, "activation_backward");
    require_same_type(outputs, delta, "activation_backward");
    require_fp32_or_bf16(outputs, "activation_backward", "outputs");
    if (outputs.is_cuda()) { activation_backward_gpu(outputs, delta, function); return; }

    require_cpu_fp32(outputs, "activation_backward", "outputs");
    activation_backward_cpu(outputs, delta, function);
}

static void linear_forward_cpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                        TensorView& output, LinearEpilogue epilogue)
{
    PROFILE_SCOPE_HOST("cpu:linear_fwd");

    const bool fuse_relu = epilogue == LinearEpilogue::ReluBias
                        || epilogue == LinearEpilogue::Relu;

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

    const Index rows = Index(output_matrix.rows());
    const Index columns = Index(output_matrix.cols());

    if (fuse_relu) add_bias_span<true>(output.as<float>(), bias.as<float>(), 0, rows, columns);
    else           add_bias_span<false>(output.as<float>(), bias.as<float>(), 0, rows, columns);
}

static void linear_backward_cpu(const TensorView& output_delta, const TensorView& input, const TensorView& weights,
                         const TensorView& weight_gradient, const TensorView& bias_gradient,
                         TensorView& input_delta, bool accumulate, const TensorView* addend)
{
    {
    PROFILE_SCOPE_HOST("cpu:bwd_bias");
    if (!bias_gradient.empty())
    {
        const auto delta_matrix = output_delta.as_flat_matrix();
        const Index rows = Index(delta_matrix.rows());
        const Index columns = Index(delta_matrix.cols());
        const Index block_rows = gemm_block_rows(rows, get_device().numThreads());
        const Index blocks = (rows + block_rows - 1) / block_rows;

        if (blocks < 2 || omp_in_parallel() || !output_delta.is_fp32() || !bias_gradient.is_fp32())
        {
            bias_gradient.as_vector().noalias() = delta_matrix.colwise().sum();
        }
        else
        {
            const float* const values = output_delta.as<float>();
            vector<float> partials(size_t(blocks) * size_t(columns));

            #pragma omp parallel for schedule(static)
            for (Index block = 0; block < blocks; block++)
            {
                const Index first = block * block_rows;

                column_sums(values, partials.data() + size_t(block) * size_t(columns),
                            rows, columns, first, min<Index>(rows, first + block_rows));
            }

            float* const sums = bias_gradient.as<float>();

            for (Index j = 0; j < columns; j++) sums[j] = partials[size_t(j)];

            for (Index block = 1; block < blocks; block++)
            {
                const float* const partial = partials.data() + size_t(block) * size_t(columns);

                for (Index j = 0; j < columns; j++) sums[j] += partial[j];
            }
        }
    }
    }

    PROFILE_SCOPE_HOST("cpu:bwd_gemms");

    if (try_linear_backward(output_delta, input, weights, weight_gradient,
                            input_delta, accumulate, addend))
        return;

    weight_gradient.as_matrix().noalias() = input.as_flat_matrix().transpose() * output_delta.as_flat_matrix();

    if (!input_delta.get_data() || input_delta.empty()) return;

    auto input_delta_mat = input_delta.as_flat_matrix();
    const auto product   = output_delta.as_flat_matrix() * weights.as_matrix().transpose();

    if (accumulate)   input_delta_mat.noalias() += product;
    else if (addend)  input_delta_mat.noalias()  = product + addend->as_flat_matrix();
    else              input_delta_mat.noalias()  = product;
}

void linear_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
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
        {
            require_same_shape(output, *pre_activation, operation);
            require_same_type(output, *pre_activation, operation);
        }
        else if (epilogue == LinearEpilogue::ReluAuxBias)
        {
            const Index rows = output.size() / output.get_shape().back();
            throw_if(!pre_activation->is_int8() || pre_activation->get_shape().get_rank() != 2
                     || pre_activation->get_shape()[0] != rows
                     || pre_activation->get_shape()[1] * 8 != output.get_shape().back(),
                     "linear_forward: ReLU mask shape or dtype is incompatible with the output.");
        }
        else
        {
            throw runtime_error("linear_forward: auxiliary output requires an auxiliary epilogue.");
        }
    }

    require_optional_tensor(input, weight_scale, operation, "weight scale");
    if (weights.is_int8())
        require_int8_linear(input, output, weight_scale, operation);

    if (input.is_cuda())
    {
        linear_forward_gpu(input, weights, bias, output, epilogue, pre_activation, weight_scale,
                           fused_activation);
        return;
    }

    throw_if(weights.is_int8(), "linear_forward: INT8 weights are CUDA-only.");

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

static int relu_head_variants(const TensorView& input, const TensorView& weights, const TensorView& bias,
                              const TensorView& head_weights, const TensorView& head_bias,
                              const TensorView& scratch, const TensorView& output)
{
    static const bool enabled = env_flag_enabled("OPENNN_RELU_HEAD_FUSION", true);
    if (!enabled || !input.is_cuda()) return 0;

    const Type type = input.get_type();
    const bool bf16 = type == Type::BF16;
    if (!bf16 && !(type == Type::FP32 && device::allow_tf32())) return 0;
    if (!relu_head_operands_serve(input, weights, bias, head_weights, head_bias, output)) return 0;

    const Index partial_bytes = input.flat_rows() * cutlass_relu_head_most_tiles(int(weights.flat_columns()))
                              * Index(sizeof(float));
    if (!scratch.is_cuda() || scratch.size() * type_bytes(scratch.get_type()) < partial_bytes
        || reinterpret_cast<uintptr_t>(scratch.get_data()) % 16 != 0)
        return 0;

    return cutlass_relu_head_variant_count(bf16);
}
#endif

bool relu_head_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                       const TensorView& head_weights, const TensorView& head_bias,
                       ActivationFunction head_activation, TensorView& scratch, TensorView& output,
                       const function<void()>& run_in_turn)
{
#ifdef OPENNN_HAS_CUDA
    const int variants = relu_head_variants(input, weights, bias, head_weights, head_bias, scratch, output);
    if (variants == 0) return false;

    const int rows = to_int(input.flat_rows());
    const int inputs = to_int(input.flat_columns());
    const int hidden = to_int(weights.flat_columns());
    const bool bf16 = input.is_bf16();
    const void* hidden_bias = (bf16 && bias.is_fp32()) ? bias_for_gemm_bf16(bias) : bias.get_data();
    float* const partials = static_cast<float*>(scratch.get_data());

    const auto run_fused = [&](int variant)
    {
        PROFILE_SCOPE("op:relu_head_fwd " + to_string(hidden) + "x" + to_string(inputs) + "x" + to_string(rows));
        const int tiles = cutlass_relu_head_forward(variant, bf16, rows, inputs, hidden, input.get_data(),
                                                    weights.get_data(), hidden_bias, head_weights.get_data(),
                                                    partials, device::get_compute_stream());
        if (tiles == 0) return false;

        output.dispatch([&]<typename T>() {
            relu_head_finish_cuda<T>(rows, tiles, partials, head_bias.get_data(),
                                     head_bias.is_fp32(), int(head_activation), output.as<T>());
        });
        return true;
    };

    // The fused kernel trades the hidden layer's store and reload for a slower
    // GEMM epilogue, so it must save a little more than the timing noise.
    static thread_local vector<pair<tuple<int, int, int, bool>, int>> choices;
    const int variant = device::kept_choice(choices, tuple{rows, inputs, hidden, bf16}, -1, [&]
    {
        constexpr float margin = 0.97f;
        return device::fastest_variant(run_in_turn, run_fused, variants, margin);
    });
    return variant >= 0 && run_fused(variant);
#else
    (void)input; (void)weights; (void)bias; (void)head_weights; (void)head_bias;
    (void)head_activation; (void)scratch; (void)output; (void)run_in_turn;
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
    {
        require_same_shape(input, input_delta, operation);
        require_same_type(input, input_delta, operation);
    }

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
        require_same_shape(input_delta, *addend, operation);
        require_same_type(input_delta, *addend, operation);
        require_same_device(input_delta, *addend, operation);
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
                          const TensorView& weight_scale)
{
    constexpr string_view operation = "linear_forward_transposed";
    validate_linear_io(input, embed_weight, output, true, operation);
    validate_linear_types(input, embed_weight, output, operation);
    require_optional_tensor(input, weight_scale, operation, "weight scale");

    if (embed_weight.is_int8())
        require_int8_linear(input, output, weight_scale, operation);

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda() && embed_weight.is_int8())
    {
        throw_if(weight_scale.empty() || !input.is_bf16() || !output.is_bf16(),
                 "linear_forward_transposed: INT8 weights require BF16 activations and a per-channel scale vector.");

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

    if (input.is_cuda()) { multiply(input, Transpose::No, embed_weight, Transpose::Yes, output, 1.0f, 0.0f); return; }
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

static void activation_backward_gpu(const TensorView& outputs, TensorView& delta, ActivationFunction function)
{
    delta.dispatch([&]<typename T>()
    {
        activation_backward_cuda<T>(delta.size(), outputs.as<T>(), delta.as<T>(), static_cast<int>(function));
    });

    device::check_last_error();
}

static Index gemm_row_chunk()
{
    static const Index rows = []
    {
        const char* const requested = getenv("OPENNN_GEMM_ROW_CHUNK");
        const long long requested_rows = requested ? atoll(requested) : -1;

        return requested_rows >= 0 ? Index(requested_rows) : Index(16384);
    }();

    return rows;
}

// Splitting a tall product into gemm_row_chunk() rows came out of a sweep on the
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
    const bool bias_epilogue = epilogue == LinearEpilogue::Bias || epilogue == LinearEpilogue::ReluBias;
    const bool relu_epilogue = epilogue == LinearEpilogue::Relu || epilogue == LinearEpilogue::ReluBias;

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

static void linear_forward_lt_gpu(const TensorView& input, const TensorView& weights, const TensorView& bias,
                                  TensorView& output, LinearEpilogue epilogue,
                                  TensorView* pre_activation)
{
    const int input_columns  = to_int(input.flat_columns());
    const int output_columns = to_int(weights.flat_columns());
    const int total_rows     = to_int(input.flat_rows());

    const void* input_for_gemm = data_for_gemm_dtype(input, weights.get_type());
    const cudaDataType_t io_type = output.cuda_dtype();

    // A bf16 contraction of at most 32 is an output write, not a GEMM; the
    // small-K kernel keeps it at the write floor where cuBLASLt's align2
    // kernel for a 28-wide input does not (kernel_small_k_linear.cu).
    const bool bias_epilogue = epilogue == LinearEpilogue::Bias
                            || epilogue == LinearEpilogue::ReluBias;
    const bool relu_epilogue = epilogue == LinearEpilogue::Relu
                            || epilogue == LinearEpilogue::ReluBias;
    const bool plain_epilogue = epilogue == LinearEpilogue::Default
                             || bias_epilogue || relu_epilogue;

    if (!pre_activation && plain_epilogue
        && input.is_bf16() && weights.is_bf16() && output.is_bf16()
        && (!bias_epilogue || (bias.get_data() && (bias.is_bf16() || bias.is_fp32())))
        && small_k_linear_forward_cuda(total_rows, input_columns, output_columns,
                                       input_for_gemm, weights.get_data(),
                                       bias_epilogue ? bias.get_data() : nullptr,
                                       bias_epilogue && bias.is_fp32(),
                                       output.get_data(), relu_epilogue,
                                       device::get_compute_stream()))
        return;

    const void* bias_for_gemm = (bias.get_data() && output.is_bf16() && bias.is_fp32())
        ? bias_for_gemm_bf16(bias)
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
    const Index chunk = pre_activation ? Index(0) : gemm_row_chunk();

    const bool narrow_k_applies = !pre_activation
        && (epilogue == LinearEpilogue::ReluBias || epilogue == LinearEpilogue::Bias)
        && input.is_bf16() && weights.is_bf16() && output.is_bf16()
        && bias.get_data() && bias.is_bf16();

    // The input is cast to the weights' type, so fp32 weights and output make
    // an fp32 product.
    const bool fp32_product = !pre_activation && weights.is_fp32() && output.is_fp32();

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
                CUBLAS_OP_N, CUBLAS_OP_N, epilogue,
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
            && chunk_tall_product({total_rows, input_columns, output_columns, int(epilogue), int(io_type)},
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
                                  LinearEpilogue::Bias, nullptr);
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

    throw_if(weight_scale.empty() || !input.is_bf16() || !output.is_bf16(),
             "linear_forward: INT8 weights require BF16 activations and a per-channel scale vector.");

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
// epilogue and operand types. Keep declines thread-local, like the plan cache,
// so one unsupported product does not disable direct FP32 stores for others.
struct WgradStoreKey
{
    int m;
    int n;
    int k;
    int epilogue;
    int dtype_a;
    int dtype_b;

    bool operator==(const WgradStoreKey&) const noexcept = default;
};

struct WgradStoreKeyHash
{
    size_t operator()(const WgradStoreKey& key) const noexcept
    {
        return hash_combine(key.m, key.n, key.k, key.epilogue, key.dtype_a, key.dtype_b);
    }
};

static bool& wgrad_direct_store_declined(const WgradStoreKey& key)
{
    thread_local unordered_map<WgradStoreKey, bool, WgradStoreKeyHash> declined;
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

// The atomic bias reduction needs a zeroed destination. Use cuDNN's fill to
// allow a kernel node on the compute stream during graph capture; whether it
// avoids a memset node depends on the cuDNN version and requires trace checks.
static void zero_bias_gradient_async(const TensorView& bias_gradient)
{
    CHECK_CUDNN(cudnnSetTensor(device::get_cudnn_handle(),
                               bias_gradient.get_descriptor(), bias_gradient.get_data(), &zero));
}


static void linear_backward_gpu(const TensorView& output_delta, const TensorView& input, const TensorView& weights,
                         const TensorView& weight_gradient, const TensorView& bias_gradient,
                         TensorView& input_delta, bool accumulate_input_delta,
                         const LinearBackwardOptions& options)
{
    const TensorView* const drelu_mask = options.drelu_mask;
    const TensorView* const addend = options.addend;

    if (single_output_backward_applies(output_delta, input, weights, weight_gradient,
                                       bias_gradient, input_delta, accumulate_input_delta,
                                       options))
    {
        PROFILE_SCOPE("op:linear_bwd_single_output");
        const Index features = input.flat_columns();
        const Index rows = input.flat_rows();
        const bool has_input_delta = !input_delta.empty() && input_delta.get_data();
        const bool fuse_relu = options.fused_input_relu && has_input_delta;

        bool done = false;
        input.dispatch([&]<typename T>() {
            done = linear_backward_single_output_cuda<T>(
                rows, features,
                output_delta.as<T>(), input.as<T>(), weights.as<T>(),
                has_input_delta ? input_delta.as<T>() : nullptr,
                fuse_relu,
                weight_gradient.as<float>(),
                bias_gradient.empty() ? nullptr : bias_gradient.as<float>(),
                options.input_bias_gradient ? options.input_bias_gradient->as<float>() : nullptr);
        });
        if (done)
        {
            if (options.fused_input_relu) *options.fused_input_relu = fuse_relu;
            return;
        }
    }

    const int input_columns  = to_int(input.flat_columns());
    const int output_columns = to_int(output_delta.flat_columns());
    const int total_rows     = to_int(input.flat_rows());

    const void* input_for_gemm = data_for_gemm_dtype(input, weights.get_type());

    if (options.fused_input_relu) *options.fused_input_relu = false;

    const bool has_bias = bias_gradient.size() > 0;

    static const bool force_staged = env_flag_enabled("OPENNN_WGRAD_STAGED", false);

    // The input has been cast to the weights' type; validation requires that
    // the weights and output delta have the same dtype.
    const cudaDataType_t delta_dtype = output_delta.cuda_dtype();
    const cudaDataType_t input_dtype = weights.cuda_dtype();
    const LinearEpilogue wgrad_epilogue =
        has_bias ? LinearEpilogue::BiasGradient : LinearEpilogue::Default;

    bool& store_declined = wgrad_direct_store_declined(
        {output_columns, input_columns, total_rows,
         int(wgrad_epilogue), int(delta_dtype), int(input_dtype)});

    const bool direct_fp32_store = !output_delta.is_bf16()
        || (!store_declined && !force_staged
            && !stage_bf16_weight_gradient(output_columns, input_columns, total_rows));

    bool stored = false;
    bool bias_stored = false;
    {
    PROFILE_SCOPE("op:linear_bwd_wgrad " + to_string(output_columns) + "x" + to_string(input_columns) + "x" + to_string(total_rows));

    if (direct_fp32_store)
    {
        try
        {
            run_lt_matmul_cached(
                output_columns, input_columns, total_rows,
                CUBLAS_OP_N, CUBLAS_OP_T,
                wgrad_epilogue,
                output_delta.get_data(), input_for_gemm, weight_gradient.get_data(),
                has_bias ? bias_gradient.as<float>() : nullptr,
                delta_dtype, input_dtype,
                CUDA_R_32F);
            stored = true;
            // Only BGRADA produces the bias gradient; other paths reduce it below.
            bias_stored = has_bias;
        }
        catch (const exception&)
        {
            if (!output_delta.is_bf16()) throw;
            store_declined = true;
            logging::warning() << "linear_backward: cuBLASLt has no BF16-in/FP32-out weight-gradient "
                    "epilogue for " << output_columns << "x" << input_columns << "x"
                 << total_rows << "; that shape uses a BF16 store + cast.\n";
            device::reset_last_error();
        }
    }

    if (!stored)
    {
        bfloat16* dw_bf16 = ensure_bf16_gradient_workspace(weight_gradient.size());
        run_lt_matmul_cached(
            output_columns, input_columns, total_rows,
            CUBLAS_OP_N, CUBLAS_OP_T,
            LinearEpilogue::Default,
            output_delta.get_data(), input_for_gemm, dw_bf16, nullptr,
            delta_dtype, input_dtype,
            CUDA_R_16BF);
        cast_bf16_to_fp32(weight_gradient.size(), dw_bf16, weight_gradient.as<float>());
    }

    if (has_bias && !bias_stored)
    {
        zero_bias_gradient_async(bias_gradient);
        output_delta.dispatch([&]<typename T>() {
            bias_grad_sum_cuda<T>(total_rows, output_columns,
                                  output_delta.as<T>(), bias_gradient.as<float>());
        });
    }
    }

    if (!input_delta.get_data() || input_delta.empty()) return;

    PROFILE_SCOPE("op:linear_bwd_dx " + to_string(output_columns) + "x" + to_string(input_columns) + "x" + to_string(total_rows));
    // Use the tuned Lt plan for nonaccumulating, single-matrix dX products.
    // Batched and accumulating products retain their existing dispatch until
    // Lt batch-key support and accumulation performance have been verified.
    const bool single_matrix_product = weights.get_rank() == 2
                                    && !accumulate_input_delta
                                    && weights.get_type() == output_delta.get_type();

    if (drelu_mask || addend || single_matrix_product)
        return run_lt_matmul_cached(
                   input_columns, total_rows, output_columns,
                   CUBLAS_OP_T, CUBLAS_OP_N,
                   drelu_mask ? LinearEpilogue::DRelu : LinearEpilogue::Default,
                   weights.get_data(), output_delta.get_data(), input_delta.get_data(), nullptr,
                   weights.cuda_dtype(), output_delta.cuda_dtype(), input_delta.cuda_dtype(),
                   drelu_mask ? drelu_mask->get_data() : nullptr,
                   addend ? addend->get_data() : nullptr,
                   1.0f, addend ? 1.0f : 0.0f);

    multiply(output_delta, Transpose::No, weights, Transpose::Yes, input_delta, 1.0f,
             accumulate_input_delta ? 1.0f : 0.0f);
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
    require_same_shape(outputs, delta, operation);
    require_same_type(outputs, delta, operation);
    require_same_device(outputs, delta, operation);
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


MatrixR append_rows(const MatrixR& starting_matrix, const MatrixR& block)
{
    if (starting_matrix.size() == 0)
        return block;
    if (block.size() == 0)
        return starting_matrix;

    throw_if(starting_matrix.cols() != block.cols(),
             "append_rows: Column mismatch ({} vs {})",
             starting_matrix.cols(), block.cols());

    MatrixR final_matrix(starting_matrix.rows() + block.rows(), starting_matrix.cols());

    final_matrix.topRows(starting_matrix.rows()) = starting_matrix;
    final_matrix.bottomRows(block.rows()) = block;

    return final_matrix;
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
    VectorR result(ssize(indices));

    for (Index i = 0; i < ssize(indices); ++i)
        result(i) = values(indices[i]);

    return result;
}


MatrixR slice_rows(const MatrixR& matrix, const vector<Index>& indices)
{
    MatrixR result(ssize(indices), matrix.cols());

    for (Index i = 0; i < ssize(indices); ++i)
        result.row(i) = matrix.row(indices[i]);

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
    const Index rows = matrix.rows();

    const VectorR distances = (matrix.rowwise() - point.transpose()).rowwise().norm();

    vector<pair<float, Index>> pairs(rows);

    for (Index i = 0; i < rows; ++i)
        pairs[i] = {distances(i), i};

    if (neighbors_number > rows)
        neighbors_number = rows;

    partial_sort(pairs.begin(), pairs.begin() + neighbors_number, pairs.end());

    VectorI result(neighbors_number);
    transform(pairs.begin(), pairs.begin() + neighbors_number, result.data(),
              [](const auto& p) { return p.second; });
    return result;
}


bool row_dominates(const MatrixR& values, const Index a, const Index b)
{
    bool strictly_better = false;

    for (Index j = 0; j < values.cols(); ++j)
    {
        const float difference = values(a, j) - values(b, j);

        if (difference < 0.0f) return false;
        if (difference > 0.0f) strictly_better = true;
    }

    return strictly_better;
}

}
