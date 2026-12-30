// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/cuda/cutlass_linear.cuh"

// The narrowest block of hidden units behind one partial sum of the ReLU head,
// and the tallest block of rows, which Hopper's tiles pad the partials to.
static constexpr int relu_head_narrowest_tile = 128;
static constexpr int relu_head_tallest_tile = 256;

long long cutlass_relu_head_partial_floats(int rows, int outputs)
{
    const long long tiles = (outputs + relu_head_narrowest_tile - 1) / relu_head_narrowest_tile;
    const long long padded_rows = (rows + relu_head_tallest_tile - 1LL) / relu_head_tallest_tile * relu_head_tallest_tile;
    return padded_rows * tiles;
}

// The ReLU head's variants as a kernel-choice trace names them, in the order
// of ampere_heads below and of heads in cutlass_relu_head_sm90.cu.
static constexpr const char* ampere_head_names[] = {
    "CUTLASS sm80 tile 128x256", "CUTLASS sm80 tile 256x128", "CUTLASS sm80 tile 128x128", "CUTLASS sm80 tile 64x128"};
static constexpr const char* hopper_head_names[] = {
    "CUTLASS sm90a tile 256x128 cooperative", "CUTLASS sm90a tile 128x256 cooperative",
    "CUTLASS sm90a tile 128x128 cooperative", "CUTLASS sm90a tile 128x128 pingpong"};
static_assert(sizeof(hopper_head_names) / sizeof(*hopper_head_names) == cutlass_relu_head_sm90_variants);

const char* cutlass_relu_head_variant_name(int variant, bool weights_transposed)
{
    constexpr int ampere_names = int(sizeof(ampere_head_names) / sizeof(*ampere_head_names));
    const int hopper = variant - (weights_transposed ? 0 : ampere_names);
    if (variant < 0 || hopper >= cutlass_relu_head_sm90_variants) return "CUTLASS tile";
    return hopper < 0 ? ampere_head_names[variant] : hopper_head_names[hopper];
}

#ifdef OPENNN_HAS_CUTLASS

#include <iterator>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include "opennn/core/cuda/cutlass_launch.cuh"
#include "opennn/core/device_backend.h"

// Hopper's tiles are built for sm_90a and run on compute capability 9.0 alone.
static int hopper_head_count()
{
#ifdef OPENNN_HAS_HOPPER_KERNELS
    static const bool hopper = opennn::device::cuda_compute_capability() == 90;
    return hopper ? cutlass_relu_head_sm90_variants : 0;
#else
    return 0;
#endif
}

namespace cutlass::epilogue::threadblock
{

// The sum of each row of a threadblock tile, stored without atomics at
// partials[row * tiles + the tile's column]. OutputTileThreadLayout spreads the
// warps over the tile's rows only, so one warp's lanes hold a whole row and
// exactly one of them writes it: the result does not depend on scheduling.
template <class ThreadMap>
struct VisitorRowSumStore
{
    struct Arguments
    {
        float* partials = nullptr;
        int tiles = 1;
    };

    using Params = Arguments;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& arguments, void*)
    {
        return arguments;
    }

    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }

    struct SharedStorage {};

    CUTLASS_HOST_DEVICE VisitorRowSumStore() {}
    CUTLASS_HOST_DEVICE VisitorRowSumStore(Params const& params, SharedStorage const&) : params_ptr(&params) {}

    Params const* params_ptr = nullptr;

    template <class GTensor, class CTensor, class ProblemShape>
    struct Callbacks : EmptyCallbacks
    {
        CUTLASS_DEVICE Callbacks(GTensor&& sums, CTensor&& coordinates, ProblemShape problem_shape, int thread_idx)
            : tC_gSum(cute::forward<GTensor>(sums)), tC_cSum(cute::forward<CTensor>(coordinates)),
              m(get<0>(problem_shape)), n(get<1>(problem_shape)),
              writes(thread_idx % ThreadMap::Detail::kAccessWidth == 0) {}

        GTensor tC_gSum;
        CTensor tC_cSum;
        int m;
        int n;
        int iteration = 0;
        bool writes;
        float sum = 0.0f;

        CUTLASS_DEVICE void begin_row(int) { sum = 0.0f; }

        template <class ElementAccumulator, class ElementInput, int FragmentSize>
        CUTLASS_DEVICE auto visit(int iter_idx, int row_idx, int column_idx, int,
                                  Array<ElementAccumulator, FragmentSize> const&,
                                  Array<ElementInput, FragmentSize> const& frg_input)
        {
            iteration = iter_idx;
            if (get<1>(tC_cSum(column_idx, row_idx, iter_idx)) < n)
                fragment_reduce<plus, FloatRoundStyle::round_to_nearest>(sum, frg_input);

            if (column_idx + 1 == ThreadMap::Iterations::kColumn)
                intra_warp_row_reduce<plus, ThreadMap::Detail::kAccessWidth>(sum);

            return frg_input;
        }

        CUTLASS_DEVICE auto end_row(int row_idx)
        {
            if (writes && get<0>(tC_cSum(_0{}, row_idx, iteration)) < m)
                tC_gSum(row_idx, iteration) = sum;
        }
    };

    template <class ProblemShape>
    CUTLASS_DEVICE auto get_callbacks(gemm::GemmCoord tile, int thread_idx, ProblemShape problem_shape)
    {
        Tensor mSum = make_tensor(make_gmem_ptr(params_ptr->partials + tile.n()), problem_shape,
                                  make_stride(params_ptr->tiles, _0{}, _0{}));
        Tensor tC_gSum = group_modes<1, 4>(ThreadMap::partition(mSum, thread_idx, tile)(_0{}, _0{}, _, _, _, _));

        Tensor cSum = make_identity_tensor(mSum.shape());
        Tensor tC_cSum = group_modes<2, 5>(ThreadMap::partition(cSum, thread_idx, tile)(_0{}, _, _, _, _, _));

        return Callbacks<decltype(tC_gSum), decltype(tC_cSum), ProblemShape>(
            cute::move(tC_gSum), cute::move(tC_cSum), problem_shape, thread_idx);
    }
};

}

namespace
{

using Layout = cutlass::layout::RowMajor;
using Bf16 = cutlass::bfloat16_t;

// A linear layer, output = act(input * weights + bias), on Ampere's tensor
// cores: fp32 on TF32, bf16 accumulated in fp32. Every tile is 64 bytes deep;
// the input is read four values at a time, the weights and the output 128 bits
// at a time, so the outputs must be a multiple of four floats or eight bf16
// values. The bias is the C operand at stride 0, added with beta = 1; without
// one beta is 0 and C is never read.
template<typename Element, int TileM, int TileN, int WarpM, int WarpN, int Stages, int Swizzle, bool Relu>
struct TiledLinear
{
    static constexpr int depth = 64 / int(sizeof(Element));
    static constexpr int access = 16 / int(sizeof(Element));

    using Epilogue = std::conditional_t<Relu,
                                        cutlass::epilogue::thread::LinearCombinationRelu<Element, access, float, float>,
                                        cutlass::epilogue::thread::LinearCombination<Element, access, float, float>>;

    using Gemm = cutlass::gemm::device::Gemm<
        Element, Layout, Element, Layout, Element, Layout, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<TileM, TileN, depth>,
        cutlass::gemm::GemmShape<WarpM, WarpN, depth>,
        cutlass::gemm::GemmShape<16, 8, 32 / int(sizeof(Element))>,
        Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swizzle>,
        Stages, 4, access>;

    static bool run(int rows, int inputs, int outputs, const Element* input, const Element* weights,
                    const Element* bias, Element* output, cudaStream_t stream)
    {
        const typename Gemm::Arguments arguments(
            {rows, outputs, inputs},
            {const_cast<Element*>(input), inputs},
            {const_cast<Element*>(weights), outputs},
            {const_cast<Element*>(bias ? bias : output), bias ? 0 : outputs},
            {output, outputs},
            {1.0f, bias ? 1.0f : 0.0f});

        return launch_cutlass<Gemm>(arguments, stream);
    }
};

template<typename Element>
using LinearRunner = bool (*)(int, int, int, const Element*, const Element*, const Element*, Element*,
                              cudaStream_t);

// On an RTX 3060 Laptop the 128 x 128 tile beat cuBLASLt on the HIGGS
// network's 28-input layer and the 64 x 128 tile on the transformer's
// 20,000-word output and feed-forward layers; which one serves a layer, if
// any, is timed by the caller. bf16 layers stay on cuBLASLt but for the
// narrow contractions below.
template<bool Relu>
constexpr LinearRunner<float> linear_runners[] = {
    &TiledLinear<float, 128, 128, 64, 64, 3, 8, Relu>::run,
    &TiledLinear<float, 64, 128, 32, 64, 3, 4, Relu>::run,
};

// The three tile shapes the narrow-contraction bf16 path has always carried.
// They used to be picked by a row ladder with boundaries at 512, 2,048 and
// 32,768, the last of which sent the widest shapes back to the middle tile --
// a non-monotone step no measurement backed. The tiles are unchanged; only the
// choice between them is now timed. All three share the epilogue, the alpha
// and beta, and -- because contraction <= 32 leaves the mainloop a single
// 32-wide K tile, walked by the same two 16-deep mma steps whatever the warp
// shape -- the accumulation order too, so they compute the same bytes and only
// the cost separates them. They also share the alignments and 48 KiB of shared
// memory, so the tile measured on a shape, or the middle one untimed, serves it
// whenever any of the three can.
template<bool Relu>
constexpr LinearRunner<Bf16> narrow_runners[] = {
    &TiledLinear<Bf16, 64, 64, 32, 64, 6, 1, Relu>::run,
    &TiledLinear<Bf16, 64, 128, 32, 64, 4, 1, Relu>::run,
    &TiledLinear<Bf16, 128, 128, 64, 64, 3, 1, Relu>::run,
};

// A ReLU layer and a one-output layer after it as one GEMM whose epilogue adds
// the bias, applies the ReLU, rounds to the layer's type, scales by the head's
// weight and sums each tile row into its partial (VisitorRowSumStore). Every
// tile is 64 bytes deep, 16 floats or 32 bf16 values.
template<typename Element, int TileM, int TileN, int WarpM, int Stages, int Swizzle>
struct ReluHead
{
    static_assert(TileN % relu_head_narrowest_tile == 0);

    static constexpr int access = 128 / cutlass::sizeof_bits<Element>::value;
    static constexpr int depth = 64 / int(sizeof(Element));
    static constexpr auto nearest = cutlass::FloatRoundStyle::round_to_nearest;

    using Threadblock = cutlass::gemm::GemmShape<TileM, TileN, depth>;
    using Warp = cutlass::gemm::GemmShape<WarpM, 64, depth>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, std::is_same_v<Element, float> ? 8 : 16>;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<Threadblock, Warp, Element, access, 1>;
    using PerUnit = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        ThreadMap, Element, cute::Stride<cute::_0, cute::_1, int32_t>>;

    template<template<class> class Function, typename Output>
    using Compute = cutlass::epilogue::threadblock::VisitorCompute<Function, Output, float, nearest>;

    template<typename Node, typename... Children>
    using Tree = cutlass::epilogue::threadblock::Sm80EVT<Node, Children...>;

    using Biased = Tree<Compute<cutlass::plus, float>, cutlass::epilogue::threadblock::VisitorAccFetch, PerUnit>;
    using Hidden = Tree<Compute<cutlass::epilogue::thread::ReLu, Element>, Biased>;
    using Weighted = Tree<Compute<cutlass::multiplies, float>, Hidden, PerUnit>;
    using Epilogue = Tree<cutlass::epilogue::threadblock::VisitorRowSumStore<ThreadMap>, Weighted>;

    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        Element, Layout, cutlass::ComplexTransform::kNone, access,
        Element, Layout, cutlass::ComplexTransform::kNone, access,
        Element, Layout, access,
        float, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        Threadblock, Warp, Instruction, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swizzle>,
        Stages, cutlass::arch::OpMultiplyAdd, 1>::GemmKernel;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static ReluHeadPartials run(int rows, int inputs, int outputs,
                                const void* input, const void* weights, const void* bias,
                                const void* head, float* partials, cudaStream_t stream)
    {
        const auto per_unit = [&](const void* values) -> typename PerUnit::Arguments
        {
            return {static_cast<const Element*>(values), Element(0), {cute::_0{}, cute::_1{}, int32_t(outputs)}};
        };

        const int tiles = (outputs + TileN - 1) / TileN;
        const typename Epilogue::Arguments epilogue{
            {{{{}, per_unit(bias), {}}, {}}, per_unit(head), {}},
            {partials, tiles}};

        const typename Gemm::Arguments arguments(
            cutlass::gemm::GemmUniversalMode::kGemm, {rows, outputs, inputs}, 1, epilogue,
            input, weights, nullptr, nullptr, 0, 0, 0, 0,
            int64_t(inputs), int64_t(outputs), int64_t(0), int64_t(0));

        return launch_cutlass<Gemm>(arguments, stream) ? ReluHeadPartials{tiles, tiles, 1} : ReluHeadPartials{};
    }
};

using HeadRunner = ReluHeadPartials (*)(int, int, int, const void*, const void*, const void*, const void*, float*,
                                        cudaStream_t);

// Fastest on the RTX 3060 Laptop's 65,536 x 1,024 -> 1,024 -> 1 layers, 6-10%
// ahead of cuBLASLt and the single-output kernel; the 64-row tile is there for
// short batches. The same tiles serve fp32 and bf16.
template<typename Element>
constexpr HeadRunner ampere_heads[] = {
    &ReluHead<Element, 128, 256, 64, 3, 8>::run,
    &ReluHead<Element, 256, 128, 64, 3, 8>::run,
    &ReluHead<Element, 128, 128, 64, 3, 8>::run,
    &ReluHead<Element, 64, 128, 32, 4, 4>::run,
};

}

static constexpr int ampere_head_count = int(std::size(ampere_heads<float>));
static_assert(std::size(ampere_head_names) == size_t(ampere_head_count));

// What runs when a narrow shape cannot be timed -- inside a graph capture, in
// deterministic mode or the steady-state freeze (device::variant_timing_allowed())
// -- or once the measurement cache is full. Medium is the old ladder's answer
// both just above 512 rows and again above 32,768, so it is the least surprising
// untimed pick; the one band it loses is 2,048-32,768, which the ladder gave to
// Large. That band is where the 16,384-row chunk lands, and capture does not
// lose it: optimizer.cpp warms training up once with capture disallowed and
// only records on the second pass, so the shape is already measured when the
// graph is taken.
static constexpr int narrow_variant_count = int(std::size(narrow_runners<false>));
static constexpr int narrow_default_variant = 1;

// Cached in place of a variant index for a shape none of the three can serve.
static constexpr int declined_variant = -1;

// One entry per shape actually seen. The narrow path is reached with a handful
// of row counts -- the batch size, the last partial batch, the 16,384-row
// chunk -- for one layer geometry, so a linear scan over a small fixed array
// beats a hash and cannot grow without bound. A shape none of the three can
// serve takes a slot as well, as a cached decline. Shapes past the cap run the
// default tile untimed rather than evicting a measurement, which keeps the cost
// of an unexpected shape at zero extra launches instead of four per call.
static constexpr int max_measured_shapes = 32;

namespace
{

struct NarrowVariantCache
{
    struct Entry
    {
        int rows = 0;
        int contraction = 0;
        int out_features = 0;
        bool relu = false;
        int variant = narrow_default_variant;
    };

    Entry entries[max_measured_shapes];
    int count = 0;

    const Entry* find(int rows, int contraction, int out_features, bool relu) const
    {
        for (int index = 0; index < count; ++index)
        {
            const Entry& entry = entries[index];
            if (entry.rows == rows && entry.contraction == contraction
                && entry.out_features == out_features && entry.relu == relu)
                return &entry;
        }
        return nullptr;
    }

    void insert(int rows, int contraction, int out_features, bool relu, int variant)
    {
        if (count >= max_measured_shapes) return;
        entries[count] = {rows, contraction, out_features, relu, variant};
        ++count;
    }
};

struct NarrowMeasurement
{
    int variant = narrow_default_variant;
    bool served = false;

    // The time of one call of each tile, infinite for one that did not run or
    // was not timed.
    float milliseconds[narrow_variant_count];
};

}

// Whether 128-bit accesses load every operand: the inputs and the outputs whole
// vectors and every pointer 16-byte aligned, which a null bias is.
template<typename... Pointers>
static bool loadable(bool bf16, int rows, int inputs, int outputs, const Pointers*... pointers)
{
    const int access = bf16 ? 8 : 4;
    return rows > 0 && inputs > 0 && outputs > 0 && inputs % access == 0 && outputs % access == 0
        && are_aligned<16>(pointers...);
}

// Thread-local for the same reason the cuBLASLt plan cache is: there is one GPU
// thread and lanes are streams within it, so a lock would guard nothing while
// being held across a device synchronize.
static NarrowVariantCache& narrow_variant_cache()
{
    static thread_local NarrowVariantCache cache;
    return cache;
}

// Times every narrow tile that can implement the shape and returns the fastest.
//
// The launches go on the caller's own pointers with no scratch, because the
// product is idempotent: alpha is 1, beta multiplies the bias operand held at
// stride 0, and the destination is never also a source, so each launch leaves
// the same bytes behind. A tile that cannot implement the shape is skipped
// rather than counted, and `served` stays false only when none of the three
// ran, which is the one case that must reach the caller as a decline.
template<bool Relu>
static NarrowMeasurement measure_narrow(int rows, int contraction, int out_features,
                                        const Bf16* input, const Bf16* weights, const Bf16* bias,
                                        Bf16* output, cudaStream_t stream)
{
    constexpr int timed_runs = 3;

    NarrowMeasurement measurement;
    std::fill(std::begin(measurement.milliseconds), std::end(measurement.milliseconds),
              std::numeric_limits<float>::infinity());
    const auto start = opennn::device::CudaEvent::try_create_timing();
    const auto stop = opennn::device::CudaEvent::try_create_timing();

    float best_ms = std::numeric_limits<float>::infinity();
    for (int variant = 0; variant < narrow_variant_count; ++variant)
    {
        const auto run = [&] {
            return narrow_runners<Relu>[variant](rows, contraction, out_features,
                                                 input, weights, bias, output, stream);
        };

        if (!run()) continue;

        if (!measurement.served)
        {
            measurement.variant = variant;
            measurement.served = true;
        }

        if (!start || !stop) continue;

        const std::optional<float> milliseconds =
            opennn::device::time_on_device(stream, run, timed_runs, start, stop);
        if (!milliseconds) { cudaGetLastError(); continue; }

        measurement.milliseconds[variant] = *milliseconds / float(timed_runs);
        if (*milliseconds < best_ms)
        {
            best_ms = *milliseconds;
            measurement.variant = variant;
        }
    }

    return measurement;
}

template<bool Relu>
static bool dispatch_narrow(int rows, int contraction, int out_features,
                            const Bf16* input, const Bf16* weights, const Bf16* bias,
                            Bf16* output, cudaStream_t stream)
{
    int variant = narrow_default_variant;

    NarrowVariantCache& cache = narrow_variant_cache();
    if (const NarrowVariantCache::Entry* const entry = cache.find(rows, contraction, out_features, Relu))
    {
        if (entry->variant == declined_variant) return false;
        variant = entry->variant;
    }
    else if (cache.count < max_measured_shapes && opennn::device::variant_timing_allowed())
    {
        const NarrowMeasurement measurement = measure_narrow<Relu>(rows, contraction, out_features,
                                                                   input, weights, bias, output, stream);

        // The decline is cached like a pick. can_implement is a pure function of
        // the problem size and the alignments, and the three tiles carry the
        // same AlignmentA, AlignmentB and epilogue vector width while the caller
        // has already fixed all four pointers at 16 bytes, so the answer cannot
        // change between calls for one key. Leaving it uncached would make a
        // declined shape re-enter measure_narrow() on every forward, paying a
        // cudaStreamIsCapturing and three can_implement checks where the old
        // ladder paid one.
        //
        // A pick is cached even when the events failed and it is only the first
        // tile that ran, so a shape is probed once rather than on every call.
        cache.insert(rows, contraction, out_features, Relu,
                     measurement.served ? measurement.variant : declined_variant);

        // The trace's times are each tile's, in narrow_runners' order. The
        // cuBLASLt kernel that serves a declined shape is not timed here, so
        // the line has no baseline.
        opennn::device::log_kernel_choice(
            "narrow-K linear",
            "rows=" + std::to_string(rows) + " inputs=" + std::to_string(contraction)
                + " outputs=" + std::to_string(out_features) + (Relu ? " bf16 bias relu" : " bf16 bias"),
            measurement.served ? "narrow-K tile " + std::to_string(measurement.variant) : std::string("cuBLASLt"),
            measurement.milliseconds);

        if (!measurement.served) return false;

        variant = measurement.variant;
    }

    return narrow_runners<Relu>[variant](rows, contraction, out_features, input, weights, bias, output, stream);
}

int cutlass_linear_variant_count()
{
    return opennn::device::has_tensor_core_tiles() ? int(std::size(linear_runners<false>)) : 0;
}

bool cutlass_linear_forward(int variant, int rows, int inputs, int outputs, const float* input,
                            const float* weights, const float* bias, float* output, bool relu,
                            cudaStream_t stream)
{
    if (!loadable(false, rows, inputs, outputs, input, weights, bias, output)
        || variant < 0 || variant >= cutlass_linear_variant_count())
        return false;

    return (relu ? linear_runners<true> : linear_runners<false>)[variant](rows, inputs, outputs, input,
                                                                          weights, bias, output, stream);
}

bool narrow_k_linear_forward_cutlass(Index rows, Index contraction, Index out_features,
                                     const void* input, const void* weights, const void* bias,
                                     void* output, bool relu, cudaStream_t stream)
{
    if (contraction <= 0 || contraction > 32 || contraction % 4 != 0) return false;
    if (out_features <= 0 || out_features % 8 != 0) return false;
    if (rows <= 0 || rows > Index(std::numeric_limits<int>::max())) return false;
    if (!bias || !are_aligned<16>(input, weights, bias, output)) return false;

    const int rows_int = int(rows);
    const int contraction_int = int(contraction);
    const int out_int = int(out_features);

    const Bf16* const a = static_cast<const Bf16*>(input);
    const Bf16* const b = static_cast<const Bf16*>(weights);
    const Bf16* const c = static_cast<const Bf16*>(bias);
    Bf16* const d = static_cast<Bf16*>(output);

    return relu
        ? dispatch_narrow<true>(rows_int, contraction_int, out_int, a, b, c, d, stream)
        : dispatch_narrow<false>(rows_int, contraction_int, out_int, a, b, c, d, stream);
}

// Ampere's tiles read the weights as stored, [inputs, outputs]. Hopper's read
// them so in bf16 and transposed in TF32; transposed bf16 weights none reads.
int cutlass_relu_head_variant_count(bool bf16, bool weights_transposed)
{
    if (!opennn::device::has_tensor_core_tiles() || (bf16 && weights_transposed)) return 0;
    return (weights_transposed ? 0 : ampere_head_count) + (bf16 != weights_transposed ? hopper_head_count() : 0);
}

ReluHeadPartials cutlass_relu_head_forward(int variant, bool bf16, bool weights_transposed, int rows, int inputs,
                                           int outputs, const void* input, const void* weights, const void* bias,
                                           const void* head, float* partials, cudaStream_t stream)
{
    if (!loadable(bf16, rows, inputs, outputs, input, weights, bias, head, partials) || !head || !partials
        || variant < 0 || variant >= cutlass_relu_head_variant_count(bf16, weights_transposed))
        return {};

    // Past Ampere's tiles come Hopper's, whose partials run down the rows.
    const int ampere_heads_offered = weights_transposed ? 0 : ampere_head_count;
    if (variant < ampere_heads_offered)
        return (bf16 ? ampere_heads<Bf16> : ampere_heads<float>)[variant](rows, inputs, outputs, input, weights,
                                                                          bias, head, partials, stream);
#ifdef OPENNN_HAS_HOPPER_KERNELS
    return cutlass_relu_head_sm90_forward(variant - ampere_heads_offered, bf16, rows, inputs, outputs, input,
                                          weights, bias, head, partials, stream);
#else
    return {};
#endif
}

#else

int cutlass_linear_variant_count()
{
    return 0;
}

bool cutlass_linear_forward(int, int, int, int, const float*, const float*, const float*, float*, bool,
                            cudaStream_t)
{
    return false;
}

bool narrow_k_linear_forward_cutlass(Index, Index, Index, const void*, const void*, const void*, void*, bool,
                                     cudaStream_t)
{
    return false;
}

int cutlass_relu_head_variant_count(bool, bool)
{
    return 0;
}

ReluHeadPartials cutlass_relu_head_forward(int, bool, bool, int, int, int, const void*, const void*, const void*,
                                           const void*, float*, cudaStream_t)
{
    return {};
}

#endif
