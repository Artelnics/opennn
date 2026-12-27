// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/cuda/cutlass_linear.cuh"

#ifdef OPENNN_HAS_HOPPER_KERNELS
#include "opennn/core/cuda/cutlass_relu_head_sm90.cuh"
#endif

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

#ifdef OPENNN_HAS_CUTLASS

#include <algorithm>
#include <initializer_list>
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

#include "opennn/core/device_backend.h"

// The tiles are built on Ampere's TF32 and BF16 mma, which trap below compute
// capability 8.0: there the kernels report no variants and callers use cuBLASLt.
static bool has_tensor_core_tiles()
{
    static const bool supported = opennn::device::cuda_compute_capability() >= 80;
    return supported;
}

// Hopper's tiles are built for sm_90a and run on compute capability 9.0 alone.
static int hopper_head_count(bool bf16)
{
#ifdef OPENNN_HAS_HOPPER_KERNELS
    static const bool hopper = opennn::device::cuda_compute_capability() == 90;
    return hopper ? cutlass_relu_head_sm90_variant_count(bf16) : 0;
#else
    (void)bf16;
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

// 128 bits per access on every operand: four floats or eight bf16 values, so
// the inputs and the outputs must be multiples of that. fp32 runs on TF32
// tensor cores, like cuBLASLt's fp32 kernels.
// A linear layer, output = act(input * weights + bias), on TF32 tiles. The
// bias is the C operand at stride 0, added with beta = 1; without one beta is
// 0 and C is never read.
template<int TileM, int TileN, int WarpM, int WarpN, int Stages, int Swizzle, bool Relu>
struct TiledLinear
{
    using Epilogue = std::conditional_t<Relu,
                                        cutlass::epilogue::thread::LinearCombinationRelu<float, 4, float, float>,
                                        cutlass::epilogue::thread::LinearCombination<float, 4, float, float>>;

    using Gemm = cutlass::gemm::device::Gemm<
        float, Layout, float, Layout, float, Layout, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<TileM, TileN, 16>,
        cutlass::gemm::GemmShape<WarpM, WarpN, 16>,
        cutlass::gemm::GemmShape<16, 8, 8>,
        Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swizzle>,
        Stages, 4, 4>;

    static bool run(int rows, int inputs, int outputs, const float* input, const float* weights,
                    const float* bias, float* output, cudaStream_t stream)
    {
        const typename Gemm::Arguments arguments(
            {rows, outputs, inputs},
            {const_cast<float*>(input), inputs},
            {const_cast<float*>(weights), outputs},
            {const_cast<float*>(bias ? bias : output), bias ? 0 : outputs},
            {output, outputs},
            {1.0f, bias ? 1.0f : 0.0f});

        Gemm gemm;
        return gemm.can_implement(arguments) == cutlass::Status::kSuccess
            && Gemm::get_workspace_size(arguments) == 0
            && gemm.initialize(arguments, nullptr, stream) == cutlass::Status::kSuccess
            && gemm(stream) == cutlass::Status::kSuccess;
    }
};

using LinearRunner = bool (*)(int, int, int, const float*, const float*, const float*, float*, cudaStream_t);

// On an RTX 3060 Laptop the 128 x 128 tile beat cuBLASLt on the HIGGS
// network's 28-input layer and the 64 x 128 tile on the transformer's
// 20,000-word output and feed-forward layers; which one serves a layer, if
// any, is timed by the caller. bf16 layers stay on cuBLASLt.
template<bool Relu>
constexpr LinearRunner linear_runners[] = {
    &TiledLinear<128, 128, 64, 64, 3, 8, Relu>::run,
    &TiledLinear<64, 128, 32, 64, 3, 4, Relu>::run,
};

// A ReLU layer and a one-output layer after it as one GEMM whose epilogue adds
// the bias, applies the ReLU, rounds to the layer's type, scales by the head's
// weight and sums each tile row into its partial (VisitorRowSumStore).
template<typename Element, int TileM, int TileN, int TileK, int WarpM, int Stages, int Swizzle>
struct ReluHead
{
    static_assert(TileN % relu_head_narrowest_tile == 0);

    static constexpr int access = 128 / cutlass::sizeof_bits<Element>::value;
    static constexpr auto nearest = cutlass::FloatRoundStyle::round_to_nearest;

    using Threadblock = cutlass::gemm::GemmShape<TileM, TileN, TileK>;
    using Warp = cutlass::gemm::GemmShape<WarpM, 64, TileK>;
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

    static int run(int rows, int inputs, int outputs,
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

        Gemm gemm;
        const bool launched = gemm.can_implement(arguments) == cutlass::Status::kSuccess
            && Gemm::get_workspace_size(arguments) == 0
            && gemm.initialize(arguments, nullptr, stream) == cutlass::Status::kSuccess
            && gemm.run(stream) == cutlass::Status::kSuccess;
        return launched ? tiles : 0;
    }
};

using HeadRunner = int (*)(int, int, int, const void*, const void*, const void*, const void*, float*,
                           cudaStream_t);

// Fastest on the RTX 3060 Laptop's 65,536 x 1,024 -> 1,024 -> 1 layers, 6-10%
// ahead of cuBLASLt and the single-output kernel; the 64-row tile is there for
// short batches.
constexpr HeadRunner fp32_heads[] = {
    &ReluHead<float, 128, 256, 16, 64, 3, 8>::run,
    &ReluHead<float, 256, 128, 16, 64, 3, 8>::run,
    &ReluHead<float, 128, 128, 16, 64, 3, 8>::run,
    &ReluHead<float, 64, 128, 16, 32, 4, 4>::run,
};

constexpr HeadRunner bf16_heads[] = {
    &ReluHead<Bf16, 128, 256, 32, 64, 3, 8>::run,
    &ReluHead<Bf16, 256, 128, 32, 64, 3, 8>::run,
    &ReluHead<Bf16, 128, 128, 32, 64, 3, 8>::run,
    &ReluHead<Bf16, 64, 128, 32, 32, 4, 4>::run,
};

// Whether 128-bit accesses load every operand: the inputs and the outputs whole
// vectors and every pointer 16-byte aligned, which a null bias is.
bool loadable(bool bf16, int rows, int inputs, int outputs, std::initializer_list<const void*> pointers)
{
    const int access = bf16 ? 8 : 4;
    return rows > 0 && inputs > 0 && outputs > 0 && inputs % access == 0 && outputs % access == 0
        && std::all_of(pointers.begin(), pointers.end(),
                       [](const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; });
}

}

int cutlass_linear_variant_count()
{
    return has_tensor_core_tiles() ? int(std::size(linear_runners<false>)) : 0;
}

bool cutlass_linear_forward(int variant, int rows, int inputs, int outputs, const float* input,
                            const float* weights, const float* bias, float* output, bool relu,
                            cudaStream_t stream)
{
    if (!loadable(false, rows, inputs, outputs, {input, weights, bias, output})
        || variant < 0 || variant >= cutlass_linear_variant_count())
        return false;

    return (relu ? linear_runners<true> : linear_runners<false>)[variant](rows, inputs, outputs, input,
                                                                          weights, bias, output, stream);
}

// Ampere's tiles read the weights as stored, [inputs, outputs]; transposed
// fp32 weights are read by Hopper's TF32 tiles alone, and bf16 ones by none.
static int ampere_head_count(bool bf16, bool weights_transposed)
{
    if (weights_transposed) return 0;
    return bf16 ? int(std::size(bf16_heads)) : int(std::size(fp32_heads));
}

int cutlass_relu_head_variant_count(bool bf16, bool weights_transposed)
{
    if (!has_tensor_core_tiles() || (bf16 && weights_transposed)) return 0;
    const bool hopper = bf16 || weights_transposed;
    return ampere_head_count(bf16, weights_transposed) + (hopper ? hopper_head_count(bf16) : 0);
}

ReluHeadPartials cutlass_relu_head_forward(int variant, bool bf16, bool weights_transposed, int rows, int inputs,
                                           int outputs, const void* input, const void* weights, const void* bias,
                                           const void* head, float* partials, cudaStream_t stream)
{
    if (!loadable(bf16, rows, inputs, outputs, {input, weights, bias, head, partials}) || !head || !partials
        || variant < 0 || variant >= cutlass_relu_head_variant_count(bf16, weights_transposed))
        return {};

    // Past Ampere's tiles come Hopper's, whose partials run down the rows.
    const int ampere_heads = ampere_head_count(bf16, weights_transposed);
    if (variant >= ampere_heads)
    {
#ifdef OPENNN_HAS_HOPPER_KERNELS
        int tile_stride = 0;
        const int tiles = cutlass_relu_head_sm90_forward(variant - ampere_heads, bf16, rows, inputs, outputs,
                                                         input, weights, bias, head, partials, &tile_stride,
                                                         stream);
        if (tiles > 0) return {tiles, 1, tile_stride};
#endif
        return {};
    }

    const int tiles = (bf16 ? bf16_heads : fp32_heads)[variant](rows, inputs, outputs, input, weights, bias,
                                                                head, partials, stream);
    return tiles > 0 ? ReluHeadPartials{tiles, tiles, 1} : ReluHeadPartials{};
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
