// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The fused ReLU and one-output layer pair of cutlass_linear.cu on Hopper's
// warpgroup MMA and TMA, in bf16 and in fp32 on TF32. cutlass_linear.cu's tiles are Ampere's mma
// and run the HIGGS network's 262,144 x 1,024 -> 1,024 -> 1 layers in 1.3-1.6 ms
// on an H100, behind cuBLASLt's 0.73 ms GEMM and the 0.18 ms single-output
// kernel after it; there the hidden layer's 512 MiB are stored and read back
// for one dot product per row. These tiles run the GEMM at Hopper's rate and
// leave, per row and block of hidden units, the partial sum
// sum_h relu(input * weights[:, h] + bias[h]) * head[h] instead.
//
// The epilogue is the same tree as the Ampere one: bias, ReLU, rounding to
// bf16 as a stored hidden layer would hold it, the head's weight, and a row
// sum per tile that CUTLASS's column reduction stores without atomics, so the
// result does not depend on scheduling. The output D is not stored at all.
//
// TF32 warpgroup MMA reads both operands K-major, so the fp32 tiles take the
// hidden layer's weights transposed, [outputs, inputs], the layout inference
// keeps fp32 weights in on Hopper (Network::activate_transposed_inference_weights);
// the bf16 tiles read them as the library stores them, [inputs, outputs].

#include "opennn/core/cuda/cutlass_relu_head_sm90.cuh"

#include <iterator>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

namespace
{

// Using-declarations, not `using namespace cute`: nvcc's host stub names this
// anonymous namespace, and with cute's own one in scope the name is ambiguous.
using cute::Shape;
using cute::Stride;
using cute::_0;
using cute::_1;
using cute::_2;
using cute::_32;
using cute::_64;
using cute::_128;
using cute::_256;
using Bf16 = cutlass::bfloat16_t;
using Layout = cutlass::layout::RowMajor;
namespace fusion = cutlass::epilogue::fusion;

constexpr auto nearest = cutlass::FloatRoundStyle::round_to_nearest;

// An epilogue without a D takes the element type its layouts are derived from
// from the tree's auxiliary output (fusion::get_element_aux_t). This tree has
// none and stores no matrix, so it names the operands' type; with no D,
// nothing of that type is allocated or written.
template<class Tree, class Element>
struct WithoutD : Tree
{
    using Tree::Tree;
    using ElementAux = Element;
};

template<class Element, class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct HopperReluHead
{
    static constexpr bool bf16 = std::is_same_v<Element, Bf16>;

    // 128 bits of the type, the alignment TMA needs of every row.
    static constexpr int access = 16 / int(sizeof(Element));

    // The weights' layout as the B operand: N-major [inputs, outputs] in bf16,
    // K-major [outputs, inputs] in TF32.
    using LayoutB = std::conditional_t<bf16, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>;

    // One value per hidden unit, broadcast down the tile's rows.
    using PerUnit = fusion::Sm90RowBroadcast<0, TileShape, Element, float, Stride<_0, _1, int64_t>, access>;

    template<template<class> class Function, typename Output>
    using Compute = fusion::Sm90Compute<Function, Output, float, nearest>;

    using Biased = fusion::Sm90EVT<Compute<cutlass::plus, float>, fusion::Sm90AccFetch, PerUnit>;
    using Hidden = fusion::Sm90EVT<Compute<cutlass::epilogue::thread::ReLu, Element>, Biased>;
    using Weighted = fusion::Sm90EVT<Compute<cutlass::multiplies, float>, Hidden, PerUnit>;

    // Not the final reduction: each tile's row sums go to the partials, which
    // relu_head_finish_cuda adds up in a fixed order.
    using RowSum = fusion::Sm90ColReduction<cutlass::plus, cutlass::plus, cutlass::plus, 0, TileShape,
                                            float, float, nearest, Stride<_1, _0, int64_t>, 4, true, false>;
    using Callbacks = WithoutD<fusion::Sm90EVT<RowSum, Weighted>, Element>;

    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float,
        void, Layout, access,
        void, Layout, access,
        EpilogueSchedule, Callbacks>::CollectiveOp;

    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        Element, Layout, access,
        Element, LayoutB, access,
        float, TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<int(sizeof(typename Epilogue::SharedStorage))>,
        KernelSchedule>::CollectiveOp;

    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static constexpr int tile_rows = int(cute::size<0>(TileShape{}));
    static constexpr int tile_columns = int(cute::size<1>(TileShape{}));

    static int run(int rows, int inputs, int outputs, const void* input, const void* weights,
                   const void* bias, const void* head, float* partials, int* tile_stride,
                   cudaStream_t stream)
    {
        // The clusters that fit at once are queried once, not on every call.
        static const cutlass::KernelHardwareInfo hardware = []
        {
            int device = 0;
            cudaGetDevice(&device);
            return cutlass::KernelHardwareInfo::make_kernel_hardware_info<Kernel>(device);
        }();

        const auto per_unit = [](const void* values) -> typename PerUnit::Arguments
        {
            return {static_cast<const Element*>(values), Element(0), {}};
        };

        typename Kernel::StrideB weight_stride{};
        if constexpr (bf16)
            weight_stride = {_1{}, int64_t(outputs), int64_t(0)};
        else
            weight_stride = {int64_t(inputs), _1{}, int64_t(0)};

        typename Gemm::Arguments arguments{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {rows, outputs, inputs, 1},
            {static_cast<const Element*>(input), typename Kernel::StrideA{int64_t(inputs), _1{}, int64_t(0)},
             static_cast<const Element*>(weights), weight_stride},
            {{}, nullptr, {}, nullptr, {}},
            hardware};

        arguments.epilogue.thread = {
            {{{{}, per_unit(bias), {}}, {}}, per_unit(head), {}},
            {partials, 0.0f, {}}};

        Gemm gemm;
        const bool launched = gemm.can_implement(arguments) == cutlass::Status::kSuccess
            && Gemm::get_workspace_size(arguments) == 0
            && gemm.initialize(arguments, nullptr, stream) == cutlass::Status::kSuccess
            && gemm.run(stream) == cutlass::Status::kSuccess;
        if (!launched) return 0;

        *tile_stride = (rows + tile_rows - 1) / tile_rows * tile_rows;
        return (outputs + tile_columns - 1) / tile_columns;
    }
};

using Cooperative = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using CooperativeEpilogue = cutlass::epilogue::TmaWarpSpecializedCooperative;
using Pingpong = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using PingpongEpilogue = cutlass::epilogue::TmaWarpSpecialized;

using HeadRunner = int (*)(int, int, int, const void*, const void*, const void*, const void*, float*, int*,
                           cudaStream_t);

// The first is the shape cuBLASLt picks for the HIGGS network's 1,024 x 1,024
// layer on an H100; the caller times them all against the unfused pair. The
// TF32 tiles are as wide, on half the depth: 32 four-byte values make the 128
// bytes a bf16 tile reads in 64.
template<class Element, class Depth>
constexpr HeadRunner heads[] = {
    &HopperReluHead<Element, Shape<_256, _128, Depth>, Shape<_1, _2, _1>, Cooperative, CooperativeEpilogue>::run,
    &HopperReluHead<Element, Shape<_128, _256, Depth>, Shape<_2, _1, _1>, Cooperative, CooperativeEpilogue>::run,
    &HopperReluHead<Element, Shape<_128, _128, Depth>, Shape<_1, _1, _1>, Cooperative, CooperativeEpilogue>::run,
    &HopperReluHead<Element, Shape<_128, _128, Depth>, Shape<_1, _1, _1>, Pingpong, PingpongEpilogue>::run,
};

constexpr const HeadRunner* bf16_heads = heads<Bf16, _64>;
constexpr const HeadRunner* tf32_heads = heads<float, _32>;
constexpr int head_count = int(std::size(heads<Bf16, _64>));

}

int cutlass_relu_head_sm90_variant_count(bool)
{
    return head_count;
}

int cutlass_relu_head_sm90_forward(int variant, bool bf16, int rows, int inputs, int outputs,
                                   const void* input, const void* weights, const void* bias,
                                   const void* head, float* partials, int* tile_stride,
                                   cudaStream_t stream)
{
    if (variant < 0 || variant >= head_count || !tile_stride) return 0;
    return (bf16 ? bf16_heads : tf32_heads)[variant](rows, inputs, outputs, input, weights, bias, head, partials,
                                                     tile_stride, stream);
}
