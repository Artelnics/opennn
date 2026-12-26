// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/cuda/cutlass_conv.cuh"

#ifdef OPENNN_HAS_CUTLASS

#include <iterator>

#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"

#include "opennn/core/device_backend.h"

// The tiles are built on Ampere's TF32 and BF16 mma, which trap below compute
// capability 8.0: there the kernels report no variants and callers use cuDNN.
static bool has_tensor_core_tiles()
{
    static const bool supported = opennn::device::cuda_compute_capability() >= 80;
    return supported;
}

namespace
{

// A convolution followed by a folded batch normalization needs two numbers
// per output channel in its epilogue, the scale and the shift, and CUTLASS
// 2.x's broadcast epilogue carries one per-channel vector. The vector is
// therefore one 64-bit element per channel holding both floats, scale in the
// low half. ElementCompute is double only so that the epilogue's conversion
// of that vector is the identity and the bits arrive as they were written;
// the arithmetic below is fp32. The alternative, a copy of the weights with
// the scale folded in, is the second set of convolution weights the folded
// path was built to avoid: 90 MiB on ResNet-50.
template<int Count>
struct ScaleShiftActivation
{
    using ElementOutput = float;
    using ElementD = float;
    using ElementC = float;
    using ElementAccumulator = float;
    using ElementCompute = double;
    using ElementZ = float;
    using ElementT = float;
    using ElementVector = double;

    static int const kElementsPerAccess = Count;
    static int const kCount = Count;
    static bool const kIsSingleSource = true;
    static bool const kStoreZ = true;
    static bool const kStoreT = false;
    static bool const kIsHeavy = false;

    using FragmentAccumulator = cutlass::Array<float, Count>;
    using FragmentCompute = cutlass::Array<double, Count>;
    using FragmentC = cutlass::Array<float, Count>;
    using FragmentZ = cutlass::Array<float, Count>;
    using FragmentT = cutlass::Array<float, Count>;
    using FragmentOutput = FragmentZ;

    struct Params
    {
        float residual = 0.0f;   // 1 reads the source tensor and adds it
        int relu = 0;

        CUTLASS_HOST_DEVICE Params() {}
        CUTLASS_HOST_DEVICE Params(float residual_, int relu_) : residual(residual_), relu(relu_) {}
    };

    float residual;
    int relu;

    CUTLASS_HOST_DEVICE explicit ScaleShiftActivation(const Params& params)
        : residual(params.residual), relu(params.relu) {}

    CUTLASS_HOST_DEVICE bool is_source_needed() const { return residual != 0.0f; }

    // Only serial split-K calls this, and every launch here has one K slice.
    CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

    CUTLASS_DEVICE static float activate(float value, int relu)
    {
        return relu ? fmaxf(value, 0.0f) : value;
    }

    CUTLASS_DEVICE static float2 unpack(double pair)
    {
        const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(pair));
        return make_float2(__uint_as_float(static_cast<unsigned>(bits)),
                           __uint_as_float(static_cast<unsigned>(bits >> 32)));
    }

    CUTLASS_DEVICE void operator()(FragmentZ& z, FragmentT&, const FragmentAccumulator& accumulator,
                                   const FragmentC& source, const FragmentCompute& pairs) const
    {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Count; ++i)
        {
            const float2 scale_shift = unpack(pairs[i]);
            z[i] = activate(fmaf(scale_shift.x, accumulator[i], scale_shift.y) + residual * source[i], relu);
        }
    }

    CUTLASS_DEVICE void operator()(FragmentZ& z, FragmentT&, const FragmentAccumulator& accumulator,
                                   const FragmentCompute& pairs) const
    {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Count; ++i)
        {
            const float2 scale_shift = unpack(pairs[i]);
            z[i] = activate(fmaf(scale_shift.x, accumulator[i], scale_shift.y), relu);
        }
    }
};

using Layout = cutlass::layout::TensorNHWC;

// Every tile loads four channels at a time.
template<int TileM, int TileN, int TileK, int WarpM, int WarpN, int Stages>
struct TiledConvolution
{
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
        float, Layout, float, Layout, float, Layout, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<TileM, TileN, TileK>,
        cutlass::gemm::GemmShape<WarpM, WarpN, TileK>,
        cutlass::gemm::GemmShape<16, 8, 8>,
        ScaleShiftActivation<4>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,
        Stages,
        cutlass::arch::OpMultiplyAdd,
        cutlass::conv::IteratorAlgorithm::kOptimized,
        cutlass::conv::StrideSupport::kUnity,
        4,
        4>::Kernel;

    using Convolution = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;

    static bool run(const cutlass::conv::Conv2dProblemSize& problem,
                    const float* input, const float* weights, const float* scale_shift,
                    const float* residual, float* output, bool relu, cudaStream_t stream)
    {
        const Layout output_layout = Layout::packed({problem.N, problem.P, problem.Q, problem.K});

        typename Convolution::Arguments arguments(
            problem,
            {const_cast<float*>(input), Layout::packed({problem.N, problem.H, problem.W, problem.C})},
            {const_cast<float*>(weights), Layout::packed({problem.K, problem.R, problem.S, problem.C})},
            {const_cast<float*>(residual ? residual : output), output_layout},
            {output, output_layout},
            {residual ? 1.0f : 0.0f, relu ? 1 : 0},
            cutlass::conv::SplitKMode::kSerial,
            const_cast<float*>(scale_shift),
            nullptr,
            0,
            problem.K);

        Convolution convolution;
        if (convolution.can_implement(arguments) != cutlass::Status::kSuccess) return false;
        if (Convolution::get_workspace_size(arguments) != 0) return false;
        if (convolution.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess) return false;

        return convolution(stream) == cutlass::Status::kSuccess;
    }
};

// Each was the fastest on at least one of ResNet-50's 23 distinct
// convolutions at batch 32 on an RTX 3060 Laptop; 256x64 and 64x256 never were
// and are left out. Which one serves a layer is timed, against cuDNN as well,
// by the caller.
using Runner = bool (*)(const cutlass::conv::Conv2dProblemSize&, const float*, const float*,
                        const float*, const float*, float*, bool, cudaStream_t);

constexpr Runner runners[] = {
    &TiledConvolution<128, 128, 16, 64, 64, 4>::run,
    &TiledConvolution<128, 128, 32, 64, 64, 3>::run,
    &TiledConvolution<128, 64, 16, 64, 32, 4>::run,
    &TiledConvolution<64, 128, 16, 32, 64, 4>::run,
    &TiledConvolution<64, 64, 16, 32, 32, 5>::run,
};

constexpr int variant_count = int(std::size(runners));

bool aligned(const void* pointer, size_t bytes)
{
    return reinterpret_cast<uintptr_t>(pointer) % bytes == 0;
}

}

int cutlass_convolution_variant_count()
{
    return has_tensor_core_tiles() ? variant_count : 0;
}

bool cutlass_convolution_forward(int variant, const CutlassConvolutionShape& shape,
                                 const float* input, const float* weights,
                                 const float* scale_shift, const float* residual,
                                 float* output, bool relu, cudaStream_t stream)
{
    // Four floats per access, and the pairs as 32-byte groups of four channels.
    if (variant < 0 || variant >= cutlass_convolution_variant_count()
        || shape.channels % 4 != 0 || shape.kernels % 4 != 0)
        return false;
    if (!aligned(input, 16) || !aligned(weights, 16) || !aligned(output, 16)
        || (residual && !aligned(residual, 16)) || !aligned(scale_shift, 32))
        return false;

    const long long input_elements = 1ll * shape.batch * shape.height * shape.width * shape.channels;
    const long long output_elements = 1ll * shape.batch * shape.output_height * shape.output_width * shape.kernels;
    if (input_elements >= (1ll << 31) || output_elements >= (1ll << 31)) return false;

    const cutlass::conv::Conv2dProblemSize problem(
        {shape.batch, shape.height, shape.width, shape.channels},
        {shape.kernels, shape.kernel_height, shape.kernel_width, shape.channels},
        {shape.padding_height, shape.padding_height, shape.padding_width, shape.padding_width},
        {shape.row_stride, shape.column_stride},
        {1, 1},
        {shape.batch, shape.output_height, shape.output_width, shape.kernels},
        cutlass::conv::Mode::kCrossCorrelation,
        1);

    return runners[variant](problem, input, weights, scale_shift, residual, output, relu, stream);
}

#else

int cutlass_convolution_variant_count()
{
    return 0;
}

bool cutlass_convolution_forward(int, const CutlassConvolutionShape&,
                                 const float*, const float*, const float*, const float*,
                                 float*, bool, cudaStream_t)
{
    return false;
}

#endif
