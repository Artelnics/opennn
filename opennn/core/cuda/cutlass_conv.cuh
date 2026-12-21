// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef CUTLASS_CONV_CUH
#define CUTLASS_CONV_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

struct CutlassConvolutionShape
{
    int batch = 0;
    int height = 0;
    int width = 0;
    int channels = 0;
    int kernels = 0;
    int kernel_height = 0;
    int kernel_width = 0;
    int padding_height = 0;
    int padding_width = 0;
    int row_stride = 1;
    int column_stride = 1;
    int output_height = 0;
    int output_width = 0;
};

// The tile shapes of the fp32 convolution below, or 0 when the library was
// built without CUTLASS.
int cutlass_convolution_variant_count();

// output = act(scale[k] * conv(input, weights) + shift[k] (+ residual)) on
// TF32 tensor cores: NHWC activations, KRSC weights, everything fp32.
// scale_shift holds one (scale, shift) pair of floats per output channel.
// Returns false, having launched nothing, when the variant cannot serve the
// shape, and false as well when the launch fails.
bool cutlass_convolution_forward(int variant, const CutlassConvolutionShape& shape,
                                 const float* input, const float* weights,
                                 const float* scale_shift, const float* residual,
                                 float* output, bool relu, cudaStream_t stream);

#endif

#endif
