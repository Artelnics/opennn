// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cfloat>
#include <cmath>

#ifdef __CUDACC__
#define OPENNN_SCALING_INLINE __host__ __device__ __forceinline__
#else
#define OPENNN_SCALING_INLINE inline
#endif

namespace opennn
{

enum class ScalerMethod
{
    None,
    MinimumMaximum,
    MeanStandardDeviation,
    StandardDeviation,
    Logarithm,
    ImageMinMax
};

namespace scaling_detail
{

// Apply in this order to preserve small differences between large nearby values.
struct Factors
{
    float center = 0.0f;
    float divisor = 1.0f;
    float multiplier = 1.0f;
    float offset = 0.0f;

    template<bool Inverse>
    static OPENNN_SCALING_INLINE Factors minmax(float minimum, float span, float low, float high)
    {
        if constexpr (Inverse) return {low, high - low, span, minimum};
        return {minimum, span, high - low, low};
    }

    template<bool Inverse>
    static OPENNN_SCALING_INLINE Factors standardize(float mean, float deviation)
    {
        if constexpr (Inverse) return {0, 1, deviation, mean};
        return {mean, deviation, 1, 0};
    }

    template<typename X>
    OPENNN_SCALING_INLINE auto apply(const X& x) const
    {
        return (x - center) / divisor * multiplier + offset;
    }
};

// Apply the operation in its switch arm so kernels can fold neutral coefficients.
template<bool Inverse, typename Apply>
OPENNN_SCALING_INLINE auto with_factors(ScalerMethod method, const float& minimum, const float& maximum,
                                      const float& mean, const float& deviation, float low, float high, Apply apply)
{
    using enum ScalerMethod;
    switch (method)
    {
    case MinimumMaximum:
    {
        const float span = maximum - minimum;
        if (span < FLT_EPSILON) return apply(Factors{0, 1, 0, Inverse ? minimum : 0.0f});
        return apply(Factors::minmax<Inverse>(minimum, span, low, high));
    }
    case MeanStandardDeviation:
    case StandardDeviation:
        if (!(deviation > FLT_EPSILON)) return apply(Factors{0, 1, 0, Inverse ? mean : 0.0f});
        return apply(Factors::standardize<Inverse>(method == MeanStandardDeviation ? mean : 0.0f, deviation));
    case ImageMinMax:
        if constexpr (Inverse) return apply(Factors{0, 1, 255, 0});
        return apply(Factors{0, 255, 1, 0});
    case None:
    case Logarithm:
        return apply(Factors{});
    }
    return apply(Factors{});
}

OPENNN_SCALING_INLINE float scale_logarithm(float x)
{
    return ::logf(x < FLT_EPSILON ? FLT_EPSILON : x);
}

template<bool Inverse>
OPENNN_SCALING_INLINE float transform(float x, ScalerMethod method, const float& minimum, const float& maximum,
                                      const float& mean, const float& deviation, float low, float high)
{
    if (method == ScalerMethod::None) return x;
    if (method == ScalerMethod::Logarithm)
    {
        if constexpr (Inverse) return ::expf(x);
        return scale_logarithm(x);
    }
    return with_factors<Inverse>(method, minimum, maximum, mean, deviation, low, high,
        [x](Factors f) { return f.multiplier == 0.0f ? f.offset : f.apply(x); });
}

}
}

#undef OPENNN_SCALING_INLINE
