// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/statistics.h"
#include "opennn/core/variable.h"

namespace opennn
{
    struct FeatureScaling
    {
        vector<Descriptives> descriptives;
        vector<ScalerMethod> scalers;
        float min_range = -1.0f;
        float max_range = 1.0f;

        // Training requests: scale with these descriptives instead of recomputing them.
        bool keep_descriptives = false;

        Index size() const noexcept
        {
            return ssize(descriptives);
        }

        auto export_factors(bool inverse) const;

        // Per-feature slopes, offsets and logarithmic mask for model export.
        auto export_coefficients(bool inverse) const;
    };

    class FeatureScalingEndpoint
    {
    public:
        virtual ~FeatureScalingEndpoint() = default;

        virtual VariableRole get_scaling_role() const noexcept = 0;
        virtual const FeatureScaling& get_feature_scaling() const = 0;
        virtual void set_feature_scaling(const FeatureScaling&) = 0;
    };

    // Raw algebraic formulas for callers that already checked the data spread.
    template<typename X>
    auto scale_minimum_maximum_formula(const X& x, const Descriptives& d, float min_range, float max_range)
    {
        return scaling_detail::Factors::minmax<false>(d.minimum, d.maximum - d.minimum, min_range, max_range).apply(x);
    }

    template<typename X>
    auto scale_mean_standard_deviation_formula(const X& x, const Descriptives& d)
    {
        return scaling_detail::Factors::standardize<false>(d.mean, d.standard_deviation).apply(x);
    }

    template<typename X>
    auto unscale_minimum_maximum_formula(const X& x, const Descriptives& d, float min_range, float max_range)
    {
        return scaling_detail::Factors::minmax<true>(d.minimum, d.maximum - d.minimum, min_range, max_range).apply(x);
    }

    template<typename X>
    auto unscale_mean_standard_deviation_formula(const X& x, const Descriptives& d)
    {
        return scaling_detail::Factors::standardize<true>(d.mean, d.standard_deviation).apply(x);
    }

    inline void validate_scaling_range(float low, float high)
    {
        const float span = high - low;
        throw_if(!std::isfinite(span) || span < EPSILON,
                 "Scaling requires a finite range of width at least EPSILON.");
    }

    template<typename Apply>
    auto with_scaling_factors(bool inverse, ScalerMethod method, const Descriptives& d,
                              float low, float high, Apply apply)
    {
        if (inverse) return scaling_detail::with_factors<true>(method, d.minimum, d.maximum, d.mean,
                                                               d.standard_deviation, low, high, apply);
        return scaling_detail::with_factors<false>(method, d.minimum, d.maximum, d.mean,
                                                   d.standard_deviation, low, high, apply);
    }

    inline scaling_detail::Factors scaling_factors(bool inverse, ScalerMethod method,
                                                   const Descriptives& d, float low, float high)
    {
        throw_if(method < ScalerMethod::None || method > ScalerMethod::ImageMinMax, "Invalid scaler method.");
        return with_scaling_factors(inverse, method, d, low, high, [](auto f) { return f; });
    }

    template<typename Column>
    void transform_scaling_column(Column& column, ScalerMethod method, const Descriptives& d,
                                  float low, float high, bool inverse)
    {
        if (method == ScalerMethod::None) return;
        if (method == ScalerMethod::Logarithm)
        {
            if (inverse) column = column.exp();
            else column = column.max(EPSILON).log();
            return;
        }

        with_scaling_factors(inverse, method, d, low, high, [&](auto f)
        {
            if (f.multiplier == 0.0f) column.setConstant(f.offset);
            else if (f.center == 0.0f && f.offset == 0.0f && f.divisor == 1.0f) column *= f.multiplier;
            // A pure division can reuse one normal reciprocal across the column.
            else if (f.center == 0.0f && f.offset == 0.0f && f.multiplier == 1.0f
                     && f.divisor <= 1.0f / numeric_limits<float>::min())
                column *= 1.0f / f.divisor;
            else column = f.apply(column);
        });
    }

    inline float scale_value(ScalerMethod method, const Descriptives& d, float value,
                             float min_range = -1.0f, float max_range = 1.0f)
    {
        return scaling_detail::transform<false>(value, method, d.minimum, d.maximum, d.mean,
                                                d.standard_deviation, min_range, max_range);
    }

    struct AffineMap
    {
        float slope = 1.0f;
        float offset = 0.0f;
    };

    inline AffineMap flat_affine(const scaling_detail::Factors& f)
    {
        const float slope = f.multiplier / f.divisor;
        return {slope, f.offset - f.center * slope};
    }

    inline AffineMap scaling_affine(ScalerMethod method, const Descriptives& d, float low, float high)
    {
        return flat_affine(scaling_factors(false, method, d, low, high));
    }

    inline AffineMap unscaling_affine(ScalerMethod method, const Descriptives& d, float low, float high)
    {
        return flat_affine(scaling_factors(true, method, d, low, high));
    }

    inline auto FeatureScaling::export_factors(bool inverse) const
    {
        throw_if(scalers.size() != descriptives.size(),
                 "FeatureScaling: expected one set of descriptives per scaler.");
        validate_scaling_range(min_range, max_range);
        vector<float> centers(size()), divisors(size()), multipliers(size()), offsets(size());
        vector<unsigned char> logarithmic(size());
        for (size_t i = 0; i < scalers.size(); ++i)
        {
            const auto f = scaling_factors(inverse, scalers[i], descriptives[i], min_range, max_range);
            centers[i] = f.center;
            divisors[i] = f.divisor;
            multipliers[i] = f.multiplier;
            offsets[i] = f.offset;
            logarithmic[i] = scalers[i] == ScalerMethod::Logarithm;
        }
        return tuple{std::move(centers), std::move(divisors), std::move(multipliers),
                     std::move(offsets), std::move(logarithmic)};
    }

    inline auto FeatureScaling::export_coefficients(bool inverse) const
    {
        auto [centers, divisors, slopes, offsets, logarithmic] = export_factors(inverse);
        for (size_t i = 0; i < slopes.size(); ++i)
        {
            slopes[i] /= divisors[i];
            offsets[i] -= centers[i] * slopes[i];
        }
        return tuple{std::move(slopes), std::move(offsets), std::move(logarithmic)};
    }

}
