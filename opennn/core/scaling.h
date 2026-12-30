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
    };

    inline void validate_scaling_range(float low, float high)
    {
        const float span = high - low;
        throw_if(!std::isfinite(span) || span < EPSILON,
                 "Scaling requires a finite range of width at least EPSILON.");
    }

    inline scaling_detail::Factors scaling_factors(bool inverse, ScalerMethod method,
                                                   const Descriptives& d, float low, float high)
    {
        throw_if(method < ScalerMethod::None || method > ScalerMethod::ImageMinMax, "Invalid scaler method.");
        const auto factors = [](scaling_detail::Factors f) { return f; };
        return inverse
            ? scaling_detail::with_factors<true>(method, d.minimum, d.maximum, d.mean, d.standard_deviation,
                                                 low, high, factors)
            : scaling_detail::with_factors<false>(method, d.minimum, d.maximum, d.mean, d.standard_deviation,
                                                  low, high, factors);
    }

    inline float scale_value(ScalerMethod method, const Descriptives& d, float value,
                             float min_range = -1.0f, float max_range = 1.0f)
    {
        return scaling_detail::transform<false>(value, method, d.minimum, d.maximum, d.mean,
                                                d.standard_deviation, min_range, max_range);
    }

    // A column's scaler for scale_rows; the default leaves the column as it is.
    struct ColumnScaler
    {
        ColumnScaler() = default;

        ColumnScaler(bool inverse, ScalerMethod new_method, const Descriptives& d, float low, float high)
            : method(new_method), factors(scaling_factors(inverse, new_method, d, low, high))
        {
        }

        ScalerMethod method = ScalerMethod::None;
        scaling_detail::Factors factors;
    };

    // Scales in place `rows` rows of `columns` consecutive floats, column j through
    // scaler_of(j), with the operations of scaling_detail::transform, which the CUDA kernels
    // run too. Affine columns go in chunks with their factors on the stack, so each row of a
    // chunk is a contiguous, vectorized loop; identity factors keep every bit, -0 included.
    template<typename ScalerOf>
    void scale_rows(float* data, Index rows, Index columns, bool inverse, const ScalerOf& scaler_of)
    {
        constexpr Index chunk = 64;

        for (Index first = 0; first < columns; first += chunk)
        {
            const Index width = min(chunk, columns - first);
            float centers[chunk], divisors[chunk], multipliers[chunk], offsets[chunk];
            bool affine = false;

            for (Index j = 0; j < width; ++j)
            {
                const ColumnScaler scaler = scaler_of(first + j);
                const bool column_affine = scaler.method != ScalerMethod::None
                                        && scaler.method != ScalerMethod::Logarithm
                                        && scaler.factors.multiplier != 0.0f;
                const scaling_detail::Factors f = column_affine
                    ? scaler.factors : scaling_detail::Factors{0.0f, 1.0f, 1.0f, -0.0f};
                affine |= column_affine;
                centers[j] = f.center;
                divisors[j] = f.divisor;
                multipliers[j] = f.multiplier;
                offsets[j] = f.offset;
            }

            if (!affine) continue;

            for (Index i = 0; i < rows; ++i)
            {
                float* const row = data + i * columns + first;
                for (Index j = 0; j < width; ++j)
                    row[j] = (row[j] - centers[j]) / divisors[j] * multipliers[j] + offsets[j];
            }
        }

        // Logarithmic and constant columns go value by value.
        for (Index j = 0; j < columns; ++j)
        {
            const ColumnScaler scaler = scaler_of(j);
            const bool logarithmic = scaler.method == ScalerMethod::Logarithm;
            if (scaler.method == ScalerMethod::None || (!logarithmic && scaler.factors.multiplier != 0.0f))
                continue;

            for (Index i = 0; i < rows; ++i)
            {
                float& value = data[i * columns + j];
                value = !logarithmic ? scaler.factors.offset
                      : inverse ? ::expf(value)
                      : scaling_detail::scale_logarithm(value);
            }
        }
    }

    struct AffineMap
    {
        float slope = 1.0f;
        float offset = 0.0f;
    };

    // The scaler, or with inverse its undoing, as one slope and one offset.
    inline AffineMap scaling_affine(bool inverse, ScalerMethod method, const Descriptives& d, float low, float high)
    {
        const scaling_detail::Factors f = scaling_factors(inverse, method, d, low, high);
        const float slope = f.multiplier / f.divisor;
        return {slope, f.offset - f.center * slope};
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

}
