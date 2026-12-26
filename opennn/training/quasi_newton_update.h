// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn::detail
{

// Internal CPU kernel. Updates the symmetric n-by-n inverse Hessian in place;
// vectors have length n and work must not overlap the other arguments.
// Nocedal (1980), "Updating Quasi-Newton Matrices With Limited Storage",
// equations (1) and (3): H+ = (I-rho*s*yT) H (I-rho*y*sT) + rho*s*sT.
// Returns false, with the matrix unchanged, when the update is unusable.
inline bool bfgs_inverse_update(Eigen::Ref<MatrixR> inverse_hessian,
                                const Eigen::Ref<const VectorR>& step,
                                const Eigen::Ref<const VectorR>& gradient_change,
                                Eigen::Ref<VectorR> work)
{
    const float curvature = step.dot(gradient_change);
    if (!(curvature > EPSILON) || !std::isfinite(curvature)) return false;

    work.noalias() = inverse_hessian * gradient_change;
    const float quadratic = gradient_change.dot(work);
    if (!(quadratic > EPSILON) || !std::isfinite(quadratic)) return false;

    const double rho = 1.0 / double(curvature);
    const double coefficient = 0.5 * rho * (1.0 + rho * double(quadratic));
    if (coefficient > double(std::numeric_limits<float>::max())) return false;

    // H+ = H + s*qT + q*sT, q = rho*((1+rho*yT*H*y)*s/2 - H*y).
    work = float(coefficient) * step - float(rho) * work;
    if (!work.allFinite()) return false;

    // No entry of H+ exceeds max|H| + 2*max|s|*max|q|. Checking that bound before
    // writing, with half the float range left for rounding, keeps H as it was
    // when the update could overflow, without a second n-by-n matrix to restore.
    const double bound = double(inverse_hessian.cwiseAbs().maxCoeff())
                       + 2.0 * double(step.cwiseAbs().maxCoeff()) * double(work.cwiseAbs().maxCoeff());
    if (!(bound < 0.5 * double(std::numeric_limits<float>::max()))) return false;

    inverse_hessian.selfadjointView<Eigen::Lower>().rankUpdate(step, work);
    inverse_hessian.triangularView<Eigen::Upper>() = inverse_hessian.triangularView<Eigen::Lower>().transpose();

    return true;
}

}
