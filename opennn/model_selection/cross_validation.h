// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn
{

class Training;

struct CandidateEvaluation
{
    float training_error = MAX;
    float validation_error = MAX;
    // Cross-validation supplies the epoch budget for refitting on all development samples.
    Index epochs = 0;
};

// Neural Designer declares the result of evaluate_folds with this name.
using FoldEvaluation = CandidateEvaluation;

vector<vector<Index>> build_fold_partition(Training* training,
                                           Index folds_number,
                                           Index folds_seed = 0);

CandidateEvaluation evaluate_folds(Training*, const vector<vector<Index>>& fold_partition);

void refit_on_development(Training*, Index epochs);

}
