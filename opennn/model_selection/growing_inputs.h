// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/model_selection/input_selection.h"

namespace opennn
{

struct CandidateEvaluation;
struct ParameterSnapshot;

class GrowingInputs final : public InputSelection
{

public:

    explicit GrowingInputs(Training* = nullptr);

    void set_default();

    void set_trials_number(const Index new_trials_number) { trials_number = new_trials_number; }
    void set_maximum_validation_failures(const Index new_maximum_validation_failures) { maximum_validation_failures = new_maximum_validation_failures; }

    void set_warm_start(bool new_warm_start) { warm_start = new_warm_start; }

    InputSelectionResult perform_input_selection() override;

    void from_JSON(const Json&) override;

    void to_JSON(Json&) const override;

private:

    CandidateEvaluation evaluate_inputs(const vector<vector<Index>>& folds, InputSelectionResult&,
                                        ParameterSnapshot&, const vector<Index>& warm_row_map) const;

    Index trials_number = 3;
    Index maximum_validation_failures = 100;

    bool warm_start = true;

};

}
