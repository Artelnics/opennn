// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/training_result.h"
#include "opennn/core/string_utilities.h"

namespace opennn
{

TrainingResult::TrainingResult(Index epochs)
    : training_error_history(VectorR::Constant(epochs, QUIET_NAN)),
      validation_error_history(VectorR::Constant(epochs, QUIET_NAN))
{
}

void TrainingResult::finish(Index completed_epochs, bool has_validation, float elapsed_seconds)
{
    training_error_history.conservativeResize(completed_epochs);
    validation_error_history.conservativeResize(has_validation ? completed_epochs : 0);
    elapsed_time = get_time(elapsed_seconds);
}

string TrainingResult::write_stopping_condition() const
{
    if (!stopping_condition) return "None";

    // Neural Designer translates these labels; keep them stable.
    switch (*stopping_condition)
    {
    case StoppingCondition::LossGoal:                        return "Loss goal";
    case StoppingCondition::MinimumLossDecrease:             return "Minimum loss decrease";
    case StoppingCondition::MaximumValidationErrorIncreases: return "Maximum validation error increases";
    case StoppingCondition::MaximumTime:                     return "Maximum training time";
    case StoppingCondition::MaximumEpochsNumber:             return "Maximum epochs number";
    }

    return {};
}

float TrainingResult::get_training_error() const
{
    if (training_error_history.size() == 0) return QUIET_NAN;

    if (restored_epoch && *restored_epoch >= 0 && *restored_epoch < training_error_history.size())
        return training_error_history(*restored_epoch);

    return training_error_history(training_error_history.size() - 1);
}

float TrainingResult::get_validation_error() const
{
    if (restored_epoch && *restored_epoch >= 0 && *restored_epoch < validation_error_history.size())
        return validation_error_history(*restored_epoch);

    for (Index i = validation_error_history.size() - 1; i >= 0; --i)
        if (isfinite(validation_error_history(i)))
            return validation_error_history(i);

    return QUIET_NAN;
}

void TrainingResult::save(const filesystem::path& file_name) const
{
    const Tensor<string, 2> override_results = write_override_results();

    ofstream file(file_name);

    throw_if(!file, "TrainingResult::save: cannot open {}", file_name.string());

    for (Index i = 0; i < override_results.dimension(0); ++i)
        file << override_results(i,0) << "; " << override_results(i,1) << "\n";
}

void TrainingResult::print(const string &message) const
{
    const Index epochs_number = training_error_history.size();
    const Index final_epoch = epochs_number - 1;

    optional<Index> best_epoch;
    for (Index epoch = 0; epoch < validation_error_history.size(); ++epoch)
        if (isfinite(validation_error_history(epoch))
            && (!best_epoch || validation_error_history(epoch) < validation_error_history(*best_epoch)))
            best_epoch = epoch;

    const bool restored_best_epoch = restored_epoch
        && *restored_epoch >= 0
        && *restored_epoch < epochs_number;

    logging::info() << message << "\n"
         << "Training results" << "\n"
         << "Epochs number: " << epochs_number << "\n"
         << "Training error: " << get_training_error() << "\n";
    if (validation_error_history.size() > 0)
    {
        logging::info() << "Validation error: " << get_validation_error() << "\n";

        if (best_epoch && *best_epoch != final_epoch)
        {
            if (restored_best_epoch)
                logging::info() << "Best epoch: " << *restored_epoch
                     << " (restored parameters and states correspond to this epoch)\n";
            else
                logging::info() << "Best validation epoch: " << *best_epoch
                     << " (final parameters correspond to epoch " << final_epoch << ")\n";
        }
    }
    logging::info() << "Stopping condition: " << write_stopping_condition() << "\n";
}

Tensor<string, 2> TrainingResult::write_override_results(const Index precision) const
{
    Tensor<string, 2> override_results(5, 2);

    static constexpr const char* labels[] = {"Epochs number", "Elapsed time", "Stopping criterion",
                                             "Training error", "Validation error"};
    for (Index i = 0; i < 5; ++i)
        override_results(i, 0) = labels[i];

    const Index size = training_error_history.size();

    if (size == 0)
    {
        for (Index i = 0; i < 5; ++i)
            override_results(i, 1) = "NA";

        return override_results;
    }

    override_results(0, 1) = to_string(size);
    override_results(1, 1) = elapsed_time;
    override_results(2, 1) = write_stopping_condition();

    override_results(3, 1) = format("{:.{}g}", get_training_error(), precision);

    const float validation_error = get_validation_error();
    override_results(4, 1) = !isfinite(validation_error)
        ? "NA"
        : format("{:.{}g}", validation_error, precision);

    return override_results;
}

}
