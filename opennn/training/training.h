// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/training/loss.h"
#include "opennn/training/optimizer.h"

namespace opennn
{

// Fit model inputs and targets on the training rows. The caller clears the
// dataset's temporary scaling when it finishes filling batches.
bool prepare_training_data(Network&, Dataset&, bool refit_scaling);

class Training
{

public:

    explicit Training(Network* = nullptr, Dataset* = nullptr);

    const Dataset* get_dataset() const noexcept { return dataset; }
    Dataset* get_dataset() { return dataset; }

    const Network* get_network() const noexcept { return network; }
    Network* get_network() { return network; }

    const Loss* get_loss() const noexcept { return loss.get(); }
    Loss* get_loss() { return loss.get(); }

    const Optimizer* get_optimization_algorithm() const noexcept { return optimizer.get(); }
    Optimizer* get_optimization_algorithm() { return optimizer.get(); }
    void set(Network* = nullptr, Dataset* = nullptr);
    void set_default();

    void set_dataset(Dataset*);
    void set_network(Network*);

    void set_loss(const string&);
    void set_optimization_algorithm(const string&);

    TrainingResult train();
    void from_JSON(const Json&);
    void to_JSON(Json&) const;

    void save(const filesystem::path&) const;
    void load(const filesystem::path&);

private:

    Dataset* dataset = nullptr;

    Network* network = nullptr;

    unique_ptr<Loss> loss;

    unique_ptr<Optimizer> optimizer;
};

}
