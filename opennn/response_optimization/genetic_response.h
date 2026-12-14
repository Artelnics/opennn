// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/response_optimization/response_optimization.h"

namespace opennn
{

class GeneticResponse : public ResponseOptimization
{
public:

    explicit GeneticResponse(Network* = nullptr);
    explicit GeneticResponse(const Model&);

private:

    MatrixR single_optimization() override;
    MatrixR multi_optimization() override;

    pair<MatrixR, MatrixR> sample_population(const pair<VectorR, VectorR>& domain,
                                             const MatrixR& ranked_parents = {}) const;

    pair<MatrixR, MatrixR> evolve_population(const pair<VectorR, VectorR>&) const;

    vector<Index> rank_population(const MatrixR& inputs, const MatrixR& outputs) const;

    static vector<vector<Index>> fast_non_dominated_sort(const MatrixR& objective_values);

    static Index binary_tournament_selection(Index parents_number);

    void simulated_binary_crossover(VectorR& first_child, VectorR& second_child,
                                    const pair<VectorR, VectorR>& domain) const;

    void mutate(VectorR& candidate, const pair<VectorR, VectorR>& domain) const;

    float crossover_probability = 0.9f;
    float crossover_distribution_index = 20.0f;
    float mutation_deviation = 0.1f;
};

}
