// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/response_optimization/genetic_response.h"
#include "opennn/response_optimization/feasibility_repair_system.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/statistics.h"
#include "opennn/core/tensor_operations.h"

namespace opennn
{

vector<vector<Index>> GeneticResponse::fast_non_dominated_sort(const MatrixR& objective_values)
{
    const Index individuals_number = objective_values.rows();

    vector<vector<Index>> dominated_individuals(individuals_number);
    vector<Index> domination_counts(individuals_number, 0);

    for (Index i = 0; i < individuals_number; i++)
        for (Index j = i + 1; j < individuals_number; j++)
            if (row_dominates(objective_values, i, j))
            {
                dominated_individuals[i].push_back(j);
                domination_counts[j]++;
            }
            else if (row_dominates(objective_values, j, i))
            {
                dominated_individuals[j].push_back(i);
                domination_counts[i]++;
            }

    vector<vector<Index>> fronts(1);

    for (Index i = 0; i < individuals_number; i++)
        if (domination_counts[i] == 0) fronts.front().push_back(i);

    while (!fronts.back().empty())
    {
        vector<Index> next_front;

        for (const Index i : fronts.back())
            for (const Index j : dominated_individuals[i])
                if (--domination_counts[j] == 0)
                    next_front.push_back(j);

        fronts.push_back(move(next_front));
    }

    fronts.pop_back();

    return fronts;
}


Index GeneticResponse::binary_tournament_selection(const Index parents_number)
{
    return min(random_integer(0, parents_number - 1), random_integer(0, parents_number - 1));
}


GeneticResponse::GeneticResponse(Network* new_network)
    : ResponseOptimization(new_network)
{
}


GeneticResponse::GeneticResponse(const Model& new_model)
    : ResponseOptimization(new_model)
{
}


pair<MatrixR, MatrixR> GeneticResponse::sample_population(const pair<VectorR, VectorR>& domain,
                                                          const MatrixR& ranked_parents) const
{
    const Index attempts_limit = get_sampling_budget_multiplier()*points_number;
    FeasibilityRepairSystem feasibility_system = make_feasibility_system(domain);

    MatrixR inputs(points_number, domain.first.size());
    MatrixR outputs(points_number, model->get_outputs_number());

    Index feasible_number = 0;
    Index attempts = 0;
    Index consecutive_failures = 0;
    VectorR second_child;

    const auto failure_limit_reached = [&]
        { return maximum_consecutive_failures > 0 && consecutive_failures >= maximum_consecutive_failures; };

    while (attempts < attempts_limit && feasible_number < points_number && !failure_limit_reached())
    {
        VectorR candidate;

        if (ranked_parents.rows() == 0)
            candidate = calculate_random_input(domain);
        else
        {
            if (second_child.size() != 0)
                candidate = exchange(second_child, VectorR());
            else
            {
                candidate = ranked_parents.row(binary_tournament_selection(ranked_parents.rows())).transpose();
                second_child = ranked_parents.row(binary_tournament_selection(ranked_parents.rows())).transpose();

                if (random_uniform(0.0f, 1.0f) < crossover_probability)
                    simulated_binary_crossover(candidate, second_child, domain);
            }

            mutate(candidate, domain);
        }

        const auto [input, output] = get_feasible_points(move(candidate), feasibility_system);
        attempts++;

        if (input.size() == 0)
        {
            consecutive_failures++;
            continue;
        }

        consecutive_failures = 0;

        inputs.row(feasible_number) = input.transpose();
        outputs.row(feasible_number) = output.transpose();

        feasible_number++;
    }

    if (feasible_number == points_number) return {move(inputs), move(outputs)};

    logging::warning() << "Warning: sampled " << feasible_number << " of " << points_number
                       << " feasible individuals with finite objectives in " << attempts << " candidate attempts. "
                       << (failure_limit_reached() ? "Consecutive failure limit reached.\n"
                                                   : "Sampling budget exhausted.\n");

    if (feasible_number == 0) return {};

    inputs.conservativeResize(feasible_number, Eigen::NoChange);
    outputs.conservativeResize(feasible_number, Eigen::NoChange);

    return {move(inputs), move(outputs)};
}


pair<MatrixR, MatrixR> GeneticResponse::evolve_population(const pair<VectorR, VectorR>& domain) const
{
    pair<MatrixR, MatrixR> population = sample_population(domain);

    throw_if(population.first.rows() == 0, get_sampling_failure());

    for (Index i = 0; i < iterations_number; i++)
    {
        const MatrixR parents = slice_rows(population.first, rank_population(population.first, population.second));
        const auto offspring = sample_population(domain, parents);

        if (offspring.first.rows() == 0) break;

        population = append_rows(population, offspring);

        vector<Index> survivors = rank_population(population.first, population.second);
        survivors.resize(min(size_t(points_number), survivors.size()));
        population = slice_rows(population, survivors);
    }

    return population;
}


MatrixR GeneticResponse::multi_optimization()
{
    const pair<VectorR, VectorR> domain = calculate_domain();
    pair<MatrixR, MatrixR> population = evolve_population(domain);

    vector<Index> front = clean_front(population.first, population.second);

    for (Index i = 0; i < iterations_number && Index(front.size()) < requested_front_size; i++)
    {
        const MatrixR parents = slice_rows(population.first, front);
        const auto offspring = sample_population(domain, parents);

        if (offspring.first.rows() == 0) break;

        population = append_rows(population, offspring);

        front = clean_front(population.first, population.second);
    }

    if (Index(front.size()) < requested_front_size)
        logging::warning() << "Warning: the front holds " << front.size() << " of the " << requested_front_size
             << " points requested. The feasible set may be too small to spread them over.\n";

    return append_columns(slice_rows(population, front));
}


MatrixR GeneticResponse::single_optimization()
{
    const pair<VectorR, VectorR> domain = calculate_domain();
    const pair<MatrixR, MatrixR> population = evolve_population(domain);

    const MatrixR objective_values = evaluate_objectives(population.first, population.second);

    Index best_point = 0;

    objective_values.col(0).maxCoeff(&best_point);

    return append_columns(population.first.row(best_point), population.second.row(best_point));
}


vector<Index> GeneticResponse::rank_population(const MatrixR& inputs, const MatrixR& outputs) const
{
    const MatrixR objective_values = evaluate_objectives(inputs, outputs);

    if (objective_values.cols() == 1)
        return ranked_indices(objective_values.col(0));

    vector<Index> ranking;
    ranking.reserve(size_t(inputs.rows()));

    const vector<vector<Index>> fronts = fast_non_dominated_sort(objective_values);

    for (const vector<Index>& front : fronts)
    {
        const MatrixR front_values = minmax_score(slice_rows(objective_values, front));

        VectorR crowding_distances = neighbor_distances(front_values,
            front_values.rows() < 3 ? 0 : Index(sqrt(float(front_values.rows()))));

        for (const Index extreme : extreme_indices(front_values))
            crowding_distances(extreme) = MAX;

        for (const Index position : ranked_indices(crowding_distances))
            ranking.push_back(front[size_t(position)]);
    }

    return ranking;
}


void GeneticResponse::simulated_binary_crossover(VectorR& first_child,
                                                  VectorR& second_child,
                                                  const pair<VectorR, VectorR>& domain) const
{
    const float exponent = 1.0f/(crossover_distribution_index + 1.0f);

    for (Index j = 0; j < first_child.size(); j++)
    {
        if (random_bool()) continue;

        const float u = random_uniform(0.0f, 1.0f);

        const float spread = (u <= 0.5f) ? pow(2.0f*u, exponent)
                                         : pow(1.0f/(2.0f*(1.0f - u)), exponent);

        const float mean = 0.5f*(first_child(j) + second_child(j));
        const float half_difference = 0.5f*spread*(first_child(j) - second_child(j));

        first_child(j) = clamp(mean + half_difference, domain.first(j), domain.second(j));

        second_child(j) = clamp(mean - half_difference, domain.first(j), domain.second(j));
    }
}


void GeneticResponse::mutate(VectorR& candidate, const pair<VectorR, VectorR>& domain) const
{
    const vector<pair<Index, Index>> categorical_blocks = model->get_categorical_blocks();

    Index variables_number = (domain.first.array() < domain.second.array()).count();

    for (const auto& [first_column, categories_number] : categorical_blocks)
    {
        const Index free_categories =
            (domain.first.segment(first_column, categories_number).array()
             < domain.second.segment(first_column, categories_number).array()).count();
        variables_number -= free_categories - Index(free_categories > 1);
    }

    if (variables_number == 0) return;

    const float probability = 1.0f/float(variables_number);

    auto block = categorical_blocks.begin();

    for (Index j = 0; j < candidate.size(); j++)
    {
        if (block != categorical_blocks.end() && j == block->first)
        {
            j += block->second - 1;
            ++block;
            continue;
        }

        const float range = domain.second(j) - domain.first(j);

        if (range <= 0.0f || random_uniform(0.0f, 1.0f) >= probability) continue;

        candidate(j) = clamp(candidate(j) + random_normal(0.0f, mutation_deviation)*range,
                             domain.first(j),
                             domain.second(j));
    }

    assign_random_categories(candidate, domain, probability);
}

}
