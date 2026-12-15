// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/response_optimization/response_optimization.h"

namespace opennn
{

class FeasibilityRepairSystem
{
public:

    using Constraint = ResponseOptimization::Constraint;
    using Solver = ResponseOptimization::FeasibilitySolver;

    FeasibilityRepairSystem(const Model&, span<const Constraint>, pair<VectorR, VectorR> domain,
                            Index rounds = 1, Index evaluations = 50,
                            float tolerance = 1e-6f, float margin = 0.1f, float constraint_tolerance = 1e-3f);

    FeasibilityRepairSystem(shared_ptr<const Model>, span<const Constraint>, pair<VectorR, VectorR> domain,
                            Index rounds = 1, Index evaluations = 50,
                            float tolerance = 1e-6f, float margin = 0.1f, float constraint_tolerance = 1e-3f);

    FeasibilityRepairSystem(Network*, span<const Constraint>, pair<VectorR, VectorR> domain,
                            Index rounds = 1, Index evaluations = 50,
                            float tolerance = 1e-6f, float margin = 0.1f, float constraint_tolerance = 1e-3f);

    void set_domain(pair<VectorR, VectorR>);
    void set_solver(Solver);

    pair<VectorR, VectorR> solve(VectorR);
    pair<Eigen::VectorXd, VectorR> solve_double(Eigen::VectorXd);

    const pair<double, string>& get_closest_failure() const { return closest_failure; }

private:

    using Condition = Constraint::Condition;

    struct LevenbergMarquardtFunctor;

    pair<Eigen::VectorXd, VectorR> repair(Eigen::VectorXd);
    bool round_discrete(Eigen::VectorXd&) const;
    vector<Index> get_held_columns(const Eigen::VectorXd&, const Eigen::VectorXd&) const;
    void set_rounding_errors(const Eigen::VectorXd&, const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>&);

    const VectorR& evaluate_outputs(const Eigen::VectorXd&);
    void evaluate_constraints(const Eigen::VectorXd&);
    pair<double, double> calculate_constraint_residual(Index) const;
    float get_bound_tolerance(float) const;
    void update_closest_failure();

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>
        calculate_jacobian(const Eigen::VectorXd&, const Eigen::VectorXd&, const VectorR&, const Eigen::VectorXd& = {}) const;
    void calculate_numerical_jacobian(const Eigen::VectorXd&, const Eigen::VectorXd&, const Eigen::VectorXd&,
                                      const vector<Index>&,
                                      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>&) const;

    void solve_levenberg_marquardt(Eigen::VectorXd&, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>);
    void solve_gauss_newton(Eigen::VectorXd&, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>, bool broyden);
    double calculate_error() const;
    Eigen::VectorXd calculate_step(const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>&,
                                   bool hold_equalities, Eigen::VectorXd& step_rows) const;
    bool try_step(const Eigen::VectorXd&, const Eigen::VectorXd&, Index trials, Index& evaluations, Eigen::VectorXd&);
    void update_jacobian(Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>&,
                         const Eigen::VectorXd& step, const Eigen::VectorXd& value_change) const;

    shared_ptr<const Model> model;
    span<const Constraint> constraints;
    pair<Eigen::VectorXd, Eigen::VectorXd> bounds;
    Eigen::VectorXd spans;
    vector<pair<Index, Index>> categorical_blocks;
    bool constraints_read_output = false;

    Solver solver = Solver::LevenbergMarquardt;
    Index feasibility_rounds;
    Index feasibility_evaluations;
    float numeric_tolerance;
    float feasibility_margin_factor;
    float constraint_tolerance;

    static constexpr float difference_step = 1e-3f;
    static constexpr float discrete_difference_step = 0.25f;
    static constexpr float box_weight = 100.0f;
    static constexpr double solver_tolerance = 1e-10;

    bool float_points = false;

    Eigen::VectorXd box_scales;
    Eigen::VectorXd row_scales;
    Eigen::VectorXd rounding_errors;
    Eigen::VectorXd row_values;
    Eigen::VectorXd row_residuals;
    Eigen::VectorXd evaluated_point;
    VectorR evaluated_output;
    vector<Index> held_columns;

    pair<double, string> closest_failure{numeric_limits<double>::infinity(), {}};
};

}
