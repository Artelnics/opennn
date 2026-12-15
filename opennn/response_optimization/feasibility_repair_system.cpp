// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/response_optimization/feasibility_repair_system.h"

#include "opennn/core/tensor_operations.h"

#ifdef OPENNN_PROFILE_RESPONSE
#include "opennn/core/profiler.h"
#define PROFILE_REPAIR(name) PROFILE_SCOPE_HOST(name)
#else
#define PROFILE_REPAIR(name)
#endif

namespace opennn
{

FeasibilityRepairSystem::FeasibilityRepairSystem(const Model& new_model, span<const Constraint> new_constraints,
                                               pair<VectorR, VectorR> domain, const Index rounds,
                                               const Index evaluations, const float tolerance, const float margin,
                                               const float new_constraint_tolerance)
    : FeasibilityRepairSystem(shared_ptr<const Model>(new_model.clone()), new_constraints, move(domain),
                              rounds, evaluations, tolerance, margin, new_constraint_tolerance)
{
}


FeasibilityRepairSystem::FeasibilityRepairSystem(shared_ptr<const Model> new_model, span<const Constraint> new_constraints,
                                               pair<VectorR, VectorR> domain, const Index rounds,
                                               const Index evaluations, const float tolerance, const float margin,
                                               const float new_constraint_tolerance)
    : model(move(new_model)), constraints(new_constraints), feasibility_rounds(rounds),
      feasibility_evaluations(evaluations), numeric_tolerance(tolerance), feasibility_margin_factor(margin),
      constraint_tolerance(new_constraint_tolerance)
{
    throw_if(!model || !model->is_set(), "Feasibility repair requires a model.");
    throw_if(rounds < 0 || evaluations < 1 || !isfinite(tolerance) || tolerance <= 0.0f
             || !isfinite(margin) || margin < 0.0f
             || !isfinite(constraint_tolerance) || constraint_tolerance <= 0.0f, "Invalid feasibility repair settings.");
    for (const Constraint& constraint : constraints)
    {
        constraint.validate();
        const auto [lower, upper] = constraint.get_bounds(numeric_tolerance, constraint_tolerance);
        throw_if(!(lower <= upper) || lower == numeric_limits<float>::infinity()
                 || upper == -numeric_limits<float>::infinity(), "Invalid feasibility constraint bounds.");
        throw_if(constraint.condition == Condition::Cardinality
                 && constraint.equation.symmetric_order != Index(constraint.values[0]) + 1,
                 "Cardinality repair requires an equation compiled for its budget.");
    }
    categorical_blocks = model->get_categorical_blocks();
    constraints_read_output = ranges::any_of(constraints, [](const Constraint& constraint)
        { return is_output_coupled(constraint.equation); });
    set_domain(move(domain));
}


FeasibilityRepairSystem::FeasibilityRepairSystem(Network* new_network, span<const Constraint> new_constraints,
                                               pair<VectorR, VectorR> domain, const Index rounds,
                                               const Index evaluations, const float tolerance, const float margin,
                                               const float new_constraint_tolerance)
    : FeasibilityRepairSystem(NetworkModel(new_network), new_constraints, move(domain), rounds, evaluations, tolerance,
                              margin, new_constraint_tolerance)
{
}


void FeasibilityRepairSystem::set_domain(pair<VectorR, VectorR> domain)
{
    throw_if(domain.first.size() == 0 || domain.first.size() != model->get_inputs_number()
             || domain.second.size() != domain.first.size()
             || !domain.first.allFinite() || !domain.second.allFinite(),
             "Feasibility repair requires finite input bounds matching the model.");
    throw_if(!(domain.second - domain.first).allFinite() || (domain.first.array() > domain.second.array()).any(),
             "Feasibility repair domain must have finite, ordered bounds.");
    bounds = {domain.first.cast<double>(), domain.second.cast<double>()};
    spans = bounds.second - bounds.first;
    box_scales = spans.cwiseMax(double(EPSILON))/double(box_weight);
}


void FeasibilityRepairSystem::set_solver(const Solver new_solver)
{
    throw_if(!is_one_of(new_solver, Solver::LevenbergMarquardt, Solver::GaussNewton, Solver::Broyden),
             "Invalid feasibility repair solver.");
    solver = new_solver;
}


pair<VectorR, VectorR> FeasibilityRepairSystem::solve(VectorR point)
{
    float_points = true;
    auto [repaired, output] = repair(point.cast<double>());
    return {repaired.cast<float>(), move(output)};
}


pair<Eigen::VectorXd, VectorR> FeasibilityRepairSystem::solve_double(Eigen::VectorXd point)
{
    float_points = false;
    return repair(move(point));
}


pair<Eigen::VectorXd, VectorR> FeasibilityRepairSystem::repair(Eigen::VectorXd point)
{
    throw_if(point.size() != spans.size(), "Feasibility repair point has the wrong size.");

    evaluated_point.resize(0);
    evaluated_output.resize(0);
    rounding_errors.resize(0);
    held_columns.clear();

    Eigen::VectorXd previous;
    Eigen::VectorXd before_previous;

    for (Index i = 0; ; i++)
    {
        PROFILE_REPAIR("repair:round");

        const Eigen::VectorXd unrounded = point;

        if (!point.allFinite() || !round_discrete(point)) return {};

        evaluate_constraints(point);

        if (!row_values.allFinite() || !row_residuals.allFinite()) return {};

        if ((row_residuals.array() == 0.0).all())
        {
            if (!evaluate_outputs(point).allFinite()) return {};
            return {move(point), move(evaluated_output)};
        }

        update_closest_failure();

        if (i == feasibility_rounds && feasibility_rounds > 0) held_columns = get_held_columns(point, unrounded);

        if (i > feasibility_rounds || (i == feasibility_rounds && held_columns.empty())) return {};

        if (held_columns.empty() && previous.size() == point.size()
         && ((point - previous).cwiseAbs().array()
             <= double(numeric_tolerance)*spans.cwiseMax(double(EPSILON)).array()).all())
            return {};

        if (held_columns.empty() && before_previous.size() == point.size() && before_previous == point) return {};

        before_previous.swap(previous);
        previous = point;

        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout> jacobian =
            calculate_jacobian(point, row_values, evaluated_output);

        if (!held_columns.empty() && (jacobian.array() == 0.0).all()) return {};

        row_scales = jacobian.rowwise().stableNorm();
        row_scales = (row_scales.array().isFinite() && row_scales.array() > double(EPSILON))
                     .select(row_scales.array(), 1.0);

        if (float_points) set_rounding_errors(point, jacobian);

        if (solver == Solver::LevenbergMarquardt) solve_levenberg_marquardt(point, move(jacobian));
        else solve_gauss_newton(point, move(jacobian), solver == Solver::Broyden);
    }
}


bool FeasibilityRepairSystem::round_discrete(Eigen::VectorXd& point) const
{
    const auto& lower_bounds = bounds.first;
    const auto& upper_bounds = bounds.second;

    const auto always_on = [&](const Index column)
        { return lower_bounds(column) > 0.0 || upper_bounds(column) < 0.0; };

    for (const Constraint& constraint : constraints)
    {
        if (constraint.condition != Condition::Cardinality) continue;

        vector<pair<Index, double>> members = constraint.equation.symmetric_terms;

        ranges::stable_sort(members, {}, [&](const pair<Index, double>& member)
            { return pair(!always_on(member.first), -abs(point(member.first))*member.second); });

        const size_t budget = size_t(constraint.values[0]);

        if (budget < members.size() && always_on(members[budget].first)) return false;

        for (size_t j = budget; j < members.size(); j++)
            point(members[j].first) = 0.0;
    }

    point = point.cwiseMax(lower_bounds).cwiseMin(upper_bounds);

    for (const auto& [first_column, categories_number] : categorical_blocks)
    {
        Index category = 0;

        const bool none_open =
            (upper_bounds.segment(first_column, categories_number).array() > 0.0)
            .select(point.segment(first_column, categories_number).array(), double(-MAX)).maxCoeff(&category)
            == double(-MAX);

        if (none_open) return false;

        point.segment(first_column, categories_number).setZero();

        point(first_column + category) = 1.0;
    }

    for (const Constraint& constraint : constraints)
        if (const Index column = constraint.get_discrete_column(); column >= 0)
        {
            const double value = point(column);

            const double lower = lower_bounds(column);
            const double upper = upper_bounds(column);

            if (constraint.condition == Condition::Integer && ceil(lower) > floor(upper)) return false;

            point(column) = constraint.condition == Condition::Integer
                          ? clamp(round(value), ceil(lower), floor(upper))
                          : double(*ranges::min_element(constraint.values, {}, [&](const float allowed)
                                { return (allowed < lower || allowed > upper)
                                       ? numeric_limits<double>::infinity() : abs(double(allowed) - value); }));
        }

    if ((point.array() < lower_bounds.array()).any() || (point.array() > upper_bounds.array()).any()) return false;

    for (const auto& [first, size] : categorical_blocks)
    {
        const auto block = point.segment(first, size).array();
        if (!(block == 0.0 || block == 1.0).all() || block.sum() != 1.0) return false;
    }

    return true;
}


vector<Index> FeasibilityRepairSystem::get_held_columns(const Eigen::VectorXd& rounded, const Eigen::VectorXd& unrounded) const
{
    vector<Index> held;

    for (const Constraint& constraint : constraints)
        if (const Index column = constraint.get_discrete_column(); column >= 0)
            held.push_back(column);
        else if (constraint.condition == Condition::Cardinality)
            for (const auto& member : constraint.equation.symmetric_terms)
                if (rounded(member.first) == 0.0 && unrounded(member.first) != 0.0)
                    held.push_back(member.first);

    return held;
}


void FeasibilityRepairSystem::set_rounding_errors(
    const Eigen::VectorXd& point, const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>& jacobian)
{
    rounding_errors = Eigen::VectorXd::Zero(row_values.size());

    for (Index j = 0; j < point.size(); j++)
    {
        const float coordinate = float(point(j));
        const double float_step = double(nextafter(coordinate, numeric_limits<float>::infinity())) - coordinate;

        for (Index i = 0; i < jacobian.rows(); i++)
            if (isfinite(jacobian(i, j))) rounding_errors(i) += abs(jacobian(i, j))*float_step;
    }

    for (Index i = 0; i < row_values.size(); i++)
        row_residuals(i) = calculate_constraint_residual(i).first;
}


const VectorR& FeasibilityRepairSystem::evaluate_outputs(const Eigen::VectorXd& point)
{
    if (evaluated_output.size() == 0 || evaluated_point.size() != point.size() || evaluated_point != point)
    {
        evaluated_output = model->calculate_output(VectorR(point.cast<float>()));
        evaluated_point = point;
    }

    return evaluated_output;
}


void FeasibilityRepairSystem::evaluate_constraints(const Eigen::VectorXd& point)
{
    PROFILE_REPAIR("repair:evaluate");

    if (constraints_read_output) evaluate_outputs(point);

    const Eigen::VectorXd input = float_points ? Eigen::VectorXd(point.cast<float>().cast<double>()) : point;
    const Eigen::VectorXd output = evaluated_output.cast<double>();

    row_values.resize(Index(constraints.size()));
    row_residuals.resize(row_values.size());

    for (Index i = 0; i < row_values.size(); i++)
    {
        row_values(i) = constraints[size_t(i)].equation.evaluate_double(input, output);
        row_residuals(i) = calculate_constraint_residual(i).first;
    }
}


pair<double, double> FeasibilityRepairSystem::calculate_constraint_residual(const Index i) const
{
    const Constraint& constraint = constraints[size_t(i)];
    const auto [lower, upper] = constraint.get_bounds(numeric_tolerance, constraint_tolerance);
    const double value = constraint.get_bounded_value(row_values(i));

    const bool below = value < double(lower) - double(get_bound_tolerance(lower));
    const bool above = value > double(upper) + double(get_bound_tolerance(upper));

    if (!below && !above) return {};

    const double half_width = 0.5*(double(upper) - double(lower));
    const double inward = rounding_errors.size() != 0 ? min(rounding_errors(i), half_width) : 0.0;
    const double crossed_bound = below ? double(lower) + inward : double(upper) - inward;

    const double residual = value - crossed_bound;
    const double margin = double(feasibility_margin_factor);
    const double inset = min(margin*max(abs(residual), margin*abs(crossed_bound)), half_width);
    const double result = residual + (residual > 0.0 ? inset : -inset);

    const double bound = result < 0.0 ? lower : upper;
    const double violation = abs(value - bound);
    const double slope = violation >= margin*abs(bound) && margin*violation < half_width ? 1.0 + margin : 1.0;

    return {result, slope};
}


float FeasibilityRepairSystem::get_bound_tolerance(const float bound) const
{
    return max(EPSILON, abs(bound)*numeric_tolerance);
}


void FeasibilityRepairSystem::update_closest_failure()
{
    Index worst = -1;
    double worst_ratio = 0.0;
    double worst_gap = 0.0;
    double worst_tolerance = 0.0;
    float worst_bound = 0.0f;

    for (Index i = 0; i < row_values.size(); i++)
    {
        if (row_residuals(i) == 0.0) continue;
        const Constraint& constraint = constraints[size_t(i)];
        const auto [lower, upper] = constraint.get_bounds(numeric_tolerance, constraint_tolerance);
        const float bound = row_residuals(i) < 0.0 ? lower : upper;
        const bool discrete = is_one_of(constraint.condition, Condition::Integer, Condition::AllowedSet);
        const double gap = discrete ? abs(constraint.get_bounded_value(row_values(i))) : abs(row_values(i) - bound);
        const double tolerance = get_bound_tolerance(bound) + (discrete ? double(constraint_tolerance) : 0.0);
        const double ratio = gap/tolerance;
        if (ratio <= worst_ratio) continue;
        worst = i;
        worst_ratio = ratio;
        worst_gap = gap;
        worst_tolerance = tolerance;
        worst_bound = bound;
    }
    if (worst < 0 || worst_ratio >= closest_failure.first) return;

    const Constraint& constraint = constraints[size_t(worst)];
    static constexpr const char* names[] = {"Equal", "Between", "GreaterEqual", "LessEqual", "Greater", "Less",
                                           "AllowedSet", "Integer", "Cardinality", "Logic"};
    const double value = row_values(worst);
    ostringstream message;
    message << setprecision(numeric_limits<double>::max_digits10)
            << "Best checked rounded candidate with a constraint violation (smallest maximum miss/tolerance): constraint '"
            << constraint.equation.text << "' (" << names[size_t(constraint.condition)] << "): "
            << (constraint.condition == Condition::Cardinality ? "cardinality measure " : "value ") << value;
    if (constraint.condition == Condition::Integer) message << ", nearest integer " << round(value);
    else if (constraint.condition == Condition::AllowedSet)
        message << ", nearest allowed value " << *ranges::min_element(constraint.values, {},
            [&](const float allowed) { return abs(value - allowed); });
    else if (constraint.condition == Condition::Logic) message << ", required at most 0: the formula is false";
    else message << ", required " << (constraint.condition == Condition::Equal ? "value " : "bound ") << worst_bound;
    message << ", absolute miss " << worst_gap << " against tolerance " << worst_tolerance
            << " (" << worst_ratio << " times tolerance). ";
    if (constraint.condition == Condition::Equal)
        message << "If exact equality is not required, consider Between. ";
    closest_failure = {worst_ratio, message.str()};
}


Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout> FeasibilityRepairSystem::calculate_jacobian(
    const Eigen::VectorXd& point, const Eigen::VectorXd& values, const VectorR& output, const Eigen::VectorXd& rows) const
{
    PROFILE_REPAIR("repair:jacobian");

    const bool every_row = rows.size() != values.size();

    Eigen::VectorXd steps = spans;

    for (const auto& [first_column, categories_number] : categorical_blocks)
        steps.segment(first_column, categories_number).setZero();

    for (const Index column : held_columns)
        steps(column) = 0.0;

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout> jacobian(values.size(), point.size());
    jacobian.setZero();

    vector<Index> probed_rows;

    const Eigen::VectorXd double_output = output.cast<double>();
    Eigen::VectorXd gradient(point.size());
    Eigen::VectorXd output_gradient;
    MatrixR model_jacobian;
    bool model_jacobian_evaluated = false;

    for (Index i = 0; i < values.size(); i++)
    {
        if (!every_row && rows(i) == 0.0) continue;

        const CompiledExpression& expression = constraints[size_t(i)].equation;

        const bool reads_output = is_output_coupled(expression);
        if (reads_output && !model_jacobian_evaluated)
        {
            model_jacobian = model->calculate_jacobian(VectorR(point.cast<float>()), output);
            model_jacobian_evaluated = true;
        }
        if (!reads_output || model_jacobian.size() != 0)
        {
            evaluate_input_gradient(expression, point, double_output, gradient);
            if (reads_output)
            {
                evaluate_output_gradient(expression, point, double_output, output_gradient);
                gradient += model_jacobian.transpose().cast<double>()*output_gradient;
            }

            if (gradient.allFinite())
            {
                jacobian.row(i) = gradient.transpose();

                continue;
            }
        }

        probed_rows.push_back(i);
    }

    for (Index j = 0; j < point.size(); j++)
        if (steps(j) == 0.0)
            jacobian.col(j).setZero();

    if (probed_rows.empty()) return jacobian;

    for (Index j = 0; j < steps.size(); j++)
        if (steps(j) > 0.0)
            steps(j) = max(double(difference_step)*max(steps(j), abs(point(j))), double(EPSILON));

    for (const Constraint& constraint : constraints)
        if (const Index column = constraint.get_discrete_column(); column >= 0)
            steps(column) = min(steps(column), double(discrete_difference_step));

    calculate_numerical_jacobian(point, values, steps, probed_rows, jacobian);

    return jacobian;
}


void FeasibilityRepairSystem::calculate_numerical_jacobian(
    const Eigen::VectorXd& point, const Eigen::VectorXd& values, const Eigen::VectorXd& steps,
    const vector<Index>& rows, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>& jacobian) const
{
    const auto& [lower_bounds, upper_bounds] = bounds;

    const bool reads_output = ranges::any_of(rows, [&](const Index i)
        { return is_output_coupled(constraints[size_t(i)].equation); });

    Eigen::VectorXd probe = point;
    VectorR probe_output;

    for (Index j = 0; j < point.size(); j++)
    {
        if (steps(j) == 0.0) continue;

        const double first_direction = point(j) + steps(j) > upper_bounds(j) ? -1.0 : 1.0;

        for (const Index i : rows) jacobian(i, j) = numeric_limits<double>::quiet_NaN();

        for (const double direction : {first_direction, -first_direction})
        {
            const double bound = direction > 0.0 ? upper_bounds(j) : lower_bounds(j);

            probe(j) = clamp(point(j) + direction*steps(j), lower_bounds(j), upper_bounds(j));
            if (probe(j) == point(j)) probe(j) = nextafter(point(j), bound);

            const double step = probe(j) - point(j);
            if (step == 0.0) continue;

            if (reads_output)
                probe_output = model->calculate_output(VectorR(probe.cast<float>()));

            const Eigen::VectorXd input = float_points ? Eigen::VectorXd(probe.cast<float>().cast<double>()) : probe;
            const Eigen::VectorXd output = probe_output.cast<double>();

            bool complete = true;

            for (const Index i : rows)
            {
                if (isfinite(jacobian(i, j))) continue;

                const double value = constraints[size_t(i)].equation.evaluate_double(input, output);
                const double derivative = (value - values(i))/step;
                if (isfinite(derivative)) jacobian(i, j) = derivative;
                else complete = false;
            }

            probe(j) = point(j);

            if (complete) break;
        }

        for (const Index i : rows)
            if (!isfinite(jacobian(i, j))) jacobian(i, j) = 0.0;
    }
}

}
