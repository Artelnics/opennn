// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "tests/response_optimization/synthetic_fixture.h"

#include "opennn/response_optimization/domain_contraction.h"
#include "opennn/response_optimization/genetic_response.h"
#include "opennn/response_optimization/model.h"

namespace
{

using Derivatives = Model::Derivatives;

enum class Driver { Contraction, Genetic };

unique_ptr<ResponseOptimization> make_driver(const Driver driver, const Model& model)
{
    if (driver == Driver::Genetic) return make_unique<GeneticResponse>(model);

    return make_unique<DomainContraction>(model);
}


unique_ptr<ResponseOptimization> make_driver(const Driver driver, Network* network)
{
    if (driver == Driver::Genetic) return make_unique<GeneticResponse>(network);

    return make_unique<DomainContraction>(network);
}


string driver_name(const testing::TestParamInfo<Driver>& info)
{
    return info.param == Driver::Genetic ? "Genetic" : "Contraction";
}


vector<Variable> make_variables(const vector<string>& names, const string& role)
{
    vector<Variable> variables;

    for (const string& name : names)
        variables.emplace_back(name, role);

    return variables;
}


pair<VectorR, VectorR> make_box(const Index size, const float minimum, const float maximum)
{
    return {VectorR::Constant(size, minimum), VectorR::Constant(size, maximum)};
}


AlgebraicModel make_algebraic_model()
{
    AlgebraicModel model(make_variables({"x1", "x2"}, "Input"),
                         make_variables({"yield", "cost"}, "Target"),
                         make_box(2, 0.0f, 10.0f));

    model.set_expressions({"x1*x2", "x1 + 2*x2"});

    return model;
}


ExternalModel make_external_model(Index& evaluated_rows)
{
    ExternalModel model(make_variables({"x1", "x2"}, "Input"),
                        make_variables({"yield", "cost"}, "Target"),
                        make_box(2, 0.0f, 10.0f));

    model.set_function([&evaluated_rows](const MatrixR& inputs)
    {
        evaluated_rows += inputs.rows();

        MatrixR outputs(inputs.rows(), 2);
        outputs.col(0) = inputs.col(0).cwiseProduct(inputs.col(1));
        outputs.col(1) = inputs.col(0) + 2.0f*inputs.col(1);

        return outputs;
    });

    return model;
}


void expect_cheapest_yield(ResponseOptimization& optimization)
{
    optimization.add_objective("cost", Sense::Minimize);
    optimization.add_constraint("yield", Condition::GreaterEqual, {18.0f});

    const MatrixR results = optimization.perform_response_optimization();

    ASSERT_EQ(results.rows(), 1);
    ASSERT_EQ(results.cols(), 4);

    EXPECT_GE(results(0, 2), 18.0f*(1.0f - 1e-5f));
    EXPECT_NEAR(results(0, 2), results(0, 0)*results(0, 1), 1e-3f) << "the outputs belong to the inputs";
    EXPECT_NEAR(results(0, 3), 12.0f, 0.1f);
    EXPECT_NEAR(results(0, 0), 6.0f, 0.5f);
    EXPECT_NEAR(results(0, 1), 3.0f, 0.25f);
}


using Method = ODEModel::Method;
using Status = ODEModel::Status;
using Solution = ODEModel::Solution;
using Statistics = ODEModel::Statistics;
using State = ODEModel::Vector;
using States = ODEModel::Matrix;

constexpr double NOT_A_NUMBER = numeric_limits<double>::quiet_NaN();

const VectorR NO_INPUT = VectorR::Zero(1);

const string BUMP = "1 + 10000/exp(((t - 10)/2)^2)";

const double KEPLER_PERIOD = 2.0*numbers::pi*pow(4.0/7.0, 1.5);

const vector<double> ROBERTSON_TIMES{40.0, 4e5, 1e11};


ODEModel make_ode_model(const vector<string>& outputs,
                        const vector<string>& expressions,
                        const vector<string>& initial_conditions,
                        const pair<string, string>& time_span,
                        const vector<string>& inputs = {"u"})
{
    ODEModel model(make_variables(inputs, "Input"), make_variables(outputs, "Target"),
                   make_box(Index(inputs.size()), -1e9f, 1e9f));

    model.set_expressions(expressions);
    model.set_initial_conditions(initial_conditions);
    model.set_time_span(time_span.first, time_span.second);

    return model;
}


ODEModel configure(ODEModel model, const Method method, const double relative, const State& absolute)
{
    model.set_method(method);
    model.set_tolerances(relative, absolute(0));
    model.set_absolute_tolerances(absolute);

    return model;
}


double calculate_tolerance_error(const States& states, const States& reference, const ODEModel& model)
{
    const State& absolute = model.get_absolute_tolerances();
    double error = 0.0;

    for (Index i = 0; i < reference.rows(); i++)
        for (Index j = 0; j < reference.cols(); j++)
            error = max(error, abs(states(i, j) - reference(i, j))
                               /(absolute(absolute.size() == 1 ? 0 : j)
                                 + model.get_relative_tolerance()*abs(reference(i, j))));

    return error;
}


ODEModel make_decay()
{
    return make_ode_model({"a", "b"}, {"-1.5*a", "-1.5*b"}, {"1", "-2"}, {"0", "5"});
}


ODEModel make_prothero_robinson(const string& stiffness)
{
    return make_ode_model({"y"}, {"-(" + stiffness + ")*(y - sin(t)) + cos(t)"}, {"0"}, {"0", "10"}, {"lambda"});
}


ODEModel make_lotka_volterra()
{
    return make_ode_model({"x", "y"}, {"1.5*x - x*y", "x*y - 3*y"}, {"10", "5"}, {"0", "15"});
}


double calculate_lotka_volterra_invariant(const State& y)
{
    return y(0) - 3.0*log(y(0)) + y(1) - 1.5*log(y(1));
}


ODEModel make_kepler_orbit()
{
    return make_ode_model({"x", "y", "vx", "vy"}, {"vx", "vy", "-x/(x^2 + y^2)^1.5", "-y/(x^2 + y^2)^1.5"},
                          {"0.0625", "0", "0", "5.5"}, {"0", "3"});
}


ODEModel make_van_der_pol()
{
    return make_ode_model({"x", "v"}, {"v", "((1 - x^2)*v - x)*1000000"}, {"2", "0"}, {"0", "2"});
}


ODEModel make_robertson()
{
    return make_ode_model({"a", "b", "c"},
                          {"-a/25 + 10000*b*c", "a/25 - 10000*b*c - 30000000*b^2", "30000000*b^2"},
                          {"1", "0", "0"}, {"0", "40"});
}


States make_robertson_reference()
{
    States reference(3, 3);
    reference << 0.7158270687193881, 9.185534764556826e-06, 0.284163745745848,
                 4.938274520980649e-03, 1.984994087954714e-08, 0.9950617056290773,
                 2.083340149701255e-08, 8.333360770334713e-14, 0.9999999791665050;
    return reference;
}


ODEModel make_decay_model()
{
    ODEModel model(make_variables({"k", "c0", "tau"}, "Input"), make_variables({"c"}, "Target"),
                   {VectorR{{0.1f, 0.5f, 0.1f}}, VectorR{{2.0f, 2.0f, 3.0f}}});

    model.set_expressions({"-k*c"});
    model.set_initial_conditions({"c0"});
    model.set_time_span("0", "tau");

    return model;
}


ODEModel make_series_reaction()
{
    ODEModel model(make_variables({"tau"}, "Input"), make_variables({"A", "B", "C"}, "Target"),
                   make_box(1, 0.1f, 3.0f));

    model.set_expressions({"-A", "A - 2*B", "2*B"});
    model.set_initial_conditions({"1", "0", "0"});
    model.set_time_span("0", "tau");

    return model;
}


unique_ptr<ResponseOptimization> make_series_optimization(const Driver driver)
{
    unique_ptr<ResponseOptimization> optimization = make_driver(driver, make_series_reaction());

    optimization->set_points_number(100);
    optimization->set_iterations_number(10);
    optimization->add_objective("B", Sense::Maximize);

    return optimization;
}


class ModelDriver : public testing::TestWithParam<Driver>
{
protected:

    void SetUp() override { set_seed(1234); }
};

}


TEST(Model, WrapsANetworkWithItsVariablesBoxAndOutputs)
{
    MinimalApproximation setup({"x1", "x2"}, {"y"}, 0.0f, 10.0f, -1.0f, 1.0f);
    Network& network = *setup.network;
    network.set_parameters(VectorR::LinSpaced(network.get_parameters_buffer_size(), -0.5f, 0.5f));

    const NetworkModel model(&network);

    EXPECT_TRUE(model.is_set());
    EXPECT_EQ(model.get_type(), ModelType::NeuralNetwork);
    EXPECT_EQ(model.get_network(), &network);
    EXPECT_EQ(model.get_inputs_number(), 2);
    EXPECT_EQ(model.get_outputs_number(), 1);
    EXPECT_EQ(model.get_input_variables()[1].name, "x2");
    EXPECT_EQ(model.get_output_variables()[0].name, "y");
    EXPECT_EQ(model.get_derivatives(), Derivatives::Analytical);
    EXPECT_TRUE(model.get_input_shape() == Shape{2});

    const auto [lower, upper] = model.get_input_bounds();
    EXPECT_TRUE(lower.isZero());
    EXPECT_TRUE((upper.array() == 10.0f).all());

    const auto [output_lower, output_upper] = model.get_output_range();
    EXPECT_EQ(output_lower(0), -1.0f);
    EXPECT_EQ(output_upper(0), 1.0f);

    MatrixR inputs(3, 2);
    inputs << 1.0f, 2.0f, 5.0f, 5.0f, 9.0f, 0.5f;

    EXPECT_TRUE(model.calculate_outputs(inputs) == network.calculate_outputs(inputs));

    const VectorR input = inputs.row(1).transpose();
    const VectorR output = model.calculate_output(input);
    const MatrixR analytical = model.calculate_jacobian(input, output);
    const MatrixR numerical = model.calculate_numerical_jacobian(input);

    ASSERT_EQ(analytical.rows(), 1);
    ASSERT_EQ(analytical.cols(), 2);
    ASSERT_GT(analytical.cwiseAbs().maxCoeff(), 1e-3f) << "the outputs must move with the inputs";
    EXPECT_LT((analytical - numerical).cwiseAbs().maxCoeff(), 1e-2f*analytical.cwiseAbs().maxCoeff());

    NetworkModel numerical_model(&network);
    numerical_model.set_derivatives(Derivatives::Numerical);
    EXPECT_EQ(numerical_model.calculate_jacobian(input, output).size(), 0)
        << "a model with numerical derivatives leaves them to finite differences";
    EXPECT_THROW(numerical_model.set_output_range(make_box(1, 0.0f, 1.0f)), runtime_error);
}


TEST(Model, ReadsTheTimeWindowOfAForecastingNetwork)
{
    LevelForecaster setup;
    const NetworkModel model(setup.network.get());

    EXPECT_EQ(model.get_type(), ModelType::ForecastingNetwork);
    EXPECT_TRUE(model.get_input_shape() == (Shape{3, 2}));
    EXPECT_EQ(model.get_inputs_number(), 6);
    EXPECT_EQ(model.get_input_bounds().first.size(), 2) << "the box of one time step";

    MatrixR window(1, 6);
    window << 2.0f, 3.0f, 4.0f, 6.0f, 5.0f, 7.0f;

    const VectorR input = window.row(0).transpose();
    const VectorR output = model.calculate_output(input);

    EXPECT_EQ(output(0), setup.network->calculate_outputs(window)(0, 0));
    EXPECT_EQ(model.calculate_jacobian(input, output).size(), 0) << "a window is outside the chain rule";

    const MatrixR numerical = model.calculate_numerical_jacobian(input);
    EXPECT_EQ(numerical.rows(), 1);
    EXPECT_EQ(numerical.cols(), 6);
    EXPECT_TRUE(numerical.allFinite());
}


TEST(Model, KeepsForecastHistoryInItsDomain)
{
    LevelForecaster setup;
    NetworkModel model(setup.network.get());

    EXPECT_THROW(model.get_domain(), runtime_error);

    MatrixR past(2, 2);
    past << 2.0f, 3.0f, 4.0f, 12.0f;
    model.set_past_inputs(past);

    const auto [lower, upper] = model.get_domain();
    ASSERT_EQ(lower.size(), 6);
    ASSERT_EQ(upper.size(), 6);
    EXPECT_TRUE(lower.head(4) == Eigen::Map<const VectorR>(past.data(), past.size()));
    EXPECT_TRUE(upper.head(4) == lower.head(4));
    EXPECT_TRUE(lower.tail(2).isZero());
    EXPECT_TRUE((upper.tail(2).array() == 10.0f).all());
    EXPECT_EQ(model.get_input_bounds().first.size(), 2);

    EXPECT_THROW(model.set_past_inputs(MatrixR::Zero(3, 2)), runtime_error);
    EXPECT_THROW(model.set_past_inputs(MatrixR::Zero(2, 3)), runtime_error);
    EXPECT_THROW(model.set_past_inputs(MatrixR::Constant(2, 2, numeric_limits<float>::quiet_NaN())), runtime_error);
    EXPECT_TRUE(model.get_domain().first == lower);

    static_cast<Scaling*>(setup.network->get_first("Scaling"))->set_descriptives(
        make_descriptives(2, -1.0f, 20.0f));

    const auto [updated_lower, updated_upper] = model.get_domain();
    EXPECT_TRUE(updated_lower.head(4) == lower.head(4));
    EXPECT_TRUE((updated_lower.tail(2).array() == -1.0f).all());
    EXPECT_TRUE((updated_upper.tail(2).array() == 20.0f).all());
}


TEST(Model, EvaluatesAndDifferentiatesAnAlgebraicModel)
{
    const AlgebraicModel model = make_algebraic_model();

    EXPECT_EQ(model.get_type(), ModelType::Algebraic);
    EXPECT_EQ(model.get_derivatives(), Derivatives::Analytical);
    EXPECT_EQ(model.get_expressions(), (vector<string>{"x1*x2", "x1 + 2*x2"}));

    MatrixR inputs(2, 2);
    inputs << 3.0f, 4.0f, 0.5f, 8.0f;

    const MatrixR outputs = model.calculate_outputs(inputs);

    EXPECT_FLOAT_EQ(outputs(0, 0), 12.0f);
    EXPECT_FLOAT_EQ(outputs(0, 1), 11.0f);
    EXPECT_FLOAT_EQ(outputs(1, 0), 4.0f);
    EXPECT_FLOAT_EQ(outputs(1, 1), 16.5f);

    const VectorR input = inputs.row(0).transpose();

    MatrixR expected(2, 2);
    expected << 4.0f, 3.0f, 1.0f, 2.0f;

    EXPECT_TRUE(model.calculate_jacobian(input, outputs.row(0).transpose()).isApprox(expected));
    EXPECT_LT((model.calculate_numerical_jacobian(input) - expected).cwiseAbs().maxCoeff(), 1e-2f);

    const auto [output_lower, output_upper] = model.get_output_range();
    EXPECT_TRUE(output_lower.isZero() && output_upper.isOnes()) << "an unknown range reads as [0, 1]";
}


TEST(Model, FindsTheDiscreteInputsByTheirTypes)
{
    const vector<Variable> inputs{Variable("temperature", "Input"),
                                  Variable("stages", "Input", VariableType::Integer),
                                  Variable("recycle", "Input", VariableType::Binary),
                                  Variable("solvent", "Input", VariableType::Categorical, "None",
                                           {"water", "ethanol", "acetone"})};

    const ExternalModel model(inputs, make_variables({"purity"}, "Target"), make_box(6, 0.0f, 1.0f));

    EXPECT_EQ(model.get_inputs_number(), 6);
    EXPECT_EQ(model.get_categorical_blocks(), (vector<pair<Index, Index>>{{3, 3}}));
    EXPECT_EQ(model.get_integer_columns(), (vector<Index>{1, 2}));
    EXPECT_EQ(model.get_input_column_name(1), "stages");
    EXPECT_EQ(model.get_input_column_name(4), "ethanol");
    EXPECT_EQ(model.get_input_column_name(6), "input column 6");
}


TEST(Model, NamesPDEModelsWithoutSolvingThem)
{
    const PDEModel pde(make_variables({"k", "c0"}, "Input"), make_variables({"c"}, "Target"),
                       make_box(2, 0.0f, 1.0f));

    EXPECT_EQ(pde.get_type(), ModelType::PDE);
    EXPECT_THROW(pde.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no PDE solver yet";
}


TEST(Model, RejectsWhatItCannotEvaluate)
{
    const vector<Variable> inputs = make_variables({"k", "c0"}, "Input");
    const vector<Variable> outputs = make_variables({"c"}, "Target");

    EXPECT_FALSE(NetworkModel().is_set());
    EXPECT_THROW(NetworkModel().calculate_outputs(MatrixR::Zero(1, 2)), runtime_error);
    EXPECT_THROW(NetworkModel().get_domain(), runtime_error);
    EXPECT_THROW(NetworkModel().set_past_inputs(MatrixR::Zero(1, 2)), runtime_error);

    EXPECT_THROW(AlgebraicModel({}, outputs, {}), runtime_error) << "no inputs";
    EXPECT_THROW(AlgebraicModel(inputs, outputs, make_box(3, 0.0f, 1.0f)), runtime_error)
        << "one bound per input column";
    EXPECT_THROW(AlgebraicModel(inputs, outputs, make_box(2, 1.0f, 0.0f)), runtime_error) << "unordered bounds";
    EXPECT_THROW(AlgebraicModel(inputs, outputs, make_box(2, -numeric_limits<float>::max(),
                                                          numeric_limits<float>::max())), runtime_error);

    AlgebraicModel algebraic(inputs, outputs, make_box(2, 0.0f, 1.0f));

    EXPECT_THROW(algebraic.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no expressions yet";
    EXPECT_THROW(algebraic.set_expressions({"k + c"}), runtime_error) << "an algebraic output reads inputs only";
    EXPECT_THROW(algebraic.set_expressions({"k", "c0"}), runtime_error) << "one expression per output";

    algebraic.set_expressions({"k*c0"});

    EXPECT_TRUE(algebraic.get_domain().first.isZero());
    EXPECT_TRUE(algebraic.get_domain().second.isOnes());
    EXPECT_THROW(algebraic.set_past_inputs(MatrixR::Zero(0, 2)), runtime_error);
    EXPECT_THROW(algebraic.calculate_outputs(MatrixR::Zero(1, 3)), runtime_error) << "two inputs, not three";

    ExternalModel external(inputs, outputs, make_box(2, 0.0f, 1.0f));

    EXPECT_THROW(external.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no function yet";
    EXPECT_THROW(external.set_derivatives(Derivatives::Analytical), runtime_error);

    external.set_function([](const MatrixR& x) { return x; });

    EXPECT_THROW(external.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "two outputs for one";
}


TEST(ODEModel, IntegratesExponentialDecayToItsToleranceWithEachMethod)
{
    const vector<double> times{0.5, 1.0, 2.0, 5.0};

    States reference(4, 2);

    for (Index i = 0; i < 4; i++)
        reference.row(i) = exp(-1.5*times[size_t(i)])*Eigen::RowVector2d(1.0, -2.0);

    for (const Method method : {Method::Automatic, Method::DormandPrince54, Method::RadauIIA5})
        for (const double relative : {1e-6, 1e-10})
        {
            const ODEModel model = configure(make_decay(), method, relative, State::Constant(1, 1e-6*relative));
            const Solution solution = model.solve(NO_INPUT, times);

            ASSERT_EQ(solution.status, Status::Success);
            EXPECT_LT(calculate_tolerance_error(solution.states, reference, model), 5.0)
                << "method " << int(method) << ", rtol " << relative;
            EXPECT_EQ(solution.time, 5.0) << "the last step lands on the last time";
        }

    const Solution automatic = configure(make_decay(), Method::Automatic, 1e-8, State::Constant(1, 1e-14))
        .solve(NO_INPUT, times);

    EXPECT_EQ(automatic.method, Method::DormandPrince54);
    EXPECT_EQ(automatic.statistics.method_switches, 0);
    EXPECT_EQ(automatic.statistics.stiff_steps, 0);
}


TEST(ODEModel, SolvesANonAutonomousProblemForwardAndBackward)
{
    for (const Method method : {Method::Automatic, Method::DormandPrince54, Method::RadauIIA5})
    {
        const ODEModel model = configure(make_prothero_robinson("lambda"), method, 1e-8, State::Constant(1, 1e-12));

        const Solution forward = model.solve(VectorR{{1.0f}}, {1.0, 2.0, 3.0});
        const Solution backward = model.solve(VectorR{{-1.0f}}, {-1.0, -2.0, -3.0});

        ASSERT_EQ(forward.status, Status::Success);
        ASSERT_EQ(backward.status, Status::Success);
        EXPECT_LT(calculate_tolerance_error(forward.states, States{{sin(1.0)}, {sin(2.0)}, {sin(3.0)}}, model), 5.0)
            << "method " << int(method);
        EXPECT_LT(calculate_tolerance_error(backward.states, States{{-sin(1.0)}, {-sin(2.0)}, {-sin(3.0)}}, model),
                  5.0) << "method " << int(method);
        EXPECT_EQ(backward.time, -3.0);
    }
}


TEST(ODEModel, KeepsTheLotkaVolterraInvariant)
{
    const double invariant = calculate_lotka_volterra_invariant(State{{10.0, 5.0}});

    for (const Method method : {Method::Automatic, Method::DormandPrince54, Method::RadauIIA5})
    {
        const Solution solution = configure(make_lotka_volterra(), method, 1e-10, State::Constant(1, 1e-12))
            .solve(NO_INPUT, {5.0, 10.0, 15.0});

        ASSERT_EQ(solution.status, Status::Success);

        for (Index i = 0; i < 3; i++)
            EXPECT_NEAR(calculate_lotka_volterra_invariant(solution.states.row(i).transpose()), invariant,
                        1e-8*abs(invariant)) << "method " << int(method) << ", row " << i;
    }
}


TEST(ODEModel, RejectsStepsOnANonStiffOrbitWithoutCallingItStiff)
{
    const Solution explicit_only = configure(make_kepler_orbit(), Method::DormandPrince54, 1e-10,
                                             State::Constant(1, 1e-14)).solve(NO_INPUT, {KEPLER_PERIOD});
    const Solution automatic = configure(make_kepler_orbit(), Method::Automatic, 1e-10, State::Constant(1, 1e-14))
        .solve(NO_INPUT, {KEPLER_PERIOD});

    ASSERT_EQ(automatic.status, Status::Success);
    EXPECT_GT(automatic.statistics.rejected_steps, 0) << "the close approach rejects steps";
    EXPECT_EQ(automatic.statistics.method_switches, 0) << "rejected steps are no evidence of stiffness";
    EXPECT_EQ(automatic.statistics.stiff_steps, 0);
    EXPECT_TRUE(automatic.states == explicit_only.states) << "the same steps as Dormand-Prince alone";
    EXPECT_EQ(automatic.statistics.jacobian_evaluations, 1) << "the Jacobian of the starting test";
    EXPECT_EQ(automatic.statistics.function_evaluations, explicit_only.statistics.function_evaluations)
        << "the expressions give the Jacobian without evaluating the derivatives";
    EXPECT_LT((automatic.states.row(0).transpose() - State{{0.0625, 0.0, 0.0, 5.5}}).cwiseAbs().maxCoeff(), 1e-5)
        << "back after a period";
}


TEST(ODEModel, SolvesTheStiffVanDerPolOscillator)
{
    const States reference{{1.706167732170469, -0.8928097010248125}};

    for (const Method method : {Method::Automatic, Method::RadauIIA5})
    {
        const ODEModel model = configure(make_van_der_pol(), method, 1e-6, State::Constant(1, 1e-10));
        const Solution solution = model.solve(NO_INPUT, {2.0});

        ASSERT_EQ(solution.status, Status::Success);
        EXPECT_LT(calculate_tolerance_error(solution.states, reference, model), 5.0) << "method " << int(method);
        EXPECT_GT(solution.statistics.stiff_steps, 0);
    }

    const Solution automatic = configure(make_van_der_pol(), Method::Automatic, 1e-6, State::Constant(1, 1e-10))
        .solve(NO_INPUT, {2.0});

    EXPECT_GE(automatic.statistics.method_switches, 2) << "Dormand-Prince takes the fast jumps";
    EXPECT_LT(automatic.statistics.stiff_steps, automatic.statistics.accepted_steps);

    ODEModel explicit_only = configure(make_van_der_pol(), Method::DormandPrince54, 1e-6, State::Constant(1, 1e-10));
    explicit_only.set_maximum_steps(20000);

    const Solution exhausted = explicit_only.solve(NO_INPUT, {2.0});

    EXPECT_EQ(exhausted.status, Status::MaximumSteps);
    EXPECT_TRUE(exhausted.states.array().isNaN().all());
    EXPECT_LT(exhausted.time, 2.0);
}


TEST(ODEModel, SolvesRobertsonKineticsAndConservesItsMass)
{
    const States reference = make_robertson_reference();

    for (const Method method : {Method::Automatic, Method::RadauIIA5})
        for (const double relative : {1e-6, 1e-10})
        {
            const ODEModel model = configure(make_robertson(), method, relative, State{{1e-4, 1e-8, 1e-4}}*relative);
            const Solution solution = model.solve(NO_INPUT, ROBERTSON_TIMES);

            ASSERT_EQ(solution.status, Status::Success);
            EXPECT_LT(calculate_tolerance_error(solution.states, reference, model), 5.0)
                << "method " << int(method) << ", rtol " << relative;
            EXPECT_LT((solution.states.rowwise().sum().array() - 1.0).abs().maxCoeff(), 1e-13) << "y1 + y2 + y3 = 1";
            EXPECT_EQ(solution.method, Method::RadauIIA5);
            EXPECT_LE(solution.statistics.method_switches, 1);
        }
}


TEST(ODEModel, SwitchesToRadauForAStiffEpisodeAndBack)
{
    for (const double relative : {1e-6, 1e-10})
    {
        const ODEModel model = configure(make_prothero_robinson(BUMP), Method::Automatic, relative,
                                         State::Constant(1, 1e-6*relative));

        const Solution inside = model.solve(NO_INPUT, {10.0});

        ASSERT_EQ(inside.status, Status::Success);
        EXPECT_EQ(inside.method, Method::RadauIIA5) << "rtol " << relative;
        EXPECT_EQ(inside.statistics.method_switches, 1);

        const Solution through = model.solve(NO_INPUT, {10.0, 30.0});

        ASSERT_EQ(through.status, Status::Success);
        EXPECT_EQ(through.method, Method::DormandPrince54) << "rtol " << relative;
        EXPECT_EQ(through.statistics.method_switches, 2);
        EXPECT_LT(calculate_tolerance_error(through.states, States{{sin(10.0)}, {sin(30.0)}}, model), 5.0);

        const Solution explicit_only = configure(make_prothero_robinson(BUMP), Method::DormandPrince54, relative,
                                                 State::Constant(1, 1e-6*relative)).solve(NO_INPUT, {10.0, 30.0});

        EXPECT_LT(10*through.statistics.function_evaluations, explicit_only.statistics.function_evaluations)
            << "rtol " << relative;
    }
}


TEST(ODEModel, StartsWithRadauWhereTheFirstStepIsAlreadyStiff)
{
    const Solution solution = configure(make_prothero_robinson("lambda"), Method::Automatic, 1e-6,
                                        State::Constant(1, 1e-12)).solve(VectorR{{1e6f}}, {10.0});

    ASSERT_EQ(solution.status, Status::Success);
    EXPECT_EQ(solution.method, Method::RadauIIA5);
    EXPECT_EQ(solution.statistics.method_switches, 0);
    EXPECT_EQ(solution.statistics.stiff_steps, solution.statistics.accepted_steps);
    EXPECT_NEAR(solution.states(0, 0), sin(10.0), 1e-5);
    EXPECT_LT(solution.statistics.accepted_steps, 50);
}


TEST(ODEModel, KeepsRadauWithinItsTolerance)
{
    const vector<tuple<string, float, double>> problems{{"lambda", 1e6f, 10.0}, {BUMP, 0.0f, 30.0}};

    for (const auto& [stiffness, lambda, end] : problems)
    {
        vector<double> times;
        States reference(30, 1);

        for (Index i = 0; i < 30; i++)
        {
            times.push_back(end*double(i + 1)/30.0);
            reference(i, 0) = sin(times.back());
        }

        for (const double relative : {1e-6, 1e-10})
        {
            const ODEModel model = configure(make_prothero_robinson(stiffness), Method::RadauIIA5, relative,
                                             State::Constant(1, 1e-6*relative));
            const Solution solution = model.solve(VectorR{{lambda}}, times);

            ASSERT_EQ(solution.status, Status::Success);
            EXPECT_LT(calculate_tolerance_error(solution.states, reference, model), 1.0)
                << "to t = " << end << ", rtol " << relative;
        }
    }
}


TEST(ODEModel, FallsBackToDifferencesWhereItsJacobianIsNotFinite)
{
    const ODEModel model = configure(make_ode_model({"y"}, {"sqrt(1 - y) - 1"}, {"1"}, {"0", "1"}),
                                     Method::RadauIIA5, 1e-8, State::Constant(1, 1e-12));
    const Solution solution = model.solve(NO_INPUT, {0.5, 1.0});

    ASSERT_EQ(solution.status, Status::Success);

    for (Index i = 0; i < 2; i++)
    {
        const double root = sqrt(1.0 - solution.states(i, 0));
        EXPECT_NEAR(-2.0*root - 2.0*log(1.0 - root), 0.5*double(i + 1), 1e-6) << "t = -2u - 2 ln(1 - u), u^2 = 1 - y";
    }
}


TEST(ODEModel, ReportsFailuresWithoutThrowing)
{
    const Solution singular = configure(make_ode_model({"y"}, {"y^2"}, {"1"}, {"0", "2"}), Method::Automatic, 1e-8,
                                        State::Constant(1, 1e-10)).solve(NO_INPUT, {0.5, 2.0});

    EXPECT_TRUE(singular.status == Status::MinimumStep || singular.status == Status::NonFinite)
        << "y = 1/(1 - t) has no value past t = 1, status " << int(singular.status);
    EXPECT_NEAR(singular.states(0, 0), 2.0, 1e-6);
    EXPECT_TRUE(isnan(singular.states(1, 0)));
    EXPECT_NEAR(singular.time, 1.0, 1e-6) << "stopped at the pole";

    const Solution not_finite = make_ode_model({"y"}, {"log(y - 2)"}, {"1"}, {"0", "1"}).solve(NO_INPUT, {1.0});

    EXPECT_EQ(not_finite.status, Status::NonFinite);
    EXPECT_TRUE(isnan(not_finite.states(0, 0)));
    EXPECT_EQ(not_finite.statistics.function_evaluations, 1);

    const Solution no_start = make_ode_model({"y"}, {"-y"}, {"1"}, {"log(u - 1)", "1"}).solve(NO_INPUT, {1.0});

    EXPECT_EQ(no_start.status, Status::NonFinite);
    EXPECT_TRUE(isnan(no_start.states(0, 0)));
    EXPECT_EQ(no_start.statistics.function_evaluations, 0);

    ODEModel short_of_steps = make_decay();
    short_of_steps.set_maximum_steps(5);

    const Solution unfinished = short_of_steps.solve(NO_INPUT, {5.0});

    EXPECT_EQ(unfinished.status, Status::MaximumSteps);
    EXPECT_EQ(unfinished.statistics.accepted_steps + unfinished.statistics.rejected_steps, 5);
}


TEST(ODEModel, ReturnsTheInitialStateAtTheInitialTime)
{
    const Solution solution = make_ode_model({"a", "b"}, {"-1.5*a", "-1.5*b"}, {"1", "-2"}, {"3", "4"})
        .solve(NO_INPUT, {3.0, 3.0});

    ASSERT_EQ(solution.status, Status::Success);
    EXPECT_TRUE(solution.states.row(0) == Eigen::RowVector2d(1.0, -2.0));
    EXPECT_TRUE(solution.states.row(1) == Eigen::RowVector2d(1.0, -2.0));
    EXPECT_EQ(solution.statistics.function_evaluations, 0);
}


TEST(ODEModel, CountsTheWorkOfEachMethod)
{
    const Solution explicit_only = configure(make_decay(), Method::DormandPrince54, 1e-6, State::Constant(1, 1e-12))
        .solve(NO_INPUT, {5.0});
    const Statistics& work = explicit_only.statistics;

    EXPECT_EQ(work.function_evaluations, 2 + 6*(work.accepted_steps + work.rejected_steps))
        << "the derivative and the probe of the first step, then six stages a step by reusing the last";
    EXPECT_EQ(work.jacobian_evaluations + work.factorizations + work.newton_iterations + work.stiff_steps, 0);

    const Solution implicit_only = configure(make_decay(), Method::RadauIIA5, 1e-6, State::Constant(1, 1e-12))
        .solve(NO_INPUT, {5.0});
    const Statistics& radau = implicit_only.statistics;

    EXPECT_EQ(radau.stiff_steps, radau.accepted_steps);
    EXPECT_GE(radau.jacobian_evaluations, 1);
    EXPECT_GE(radau.factorizations, radau.jacobian_evaluations);
    EXPECT_GE(radau.newton_iterations, radau.accepted_steps);

    ODEModel bounded = configure(make_decay(), Method::DormandPrince54, 1e-6, State::Constant(1, 1e-12));
    bounded.set_maximum_step(0.01);

    EXPECT_GE(bounded.solve(NO_INPUT, {1.0}).statistics.accepted_steps, 100);
}


TEST(ODEModel, RejectsInvalidSettings)
{
    ODEModel model = make_decay();

    EXPECT_THROW(model.set_method(Method(7)), runtime_error);
    EXPECT_THROW(model.set_tolerances(0.0, 1e-9), runtime_error);
    EXPECT_THROW(model.set_tolerances(1.0, 1e-9), runtime_error);
    EXPECT_THROW(model.set_tolerances(1e-6, 0.0), runtime_error);
    EXPECT_THROW(model.set_absolute_tolerances(State()), runtime_error);
    EXPECT_THROW(model.set_absolute_tolerances(State::Constant(2, NOT_A_NUMBER)), runtime_error);
    EXPECT_THROW(model.set_absolute_tolerances(State::Constant(3, 1e-9)), runtime_error) << "three, for two outputs";
    EXPECT_THROW(model.set_initial_step(-1.0), runtime_error);
    EXPECT_THROW(model.set_maximum_step(NOT_A_NUMBER), runtime_error);
    EXPECT_THROW(model.set_maximum_steps(0), runtime_error);

    EXPECT_THROW(model.solve(NO_INPUT, {}), runtime_error) << "no times";
    EXPECT_THROW(model.solve(NO_INPUT, {2.0, 1.0}), runtime_error) << "times out of order";
    EXPECT_THROW(model.solve(NO_INPUT, {2.0, -0.5}), runtime_error) << "on both sides";
    EXPECT_THROW(model.solve(NO_INPUT, {NOT_A_NUMBER}), runtime_error);
    EXPECT_THROW(model.solve(VectorR::Zero(2), {1.0}), runtime_error) << "one input, not two";

    model.set_absolute_tolerances(State::Constant(2, 1e-9));

    EXPECT_EQ(model.solve(NO_INPUT, {1.0}).status, Status::Success);
}


TEST(ODEModel, SolvesEachRowToItsFinalTime)
{
    const ODEModel model = make_decay_model();

    EXPECT_EQ(model.get_type(), ModelType::ODE);
    EXPECT_EQ(model.get_derivatives(), Derivatives::Numerical);
    EXPECT_EQ(model.get_expressions(), vector<string>{"-k*c"});
    EXPECT_EQ(model.get_initial_conditions(), vector<string>{"c0"});
    EXPECT_EQ(model.get_time_span(), (pair<string, string>{"0", "tau"}));
    EXPECT_EQ(model.get_method(), Method::Automatic);
    EXPECT_EQ(model.get_relative_tolerance(), 1e-8) << "strict by default";
    EXPECT_TRUE(model.get_absolute_tolerances() == State::Constant(1, 1e-10));

    MatrixR inputs(3, 3);
    inputs << 1.0f, 1.0f, 1.0f,
              0.5f, 2.0f, 3.0f,
              2.0f, 0.5f, 0.1f;

    const MatrixR outputs = model.calculate_outputs(inputs);

    ASSERT_EQ(outputs.rows(), 3);
    ASSERT_EQ(outputs.cols(), 1);

    for (Index i = 0; i < 3; i++)
    {
        const float expected = inputs(i, 1)*exp(-inputs(i, 0)*inputs(i, 2));
        EXPECT_NEAR(outputs(i, 0), expected, 1e-6f*expected) << "row " << i;
    }
}


TEST(ODEModel, GivesItsTrajectoryWithMorePoints)
{
    const ODEModel model = make_decay_model();
    const VectorR input{{0.8f, 1.5f, 2.0f}};

    const MatrixR point = model.calculate_trajectory(input);

    ASSERT_EQ(point.rows(), 1);
    ASSERT_EQ(point.cols(), 2);
    EXPECT_EQ(point(0, 0), 2.0f) << "the final time";
    EXPECT_EQ(point(0, 1), model.calculate_output(input)(0)) << "the final point, as the output";

    const MatrixR trajectory = model.calculate_trajectory(input, 5);

    ASSERT_EQ(trajectory.rows(), 5);
    ASSERT_EQ(trajectory.cols(), 2);

    for (Index i = 0; i < 5; i++)
    {
        EXPECT_EQ(trajectory(i, 0), 0.5f*float(i));
        EXPECT_NEAR(trajectory(i, 1), 1.5f*exp(-0.8f*trajectory(i, 0)), 1e-6f) << "row " << i;
    }

    EXPECT_THROW(model.calculate_trajectory(input, 0), runtime_error);
    EXPECT_THROW(model.calculate_trajectory(VectorR{{0.8f, 1.5f}}), runtime_error) << "three inputs, not two";
}


TEST(ODEModel, FinalOutputsMatchTrajectoriesAtFiniteAndNonfiniteTimes)
{
    ODEModel model = make_ode_model({"y"}, {"-y"}, {"1"}, {"start", "end"}, {"start", "end"});
    const float infinity = numeric_limits<float>::infinity();
    const float nan = numeric_limits<float>::quiet_NaN();
    MatrixR inputs(8, 2);
    inputs << 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, nan, 1.0f,
              0.0f, nan, infinity, 1.0f, 0.0f, infinity, -infinity, 0.0f;

    for (const Method method : {Method::Automatic, Method::DormandPrince54, Method::RadauIIA5})
    {
        SCOPED_TRACE(int(method));
        model.set_method(method);
        const MatrixR outputs = model.calculate_outputs(inputs);
        ASSERT_EQ(outputs.rows(), inputs.rows());
        ASSERT_EQ(outputs.cols(), 1);
        for (Index i = 0; i < inputs.rows(); i++)
        {
            SCOPED_TRACE(i);
            const float expected = model.calculate_trajectory(inputs.row(i).transpose())(0, 1);
            if (isnan(expected)) EXPECT_TRUE(isnan(outputs(i, 0)));
            else EXPECT_EQ(outputs(i, 0), expected);
        }
    }
}


TEST(ODEModel, DifferentiatesThroughTheSolverByFiniteDifferences)
{
    const ODEModel model = make_decay_model();
    const VectorR input{{0.8f, 1.5f, 2.0f}};

    const float decay = exp(-0.8f*2.0f);
    MatrixR expected(1, 3);
    expected << -2.0f*1.5f*decay, decay, -0.8f*1.5f*decay;

    const MatrixR jacobian = model.calculate_numerical_jacobian(input);

    ASSERT_EQ(jacobian.rows(), 1);
    ASSERT_EQ(jacobian.cols(), 3);
    EXPECT_LT((jacobian - expected).cwiseAbs().maxCoeff(), 1e-3f*expected.cwiseAbs().maxCoeff());
    EXPECT_EQ(model.calculate_jacobian(input, model.calculate_output(input)).size(), 0)
        << "an ODE model leaves its derivatives to finite differences";
}


TEST(ODEModel, ReadsTheTimeAndRunsEitherWay)
{
    const ODEModel model = make_ode_model({"y"}, {"a*cos(t)"}, {"y0"}, {"t0", "t1"}, {"a", "y0", "t0", "t1"});

    MatrixR inputs(2, 4);
    inputs << 2.0f, 1.0f, 0.5f, 3.0f,
              -1.0f, 0.5f, 2.0f, -1.0f;

    const MatrixR outputs = model.calculate_outputs(inputs);

    for (Index i = 0; i < 2; i++)
        EXPECT_NEAR(outputs(i, 0), inputs(i, 1) + inputs(i, 0)*(sin(inputs(i, 3)) - sin(inputs(i, 2))), 1e-5f)
            << "row " << i;
}


TEST(ODEModel, TakesNumbersForItsConstantParts)
{
    const ODEModel model = make_ode_model({"y1", "y2"}, {" 2 ", "y1"}, {"0.5", "-0"}, {"0", "tau"}, {"tau"});

    const MatrixR outputs = model.calculate_outputs(MatrixR::Constant(1, 1, 1.5f));

    EXPECT_NEAR(outputs(0, 0), 3.5f, 1e-6f);
    EXPECT_NEAR(outputs(0, 1), 3.0f, 1e-6f);
}


TEST(ODEModel, SolvesStiffKinetics)
{
    const ODEModel model = make_ode_model({"y1", "y2", "y3"},
                                          {"-k1*y1 + k3*y2*y3", "k1*y1 - k3*y2*y3 - k2*y2^2", "k2*y2^2"},
                                          {"1", "0", "0"}, {"0", "time"}, {"k1", "k2", "k3", "time"});

    const VectorR output = model.calculate_output(VectorR{{0.04f, 3e7f, 1e4f, 40.0f}});
    const VectorR expected{{0.7158270687193881f, 9.185534764556826e-06f, 0.284163745745848f}};

    EXPECT_LT((output - expected).cwiseQuotient(expected).cwiseAbs().maxCoeff(), 1e-5f);
}


TEST(ODEModel, GivesNaNOutputsWhereItsProblemHasNoSolution)
{
    ODEModel model = make_ode_model({"y"}, {"y^2"}, {"1"}, {"0", "final"}, {"final"});

    MatrixR inputs(2, 1);
    inputs << 0.5f, 2.0f;

    const MatrixR outputs = model.calculate_outputs(inputs);

    EXPECT_NEAR(outputs(0, 0), 2.0f, 1e-5f);
    EXPECT_TRUE(isnan(outputs(1, 0))) << "the solution blows up at t = 1";

    const MatrixR trajectory = model.calculate_trajectory(VectorR{{2.0f}}, 4);

    EXPECT_TRUE(trajectory.col(0).allFinite()) << "the times are known";
    EXPECT_EQ(trajectory(0, 1), 1.0f);
    EXPECT_NEAR(trajectory(1, 1), 3.0f, 1e-5f);
    EXPECT_TRUE(trajectory.col(1).tail(2).array().isNaN().all()) << "no states past t = 1:\n" << trajectory;

    model.set_initial_conditions({"log(final - 1)"});

    const MatrixR undefined = model.calculate_outputs(inputs);

    EXPECT_TRUE(isnan(undefined(0, 0))) << "an initial condition without a value";
    EXPECT_EQ(undefined(1, 0), 0.0f) << "y stays at log(1) = 0";
}


TEST(ODEModel, KeepsItsSettingsInItsCopies)
{
    ODEModel model = make_decay_model();

    model.set_method(Method::RadauIIA5);
    model.set_tolerances(1e-10, 1e-12);

    EXPECT_EQ(model.get_method(), Method::RadauIIA5);
    EXPECT_EQ(model.get_relative_tolerance(), 1e-10);
    EXPECT_TRUE(model.get_absolute_tolerances() == State::Constant(1, 1e-12));
    EXPECT_NEAR(model.calculate_output(VectorR{{1.0f, 1.0f, 1.0f}})(0), exp(-1.0f), 1e-6f);

    const unique_ptr<Model> copy = model.clone();

    EXPECT_EQ(copy->get_type(), ModelType::ODE);
    EXPECT_EQ(static_cast<const ODEModel&>(*copy).get_method(), Method::RadauIIA5);
    EXPECT_TRUE(copy->calculate_outputs(MatrixR::Ones(1, 3)) == model.calculate_outputs(MatrixR::Ones(1, 3)));

    EXPECT_THROW(model.set_absolute_tolerances(State::Constant(2, 1e-9)), runtime_error) << "two for one output";
}


TEST(ODEModel, RejectsIncompleteOrConflictingDefinitions)
{
    const vector<Variable> inputs = make_variables({"k", "c0"}, "Input");
    const vector<Variable> outputs = make_variables({"c"}, "Target");

    ODEModel model(inputs, outputs, make_box(2, 0.0f, 1.0f));

    EXPECT_THROW(model.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no derivatives";
    model.set_expressions({"-k*c"});
    EXPECT_THROW(model.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no initial conditions";
    model.set_initial_conditions({"c0"});
    EXPECT_THROW(model.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no time span";
    EXPECT_THROW(model.calculate_trajectory(VectorR::Zero(2), 3), runtime_error) << "no time span";
    EXPECT_THROW(model.solve(VectorR::Zero(2), {1.0}), runtime_error) << "no time span";
    model.set_time_span("0", "1");
    EXPECT_NO_THROW(model.calculate_outputs(MatrixR::Zero(1, 2)));
    EXPECT_NO_THROW(model.calculate_trajectory(VectorR::Zero(2), 3));

    EXPECT_THROW(model.set_expressions({"-k*c", "c"}), runtime_error) << "one derivative per output";
    EXPECT_THROW(model.set_expressions({"-k*x"}), runtime_error) << "an unknown name";
    EXPECT_THROW(model.set_initial_conditions({"c"}), runtime_error) << "initial conditions read inputs only";
    EXPECT_THROW(model.set_initial_conditions({"c0", "k"}), runtime_error);
    EXPECT_THROW(model.set_time_span("0", "t"), runtime_error) << "the time span reads inputs only";
    EXPECT_THROW(model.set_derivatives(Derivatives::Analytical), runtime_error);

    ODEModel timed(make_variables({"t", "c0"}, "Input"), outputs, make_box(2, 0.0f, 1.0f));
    EXPECT_THROW(timed.set_expressions({"-c"}), runtime_error) << "t is the time";

    ODEModel shadowed(make_variables({"c", "c0"}, "Input"), outputs, make_box(2, 0.0f, 1.0f));
    EXPECT_THROW(shadowed.set_expressions({"-c"}), runtime_error) << "an input named as an output";
}


TEST_P(ModelDriver, OptimizesAnAlgebraicModelWithItsExactDerivatives)
{
    const unique_ptr<ResponseOptimization> optimization = make_driver(GetParam(), make_algebraic_model());

    EXPECT_EQ(optimization->get_model().get_type(), ModelType::Algebraic);

    expect_cheapest_yield(*optimization);
}


TEST_P(ModelDriver, OptimizesExternalSoftwareThroughFiniteDifferences)
{
    Index evaluated_rows = 0;

    const unique_ptr<ResponseOptimization> optimization = make_driver(GetParam(), make_external_model(evaluated_rows));

    expect_cheapest_yield(*optimization);

    EXPECT_GT(evaluated_rows, 0);
}


TEST_P(ModelDriver, GivesANetworkTheSameResultsThroughAModel)
{
    MinimalApproximation setup({"x1", "x2"}, {"y"}, 0.0f, 10.0f);
    Network& network = *setup.network;
    network.set_parameters(VectorR::LinSpaced(network.get_parameters_buffer_size(), -0.5f, 0.5f));

    const float level = network.calculate_outputs(MatrixR::Constant(1, 2, 3.0f))(0, 0);

    MatrixR results[2];

    for (const bool through_model : {false, true})
    {
        set_seed(1234);

        const unique_ptr<ResponseOptimization> optimization =
            through_model ? make_driver(GetParam(), NetworkModel(&network)) : make_driver(GetParam(), &network);

        optimization->set_points_number(100);
        optimization->set_iterations_number(4);
        optimization->add_objective("y", Sense::Maximize);
        optimization->add_constraint("x1 + x2", Condition::LessEqual, {8.0f});
        optimization->add_constraint("y", Condition::LessEqual, {level});

        results[through_model] = optimization->perform_response_optimization();
    }

    ASSERT_GT(results[0].rows(), 0);
    EXPECT_TRUE(results[0] == results[1]);
}


TEST_P(ModelDriver, UsesTheHistoryFromItsModelAndOwnsItsCopy)
{
    LevelForecaster setup;
    NetworkModel model(setup.network.get());
    MatrixR past(2, 2);
    past << 2.0f, 3.0f, 4.0f, 12.0f;
    model.set_past_inputs(past);

    const unique_ptr<ResponseOptimization> optimization = make_driver(GetParam(), model);
    model.set_past_inputs(MatrixR::Zero(2, 2));

    optimization->set_points_number(2);
    optimization->set_iterations_number(1);
    optimization->add_objective("temp[t]", Sense::Minimize);
    optimization->add_constraint("temp[t]", Condition::Equal, {5.0f});

    const MatrixR results = optimization->perform_response_optimization();
    ASSERT_EQ(results.rows(), 1);
    ASSERT_EQ(results.cols(), 7);
    EXPECT_TRUE(results.row(0).head(4).transpose() == Eigen::Map<const VectorR>(past.data(), past.size()));
    EXPECT_FLOAT_EQ(results(0, 5), 5.0f);
    EXPECT_FLOAT_EQ(results(0, 6), setup.network->calculate_outputs(results.leftCols(6))(0, 0));

    optimization->set_past_inputs(MatrixR::Ones(2, 2));
    EXPECT_TRUE(optimization->get_model().get_domain().first.head(4).isOnes());
    EXPECT_TRUE(model.get_domain().first.head(4).isZero());

    optimization->set(setup.network.get());
    EXPECT_THROW(optimization->get_model().get_domain(), runtime_error);
}


TEST_P(ModelDriver, KeepsExternalFunctionStateAcrossRepairBatches)
{
    ExternalModel model(make_variables({"x"}, "Input"), make_variables({"score"}, "Target"), make_box(1, 0.0f, 1.0f));
    model.set_function([calls = 0](const MatrixR& inputs) mutable
    {
        MatrixR outputs(inputs.rows(), 1);
        for (Index i = 0; i < inputs.rows(); i++) outputs(i, 0) = float(++calls);
        return outputs;
    });
    const auto optimization = make_driver(GetParam(), model);
    optimization->set_points_number(3);
    optimization->set_iterations_number(2);
    optimization->add_objective("score", Sense::Maximize);

    const float evaluations = GetParam() == Driver::Genetic ? 9.0f : 6.0f;
    const MatrixR first = optimization->perform_response_optimization();
    ASSERT_EQ(first.rows(), 1);
    EXPECT_EQ(first(0, 1), evaluations);
    EXPECT_EQ(optimization->get_model().calculate_output(VectorR::Zero(1))(0), evaluations + 1.0f);
    EXPECT_EQ(model.calculate_output(VectorR::Zero(1))(0), 1.0f);

    const MatrixR second = optimization->perform_response_optimization();
    ASSERT_EQ(second.rows(), 1);
    EXPECT_EQ(second(0, 1), 2.0f*evaluations + 1.0f);
}


TEST_P(ModelDriver, MaximizesTheIntermediateOfASeriesReaction)
{
    const unique_ptr<ResponseOptimization> optimization = make_series_optimization(GetParam());

    const MatrixR results = optimization->perform_response_optimization();

    ASSERT_EQ(results.rows(), 1);
    ASSERT_EQ(results.cols(), 4);
    EXPECT_NEAR(results(0, 0), log(2.0f), 0.01f) << "the residence time of the peak";
    EXPECT_NEAR(results(0, 2), 0.25f, 1e-4f);
}


TEST_P(ModelDriver, StopsTheReactionWhereTheByproductReachesItsLimit)
{
    const unique_ptr<ResponseOptimization> optimization = make_series_optimization(GetParam());

    optimization->add_constraint("C", Condition::LessEqual, {0.1f});

    const MatrixR results = optimization->perform_response_optimization();

    const float limit = -log(1.0f - sqrt(0.1f));

    ASSERT_EQ(results.rows(), 1);
    EXPECT_LE(results(0, 3), 0.1f*(1.0f + 1e-4f));
    EXPECT_NEAR(results(0, 0), limit, 0.01f);
    EXPECT_NEAR(results(0, 2), exp(-limit) - exp(-2.0f*limit), 1e-3f);
}


INSTANTIATE_TEST_SUITE_P(Drivers, ModelDriver, testing::Values(Driver::Contraction, Driver::Genetic), driver_name);
