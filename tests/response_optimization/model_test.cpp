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


Model make_algebraic_model()
{
    Model model(ModelType::Algebraic,
                make_variables({"x1", "x2"}, "Input"),
                make_variables({"yield", "cost"}, "Target"),
                make_box(2, 0.0f, 10.0f));

    model.set_expressions({"x1*x2", "x1 + 2*x2"});

    return model;
}


Model make_external_model(Index& evaluated_rows)
{
    Model model(ModelType::ExternalSoftware,
                make_variables({"x1", "x2"}, "Input"),
                make_variables({"yield", "cost"}, "Target"),
                make_box(2, 0.0f, 10.0f));

    model.set_external_function([&evaluated_rows](const MatrixR& inputs)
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

    const Model model(&network);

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

    Model numerical_model(&network);
    numerical_model.set_derivatives(Derivatives::Numerical);
    EXPECT_EQ(numerical_model.calculate_jacobian(input, output).size(), 0)
        << "a model with numerical derivatives leaves them to finite differences";
}


TEST(Model, ReadsTheTimeWindowOfAForecastingNetwork)
{
    LevelForecaster setup;
    const Model model(setup.network.get());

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
    Model model(setup.network.get());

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
    const Model model = make_algebraic_model();

    EXPECT_EQ(model.get_type(), ModelType::Algebraic);
    EXPECT_EQ(model.get_derivatives(), Derivatives::Analytical);
    EXPECT_EQ(model.get_expressions(), (vector<string>{"x1*x2", "x1 + 2*x2"}));
    EXPECT_EQ(model.get_network(), nullptr);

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

    const Model model(ModelType::ExternalSoftware, inputs, make_variables({"purity"}, "Target"),
                      make_box(6, 0.0f, 1.0f));

    EXPECT_EQ(model.get_inputs_number(), 6);
    EXPECT_EQ(model.get_categorical_blocks(), (vector<pair<Index, Index>>{{3, 3}}));
    EXPECT_EQ(model.get_integer_columns(), (vector<Index>{1, 2}));
    EXPECT_EQ(model.get_input_column_name(1), "stages");
    EXPECT_EQ(model.get_input_column_name(4), "ethanol");
    EXPECT_EQ(model.get_input_column_name(6), "input column 6");
}


TEST(Model, NamesODEAndPDEModelsWithoutSolvingThem)
{
    const vector<Variable> inputs = make_variables({"k", "c0"}, "Input");
    const vector<Variable> outputs = make_variables({"c"}, "Target");

    Model ode(ModelType::ODE, inputs, outputs, make_box(2, 0.0f, 1.0f));
    ode.set_expressions({"-k*c"});

    EXPECT_EQ(ode.get_expressions(), vector<string>{"-k*c"});
    EXPECT_EQ(ode.get_derivatives(), Derivatives::Numerical);
    EXPECT_THROW(ode.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no ODE solver yet";

    const Model pde(ModelType::PDE, inputs, outputs, make_box(2, 0.0f, 1.0f));
    EXPECT_THROW(pde.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no PDE solver yet";
}


TEST(Model, RejectsWhatItCannotEvaluate)
{
    const vector<Variable> inputs = make_variables({"k", "c0"}, "Input");
    const vector<Variable> outputs = make_variables({"c"}, "Target");

    EXPECT_FALSE(Model().is_set());
    EXPECT_FALSE(Model(static_cast<Network*>(nullptr)).is_set());
    EXPECT_THROW(Model().calculate_outputs(MatrixR::Zero(1, 2)), runtime_error);
    EXPECT_THROW(Model().get_domain(), runtime_error);
    EXPECT_THROW(Model().set_past_inputs(MatrixR::Zero(1, 2)), runtime_error);

    EXPECT_THROW(Model(ModelType::NeuralNetwork, inputs, outputs, make_box(2, 0.0f, 1.0f)), runtime_error)
        << "a network model comes from its network";
    EXPECT_THROW(Model(ModelType::Algebraic, inputs, outputs, make_box(3, 0.0f, 1.0f)), runtime_error)
        << "one bound per input column";
    EXPECT_THROW(Model(ModelType::Algebraic, inputs, outputs, make_box(2, 1.0f, 0.0f)), runtime_error)
        << "unordered bounds";
    EXPECT_THROW(Model(ModelType::Algebraic, inputs, outputs,
                       make_box(2, -numeric_limits<float>::max(), numeric_limits<float>::max())), runtime_error);

    Model algebraic(ModelType::Algebraic, inputs, outputs, make_box(2, 0.0f, 1.0f));

    EXPECT_THROW(algebraic.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no expressions yet";
    EXPECT_THROW(algebraic.set_expressions({"k + c"}), runtime_error) << "an algebraic output reads inputs only";
    EXPECT_THROW(algebraic.set_expressions({"k", "c0"}), runtime_error) << "one expression per output";

    algebraic.set_expressions({"k*c0"});

    EXPECT_TRUE(algebraic.get_domain().first.isZero());
    EXPECT_TRUE(algebraic.get_domain().second.isOnes());
    EXPECT_THROW(algebraic.set_past_inputs(MatrixR::Zero(0, 2)), runtime_error);
    EXPECT_THROW(algebraic.calculate_outputs(MatrixR::Zero(1, 3)), runtime_error) << "two inputs, not three";
    EXPECT_THROW(algebraic.set_external_function([](const MatrixR& x) { return x; }), runtime_error);

    Model external(ModelType::ExternalSoftware, inputs, outputs, make_box(2, 0.0f, 1.0f));

    EXPECT_THROW(external.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "no function yet";
    EXPECT_THROW(external.set_derivatives(Derivatives::Analytical), runtime_error);
    EXPECT_THROW(external.set_expressions({"k"}), runtime_error);

    external.set_external_function([](const MatrixR& x) { return x; });

    EXPECT_THROW(external.calculate_outputs(MatrixR::Zero(1, 2)), runtime_error) << "two outputs for one";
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
            through_model ? make_driver(GetParam(), Model(&network)) : make_driver(GetParam(), &network);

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
    Model model(setup.network.get());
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


INSTANTIATE_TEST_SUITE_P(Drivers, ModelDriver, testing::Values(Driver::Contraction, Driver::Genetic), driver_name);
