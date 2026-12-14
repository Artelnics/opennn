// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <random>

#include "tests/response_optimization/synthetic_fixture.h"

#include "opennn/core/profiler.h"
#include "opennn/response_optimization/domain_contraction.h"
#include "opennn/response_optimization/expression_evaluator.h"
#include "opennn/response_optimization/feasibility_repair_system.h"
#include "opennn/response_optimization/genetic_response.h"

namespace
{

using Constraint = ResponseOptimization::Constraint;
using Repair = FeasibilityRepairSystem;
using Truth = function<bool(bool, bool, bool)>;

constexpr LogicFormulation FORMULATIONS[] = {LogicFormulation::Classical, LogicFormulation::Quadratic};


string formulation_name(const LogicFormulation formulation)
{
    return formulation == LogicFormulation::Quadratic ? "quadratic" : "classical";
}


Eigen::VectorXd point(const double x1, const double x2, const double x3)
{
    return Eigen::Vector3d(x1, x2, x3);
}


// Three inputs in [0, 10] and one output.
struct LogicCase
{
    MinimalApproximation setup{{"x1", "x2", "x3"}, {"y1"}};

    pair<VectorR, VectorR> domain() const
    {
        return {VectorR::Zero(3), VectorR::Constant(3, 10.0f)};
    }

    CompiledExpression compile(const string& formula,
                               const LogicFormulation formulation = LogicFormulation::Classical,
                               const vector<pair<Index, vector<float>>>& discrete = {}) const
    {
        return compile_logic(formula, setup.network.get(), domain(), discrete, formulation);
    }
};


double evaluate(const CompiledExpression& expression, const Eigen::VectorXd& input, const double output = 0.0)
{
    return expression.evaluate_double(input, Eigen::VectorXd::Constant(1, output));
}


class LogicProbe : public DomainContraction
{
public:

    explicit LogicProbe(Network* network) : DomainContraction(network) {}

    using DomainContraction::constraints;
};


enum class Driver { Contraction, Genetic };

unique_ptr<ResponseOptimization> make_driver(const Driver driver, Network* network)
{
    if (driver == Driver::Genetic) return make_unique<GeneticResponse>(network);

    return make_unique<DomainContraction>(network);
}


class LogicDriver : public testing::TestWithParam<Driver>
{
protected:

    void SetUp() override { set_seed(1234); }
};


string with_digits(const float value)
{
    ostringstream text;
    text << setprecision(9) << value;
    return text.str();
}

}


TEST(LogicConstraint, MatchesTheTruthTablesOfItsConnectives)
{
    const LogicCase logic;

    // a, b and c are x1 <= 5, x2 <= 5 and x3 <= 5, decided at 2 (true) or 8 (false).
    const vector<pair<string, Truth>> formulas = {
        {"x1 <= 5 AND x2 <= 5",                  [](bool a, bool b, bool) { return a && b; }},
        {"x1 <= 5 OR x2 <= 5",                   [](bool a, bool b, bool) { return a || b; }},
        {"NOT x1 <= 5",                          [](bool a, bool, bool) { return !a; }},
        {"x1 <= 5 XOR x2 <= 5",                  [](bool a, bool b, bool) { return a != b; }},
        {"x1 <= 5 IFF x2 <= 5",                  [](bool a, bool b, bool) { return a == b; }},
        {"x1 <= 5 IMPLIES x2 <= 5",              [](bool a, bool b, bool) { return !a || b; }},
        {"IF x1 <= 5 THEN x2 <= 5",              [](bool a, bool b, bool) { return !a || b; }},
        {"IF x1 <= 5 THEN x2 <= 5 ELSE x3 <= 5", [](bool a, bool b, bool c) { return a ? b : c; }},
        {"AND(x1 <= 5, x2 <= 5, x3 <= 5)",       [](bool a, bool b, bool c) { return a && b && c; }},
        {"OR(x1 <= 5; x2 <= 5; x3 <= 5)",        [](bool a, bool b, bool c) { return a || b || c; }},
        {"XOR(x1 <= 5, x2 <= 5, x3 <= 5)",       [](bool a, bool b, bool c) { return (a != b) != c; }},
        {"NOT(x1 <= 5)",                         [](bool a, bool, bool) { return !a; }},
        {"IMPLIES(x1 <= 5, x2 <= 5)",            [](bool a, bool b, bool) { return !a || b; }},
        {"IFF(x1 <= 5, x2 <= 5)",                [](bool a, bool b, bool) { return a == b; }},
        {"IF(x1 <= 5, x2 <= 5)",                 [](bool a, bool b, bool) { return !a || b; }},
        {"IF(x1 <= 5, x2 <= 5, x3 <= 5)",        [](bool a, bool b, bool c) { return a ? b : c; }}};

    for (const LogicFormulation formulation : FORMULATIONS)
        for (const auto& [formula, truth] : formulas)
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula);

            const CompiledExpression expression = logic.compile(formula, formulation);

            for (int mask = 0; mask < 8; mask++)
            {
                const bool a = (mask & 1) != 0;
                const bool b = (mask & 2) != 0;
                const bool c = (mask & 4) != 0;

                const double value = evaluate(expression, point(a ? 2.0 : 8.0, b ? 2.0 : 8.0, c ? 2.0 : 8.0));

                if (truth(a, b, c))
                    EXPECT_LT(value, 0.0) << "a=" << a << " b=" << b << " c=" << c;
                else
                    EXPECT_GT(value, 0.0) << "a=" << a << " b=" << b << " c=" << c;
            }
        }
}


TEST(LogicConstraint, SettlesBoundaryZerosByTheExactPredicate)
{
    const LogicCase logic;

    // At x1 = x2 = 5 each comparison is met with equality or fails exactly there.
    const vector<pair<string, bool>> formulas = {
        {"x1 <= 5", true}, {"x1 < 5", false}, {"x1 >= 5", true}, {"x1 > 5", false},
        {"NOT x1 < 5", true}, {"NOT x1 <= 5", false}, {"x1 = 5", true}, {"x1 <> 5", false},
        {"x1 >= 5 AND x2 <= 5", true}, {"x1 > 5 OR x2 < 5", false}, {"NOT (x1 > 5 OR x2 < 5)", true},
        {"x1 <= 5 IMPLIES x2 < 5", false}, {"x1 <= 5 XOR x2 <= 5", false}, {"x1 < 5 IFF x2 > 5", true}};

    for (const LogicFormulation formulation : FORMULATIONS)
        for (const auto& [formula, holds] : formulas)
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula);

            const double value = evaluate(logic.compile(formula, formulation), point(5.0, 5.0, 5.0));

            EXPECT_EQ(value <= 0.0, holds) << "value " << value;
        }
}


// Where both branches fail, crossing the condition's boundary does not help: a value falling to zero there
// would be a valley of infeasible points in which repair stalls.
TEST(LogicConstraint, StaysPositiveOnTheConditionBoundaryWhereBothBranchesFail)
{
    const LogicCase logic;

    for (const LogicFormulation formulation : FORMULATIONS)
        for (const string formula : {"IF x1 > 5 THEN x2 <= 2 ELSE x3 <= 2", "IF(x1 > 5, x2 <= 2, x3 <= 2)"})
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula);

            const CompiledExpression expression = logic.compile(formula, formulation);

            for (const double x1 : {4.99, 5.0, 5.01})
                EXPECT_GT(evaluate(expression, point(x1, 6.0, 6.0)), 0.01) << "x1 = " << x1;
        }
}


// sqrt(x1 - 8) is undefined below 8, where comparing it fails, and log(x1) is minus infinity at 0.
TEST(LogicConstraint, FailsUndefinedComparisonsAndTakesInfinitiesAtTheirLimits)
{
    const LogicCase logic;

    const vector<tuple<string, Eigen::VectorXd, bool>> cases = {
        {"IF x1 > 5 THEN sqrt(x1 - 8) <= 1", point(2.0, 0.0, 0.0), true},
        {"IF x1 > 5 THEN sqrt(x1 - 8) <= 1", point(6.0, 0.0, 0.0), false},
        {"IF x1 > 5 THEN sqrt(x1 - 8) <= 1", point(8.5, 0.0, 0.0), true},
        {"NOT sqrt(x1 - 8) <= 1", point(6.0, 0.0, 0.0), true},
        {"log(x1) <= 0 AND x2 <= 5", point(0.0, 2.0, 0.0), true},
        {"log(x1) <= 0 AND x2 <= 5", point(0.0, 8.0, 0.0), false},
        {"log(x1) >= 0 OR x2 <= 5", point(0.0, 2.0, 0.0), true},
        {"log(x1) >= 0 OR x2 <= 5", point(0.0, 8.0, 0.0), false}};

    for (const LogicFormulation formulation : FORMULATIONS)
        for (const auto& [formula, at, holds] : cases)
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula + " at x1 = " + to_string(at(0)));

            const double value = evaluate(logic.compile(formula, formulation), at);

            EXPECT_FALSE(isnan(value));
            EXPECT_EQ(value <= 0.0, holds) << "value " << value;
        }
}


TEST(LogicConstraint, FeasibilityFollowsThePredicateAndTheEqualTolerance)
{
    MinimalApproximation setup({"x1", "x2", "x3"}, {"y1"});

    DomainContraction strict(setup.network.get());
    strict.add_constraint("x1 < 5 OR x2 > 5", Condition::Logic);

    MatrixR inputs(3, 3);
    inputs << 5.0f, 5.0f, 0.0f,
              4.999f, 5.0f, 0.0f,
              5.0f, 5.001f, 0.0f;

    const VectorB feasible = strict.calculate_feasibility(inputs, MatrixR::Zero(3, 1));

    EXPECT_FALSE(feasible(0));
    EXPECT_TRUE(feasible(1));
    EXPECT_TRUE(feasible(2));

    DomainContraction logic(setup.network.get());
    logic.add_constraint("x1 = 5", Condition::Logic);

    DomainContraction equal(setup.network.get());
    equal.add_constraint("x1", Condition::Equal, {5.0f});

    MatrixR near(6, 3);
    near.setZero();
    near.col(0) << 5.0f, 5.000004f, 4.999996f, 5.000006f, 4.999994f, 5.1f;

    const VectorB by_logic = logic.calculate_feasibility(near, MatrixR::Zero(6, 1));
    const VectorB by_equal = equal.calculate_feasibility(near, MatrixR::Zero(6, 1));

    for (Index i = 0; i < near.rows(); i++)
        EXPECT_EQ(by_logic(i), by_equal(i)) << "x1 = " << near(i, 0);

    EXPECT_TRUE(by_logic(1));
    EXPECT_FALSE(by_logic(3));
}


TEST(LogicConstraint, ReadsPrecedenceNestingAndExcelForms)
{
    const LogicCase logic;

    const vector<pair<string, string>> equivalent = {
        {"x1 < 3 OR x2 < 3 AND x3 < 3", "x1 < 3 OR (x2 < 3 AND x3 < 3)"},
        {"NOT x1 < 3 AND x2 < 3", "(NOT x1 < 3) AND x2 < 3"},
        {"x1 < 3 XOR x2 < 3 AND x3 < 3", "x1 < 3 XOR (x2 < 3 AND x3 < 3)"},
        {"x1 < 3 OR x2 < 3 XOR x3 < 3", "x1 < 3 OR (x2 < 3 XOR x3 < 3)"},
        {"x1 < 3 IMPLIES x2 < 3 IMPLIES x3 < 3", "x1 < 3 IMPLIES (x2 < 3 IMPLIES x3 < 3)"},
        {"x1 < 3 IMPLIES x2 < 3 IFF x3 < 3", "(x1 < 3 IMPLIES x2 < 3) IFF x3 < 3"},
        {"=AND(x1 > 2, OR(x2 < 3; NOT(x3 = 4)))", "x1 > 2 and (x2 < 3 or x3 != 4)"},
        {"IF(x1 >= 5, x2 + x3 <= 8, x2 - x3 > 1)", "if x1 >= 5 then x2 + x3 <= 8 else x2 - x3 > 1"},
        {"IF (x1 + x2)/2 > 4 THEN x3 < 2", "(x1 + x2)/2 <= 4 OR x3 < 2"},
        {"((x1 + x2) >= 6)", "6 <= x1 + x2"},
        {"TRUE AND x1 < 3", "x1 < 3"},
        {"FALSE OR NOT NOT x1 < 3", "`x1` < 3"},
        {"max(x1, x2) > 4 AND abs(x3 - 5) <= 2", "(x1 > 4 OR x2 > 4) AND x3 >= 3 AND x3 <= 7"}};

    const vector<double> grid = {0.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 10.0};

    const auto nested = [](const double x1, const double x2, const double x3)
        { return (x1 >= 2.0 && x2 <= 8.0) || !((x3 > 5.0) != (x1 < 1.0)); };

    for (const LogicFormulation formulation : FORMULATIONS)
    {
        SCOPED_TRACE(formulation_name(formulation));

        const CompiledExpression nested_formula =
            logic.compile("(x1 >= 2 AND x2 <= 8) OR NOT (x3 > 5 XOR x1 < 1)", formulation);

        for (const double x1 : grid)
            for (const double x2 : grid)
                for (const double x3 : grid)
                    EXPECT_EQ(evaluate(nested_formula, point(x1, x2, x3)) <= 0.0, nested(x1, x2, x3))
                        << x1 << " " << x2 << " " << x3;

        for (const auto& [first, second] : equivalent)
        {
            SCOPED_TRACE(first);

            const CompiledExpression first_formula = logic.compile(first, formulation);
            const CompiledExpression second_formula = logic.compile(second, formulation);

            for (const double x1 : grid)
                for (const double x2 : grid)
                    for (const double x3 : grid)
                        EXPECT_EQ(evaluate(first_formula, point(x1, x2, x3)) <= 0.0,
                                  evaluate(second_formula, point(x1, x2, x3)) <= 0.0)
                            << x1 << " " << x2 << " " << x3;
        }
    }
}


TEST(LogicConstraint, ReportsFormulasItCannotReadOrThatAreNeverTrue)
{
    const LogicCase logic;

    for (const string formula : {"", "x1 >", "x1 AND x2 > 3", "1 < x1 < 2", "x1 > 2 AND", "IF x1 > 2 x2 < 3",
                                 "IMPLIES(x1 > 2)", "x9 > 1", "x1 > 2)", "(x1 > 2", "x1 ! 2", "x1 > 2, x2 < 1",
                                 "IF(x1 > 1, x2 > 1, x3 > 1, x1 < 9)", "x1 > \"two\""})
        EXPECT_THROW(logic.compile(formula), runtime_error) << formula;

    EXPECT_THROW(logic.compile("1 > 2 OR 3 < 2"), runtime_error);
    EXPECT_THROW(logic.compile("x1 = 2.5", LogicFormulation::Classical, {{0, {}}}), runtime_error);

    const CompiledExpression always = logic.compile("1 < 2 OR x1 > 20");
    EXPECT_TRUE(always.program.operations.empty());
    EXPECT_EQ(evaluate(always, point(1.0, 1.0, 1.0)), 0.0);

    try
    {
        logic.compile("x1 >= 2 AND");
        FAIL() << "an incomplete formula was read";
    }
    catch (const runtime_error& error)
    {
        EXPECT_NE(string(error.what()).find("Logic constraint 'x1 >= 2 AND' cannot be read"), string::npos)
            << error.what();
    }
}


TEST(LogicConstraint, AnalyticGradientsMatchCentralDifferences)
{
    const LogicCase logic;

    const vector<string> formulas = {"(x1 >= 2 AND x2 <= 8) OR y1 >= 0.5",
                                     "IF x1 > 3 THEN x2 + y1 <= 6 ELSE x3^2 < 30",
                                     "x1*x2 >= 10 XOR y1 < 0",
                                     "NOT (x1 - x3 > 1 AND y1 > -0.5) IFF x2 <= 4"};

    mt19937 generator(2026);
    uniform_real_distribution<double> input_value(0.5, 9.5);
    uniform_real_distribution<double> output_value(-0.9, 0.9);

    for (const LogicFormulation formulation : FORMULATIONS)
        for (const string& formula : formulas)
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula);

            const CompiledExpression expression = logic.compile(formula, formulation);

            for (int trial = 0; trial < 25; trial++)
            {
                Eigen::VectorXd input = point(input_value(generator), input_value(generator), input_value(generator));
                Eigen::VectorXd output = Eigen::VectorXd::Constant(1, output_value(generator));

                Eigen::VectorXd input_gradient;
                Eigen::VectorXd output_gradient;
                evaluate_input_gradient(expression, input, output, input_gradient);
                evaluate_output_gradient(expression, input, output, output_gradient);

                const auto central_difference = [&](Eigen::VectorXd& variables, const Index i)
                {
                    const double original = variables(i);
                    const double step = 1e-6*(1.0 + abs(original));
                    variables(i) = original + step;
                    const double forward = expression.evaluate_double(input, output);
                    variables(i) = original - step;
                    const double backward = expression.evaluate_double(input, output);
                    variables(i) = original;
                    return (forward - backward)/(2.0*step);
                };

                for (Index i = 0; i < 3; i++)
                {
                    const double numerical = central_difference(input, i);
                    EXPECT_NEAR(input_gradient(i), numerical, 1e-6*max(1.0, abs(numerical))) << "input " << i;
                }

                const double numerical = central_difference(output, 0);
                EXPECT_NEAR(output_gradient(0), numerical, 1e-6*max(1.0, abs(numerical))) << "output";
            }
        }
}


TEST(LogicConstraint, GradientsAtSimultaneousZerosAreTheDocumentedSlopes)
{
    const LogicCase logic;

    // Both comparisons are zero at x1 = x2 = 5, where each moves by 1/10 per unit of its input.
    for (const string formula : {"x1 <= 5 AND x2 <= 5", "x1 <= 5 OR x2 <= 5", "NOT (x1 > 5 OR x2 > 5)"})
        for (const LogicFormulation formulation : FORMULATIONS)
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula);

            Eigen::VectorXd gradient;
            evaluate_input_gradient(logic.compile(formula, formulation), point(5.0, 5.0, 5.0),
                                    Eigen::VectorXd::Zero(1), gradient);

            ASSERT_TRUE(gradient.allFinite());

            const double slope = formulation == LogicFormulation::Classical ? 0.1 : 0.0;

            EXPECT_NEAR(gradient(0), slope, 1e-7);
            EXPECT_NEAR(gradient(1), slope, 1e-7);
            EXPECT_EQ(gradient(2), 0.0);
        }
}


TEST(LogicConstraint, DecidesDiscreteComparisonsOnTheValuesInputsTake)
{
    const LogicCase logic;

    const vector<float> listed = {1.0f, 2.5f, 4.0f, 10.0f};
    const vector<pair<Index, vector<float>>> discrete = {{0, {}}, {1, listed}, {2, {}}};

    const vector<pair<string, function<bool(double, double, double)>>> formulas = {
        {"x1 < 3",            [](double x1, double, double) { return x1 < 3.0; }},
        {"x1 >= 2.5",         [](double x1, double, double) { return x1 >= 2.5; }},
        {"x1 = 4",            [](double x1, double, double) { return x1 == 4.0; }},
        {"x1 <> 4",           [](double x1, double, double) { return x1 != 4.0; }},
        {"2*x1 + 1 <= 7",     [](double x1, double, double) { return 2.0*x1 + 1.0 <= 7.0; }},
        {"x2 <= 3",           [](double, double x2, double) { return x2 <= 3.0; }},
        {"x2 = 4",            [](double, double x2, double) { return x2 == 4.0; }},
        {"x2 > 2.5",          [](double, double x2, double) { return x2 > 2.5; }},
        {"x2 <> 10",          [](double, double x2, double) { return x2 != 10.0; }},
        {"x1 + x3 < 5",       [](double x1, double, double x3) { return x1 + x3 < 5.0; }},
        {"x1 - 2*x3 = 1",     [](double x1, double, double x3) { return x1 - 2.0*x3 == 1.0; }},
        {"IF x1 > 6 THEN x2 = 10 ELSE x1 + x3 <= 4",
                              [](double x1, double x2, double x3) { return x1 > 6.0 ? x2 == 10.0 : x1 + x3 <= 4.0; }}};

    for (const LogicFormulation formulation : FORMULATIONS)
        for (const auto& [formula, truth] : formulas)
        {
            SCOPED_TRACE(formulation_name(formulation) + ": " + formula);

            const CompiledExpression expression = logic.compile(formula, formulation, discrete);

            for (int x1 = 0; x1 <= 10; x1++)
                for (const float x2 : listed)
                    for (int x3 = 0; x3 <= 10; x3 += 2)
                    {
                        const double value = evaluate(expression, point(x1, x2, x3));

                        EXPECT_NE(value, 0.0) << x1 << " " << x2 << " " << x3;
                        EXPECT_EQ(value < 0.0, truth(x1, x2, x3)) << x1 << " " << x2 << " " << x3;
                    }
        }

    // Between whole numbers x1 < 3 changes sign halfway, at 2.5, and x2 <= 3 halfway between 2.5 and 4.
    const CompiledExpression below_three = logic.compile("x1 < 3", LogicFormulation::Classical, discrete);
    EXPECT_LT(evaluate(below_three, point(2.4, 1.0, 0.0)), 0.0);
    EXPECT_GT(evaluate(below_three, point(2.6, 1.0, 0.0)), 0.0);

    const CompiledExpression listed_three = logic.compile("x2 <= 3", LogicFormulation::Classical, discrete);
    EXPECT_LT(evaluate(listed_three, point(0.0, 3.2, 0.0)), 0.0);
    EXPECT_GT(evaluate(listed_three, point(0.0, 3.3, 0.0)), 0.0);
}


TEST(LogicConstraint, ComparesCategoricalAndBinaryInputsByName)
{
    CategoricalApproximation setup({"x1", "treated"}, "material", {"steel", "copper", "brass"});

    vector<Variable> variables = setup.network->get_input_variables();
    variables[1].type = VariableType::Binary;
    variables[1].set_categories({"no", "yes"});
    setup.network->set_input_variables(variables);

    const pair<VectorR, VectorR> domain{VectorR::Zero(5), VectorR::Constant(5, 10.0f)};
    const vector<pair<Index, vector<float>>> discrete = {{1, {0.0f, 1.0f}}};

    const auto compile = [&](const string& formula)
        { return compile_logic(formula, setup.network.get(), domain, discrete); };

    const auto at = [](const float x1, const float treated, const Index category)
    {
        Eigen::VectorXd input = Eigen::VectorXd::Zero(5);
        input << x1, treated, 0.0, 0.0, 0.0;
        input(2 + category) = 1.0;
        return input;
    };

    const CompiledExpression rule = compile("IF material = \"steel\" THEN x1 <= 4 ELSE treated = \"yes\"");
    const CompiledExpression excel = compile("=IF(material=\"steel\";x1<=4;treated=\"yes\")");
    const CompiledExpression other = compile("\"copper\" <> material AND `treated` <> \"yes\"");

    for (const Index category : {0, 1, 2})
        for (const float x1 : {2.0f, 6.0f})
            for (const float treated : {0.0f, 1.0f})
            {
                const Eigen::VectorXd input = at(x1, treated, category);
                const Eigen::VectorXd output = Eigen::VectorXd::Zero(1);
                const bool expected = category == 0 ? x1 <= 4.0f : treated == 1.0f;

                EXPECT_EQ(rule.evaluate_double(input, output) < 0.0, expected) << category << " " << x1 << " " << treated;
                EXPECT_EQ(excel.evaluate_double(input, output) < 0.0, expected) << category << " " << x1 << " " << treated;
                EXPECT_EQ(other.evaluate_double(input, output) < 0.0, category != 1 && treated == 0.0f);
            }

    for (const string formula : {"material = \"iron\"", "material < \"steel\"", "material = 1", "y1 = \"steel\"",
                                 "x1 = \"steel\"", "material = \"steel"})
        EXPECT_THROW(compile(formula), runtime_error) << formula;

    try
    {
        compile("material = \"iron\"");
    }
    catch (const runtime_error& error)
    {
        EXPECT_NE(string(error.what()).find("steel, copper, brass"), string::npos) << error.what();
    }
}


TEST(LogicConstraint, CompilesAlikeWhicheverOrderDiscreteConstraintsArrive)
{
    MinimalApproximation setup({"x1", "x2"}, {"y1"});

    LogicProbe logic_first(setup.network.get());
    logic_first.add_constraint("x1 < 3 OR x2 > 7", Condition::Logic);
    logic_first.add_constraint("x1", Condition::Integer);

    LogicProbe integer_first(setup.network.get());
    integer_first.add_constraint("x1", Condition::Integer);
    integer_first.add_constraint("x1 < 3 OR x2 > 7", Condition::Logic);

    ASSERT_EQ(logic_first.constraints.size(), 2);
    ASSERT_EQ(integer_first.constraints.size(), 2);
    EXPECT_EQ(logic_first.constraints[0].equation.program.operations,
              integer_first.constraints[1].equation.program.operations);

    const vector<ExpressionOp> classical = logic_first.constraints[0].equation.program.operations;
    logic_first.set_logic_formulation(LogicFormulation::Quadratic);
    EXPECT_NE(logic_first.constraints[0].equation.program.operations, classical);

    LogicProbe never(setup.network.get());
    never.add_constraint("x2 = 2.5", Condition::Logic);
    EXPECT_THROW(never.add_constraint("x2", Condition::Integer), runtime_error);
    EXPECT_EQ(never.constraints.size(), 1);

    never.add_constraint("1 < 2", Condition::Logic);
    EXPECT_EQ(never.constraints.size(), 1);
}


TEST_P(LogicDriver, HoldsOnCategoricalBinaryAndIntegerInputs)
{
    for (const LogicFormulation formulation : FORMULATIONS)
    {
        SCOPED_TRACE(formulation_name(formulation));
        set_seed(1234);

        CategoricalApproximation setup({"x1", "treated", "count"}, "material", {"steel", "copper", "brass"});

        vector<Variable> variables = setup.network->get_input_variables();
        variables[1].type = VariableType::Binary;
        variables[1].set_categories({"no", "yes"});
        setup.network->set_input_variables(variables);

        const unique_ptr<ResponseOptimization> optimization = make_driver(GetParam(), setup.network.get());

        optimization->set_logic_formulation(formulation);
        optimization->add_objective("x1", Sense::Maximize);
        optimization->add_constraint("treated", Condition::AllowedSet, {0.0f, 1.0f});
        optimization->add_constraint("count", Condition::Integer);
        optimization->add_constraint("IF material = \"steel\" THEN x1 <= 4 ELSE (treated = \"yes\" AND x1 < 7)",
                                     Condition::Logic);
        optimization->add_constraint("count = 1 OR count >= 8", Condition::Logic);

        const MatrixR results = optimization->perform_response_optimization();

        ASSERT_GT(results.rows(), 0);

        for (Index i = 0; i < results.rows(); i++)
        {
            const Index category = read_category(results, i, 3, 3);
            const float x1 = results(i, 0);
            const float treated = results(i, 1);
            const float count = results(i, 2);

            ASSERT_GE(category, 0) << "row " << i;
            EXPECT_TRUE(treated == 0.0f || treated == 1.0f) << "row " << i << " treated " << treated;
            EXPECT_EQ(count, round(count)) << "row " << i;
            EXPECT_TRUE(count == 1.0f || count >= 8.0f) << "row " << i << " count " << count;
            EXPECT_TRUE(category == 0 ? x1 <= 4.0f : treated == 1.0f && x1 < 7.0f)
                << "row " << i << " category " << category << " x1 " << x1 << " treated " << treated;
        }

        EXPECT_TRUE(optimization->calculate_feasibility(results.leftCols(6), results.rightCols(1)).all());
    }
}


TEST_P(LogicDriver, HoldsOnNetworkOutputs)
{
    for (const LogicFormulation formulation : FORMULATIONS)
    {
        SCOPED_TRACE(formulation_name(formulation));
        set_seed(1234);

        MinimalApproximation setup({"x1", "x2"}, {"y1"}, 0.0f, 10.0f);

        const auto [median, span] = sample_response(*setup.network, 2, 0.0f, 10.0f);

        const unique_ptr<ResponseOptimization> optimization = make_driver(GetParam(), setup.network.get());

        optimization->set_logic_formulation(formulation);
        optimization->add_objective("x1", Sense::Minimize);
        optimization->add_constraint("y1 >= " + with_digits(median) + " AND (x2 >= 2 OR y1 > " + with_digits(median + 0.25f*span) + ")",
                                     Condition::Logic);

        const MatrixR results = optimization->perform_response_optimization();

        ASSERT_GT(results.rows(), 0);

        for (Index i = 0; i < results.rows(); i++)
        {
            const float y1 = results(i, 2);
            EXPECT_GE(y1, median - 1e-5f*span) << "row " << i;
            EXPECT_TRUE(results(i, 1) >= 2.0f || y1 > median + 0.25f*span - 1e-5f*span) << "row " << i;
        }

        EXPECT_TRUE(optimization->calculate_feasibility(results.leftCols(2), results.rightCols(1)).all());
    }
}


INSTANTIATE_TEST_SUITE_P(Drivers, LogicDriver, testing::Values(Driver::Contraction, Driver::Genetic),
                         [](const testing::TestParamInfo<Driver>& info)
                         { return info.param == Driver::Genetic ? "Genetic" : "Contraction"; });


// Repairs the same random starts with both formulations and every solver, checks that each repaired point
// meets its formula, and prints success rate, outer rounds, constraint evaluations, Jacobians, network
// passes and time per start.
TEST(LogicRepair, ComparesFormulationsFromIdenticalStarts)
{
    set_seed(1234);

    MinimalApproximation setup({"x1", "x2", "x3"}, {"y1"});
    Network* network = setup.network.get();

    const pair<VectorR, VectorR> domain{VectorR::Zero(3), VectorR::Constant(3, 10.0f)};

    MatrixR samples(512, 3);
    set_random_uniform(samples, 0.0f, 10.0f);
    MatrixR responses = network->calculate_outputs(samples);
    vector<float> sorted(responses.data(), responses.data() + responses.size());
    ranges::sort(sorted);
    const float low = sorted[sorted.size()/4];
    const float high = sorted[3*sorted.size()/4];

    // The formulas are checked in double, as calculate_feasibility and the repair check constraints: a sum of
    // floats can round onto a threshold that the exact sum misses.
    using Point = Eigen::VectorXd;

    struct Problem
    {
        string name;
        vector<string> formulas;
        vector<pair<Index, vector<float>>> discrete;
        function<bool(const Point&, const Point&)> holds;
    };

    const vector<Problem> problems = {
        {"disjoint boxes", {"(x1 >= 7 AND x2 <= 3) OR (x1 <= 2 AND x2 >= 8)"}, {},
         [](const Point& x, const Point&) { return (x(0) >= 7 && x(1) <= 3) || (x(0) <= 2 && x(1) >= 8); }},
        {"if-then-else", {"IF x1 > 5 THEN x2 + x3 <= 6 ELSE x2 - x3 >= 2"}, {},
         [](const Point& x, const Point&) { return x(0) > 5 ? x(1) + x(2) <= 6 : x(1) - x(2) >= 2; }},
        {"exclusive", {"x1 + x2 >= 12 XOR x3 <= 2"}, {},
         [](const Point& x, const Point&) { return (x(0) + x(1) >= 12) != (x(2) <= 2); }},
        {"network output", {"(y1 >= " + with_digits(high) + " AND x1 <= 4) OR (y1 <= " + with_digits(low) + " AND x2 >= 6)"}, {},
         [&](const Point& x, const Point& y) { return (y(0) >= high && x(0) <= 4) || (y(0) <= low && x(1) >= 6); }},
        {"integer", {"x1 = 2 OR x1 >= 8", "IF x1 >= 8 THEN x2 < 3"}, {{0, {}}},
         [](const Point& x, const Point&)
         { return x(0) == round(x(0)) && (x(0) == 2 || x(0) >= 8) && (x(0) < 8 || x(1) < 3); }},
        // The same rules as one formula, whose R-function weighs both where two constraints are repaired apart.
        {"integer joined", {"(x1 = 2 OR x1 >= 8) AND (IF x1 >= 8 THEN x2 < 3)"}, {{0, {}}},
         [](const Point& x, const Point&)
         { return x(0) == round(x(0)) && (x(0) == 2 || x(0) >= 8) && (x(0) < 8 || x(1) < 3); }}};

    constexpr Index starts_number = 200;
    MatrixR starts(starts_number, 3);
    set_random_uniform(starts, 0.0f, 10.0f);

    const Repair::Solver solvers[] = {Repair::Solver::LevenbergMarquardt, Repair::Solver::GaussNewton,
                                      Repair::Solver::Broyden};

    const auto solver_name = [](const Repair::Solver solver)
    {
        return solver == Repair::Solver::GaussNewton ? "Gauss-Newton"
             : solver == Repair::Solver::Broyden ? "Broyden" : "Levenberg-Marquardt";
    };

    const bool profiling_enabled = profiler::is_enabled();
    profiler::set_enabled(true);

    ostringstream table;
    table << fixed << setprecision(2)
          << "\nLogic repair from " << starts_number << " identical starts per problem\n"
          << left << setw(16) << "problem" << setw(11) << "R-function" << setw(21) << "solver"
          << right << setw(9) << "solved %" << setw(8) << "rounds" << setw(8) << "evals" << setw(8) << "jacob."
          << setw(8) << "passes" << setw(10) << "us/start" << "\n";

    for (const Problem& problem : problems)
        for (const LogicFormulation formulation : FORMULATIONS)
        {
            vector<Constraint> constraints;

            for (const auto& [column, values] : problem.discrete)
                constraints.push_back({compile_expression("x" + to_string(column + 1), network), Condition::Integer, {}});

            for (const string& formula : problem.formulas)
                constraints.push_back({compile_logic(formula, network, domain, problem.discrete, formulation),
                                       Condition::Logic, {}});

            for (const Repair::Solver solver : solvers)
            {
                SCOPED_TRACE(problem.name + ", " + formulation_name(formulation) + ", " + solver_name(solver));

                Repair repair(network, constraints, domain);
                repair.set_solver(solver);

                const auto count = [](const string& key) { return profiler::stats().call_count(key); };
                const long rounds = count("repair:round");
                const long evaluations = count("repair:evaluate");
                const long jacobians = count("repair:jacobian");
                const long passes = count("fp:set");

                Index solved = 0;
                const auto start_time = chrono::steady_clock::now();

                for (Index i = 0; i < starts_number; i++)
                {
                    const auto [input, output] = repair.solve(starts.row(i).transpose());

                    if (input.size() == 0) continue;

                    solved++;
                    EXPECT_TRUE(problem.holds(input.cast<double>(), output.cast<double>()))
                        << "start " << i << ": " << input.transpose();
                }

                const double microseconds =
                    chrono::duration<double, micro>(chrono::steady_clock::now() - start_time).count();

                const double per_start = 1.0/double(starts_number);

                table << left << setw(16) << problem.name << setw(11) << formulation_name(formulation)
                      << setw(21) << solver_name(solver) << right
                      << setw(9) << 100.0*double(solved)*per_start;

                if (count("repair:round") > rounds)
                    table << setw(8) << double(count("repair:round") - rounds)*per_start
                          << setw(8) << double(count("repair:evaluate") - evaluations)*per_start
                          << setw(8) << double(count("repair:jacobian") - jacobians)*per_start;
                else
                    table << setw(8) << "-" << setw(8) << "-" << setw(8) << "-";

                table << setw(8) << double(count("fp:set") - passes)*per_start
                      << setw(10) << microseconds*per_start << "\n";

                EXPECT_GT(solved, 0);
            }
        }

    profiler::set_enabled(profiling_enabled);

    cout << table.str() << flush;
}
