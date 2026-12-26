// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/network/model_expression.h"
#include "opennn/network/network.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/core/device_backend.h"

#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#endif

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

using namespace opennn;

namespace
{

string read_whole_file(const filesystem::path& path)
{
    ifstream file(path);
    stringstream stream;
    stream << file.rdbuf();
    return stream.str();
}

bool contains_token(const string& text, const string& token)
{
    return text.find(token) != string::npos;
}

filesystem::path unique_model_expression_path(const string& file_name)
{
    const auto timestamp = chrono::high_resolution_clock::now()
        .time_since_epoch().count();
    const unsigned random_suffix = random_device{}();
    return filesystem::temp_directory_path()
        / (to_string(timestamp) + "_" + to_string(random_suffix) + "_" + file_name);
}

}

class ModelExpressionTest : public ::testing::Test
{
protected:

    unique_ptr<ApproximationNetwork> network;

    const vector<string> input_names = { "alpha", "beta" };
    const vector<string> output_names = { "gamma" };

    void SetUp() override
    {
        network = make_unique<ApproximationNetwork>(Shape{ 2 }, Shape{ 3 }, Shape{ 1 });
        network->set_input_variables(vector<Variable>(network->get_inputs_number()));
        network->set_output_variables(vector<Variable>(network->get_outputs_number()));
        network->set_input_names(input_names);
        network->set_output_names(output_names);
    }
};

TEST_F(ModelExpressionTest, BuildExpressionNotEmpty)
{
    const ModelExpression model_expression(network.get());

    const string expression = model_expression.build_expression();

    EXPECT_FALSE(expression.empty());
}

TEST_F(ModelExpressionTest, JavaScriptCategoricalInputUsesOneHotDropdownAndEscapesLabels)
{
    network->set_input_variables({Variable("kind <&>\"", "Input",
        VariableType::Categorical, "None", {"first <choice>", "second & choice"})});
    network->set_output_names({"result <&>"});
    const auto path = unique_model_expression_path("categorical.html");
    ModelExpression(network.get()).save(path, ModelExpression::ProgrammingLanguage::JavaScript);
    const string html = read_whole_file(path);
    EXPECT_TRUE(contains_token(html, "kind &lt;&amp;&gt;&quot;"));
    EXPECT_TRUE(contains_token(html, "first &lt;choice&gt;"));
    EXPECT_TRUE(contains_token(html, "second &amp; choice"));
    EXPECT_TRUE(contains_token(html, "result &lt;&amp;&gt;"));
    EXPECT_TRUE(contains_token(html, "this.selectedIndex===0?1:0"));
    EXPECT_TRUE(contains_token(html, "this.selectedIndex===1?1:0"));
    EXPECT_FALSE(contains_token(html, "<input type=\"range\""));
    EXPECT_TRUE(contains_token(html, "type=\"hidden\""));
    filesystem::remove(path);
}

TEST_F(ModelExpressionTest, BuildExpressionContainsVariableNames)
{
    const ModelExpression model_expression(network.get());

    const string expression = model_expression.build_expression();

    EXPECT_TRUE(contains_token(expression, "alpha"));
    EXPECT_TRUE(contains_token(expression, "beta"));
    EXPECT_TRUE(contains_token(expression, "gamma"));
}

TEST_F(ModelExpressionTest, BuildExpressionContainsScalingAndActivations)
{
    const ModelExpression model_expression(network.get());

    const string expression = model_expression.build_expression();

    EXPECT_TRUE(contains_token(expression, " = alpha;"));
    EXPECT_TRUE(contains_token(expression, " = beta;"));
    EXPECT_TRUE(contains_token(expression, "Tanh"));
    EXPECT_TRUE(contains_token(expression, "Identity"));
}

TEST_F(ModelExpressionTest, InternalBindingsAreIndependentOfLayerLabels)
{
    const string before = ModelExpression(network.get()).build_expression();
    for (const auto& layer : network->get_layers())
        layer->set_label("same label with spaces");
    EXPECT_EQ(ModelExpression(network.get()).build_expression(), before);
}

TEST_F(ModelExpressionTest, BuildExpressionHasOneLinePerNonInputNeuron)
{
    const ModelExpression model_expression(network.get());

    const string expression = model_expression.build_expression();

    const Index assignments = ranges::count(expression, '=');

    EXPECT_GT(assignments, 0);
}

TEST_F(ModelExpressionTest, SaveCExpression)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test.c";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::C);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_FALSE(source.empty());
    EXPECT_TRUE(contains_token(source, "calculate_outputs"));
    EXPECT_TRUE(contains_token(source, "int main"));
    EXPECT_TRUE(contains_token(source, "float Identity"));
    EXPECT_TRUE(contains_token(source, "gamma"));

    filesystem::remove(path);
}

TEST_F(ModelExpressionTest, SaveCEmbeddedExpression)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test_embedded.c";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::CEmbedded);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_FALSE(source.empty());
    EXPECT_TRUE(contains_token(source, "static const float"));
    EXPECT_TRUE(contains_token(source, "NN_FLASH"));
    EXPECT_TRUE(contains_token(source, "nn_dense_forward"));
    EXPECT_TRUE(contains_token(source, "nn_affine_forward"));
    EXPECT_TRUE(contains_token(source, "float* calculate_outputs"));
    EXPECT_TRUE(contains_token(source, "int main"));
    EXPECT_TRUE(contains_token(source, "OPENNN_EXPORT_NO_MAIN"));

    filesystem::remove(path);
}

TEST(ModelExpressionForecastingTest, SaveCEmbeddedLstm)
{
    ForecastingNetwork network(Shape{4, 2}, Shape{3}, Shape{1}, ForecastingNetwork::Cell::LSTM);

    const ModelExpression model_expression(&network);

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test_lstm.c";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::CEmbedded);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_TRUE(contains_token(source, "nn_lstm_forward"));
    EXPECT_TRUE(contains_token(source, "nn_affine_forward"));
    EXPECT_TRUE(contains_token(source, "static const float"));
    EXPECT_TRUE(contains_token(source, "#define NN_INPUTS_NUMBER 8"));
    EXPECT_TRUE(contains_token(source, "float* calculate_outputs"));

    filesystem::remove(path);
}

TEST(ModelExpressionForecastingTest, SaveCEmbeddedRecurrent)
{
    ForecastingNetwork network(Shape{4, 2}, Shape{3}, Shape{1});

    const ModelExpression model_expression(&network);

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test_rnn.c";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::CEmbedded);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_TRUE(contains_token(source, "nn_recurrent_forward"));
    EXPECT_TRUE(contains_token(source, "#define NN_INPUTS_NUMBER 8"));

    filesystem::remove(path);
}

TEST(ModelExpressionForecastingTest, ExpressionCoversAllTimeSteps)
{
    ForecastingNetwork network(Shape{4, 2}, Shape{3}, Shape{1}, ForecastingNetwork::Cell::LSTM);

    const ModelExpression model_expression(&network);

    const string expression = model_expression.build_expression();

    EXPECT_TRUE(contains_token(expression, "input_0_t0"));
    EXPECT_TRUE(contains_token(expression, "input_1_t3"));
}

TEST_F(ModelExpressionTest, SavePythonExpression)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test.py";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::Python);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_FALSE(source.empty());
    EXPECT_TRUE(contains_token(source, "import numpy as np"));
    EXPECT_FALSE(contains_token(source, "pandas"));
    EXPECT_TRUE(contains_token(source, "class Network"));
    EXPECT_TRUE(contains_token(source, "def calculate_outputs"));
    EXPECT_TRUE(contains_token(source, "def calculate_batch_output"));
    EXPECT_TRUE(contains_token(source, "output = self.calculate_outputs(inputs)"));
    EXPECT_FALSE(contains_token(source, "perceptron_layer"));
    EXPECT_FALSE(contains_token(source, "probabilistic_layer"));
    EXPECT_TRUE(contains_token(source, "def main"));

    filesystem::remove(path);
}

TEST_F(ModelExpressionTest, SaveJavaScriptExpression)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test.html";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::JavaScript);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_FALSE(source.empty());
    EXPECT_TRUE(contains_token(source, "function network"));
    EXPECT_TRUE(contains_token(source, "function calculate_outputs"));
    EXPECT_TRUE(contains_token(source, "<script>"));

    filesystem::remove(path);
}

TEST_F(ModelExpressionTest, SavePhpExpression)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test.php";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::PHP);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_FALSE(source.empty());
    EXPECT_TRUE(contains_token(source, "<?php"));
    EXPECT_TRUE(contains_token(source, "session_start"));
    EXPECT_TRUE(contains_token(source, "json_encode"));
    EXPECT_TRUE(contains_token(source, "function OpenNNTanh"));
    EXPECT_TRUE(contains_token(source, "OpenNNTanh("));
    EXPECT_FALSE(contains_token(source, "function Tanh("));

    filesystem::remove(path);
}

TEST_F(ModelExpressionTest, SaveCSharpExpression)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_model_expression_test.cs";

    model_expression.save(path, ModelExpression::ProgrammingLanguage::CSharp);

    ASSERT_TRUE(filesystem::exists(path));

    const string source = read_whole_file(path);

    EXPECT_FALSE(source.empty());
    EXPECT_TRUE(contains_token(source, "using System;"));
    EXPECT_TRUE(contains_token(source, "public static class Network"));
    EXPECT_TRUE(contains_token(source, "public static double[] CalculateOutputs(double[] inputs)"));
    EXPECT_TRUE(contains_token(source, "public static double Identity"));
    EXPECT_TRUE(contains_token(source, "public static void Main()"));
    EXPECT_TRUE(contains_token(source, "#if !OPENNN_EXPORT_NO_MAIN"));
    EXPECT_TRUE(contains_token(source, "double alpha = inputs[0];"));
    EXPECT_TRUE(contains_token(source, "gamma"));
    EXPECT_FALSE(contains_token(source, "float "));

    filesystem::remove(path);
}

TEST_F(ModelExpressionTest, SaveThrowsOnUnwritablePath)
{
    const ModelExpression model_expression(network.get());

    const filesystem::path path = "/this_directory_should_not_exist_12345/model.c";

    EXPECT_ANY_THROW(model_expression.save(path, ModelExpression::ProgrammingLanguage::C));
}

class ModelExpressionSoftmaxTest : public ::testing::Test
{
protected:

    unique_ptr<ClassificationNetwork> network;

    const vector<string> input_names = { "alpha", "beta" };
    const vector<string> output_names = { "setosa", "versicolor", "virginica" };

    void SetUp() override
    {
        network = make_unique<ClassificationNetwork>(Shape{ 2 }, Shape{ 3 }, Shape{ 3 });
        network->set_input_variables(vector<Variable>(network->get_inputs_number()));
        network->set_output_variables(vector<Variable>(network->get_outputs_number()));
        network->set_input_names(input_names);
        network->set_output_names(output_names);
    }

    string save_and_read(ModelExpression::ProgrammingLanguage language, const string& file_name) const
    {
        const ModelExpression model_expression(network.get());

        const filesystem::path path = filesystem::temp_directory_path() / file_name;

        model_expression.save(path, language);

        const string source = read_whole_file(path);
        filesystem::remove(path);
        return source;
    }
};

TEST_F(ModelExpressionSoftmaxTest, BuildExpressionContainsSoftmax)
{
    const ModelExpression model_expression(network.get());

    EXPECT_TRUE(contains_token(model_expression.build_expression(), "Softmax"));
}

TEST_F(ModelExpressionSoftmaxTest, SaveCExpressionContainsSoftmaxBlock)
{
    const string source =
        save_and_read(ModelExpression::ProgrammingLanguage::C, "opennn_model_expression_softmax_test.c");

    EXPECT_TRUE(contains_token(source, "// Softmax (numerically stable)"));
    EXPECT_TRUE(contains_token(source, "float max_out = out[0];"));
    EXPECT_TRUE(contains_token(source, "for(int i = 1; i < 3; ++i) if(out[i] > max_out) max_out = out[i];"));
    EXPECT_TRUE(contains_token(source, "float sum = 0.0f;"));
    EXPECT_TRUE(contains_token(source, "out[i] = expf(out[i] - max_out); sum += out[i];"));
    EXPECT_TRUE(contains_token(source, "for(int i = 0; i < 3; ++i) out[i] /= sum;"));
}

TEST_F(ModelExpressionSoftmaxTest, SaveCEmbeddedExpressionContainsSoftmaxBlock)
{
    const string source =
        save_and_read(ModelExpression::ProgrammingLanguage::CEmbedded, "opennn_model_expression_softmax_test_embedded.c");

    EXPECT_TRUE(contains_token(source, "nn_softmax_inplace"));
    EXPECT_TRUE(contains_token(source, "float max_value = values[0];"));
    EXPECT_TRUE(contains_token(source, "values[i] = expf(values[i] - max_value); sum += values[i];"));
    EXPECT_TRUE(contains_token(source, "for (int i = 0; i < n; ++i) values[i] /= sum;"));
}

TEST_F(ModelExpressionSoftmaxTest, SaveJavaScriptExpressionContainsSoftmaxBlock)
{
    const string source =
        save_and_read(ModelExpression::ProgrammingLanguage::JavaScript, "opennn_model_expression_softmax_test.html");

    EXPECT_TRUE(contains_token(source, "// Softmax (numerically stable)"));
    EXPECT_TRUE(contains_token(source, "var max_out = out[0];"));
    EXPECT_TRUE(contains_token(source, "for(var i = 1; i < out.length; ++i) if(out[i] > max_out) max_out = out[i];"));
    EXPECT_TRUE(contains_token(source, "var sum = 0;"));
    EXPECT_TRUE(contains_token(source, "out[i] = Math.exp(out[i] - max_out); sum += out[i];"));
    EXPECT_TRUE(contains_token(source, "for(var i = 0; i < out.length; ++i) out[i] /= sum;"));
}

TEST_F(ModelExpressionSoftmaxTest, SavePythonExpressionContainsSoftmaxBlock)
{
    const string source =
        save_and_read(ModelExpression::ProgrammingLanguage::Python, "opennn_model_expression_softmax_test.py");

    EXPECT_TRUE(contains_token(source, "# Softmax (numerically stable)"));
    EXPECT_TRUE(contains_token(source, "max_out = np.max(outputs)"));
    EXPECT_TRUE(contains_token(source, "outputs = [np.exp(x - max_out) for x in outputs]"));
    EXPECT_TRUE(contains_token(source, "sum_val = np.sum(outputs)"));
    EXPECT_TRUE(contains_token(source, "outputs = [x / sum_val for x in outputs]"));
}

TEST_F(ModelExpressionSoftmaxTest, SavePhpExpressionContainsSoftmaxBlock)
{
    const string source =
        save_and_read(ModelExpression::ProgrammingLanguage::PHP, "opennn_model_expression_softmax_test.php");

    EXPECT_TRUE(contains_token(source, "// Softmax (numerically stable)"));
    EXPECT_TRUE(contains_token(source, "$max_out = max($setosa, $versicolor, $virginica);"));
    EXPECT_TRUE(contains_token(source, "$setosa = exp($setosa - $max_out);"));
    EXPECT_TRUE(contains_token(source, "$sum += $virginica;"));
    EXPECT_TRUE(contains_token(source, "$versicolor /= $sum;"));
}

TEST_F(ModelExpressionSoftmaxTest, SaveCSharpExpressionContainsSoftmaxBlock)
{
    const string source =
        save_and_read(ModelExpression::ProgrammingLanguage::CSharp, "opennn_model_expression_softmax_test.cs");

    EXPECT_TRUE(contains_token(source, "// Softmax (numerically stable)"));
    EXPECT_TRUE(contains_token(source, "private static void ApplySoftmax(double[] values)"));
    EXPECT_TRUE(contains_token(source, "double max_out = values[0];"));
    EXPECT_TRUE(contains_token(source, "for(int i = 1; i < values.Length; ++i) if(values[i] > max_out) max_out = values[i];"));
    EXPECT_TRUE(contains_token(source, "values[i] = Math.Exp(values[i] - max_out); sum += values[i];"));
    EXPECT_TRUE(contains_token(source, "ApplySoftmax(outputs);"));
}

TEST(ModelExpressionActivationTest, ExportsEveryActivationToEveryLanguage)
{
    struct ActivationCase
    {
        const char* name;
        const char* embedded_constant;
    };

    const std::array<ActivationCase, 9> activations = {{
        {"Identity", "NN_IDENTITY"},
        {"Sigmoid", "NN_SIGMOID"},
        {"Tanh", "NN_TANH"},
        {"ReLU", "NN_RELU"},
        {"Softmax", nullptr},
        {"LeakyReLU", "NN_LEAKY_RELU"},
        {"GELU", "NN_GELU"},
        {"GELUTanh", "NN_GELU_TANH"},
        {"SiLU", "NN_SILU"}
    }};

    struct LanguageCase
    {
        ModelExpression::ProgrammingLanguage language;
        const char* suffix;
        const char* definition_prefix;
    };

    using enum ModelExpression::ProgrammingLanguage;
    const std::array<LanguageCase, 5> languages = {{
        {C, "c", "float "},
        {Python, "py", "def "},
        {JavaScript, "html", "function "},
        {PHP, "php", "function "},
        {CSharp, "cs", "public static double "}
    }};

    for (const ActivationCase& activation : activations)
    {
        SCOPED_TRACE(activation.name);

        Network network;
        network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, activation.name));
        network.compile();
        network.set_input_variables(vector<Variable>(2));
        network.set_output_variables(vector<Variable>(2));
        network.set_input_names({"input_0", "input_1"});
        network.set_output_names({"output_0", "output_1"});

        const ModelExpression model_expression(&network);
        EXPECT_TRUE(contains_token(model_expression.build_expression(),
                                   string(activation.name) + "("));

        for (const LanguageCase& language : languages)
        {
            SCOPED_TRACE(language.suffix);

            const filesystem::path path = unique_model_expression_path(
                string("activation_") + activation.name + "." + language.suffix);
            model_expression.save(path, language.language);
            const string source = read_whole_file(path);
            filesystem::remove(path);

            const string exported_activation_name =
                language.language == PHP && string(activation.name) == "Tanh"
                    ? "OpenNNTanh"
                    : activation.name;

            EXPECT_TRUE(contains_token(source,
                string(language.definition_prefix) + exported_activation_name));
        }

        const filesystem::path embedded_path = unique_model_expression_path(
            string("embedded_") + activation.name + ".c");
        model_expression.save(embedded_path, CEmbedded);
        const string embedded_source = read_whole_file(embedded_path);
        filesystem::remove(embedded_path);

        if (activation.embedded_constant)
            EXPECT_TRUE(contains_token(embedded_source,
                string(", ") + activation.embedded_constant + ", "));
        else
            EXPECT_TRUE(contains_token(embedded_source, "nn_softmax_inplace"));
    }
}

// Every exporter writes each layer as a function of the one before it. A layer
// that reads an earlier one, or a gated Dense, cannot be written that way, so
// every language must refuse the network instead of emitting a different model.
TEST(ModelExpressionTopologyTest, EveryLanguageRejectsWhatItCannotWrite)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network skipping;
    skipping.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Tanh"));
    skipping.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Tanh"));
    skipping.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Identity"), {0});
    skipping.compile();

    Network gated;
    auto gated_dense = make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Identity");
    gated_dense->set_gated(true);
    gated.add_layer(std::move(gated_dense));
    gated.compile();

    using enum ModelExpression::ProgrammingLanguage;
    for (const Network* network : {&skipping, &gated})
        for (const ModelExpression::ProgrammingLanguage language : {C, CEmbedded, Python, JavaScript, PHP, CSharp})
        {
            SCOPED_TRACE(string(network == &skipping ? "skipping " : "gated ") + to_string(int(language)));
            const filesystem::path path = unique_model_expression_path("rejected_model.txt");
            EXPECT_THROW(ModelExpression(network).save(path, language), runtime_error);
            EXPECT_FALSE(filesystem::exists(path));
        }
}

#if defined(OPENNN_HAS_CUDA) && !defined(OPENNN_NO_VISION)
// A CUDA forward pass leaves the batch-normalization statistics on the device
// next to the parameters. The export folds both into the convolution weights,
// so it must bring both to the host, and give the CPU network's expression.
TEST(ModelExpressionCudaTest, BatchNormalizedConvolutionExportsAfterCudaInference)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const ScopeExit restore_configuration([]
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
    });

    const auto build = [](Device device)
    {
        Configuration::instance().set(device, Type::FP32);
        auto network = make_unique<Network>();
        network->add_layer(make_unique<Convolutional>(Shape{4, 4, 1}, Shape{3, 3, 1, 2}, "ReLU",
                                                      Shape{1, 1}, "Same", BatchNormalization::Yes));
        network->add_layer(make_unique<Flatten>(network->get_output_shape()));
        network->add_layer(make_unique<opennn::Dense>(network->get_output_shape(), Shape{1}, "Identity"));
        network->compile();
        network->set_parameters(VectorR::LinSpaced(network->get_parameters_buffer_size(), -0.5f, 0.6f));
        network->set_states(VectorR::LinSpaced(network->get_states_buffer_size(), 0.25f, 1.5f));
        return network;
    };

    const auto reference = build(Device::CPU);
    ASSERT_GT(reference->get_states_buffer_size(), 0);
    const string expected = ModelExpression(reference.get()).build_expression();

    const auto network = build(Device::CUDA);
    Tensor4 images(2, 4, 4, 1);
    for (Index i = 0; i < images.size(); ++i) images.data()[i] = float(i % 7) * 0.25f - 0.5f;
    const MatrixR outputs = network->calculate_outputs(images);

    string exported;
    ASSERT_NO_THROW(exported = ModelExpression(network.get()).build_expression());
    EXPECT_EQ(exported, expected);
    EXPECT_TRUE(network->calculate_outputs(images).isApprox(outputs, 1e-4f))
        << "the export did not give the device its parameters and states back";
}
#endif

TEST_F(ModelExpressionTest, RejectsUnknownProgrammingLanguage)
{
    const ModelExpression model_expression(network.get());
    const filesystem::path path = unique_model_expression_path("unknown_language.txt");

    EXPECT_THROW(model_expression.save(
        path, static_cast<ModelExpression::ProgrammingLanguage>(999)), runtime_error);
    EXPECT_FALSE(filesystem::exists(path));
}
