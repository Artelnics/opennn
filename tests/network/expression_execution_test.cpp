// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The exported model is a second implementation of the network: every layer
// writes its own arithmetic as source text in write_expression, and nothing
// forces that text to agree with forward_propagate. The other expression tests
// check that the emitted source contains the right tokens, which cannot catch a
// formula that is merely wrong.
//
// This one runs it. The emitted Python is executed and its outputs compared
// against calculate_outputs on the same network and the same inputs.
//
// The comparison is deliberately loose: the emitter writes constants at stream
// precision, so the exported model carries about six significant digits. The
// target is a structurally wrong formula, not the last ulp.

#include "tests/common/pch.h"

#include "opennn/network/model_expression.h"
#include "opennn/network/network.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/core/statistics.h"
#include "opennn/core/configuration.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <random>
#include <sstream>

using namespace opennn;

namespace
{

// Quoted so a temporary directory containing spaces still works.
string quoted_path(const filesystem::path& path)
{
    return "\"" + path.string() + "\"";
}

bool python_is_available()
{
    static const bool available = []
    {
        const filesystem::path probe = filesystem::temp_directory_path() / "opennn_python_probe.txt";
        const string command = "python --version > " + quoted_path(probe) + " 2>&1";
        const bool ran = system(command.c_str()) == 0;
        error_code error;
        filesystem::remove(probe, error);
        return ran;
    }();

    return available;
}

void write_file(const filesystem::path& path, const string& text)
{
    ofstream file(path, ios::binary);
    file << text;
}

string read_file(const filesystem::path& path)
{
    ifstream file(path);
    stringstream stream;
    stream << file.rdbuf();
    return stream.str();
}

// Runs a command, returning whatever it printed. Failures come back tagged so
// the assertion that spots them can show the compiler or interpreter output
// rather than an empty string.
string run_capturing(const string& command, const filesystem::path& output_path,
                     const char* failure_tag)
{
    string line = command + " > " + quoted_path(output_path) + " 2>&1";
#ifdef _WIN32
    // cmd.exe strips the outer quotes of a command line that begins with one,
    // which breaks the redirect. Wrapping the whole line gives it a pair to eat.
    if (!line.empty() && line.front() == '"') line = "\"" + line + "\"";
#endif

    const string output = system(line.c_str()) == 0 ? string() : string(failure_tag) + ": ";

    return output + read_file(output_path);
}

// Feeds each row to the exported model and returns whatever it printed.
// The emitted module guards its own main with __name__, so importing it runs
// nothing; the driver drives it explicitly.
string run_exported_python_model(const filesystem::path& directory,
                          const ModelExpression& model_expression,
                          const MatrixR& inputs)
{
    // Exactly the call a user makes to export a model.
    model_expression.save(directory / "opennn_exported_model.py",
                          ModelExpression::ProgrammingLanguage::Python);

    ostringstream driver;
    driver << setprecision(9) << "import sys\n"
           << "sys.path.insert(0, " << "r'" << directory.string() << "'" << ")\n"
           << "from opennn_exported_model import Network\n"
           << "network = Network()\n"
           << "rows = [\n";

    for (Index row = 0; row < inputs.rows(); ++row)
    {
        driver << "    [";
        for (Index column = 0; column < inputs.cols(); ++column)
            driver << (column ? ", " : "") << inputs(row, column);
        driver << "],\n";
    }

    driver << "]\n"
           << "for row in rows:\n"
           << "    values = network.calculate_outputs(list(row))\n"
           << "    print(' '.join('%.9g' % float(v) for v in values))\n";

    const filesystem::path driver_path = directory / "opennn_exported_driver.py";
    const filesystem::path output_path = directory / "opennn_exported_output.txt";
    write_file(driver_path, driver.str());

    return run_capturing("python " + quoted_path(driver_path),
                         output_path, "PYTHON FAILED");
}

// clang and gcc both link the emitted C without any MSVC environment set up, so
// this does not depend on the toolchain that built the library being reachable.
string find_c_compiler()
{
    static const string compiler = []() -> string
    {
        for (const char* candidate : {"clang", "gcc", "cc"})
        {
            const filesystem::path probe =
                filesystem::temp_directory_path() / "opennn_c_compiler_probe.txt";
            const string command =
                string(candidate) + " --version > " + quoted_path(probe) + " 2>&1";

            const bool ran = system(command.c_str()) == 0;

            error_code error;
            filesystem::remove(probe, error);

            if (ran) return candidate;
        }

        return {};
    }();

    return compiler;
}

// Same idea as the Python path, but the emitted C has to be compiled first.
// OPENNN_EXPORT_NO_MAIN is the emitter's own switch for dropping its
// placeholder main, which exists so the code can be linked into something else.
string run_exported_c_model(const filesystem::path& directory,
                            const ModelExpression& model_expression,
                            const MatrixR& inputs,
                            Index outputs_number,
                            ModelExpression::ProgrammingLanguage language)
{
    const filesystem::path model_path = directory / "opennn_exported_model.c";
    model_expression.save(model_path, language);

    ostringstream driver;
    driver << setprecision(9);
    driver << "#include <stdio.h>\n\n"
           << "float* calculate_outputs(const float* inputs);\n\n"
           << "int main(void)\n{\n"
           << "\tstatic const float rows[" << inputs.rows()
           << "][" << inputs.cols() << "] = {\n";

    for (Index row = 0; row < inputs.rows(); ++row)
    {
        driver << "\t\t{";
        for (Index column = 0; column < inputs.cols(); ++column)
            driver << (column ? ", " : "") << inputs(row, column);
        driver << "},\n";
    }

    driver << "\t};\n\n"
           << "\tfor (int row = 0; row < " << inputs.rows() << "; ++row)\n\t{\n"
           << "\t\tconst float* outputs = calculate_outputs(rows[row]);\n"
           << "\t\tfor (int i = 0; i < " << outputs_number << "; ++i)\n"
           << "\t\t\tprintf(\"%s%.9g\", i ? \" \" : \"\", (double)outputs[i]);\n"
           << "\t\tprintf(\"\\n\");\n"
           << "\t}\n\n\treturn 0;\n}\n";

    const filesystem::path driver_path = directory / "opennn_exported_driver.c";
    write_file(driver_path, driver.str());

    const filesystem::path program_path = directory / "opennn_exported_model.exe";
    const filesystem::path build_log = directory / "opennn_exported_build.txt";

    string build = find_c_compiler() + " -DOPENNN_EXPORT_NO_MAIN "
                 + quoted_path(model_path) + " " + quoted_path(driver_path)
                 + " -o " + quoted_path(program_path);
#ifndef _WIN32
    build += " -lm";
#endif
    // A successful compile still prints warnings, so test the tag rather than
    // whether anything was written.
    const string build_output = run_capturing(build, build_log, "COMPILE FAILED");
    if (build_output.starts_with("COMPILE FAILED")) return build_output;

    const filesystem::path output_path = directory / "opennn_exported_output.txt";

    return run_capturing(quoted_path(program_path), output_path, "RUN FAILED");
}

// Any C# compiler that takes csc-style options: csc on PATH, Mono's mcs, or the
// csc that every Windows installation carries with the .NET Framework.
string find_csharp_compiler()
{
    static const string compiler = []() -> string
    {
        vector<string> candidates = {"csc", "mcs"};
#ifdef _WIN32
        if (const char* windows = getenv("WINDIR"))
            candidates.push_back(quoted_path(filesystem::path(windows)
                / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"));
#endif
        for (const string& candidate : candidates)
        {
            const filesystem::path probe =
                filesystem::temp_directory_path() / "opennn_csharp_compiler_probe.txt";
            const string output = run_capturing(candidate + " -help", probe, "NOT FOUND");

            error_code error;
            filesystem::remove(probe, error);

            if (!output.starts_with("NOT FOUND")) return candidate;
        }

        return {};
    }();

    return compiler;
}

// The emitted class is compiled with its own Main excluded, next to a driver
// that prints every row in the invariant culture so a decimal comma never
// reaches the parser.
string run_exported_csharp_model(const filesystem::path& directory,
                                 const ModelExpression& model_expression,
                                 const MatrixR& inputs)
{
    const filesystem::path model_path = directory / "opennn_exported_model.cs";
    model_expression.save(model_path, ModelExpression::ProgrammingLanguage::CSharp);

    ostringstream driver;
    driver << setprecision(9);
    driver << "using System;\nusing System.Globalization;\n\n"
           << "public static class Driver\n{\n"
           << "\tpublic static void Main()\n\t{\n"
           << "\t\tdouble[][] rows = new double[][] {\n";

    for (Index row = 0; row < inputs.rows(); ++row)
    {
        driver << "\t\t\tnew double[] {";
        for (Index column = 0; column < inputs.cols(); ++column)
            driver << (column ? ", " : "") << inputs(row, column);
        driver << "},\n";
    }

    driver << "\t\t};\n\n"
           << "\t\tforeach (double[] row in rows)\n\t\t{\n"
           << "\t\t\tdouble[] outputs = Network.CalculateOutputs(row);\n"
           << "\t\t\tstring[] text = new string[outputs.Length];\n"
           << "\t\t\tfor (int i = 0; i < outputs.Length; ++i)\n"
           << "\t\t\t\ttext[i] = outputs[i].ToString(\"R\", CultureInfo.InvariantCulture);\n"
           << "\t\t\tConsole.WriteLine(string.Join(\" \", text));\n"
           << "\t\t}\n\t}\n}\n";

    const filesystem::path driver_path = directory / "opennn_exported_driver.cs";
    write_file(driver_path, driver.str());

    const filesystem::path program_path = directory / "opennn_exported_model.exe";

    const string compiler = find_csharp_compiler();
    const string build = compiler + " -define:OPENNN_EXPORT_NO_MAIN -out:" + quoted_path(program_path)
                       + " " + quoted_path(model_path) + " " + quoted_path(driver_path);

    const string build_output = run_capturing(build, directory / "opennn_exported_build.txt", "COMPILE FAILED");
    if (build_output.starts_with("COMPILE FAILED")) return build_output;

    const string run = compiler == "mcs" ? "mono " + quoted_path(program_path) : quoted_path(program_path);

    return run_capturing(run, directory / "opennn_exported_output.txt", "RUN FAILED");
}

// Opens the exported page the way a browser does: each row goes into the input
// fields, the button's network() runs, and the output fields are read back.
// getElementById returns the first element with an id, so every id must be unique.
string run_exported_javascript_page(const filesystem::path& directory,
                                    const ModelExpression& model_expression,
                                    const MatrixR& inputs)
{
    const filesystem::path page_path = directory / "model.html";
    model_expression.save(page_path, ModelExpression::ProgrammingLanguage::JavaScript);

    ostringstream driver;
    driver << setprecision(9) << R"JS(
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const ids = [...html.matchAll(/id="([^"]+)"/g)].map(match => match[1]);
assert.strictEqual(new Set(ids).size, ids.length, 'repeated element ids: ' + ids.join(' '));
const nodes = {};
for (const id of ids) nodes[id] = {value: ''};
global.document = {getElementById: id => { assert(nodes[id], 'no element ' + id); return nodes[id]; }};
vm.runInThisContext(html.match(/<script>\r?\n([\s\S]*?)<\/script>/)[1]);
const fields = ids.filter(id => id.endsWith('_text'));
const outputs = [...html.matchAll(/id="([^"]+)" value="" type="text"  disabled/g)].map(match => match[1]);
const rows = [
)JS";

    for (Index row = 0; row < inputs.rows(); ++row)
    {
        driver << "    [";
        for (Index column = 0; column < inputs.cols(); ++column)
            driver << (column ? ", " : "") << inputs(row, column);
        driver << "],\n";
    }

    driver << R"JS(];
for (const row of rows) {
    fields.forEach((id, i) => { nodes[id].value = String(row[i]); });
    network();
    console.log(outputs.map(id => nodes[id].value).join(' '));
}
)JS";

    const filesystem::path driver_path = directory / "driver.js";
    write_file(driver_path, driver.str());

    return run_capturing("node " + quoted_path(driver_path) + " " + quoted_path(page_path),
                         directory / "output.txt", "RUN FAILED");
}

MatrixR parse_output(const string& text, Index rows, Index columns)
{
    MatrixR values(rows, columns);
    values.setConstant(numeric_limits<float>::quiet_NaN());

    istringstream stream(text);
    string line;

    for (Index row = 0; row < rows && getline(stream, line); ++row)
    {
        istringstream row_stream(line);
        for (Index column = 0; column < columns; ++column)
            row_stream >> values(row, column);
    }

    return values;
}

// Scaling covers a healthy feature per method plus one with no spread, since
// that is where the scalers have historically drifted apart.
unique_ptr<ApproximationNetwork> build_network()
{
    auto network = make_unique<ApproximationNetwork>(Shape{4}, Shape{5}, Shape{2});

    network->set_input_variables(vector<Variable>(network->get_inputs_number()));
    network->set_output_variables(vector<Variable>(network->get_outputs_number()));
    network->set_input_names({"alpha", "beta", "gamma", "delta"});
    network->set_output_names({"first", "second"});

    Scaling* scaling = static_cast<Scaling*>(network->get_first("Scaling"));
    scaling->set_scalers(vector<string>{"MinimumMaximum",
                                        "MeanStandardDeviation",
                                        "StandardDeviation",
                                        "None"});
    scaling->set_descriptives({Descriptives(-2.0f, 6.0f, 1.0f, 2.0f),
                               Descriptives(0.0f, 9.0f, 3.0f, 1.5f),
                               Descriptives(-4.0f, 4.0f, 0.0f, 2.0f),
                               Descriptives(-1.0f, 1.0f, 0.0f, 1.0f)});

    Scaling* unscaling = static_cast<Scaling*>(network->get_first("Unscaling"));
    unscaling->set_scalers(vector<string>{"MinimumMaximum", "MeanStandardDeviation"});
    unscaling->set_descriptives({Descriptives(-5.0f, 5.0f, 0.0f, 2.5f),
                                 Descriptives(1.0f, 7.0f, 4.0f, 1.25f)});

    network->set_parameters_random();

    return network;
}

MatrixR sample_inputs()
{
    MatrixR inputs(4, 4);
    inputs << 0.0f,  1.0f, -1.0f,  2.0f,
              2.5f, -3.0f,  4.0f,  0.5f,
             -7.0f,  8.0f,  0.0f, -2.0f,
              1.0f,  0.0f,  3.0f,  1.5f;
    return inputs;
}

// Four time steps of two features, flattened the way the network takes them.
MatrixR forecasting_inputs()
{
    MatrixR inputs(3, 8);
    inputs <<  0.10f, -0.20f,  0.30f,  0.40f, -0.50f,  0.60f,  0.70f, -0.80f,
               1.10f,  0.90f, -0.30f,  0.25f,  0.05f, -0.15f,  0.45f,  0.35f,
              -0.60f,  0.55f,  0.15f, -0.05f,  0.85f,  0.20f, -0.40f,  0.65f;
    return inputs;
}


// A feature with no spread is the case the scalers kept getting wrong, so the
// exported model has to reproduce that constant too.
unique_ptr<ApproximationNetwork> build_degenerate_network()
{
    auto network = make_unique<ApproximationNetwork>(Shape{2}, Shape{3}, Shape{1});

    network->set_input_variables(vector<Variable>(network->get_inputs_number()));
    network->set_output_variables(vector<Variable>(network->get_outputs_number()));
    network->set_input_names({"flat", "spread"});
    network->set_output_names({"result"});

    Scaling* scaling = static_cast<Scaling*>(network->get_first("Scaling"));
    scaling->set_scalers(vector<string>{"StandardDeviation", "MinimumMaximum"});
    scaling->set_descriptives({Descriptives(3.0f, 3.0f, 3.0f, 0.0f),
                               Descriptives(-1.0f, 1.0f, 0.0f, 1.0f)});

    Scaling* unscaling = static_cast<Scaling*>(network->get_first("Unscaling"));
    unscaling->set_scalers(vector<string>{"StandardDeviation"});
    unscaling->set_descriptives({Descriptives(7.0f, 7.0f, 7.0f, 0.0f)});

    network->set_parameters_random();

    return network;
}

MatrixR degenerate_inputs()
{
    MatrixR inputs(2, 2);
    inputs << 5.0f,  0.5f,
             -2.0f, -0.5f;
    return inputs;
}

// The logarithmic scaler is the one whose expression calls log() and exp(), which
// each language has to resolve on its own.
unique_ptr<ApproximationNetwork> build_logarithmic_network()
{
    auto network = make_unique<ApproximationNetwork>(Shape{2}, Shape{3}, Shape{1});

    network->set_input_variables(vector<Variable>(network->get_inputs_number()));
    network->set_output_variables(vector<Variable>(network->get_outputs_number()));
    network->set_input_names({"positive", "ranged"});
    network->set_output_names({"result"});

    Scaling* scaling = static_cast<Scaling*>(network->get_first("Scaling"));
    scaling->set_scalers(vector<string>{"Logarithm", "MinimumMaximum"});
    scaling->set_descriptives({Descriptives(0.1f, 100.0f, 10.0f, 20.0f),
                               Descriptives(-1.0f, 1.0f, 0.0f, 1.0f)});

    Scaling* unscaling = static_cast<Scaling*>(network->get_first("Unscaling"));
    unscaling->set_scalers(vector<string>{"Logarithm"});
    unscaling->set_descriptives({Descriptives(0.5f, 50.0f, 5.0f, 10.0f)});

    network->set_parameters_random();

    return network;
}

MatrixR logarithmic_inputs()
{
    MatrixR inputs(5, 2);
    inputs << -1.0f, 1.0f,
              0.0f, 0.0f,
              0.5f, -0.5f,
              7.0f,  0.25f,
             80.0f,  0.9f;
    return inputs;
}

// The targets differ only in how the export is run, so every check below is
// written once and pointed at any of them.
enum class Target { Python, C, CEmbedded, JavaScript, JavaScriptPage, CSharp, PHP };

bool target_available(Target target)
{
    if (target == Target::CSharp) return !find_csharp_compiler().empty();

    if (target == Target::PHP)
    {
#ifdef _WIN32
        return system("php -n --version >NUL 2>&1") == 0;
#else
        return system("php -n --version >/dev/null 2>&1") == 0;
#endif
    }
    if (target == Target::JavaScript || target == Target::JavaScriptPage)
    {
#ifdef _WIN32
        return system("node --version >NUL 2>&1") == 0;
#else
        return system("node --version >/dev/null 2>&1") == 0;
#endif
    }
    return target == Target::Python ? python_is_available() : !find_c_compiler().empty();
}

const char* target_missing(Target target)
{
    if (target == Target::PHP) return "php is not on PATH.";
    if (target == Target::JavaScript || target == Target::JavaScriptPage) return "node is not on PATH.";
    if (target == Target::CSharp) return "no C# compiler found.";
    return target == Target::Python ? "python is not on PATH." : "no C compiler on PATH.";
}

const char* target_name(Target target)
{
    switch (target)
    {
    case Target::Python:    return "python";
    case Target::C:         return "c";
    case Target::CEmbedded: return "embedded";
    case Target::JavaScript: return "javascript";
    case Target::JavaScriptPage: return "javascript_page";
    case Target::CSharp:    return "csharp";
    case Target::PHP:       return "php";
    }
    return "unknown";
}

ModelExpression::ProgrammingLanguage target_language(Target target)
{
    using enum ModelExpression::ProgrammingLanguage;
    switch (target)
    {
    case Target::Python:    return Python;
    case Target::C:         return C;
    case Target::CEmbedded: return CEmbedded;
    case Target::JavaScript: return JavaScript;
    case Target::JavaScriptPage: return JavaScript;
    case Target::CSharp:    return CSharp;
    case Target::PHP:       return PHP;
    }
    return C;
}

// Exports the network, runs it, and compares row by row. The tolerance is loose
// on purpose: the emitters write constants at stream precision, so the target is
// a structurally wrong formula, not the last ulp.
void expect_export_matches(Target target, const string& directory_name,
                           const Network& network, const MatrixR& inputs,
                           const MatrixR& expected)
{
    const ModelExpression model_expression(&network);

    const auto timestamp = chrono::high_resolution_clock::now().time_since_epoch().count();
    const unsigned random_suffix = random_device{}();
    const filesystem::path directory = filesystem::temp_directory_path()
        / (directory_name + "_" + to_string(timestamp) + "_" + to_string(random_suffix));
    filesystem::create_directories(directory);

    string output;
    if (target == Target::JavaScript)
    {
        const filesystem::path html_path = directory / "model.html";
        model_expression.save(html_path, ModelExpression::ProgrammingLanguage::JavaScript);
        const string html = read_file(html_path);
        const size_t begin = html.find("<script>\n");
        ASSERT_NE(begin, string::npos);
        const size_t end = html.find("</script>", begin);
        ASSERT_NE(end, string::npos);
        ostringstream script;
        script << setprecision(9) << html.substr(begin + 9, end - begin - 9) << '\n';
        for (Index row = 0; row < inputs.rows(); ++row)
        {
            script << "console.log(calculate_outputs([";
            for (Index col = 0; col < inputs.cols(); ++col)
                script << (col ? "," : "") << inputs(row, col);
            script << "]).join(' '));\n";
        }
        const filesystem::path script_path = directory / "model.js";
        write_file(script_path, script.str());
        output = run_capturing("node " + quoted_path(script_path), directory / "output.txt", "RUN FAILED");
    }
    else if (target == Target::JavaScriptPage)
        output = run_exported_javascript_page(directory, model_expression, inputs);
    else if (target == Target::CSharp)
        output = run_exported_csharp_model(directory, model_expression, inputs);
    else if (target == Target::PHP)
    {
        model_expression.save(directory / "model.php", ModelExpression::ProgrammingLanguage::PHP);
        ostringstream script;
        script << "<?php\n$rows = [\n" << setprecision(9);
        for (Index row = 0; row < inputs.rows(); ++row)
        {
            script << "[";
            for (Index col = 0; col < inputs.cols(); ++col)
                script << (col ? "," : "") << inputs(row, col);
            script << "],\n";
        }
        script << "];\nforeach ($rows[(int)$argv[1]] as $i => $value) $_GET['num'.$i] = $value;\n"
               << "ob_start();\ninclude __DIR__.'/model.php';\nob_end_clean();\n"
               << "unset($response['status'], $response['status_message']);\n"
               << "echo implode(' ', $response), PHP_EOL;\n";
        const filesystem::path script_path = directory / "driver.php";
        write_file(script_path, script.str());
        // Each request gets a fresh process, as the generated API declares functions.
        for (Index row = 0; row < inputs.rows(); ++row)
            output += run_capturing("php -n " + quoted_path(script_path) + " " + to_string(row),
                                    directory / "output.txt", "RUN FAILED");
    }
    else output = target == Target::Python
        ? run_exported_python_model(directory, model_expression, inputs)
        : run_exported_c_model(directory, model_expression, inputs, expected.cols(),
                               target_language(target));

    for (const char* failure : {"PYTHON FAILED", "COMPILE FAILED", "RUN FAILED"})
        ASSERT_EQ(output.find(failure), string::npos) << output;

    ASSERT_FALSE(output.empty()) << "the exported model printed nothing";

    const MatrixR actual = parse_output(output, expected.rows(), expected.cols());

    for (Index row = 0; row < expected.rows(); ++row)
        for (Index column = 0; column < expected.cols(); ++column)
        {
            const float reference = expected(row, column);
            EXPECT_NEAR(reference, actual(row, column), 1e-3f * max(1.0f, abs(reference)))
                << "exported model disagrees at row " << row << ", output " << column
                << "\n--- it printed ---\n" << output;
        }

    if (::testing::Test::HasFailure())
    {
        ADD_FAILURE() << "Export artifacts retained in " << directory.string();
        return;
    }
    error_code error;
    filesystem::remove_all(directory, error);
}

}

TEST(ExpressionExecution, RenamedLayersAndInternalNameCollisionsMatchNetwork)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    auto network = build_network();
    network->set_input_names({"opennn_layer_0_output_0", "opennn layer 0 output 1", "third", "fourth"});
    network->set_output_names({"opennn_layer_1_output_0", "result"});
    for (const auto& layer : network->get_layers()) layer->set_label("renamed layer");
    const MatrixR inputs = sample_inputs();
    const MatrixR expected = network->calculate_outputs(inputs);
    bool ran = false;
    for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript})
    {
        if (!target_available(target)) continue;
        ran = true;
        SCOPED_TRACE(target_name(target));
        expect_export_matches(target, "opennn_binding_collision", *network, inputs, expected);
    }
    if (!ran) GTEST_SKIP() << "No export runtime available.";
}

// One-hot inputs are named after their categories, so two categorical variables
// that share a level (a solvent and a co-solvent that can both be MeOH) give two
// inputs the same name. Each must still read its own value, also when the
// suffix that tells them apart is already another input's name.
TEST(ExpressionExecution, RepeatedInputNamesKeepTheirOwnValues)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    auto network = build_network();
    const MatrixR inputs = sample_inputs();
    for (const vector<string>& names : {vector<string>{"MeOH", "water", "MeOH", "none"},
                                        vector<string>{"MeOH", "MeOH_2", "MeOH", "water"}})
    {
        network->set_input_names(names);
        const MatrixR expected = network->calculate_outputs(inputs);
        bool ran = false;
        for (const Target target : {Target::Python, Target::C, Target::CEmbedded,
                                    Target::JavaScript, Target::CSharp, Target::PHP})
        {
            if (!target_available(target)) continue;
            ran = true;
            SCOPED_TRACE(string(target_name(target)) + ": " + names[1]);
            expect_export_matches(target, "opennn_repeated_input_names", *network, inputs, expected);
        }
        if (!ran) GTEST_SKIP() << "No export runtime available.";
    }
}

TEST(ExpressionExecution, PhpHandlesSharedNamesSanitizedCollisionsAndScientificLiterals)
{
    if (!target_available(Target::PHP)) GTEST_SKIP() << target_missing(Target::PHP);
    Configuration::instance().set(Device::CPU, Type::FP32);
    auto network = build_network();
    network->set_input_names({"Tanh", "e", "signal[0]", "signal0"});
    network->set_output_names({"Tanh", "e"});
    const MatrixR inputs = sample_inputs();
    expect_export_matches(Target::PHP, "opennn_php_identifiers", *network,
                          inputs, network->calculate_outputs(inputs));
    network->get_parameters_map().setConstant(1e-6f);
    const MatrixR large_inputs = inputs * 1e6f;
    expect_export_matches(Target::PHP, "opennn_php_exponents", *network,
                          large_inputs, network->calculate_outputs(large_inputs));
    // The response keys are single-quoted strings: an apostrophe would end one
    // early and a trailing backslash would escape its closing quote.
    network->set_output_names({"Owner's age", "back\\slash\\"});
    expect_export_matches(Target::PHP, "opennn_php_quoted_names", *network,
                          inputs, network->calculate_outputs(inputs));
}

TEST(ExpressionExecution, PhpForecastingMatchesNetwork)
{
    if (!target_available(Target::PHP)) GTEST_SKIP() << target_missing(Target::PHP);
    Configuration::instance().set(Device::CPU, Type::FP32);
    ForecastingNetwork network(Shape{3, 2}, Shape{2}, Shape{1}, ForecastingNetwork::Cell::LSTM);
    network.get_parameters_map().setLinSpaced(-0.4f, 0.5f);
    MatrixR inputs(2, 6);
    inputs << -1, 2, 0, 0.5f, 1, -2, 3, 0, 1, -1, 0.25f, 0.5f;
    expect_export_matches(Target::PHP, "opennn_php_lstm", network,
                          inputs, network.calculate_outputs(inputs));
}

// Each LSTM unit writes its gates and cell state right before its output, so an
// LSTM as last layer interleaves temporaries with the outputs. Every output must
// still reach the caller, not the cell state written just before it.
TEST(ExpressionExecution, LstmAsLastLayerMatchesEveryExecutableTarget)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network network;
    network.add_layer(make_unique<Scaling>(Shape{3, 2}));
    network.add_layer(make_unique<LSTM>(Shape{3, 2}, Shape{2}));
    network.compile();
    network.get_parameters_map().setLinSpaced(-0.4f, 0.5f);

    MatrixR inputs(2, 6);
    inputs << -1, 2, 0, 0.5f, 1, -2,
              3, 0, 1, -1, 0.25f, 0.5f;
    const MatrixR expected = network.calculate_outputs(inputs);
    bool ran = false;
    for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript,
                                Target::CSharp, Target::PHP})
    {
        if (!target_available(target)) continue;
        ran = true;
        SCOPED_TRACE(target_name(target));
        expect_export_matches(target, "opennn_lstm_last", network, inputs, expected);
    }
    if (!ran) GTEST_SKIP() << "No export runtime available.";
}

// A variable named after an activation is no call to it: no export may apply
// softmax to a regression output called "Softmax score", nor reject an input
// called "Softmax" as a softmax in a hidden layer.
TEST(ExpressionExecution, VariablesNamedSoftmaxAreNotSoftmax)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    auto network = build_network();
    const MatrixR inputs = sample_inputs();
    for (const auto& [input_names, output_names] :
         {pair{vector<string>{"alpha", "beta", "gamma", "delta"}, vector<string>{"Softmax score", "second"}},
          pair{vector<string>{"Softmax", "beta", "gamma", "delta"}, vector<string>{"first", "second"}}})
    {
        SCOPED_TRACE(input_names[0] + ", " + output_names[0]);
        network->set_input_names(input_names);
        network->set_output_names(output_names);
        EXPECT_NO_THROW(ModelExpression(network.get()).build_expression());
        const MatrixR expected = network->calculate_outputs(inputs);
        for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript,
                                    Target::CSharp, Target::PHP})
        {
            if (!target_available(target)) continue;
            SCOPED_TRACE(target_name(target));
            expect_export_matches(target, "opennn_softmax_names", *network, inputs, expected);
        }
    }
}

TEST(ExpressionExecution, DenseWithoutBiasMatchesNetwork)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network network;
    auto dense = make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Tanh");
    dense->set_use_bias(false);
    network.add_layer(std::move(dense));
    network.compile();
    network.get_parameters_map().setLinSpaced(-0.7f, 0.9f);
    network.set_input_variables(vector<Variable>(2));
    network.set_output_variables(vector<Variable>(3));
    network.set_input_names({"x", "y"});
    network.set_output_names({"a", "b", "c"});
    MatrixR inputs(3, 2);
    inputs << -2, 1, 0, 0, 1, 3;
    const MatrixR expected = network.calculate_outputs(inputs);
    bool ran = false;
    for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript})
    {
        if (!target_available(target)) continue;
        ran = true;
        SCOPED_TRACE(target_name(target));
        expect_export_matches(target, "opennn_dense_without_bias", network, inputs, expected);
    }
    if (!ran) GTEST_SKIP() << "No export runtime available.";
}

TEST(ExpressionExecution, EveryDenseActivationMatchesEveryExecutableTarget)
{
    constexpr std::array<const char*, 9> activations = {
        "Identity", "Sigmoid", "Tanh", "ReLU", "Softmax",
        "LeakyReLU", "GELU", "GELUTanh", "SiLU"
    };
    constexpr std::array<Target, 6> targets = {
        Target::Python, Target::C, Target::CEmbedded, Target::JavaScript, Target::CSharp, Target::PHP};

    MatrixR inputs(4, 2);
    inputs << -2.0f,  1.0f,
              -0.5f, -1.5f,
               0.0f,  2.0f,
               1.5f,  0.25f;

    bool ran_target = false;

    for (const Target target : targets)
    {
        if (!target_available(target)) continue;

        ran_target = true;

        for (const char* activation : activations)
        {
            SCOPED_TRACE(string(target_name(target)) + ": " + activation);

            Network network;
            network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, activation));
            network.compile();
            network.set_input_variables(vector<Variable>(2));
            network.set_output_variables(vector<Variable>(2));
            network.set_input_names({"input_0", "input_1"});
            network.set_output_names({"output_0", "output_1"});

            VectorR parameters = VectorR::LinSpaced(
                network.get_parameters_buffer_size(), -0.75f, 0.85f);
            network.set_parameters(parameters);

            expect_export_matches(target,
                string("opennn_activation_") + target_name(target) + "_" + activation,
                network, inputs, network.calculate_outputs(inputs));
        }
    }

    if (!ran_target) GTEST_SKIP() << "Neither Python nor a C compiler is available.";
}

#ifndef OPENNN_NO_VISION
TEST(ExpressionExecution, ImageClassifierMatchesExecutableExports)
{
    ImageClassificationNetwork network({4, 6, 3}, {2}, {10});
    Tensor4 images(2, 4, 6, 3);
    for (Index i = 0; i < images.size(); ++i) images.data()[i] = float(i * 19 % 251);
    const MatrixR inputs = Eigen::Map<const MatrixR>(images.data(), 2, 4 * 6 * 3);
    const MatrixR expected = network.calculate_outputs(images);
    bool ran = false;
    for (Target target : {Target::C, Target::Python, Target::JavaScript, Target::PHP, Target::CSharp})
        if (target_available(target))
        {
            expect_export_matches(target, "image_classifier", network, inputs, expected);
            ran = true;
        }
    if (!ran) GTEST_SKIP() << "No export runtime available.";
}
#endif

TEST(ExpressionExecution, PythonModelMatchesTheNetworkItCameFrom)
{
    if (!target_available(Target::Python)) GTEST_SKIP() << target_missing(Target::Python);

    const unique_ptr<ApproximationNetwork> network = build_network();
    const MatrixR inputs = sample_inputs();

    expect_export_matches(Target::Python, "opennn_expression_python",
                          *network, inputs, network->calculate_outputs(inputs));
}

TEST(ExpressionExecution, UnnamedNetworkExportsProducePredictions)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{1}, "Tanh"));
    network.compile();
    network.set_parameters(VectorR::LinSpaced(
        network.get_parameters_buffer_size(), -0.5f, 0.5f));

    MatrixR inputs(2, 3);
    inputs << 0.25f, -0.5f, 1.0f,
              -0.75f, 0.125f, 0.5f;
    const MatrixR expected = network.calculate_outputs(inputs);

    bool ran_target = false;
    for (Target target : {Target::C, Target::Python, Target::JavaScript, Target::JavaScriptPage})
    {
        if (!target_available(target)) continue;
        ran_target = true;
        expect_export_matches(target,
            string("opennn_unnamed_") + target_name(target),
            network, inputs, expected);
    }
    if (!ran_target) GTEST_SKIP() << "No export runtime available.";
}

TEST(ExpressionExecution, JavaScriptPreservesNumericAndOverlappingFeatureLabels)
{
    if (!target_available(Target::JavaScript)) GTEST_SKIP() << target_missing(Target::JavaScript);
    auto network = build_network();
    const MatrixR inputs = sample_inputs();
    for (const vector<string> names : {vector<string>{"1", "ER+/HER2- 1 Prolif", "third", "fourth"},
                                      vector<string>{"examined", "inferred", "third", "fourth"},
                                      vector<string>{"x", "xx", "third", "fourth"}})
    {
        network->set_input_names(names);
        network->set_output_names({"result 1", "result 2"});
        expect_export_matches(Target::JavaScript, "opennn_js_labels", *network,
                              inputs, network->calculate_outputs(inputs));
        EXPECT_EQ(network->get_input_feature_names(), names);
        EXPECT_EQ(network->get_output_feature_names(), (vector<string>{"result 1", "result 2"}));
    }
}

TEST(ExpressionExecution, JavaScriptCategoricalControlsUpdateDisplayedOutputs)
{
    if (!target_available(Target::JavaScript)) GTEST_SKIP() << target_missing(Target::JavaScript);
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{6}, "Identity"));
    network.compile();
    network.set_input_variables({Variable("kind", "Input", VariableType::Categorical,
                                         "None", {"red", "blue"})});
    network.set_output_variables(vector<Variable>(6));
    network.set_output_names({"a", "b", "c", "d", "e", "f"});
    network.set_parameters(VectorR::LinSpaced(network.get_parameters_buffer_size(), -0.8f, 0.9f));
    const auto directory = filesystem::temp_directory_path()
        / ("opennn_js_controls_" + to_string(random_device{}()));
    filesystem::create_directories(directory);
    ModelExpression(&network).save(directory / "model.html", ModelExpression::ProgrammingLanguage::JavaScript);
    const string driver = R"JS(
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const nodes = {};
for (const match of html.matchAll(/id="([^"]+)"/g)) nodes[match[1]] = {value: ''};
for (const match of html.matchAll(/type="hidden" id="([^"]+)" value="([^"]+)"/g))
    nodes[match[1]].value = match[2];
global.document = {getElementById: id => { assert(nodes[id], id); return nodes[id]; }};
nodes.category_select.value = 'f';
vm.runInThisContext(html.match(/<script>\r?\n([\s\S]*?)<\/script>/)[1]);
const change = html.match(/<select style="text-align:left" onchange="([^"]+)"/)[1];
for (let choice = 0; choice < 2; ++choice) {
    new Function(change).call({selectedIndex: choice});
    const inputs = Object.keys(nodes).filter(id => id.endsWith('_text')).map(id => +nodes[id].value);
    assert.deepStrictEqual(inputs, choice ? [0, 1] : [1, 0]);
    network();
    assert.strictEqual(nodes.selected_value.value, nodes.f.value);
    console.log(['a','b','c','d','e','f'].map(id => nodes[id].value).join(' '));
}
)JS";
    write_file(directory / "driver.js", driver);
    const string output = run_capturing("node " + quoted_path(directory / "driver.js")
        + " " + quoted_path(directory / "model.html"), directory / "output.txt", "RUN FAILED");
    ASSERT_EQ(output.find("RUN FAILED"), string::npos) << output;
    MatrixR inputs(2, 2);
    inputs << 1, 0, 0, 1;
    const MatrixR expected = network.calculate_outputs(inputs);
    const MatrixR actual = parse_output(output, 2, 6);
    for (Index row = 0; row < 2; ++row)
        for (Index col = 0; col < 6; ++col)
            EXPECT_NEAR(actual(row, col), expected(row, col), 1e-3f);
    error_code error;
    filesystem::remove_all(directory, error);
}

// C is the language customers embed, and it does not share the Python emitter's
// prelude, activation table or float-literal formatting - only the expression
// body underneath. Running it is what covers that half.
TEST(ExpressionExecution, CModelMatchesTheNetworkItCameFrom)
{
    if (!target_available(Target::C)) GTEST_SKIP() << target_missing(Target::C);

    const unique_ptr<ApproximationNetwork> network = build_network();
    const MatrixR inputs = sample_inputs();

    expect_export_matches(Target::C, "opennn_expression_c",
                          *network, inputs, network->calculate_outputs(inputs));
}

TEST(ExpressionExecution, CSharpModelMatchesTheNetworkItCameFrom)
{
    if (!target_available(Target::CSharp)) GTEST_SKIP() << target_missing(Target::CSharp);

    const unique_ptr<ApproximationNetwork> network = build_network();
    const MatrixR inputs = sample_inputs();

    expect_export_matches(Target::CSharp, "opennn_expression_csharp",
                          *network, inputs, network->calculate_outputs(inputs));
}

TEST(ExpressionExecution, CSharpModelReproducesDegenerateScaling)
{
    if (!target_available(Target::CSharp)) GTEST_SKIP() << target_missing(Target::CSharp);

    const unique_ptr<ApproximationNetwork> network = build_degenerate_network();
    const MatrixR inputs = degenerate_inputs();

    expect_export_matches(Target::CSharp, "opennn_degenerate_csharp",
                          *network, inputs, network->calculate_outputs(inputs));
}

// Auto-associative networks name every output after an input. No export may
// declare those identifiers twice, give an output field the id of an input
// field, or overwrite an input that a later neuron still reads - the last case
// only shows up without a scaling layer. The second set of names makes the
// first output's new identifier another output's own.
TEST(ExpressionExecution, ExportsHandleOutputsNamedAfterInputs)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    const unique_ptr<ApproximationNetwork> scaled = build_network();

    Network unscaled;
    unscaled.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Tanh"));
    unscaled.compile();
    unscaled.set_input_variables(vector<Variable>(2));
    unscaled.set_output_variables(vector<Variable>(2));
    unscaled.set_input_names({"first", "second"});
    unscaled.set_output_names({"first", "second"});
    unscaled.set_parameters(VectorR::LinSpaced(unscaled.get_parameters_buffer_size(), -0.75f, 0.85f));

    MatrixR inputs(2, 2);
    inputs << 0.5f, -1.0f,
              2.0f,  0.25f;

    bool ran = false;
    for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript,
                                Target::JavaScriptPage, Target::CSharp, Target::PHP})
    {
        if (!target_available(target)) continue;
        ran = true;
        SCOPED_TRACE(target_name(target));
        for (const vector<string>& output_names : {vector<string>{"alpha", "beta"},
                                                   vector<string>{"alpha", "alpha_output"}})
        {
            scaled->set_output_names(output_names);
            expect_export_matches(target, "opennn_autoassociation_scaled", *scaled,
                                  sample_inputs(), scaled->calculate_outputs(sample_inputs()));
        }
        expect_export_matches(target, "opennn_autoassociation_unscaled",
                              unscaled, inputs, unscaled.calculate_outputs(inputs));
    }
    if (!ran) GTEST_SKIP() << "No export runtime available.";
}

// The degenerate scaler rule has to survive into both exports: the emitters are
// separate code from the numeric paths and from each other.
TEST(ExpressionExecution, PythonModelReproducesDegenerateScaling)
{
    if (!target_available(Target::Python)) GTEST_SKIP() << target_missing(Target::Python);

    const unique_ptr<ApproximationNetwork> network = build_degenerate_network();
    const MatrixR inputs = degenerate_inputs();
    const MatrixR expected = network->calculate_outputs(inputs);

    for (Index row = 0; row < expected.rows(); ++row)
        EXPECT_NEAR(7.0f, expected(row, 0), 1e-4f) << "the library lost the constant";

    expect_export_matches(Target::Python, "opennn_degenerate_python",
                          *network, inputs, expected);
}

TEST(ExpressionExecution, CModelReproducesDegenerateScaling)
{
    if (!target_available(Target::C)) GTEST_SKIP() << target_missing(Target::C);

    const unique_ptr<ApproximationNetwork> network = build_degenerate_network();
    const MatrixR inputs = degenerate_inputs();
    const MatrixR expected = network->calculate_outputs(inputs);

    for (Index row = 0; row < expected.rows(); ++row)
        EXPECT_NEAR(7.0f, expected(row, 0), 1e-4f) << "the library lost the constant";

    expect_export_matches(Target::C, "opennn_degenerate_c",
                          *network, inputs, expected);
}

TEST(ExpressionExecution, CenteredScalingAndThresholdsMatchEveryExecutableTarget)
{
    using enum ScalerMethod;
    Network network;
    const Descriptives large(9999999, 10000008, 9999999, 3);
    const Descriptives threshold(7, 7, 7, EPSILON);
    auto direct = make_unique<Scaling>(Shape{4});
    direct->set_feature_scaling({{large, large, large, large},
                                 {MeanStandardDeviation, MinimumMaximum, ImageMinMax, None}, -2, 4});
    network.add_layer(std::move(direct));
    auto inverse = make_unique<Scaling>(Scaling::Direction::Inverse, Shape{4});
    inverse->set_feature_scaling({{large, large, large, threshold}, {None, None, Logarithm, StandardDeviation}});
    network.add_layer(std::move(inverse));
    network.compile();
    network.set_input_variables(vector<Variable>(4));
    network.set_output_variables(vector<Variable>(4));
    network.set_input_names({"temperature", "pressure", "pixel", "constant"});
    network.set_output_names({"a", "b", "c", "d"});

    MatrixR inputs(1, 4), expected(1, 4);
    inputs << 10000000, 10000000, 255, 8388608;
    expected << 1.0f / 3, 6.0f / 9 - 2, exp(1.0f), 7;
    bool ran = false;
    for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript, Target::CSharp, Target::PHP})
    {
        if (!target_available(target)) continue;
        ran = true;
        SCOPED_TRACE(target_name(target));
        expect_export_matches(target, "opennn_centered_scaling", network, inputs, expected);
    }
    if (!ran) GTEST_SKIP() << "No export target is available.";
}

TEST(ExpressionExecution, LogarithmicScalingMatchesEveryExecutableTarget)
{
    const unique_ptr<ApproximationNetwork> network = build_logarithmic_network();
    const MatrixR inputs = logarithmic_inputs();
    const MatrixR expected = network->calculate_outputs(inputs);

    bool ran_target = false;

    for (const Target target : {Target::Python, Target::C, Target::CEmbedded, Target::JavaScript, Target::CSharp})
    {
        if (!target_available(target)) continue;

        ran_target = true;
        SCOPED_TRACE(target_name(target));

        expect_export_matches(target, string("opennn_logarithmic_") + target_name(target),
                              *network, inputs, expected);
    }

    if (!ran_target) GTEST_SKIP() << "No export target is available.";
}

// The embedded export is a separate emitter again - weight tables and its own
// nn_dense_forward rather than one expression per neuron - and it is the one
// documented as going into firmware, where a wrong number is hardest to recall.
TEST(ExpressionExecution, EmbeddedModelMatchesTheNetworkItCameFrom)
{
    if (!target_available(Target::CEmbedded)) GTEST_SKIP() << target_missing(Target::CEmbedded);

    const unique_ptr<ApproximationNetwork> network = build_network();
    const MatrixR inputs = sample_inputs();

    // Both C dialects compile and run the same way, so confirm this really is
    // the embedded one: a silent fall back to plain C would pass identically.
    const filesystem::path probe =
        filesystem::temp_directory_path() / "opennn_embedded_probe.c";
    ModelExpression(network.get()).save(probe, ModelExpression::ProgrammingLanguage::CEmbedded);
    const string emitted = read_file(probe);
    EXPECT_NE(emitted.find("NN_FLASH"), string::npos) << "not the embedded emitter";
    EXPECT_NE(emitted.find("nn_dense_forward"), string::npos) << "not the embedded emitter";
    filesystem::remove(probe);

    expect_export_matches(Target::CEmbedded, "opennn_expression_embedded",
                          *network, inputs, network->calculate_outputs(inputs));
}

TEST(ExpressionExecution, EmbeddedModelReproducesDegenerateScaling)
{
    if (!target_available(Target::CEmbedded)) GTEST_SKIP() << target_missing(Target::CEmbedded);

    const unique_ptr<ApproximationNetwork> network = build_degenerate_network();
    const MatrixR inputs = degenerate_inputs();
    const MatrixR expected = network->calculate_outputs(inputs);

    for (Index row = 0; row < expected.rows(); ++row)
        EXPECT_NEAR(7.0f, expected(row, 0), 1e-4f) << "the library lost the constant";

    expect_export_matches(Target::CEmbedded, "opennn_degenerate_embedded",
                          *network, inputs, expected);
}

// The embedded exporter is the only one that emits Recurrent and LSTM: it packs
// their weights into flat tables and calls nn_recurrent_forward /
// nn_lstm_forward. Until these two tests, nothing checked the values in those
// tables - SaveCEmbeddedLstm and SaveCEmbeddedRecurrent only look for tokens -
// so a transposed or mis-strided table would have exported silently.
TEST(ExpressionExecution, EmbeddedRecurrentModelMatchesTheNetworkItCameFrom)
{
    if (!target_available(Target::CEmbedded)) GTEST_SKIP() << target_missing(Target::CEmbedded);

    ForecastingNetwork network(Shape{4, 2}, Shape{3}, Shape{1});
    network.set_parameters_random();

    const MatrixR inputs = forecasting_inputs();

    expect_export_matches(Target::CEmbedded, "opennn_expression_embedded_recurrent",
                          network, inputs, network.calculate_outputs(inputs));
}


TEST(ExpressionExecution, EmbeddedLstmModelMatchesTheNetworkItCameFrom)
{
    if (!target_available(Target::CEmbedded)) GTEST_SKIP() << target_missing(Target::CEmbedded);

    ForecastingNetwork network(Shape{4, 2}, Shape{3}, Shape{1}, ForecastingNetwork::Cell::LSTM);
    network.set_parameters_random();

    const MatrixR inputs = forecasting_inputs();

    expect_export_matches(Target::CEmbedded, "opennn_expression_embedded_lstm",
                          network, inputs, network.calculate_outputs(inputs));
}


// The layer emitters are reached through the executed exports above, but this
// one runs without an interpreter or a compiler - so the degenerate-scaler rule
// stays covered on a machine that has neither.
TEST(ExpressionExecution, UnscalingEmitsTheDegenerateConstantWithoutRunningAnything)
{
    const float constant = 7.0f;

    Scaling layer(Scaling::Direction::Inverse, Shape{1});
    layer.set_scalers("StandardDeviation");
    layer.set_descriptives({Descriptives(constant, constant, constant, 0.0f)});

    const string expression = layer.write_expression({"x"}, {"y"});

    EXPECT_NE(expression.find(to_string(int(constant))), string::npos)
        << "expected the constant in: " << expression;
    EXPECT_EQ(expression.find("x*0"), string::npos)
        << "must not multiply by a zero standard deviation: " << expression;
}
