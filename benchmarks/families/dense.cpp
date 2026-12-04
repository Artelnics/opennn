// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/network/onnx_export.h"
#include "opennn/evaluation/evaluation.h"
#include "opennn/training/adam.h"
#include "opennn/training/training.h"

#include "../tools/process_memory.h"

using namespace opennn;
using clock_type = chrono::steady_clock;

namespace
{

double resident_mb()
{
#ifdef __linux__
    // statm reports pages; the second field is resident.
    ifstream statm("/proc/self/statm");
    long total = 0, resident = 0;
    if (statm >> total >> resident)
        return double(resident) * double(sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0);
#endif
    return 0.0;
}

constexpr Index SEED = 42;

struct Options
{
    Index hidden = 1024;
    Index layers = 2;
    string activation = "ReLU";
    Device device = Device::CUDA;
    Type precision = Type::FP32;
};

unique_ptr<Network> build(const Shape& inputs, const Shape& targets, const Options& options)
{
    set_seed(SEED);

    auto network = make_unique<Network>();
    Shape current = inputs;

    for (Index i = 0; i < options.layers; ++i)
    {
        network->add_layer(make_unique<opennn::Dense>(current, Shape{options.hidden},
                                                     options.activation, BatchNormalization::No,
                                                     "dense_" + to_string(i + 1)));
        current = network->get_output_shape();
    }

    network->add_layer(make_unique<opennn::Dense>(current, targets, "Sigmoid", BatchNormalization::No, "output"));
    network->compile();
    network->set_parameters_glorot();

    return network;
}

vector<Index> parse_batches(const string& text)
{
    vector<Index> batches;
    stringstream stream(text);

    for (string item; getline(stream, item, ',');)
        if (!item.empty())
            batches.push_back(stoll(item));

    return batches;
}

// Trailing options are positional and shared by every mode, so each mode only
// says where its own arguments stop.
Options parse_options(int argc, char* argv[], int first)
{
    Options options;

    if (argc > first)     options.hidden = stoll(argv[first]);
    if (argc > first + 1) options.layers = stoll(argv[first + 1]);
    if (argc > first + 2) options.activation = string(argv[first + 2]) == "tanh" ? "Tanh" : "ReLU";
    if (argc > first + 3) options.device = string(argv[first + 3]) == "cpu" ? Device::CPU : Device::CUDA;
    if (argc > first + 4) options.precision = string(argv[first + 4]) == "bf16" ? Type::BF16 : Type::FP32;

    return options;
}

Adam* configure(Training& training, Index batch)
{
    training.set_loss("CrossEntropy");
    training.set_optimization_algorithm("Adam");

    auto* adam = dynamic_cast<Adam*>(training.get_optimization_algorithm());
    adam->set_batch_size(batch);
    adam->set_shuffle(false);
    adam->set_epsilon(1.0e-8f);
    adam->set_display_period(1000000);
    adam->set_gradient_clip_norm(0.0f);

    return adam;
}

int usage()
{
    cerr << "usage: dense_opennn train    <train_csv> <test_csv> [epochs] [batch,...] [opts]\n"
            "       dense_opennn infer    <test_csv>             [reps]   [batch,...] [opts]\n"
            "       dense_opennn capacity <train_csv>            [batch]              [opts]\n"
            "       dense_opennn quality  <train_csv> <test_csv> [epochs] [batch]     [opts]\n"
            "       dense_opennn export   <out_onnx>  <inputs>                        [opts]\n"
            "       opts: [hidden] [layers] [relu|tanh] [cpu|cuda] [fp32|bf16]\n";
    return 2;
}

}   // namespace

int main(int argc, char* argv[])
{
    // Each engine at its best, as PROTOCOL.md requires. The library defaults to
    // Eigen so a plain build behaves like a plain build; a build that has the
    // MKL kernels is told to use them here rather than inheriting them.
    Configuration::instance().set_blas(Blas::Mkl);
    cout << "blas=" << (blas_mkl_available() ? "mkl" : "eigen") << "\n";

    const string mode = argc > 1 ? argv[1] : "";

    if (mode == "train" || mode == "quality")
    {
        if (argc < 4) return usage();

        const Index epochs = argc > 4 ? stoll(argv[4]) : 1;
        const vector<Index> batches = parse_batches(argc > 5 ? argv[5] : "1024");
        const Options options = parse_options(argc, argv, 6);

        Configuration::instance().set(options.device, options.precision);
        cout << "baseline_rss_mib=" << resident_mb() << "\n";
        report_anonymous_baseline();
        cout << "engine=opennn\nmode=" << mode
             << "\ndevice=" << (options.device == Device::CPU ? "cpu" : "cuda") << "\n";

        cout << "dataset_train=" << filesystem::absolute(argv[2]).string() << "\n" << flush;
        TabularDataset dataset(argv[2], ",", false, false);

        if (options.device == Device::CUDA)
            dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

        dataset.set_sample_roles("Training");
        dataset.set_variable_scalers("None");     // prepare.py already normalised

        cout << "dataset_test=" << filesystem::absolute(argv[3]).string() << "\n" << flush;
        TabularDataset test_dataset(argv[3], ",", false, false);
        test_dataset.set_sample_roles("Testing");

        const Index samples = dataset.get_samples_number();

        // Whole batches only, matching the PyTorch driver's
        // range(0, n - batch + 1, batch): the remainder is left out of the
        // epoch rather than trained as a short tail batch. Otherwise OpenNN
        // does work the throughput figure does not count, and keeps a second
        // set of activation contexts for the tail -- at large batches that is
        // the difference between fitting and paging.
        const auto drop_tail = [&](Index batch)
        {
            dataset.set_sample_roles("Training");

            for (Index sample = (samples / batch) * batch; sample < samples; ++sample)
                dataset.set_sample_role(sample, SampleRole::None);
        };

        const bool timing = mode == "train";
        const Index warmup = timing ? 2 : 0;

        for (const Index batch : batches)
        {
            drop_tail(batch);

            auto network = build(dataset.get_input_shape(), dataset.get_target_shape(), options);
            if (batch == batches.front())
                cout << "parameters=" << network->get_parameters_number() << "\n" << flush;

            Training training(network.get(), &dataset);
            const bool graph = options.device == Device::CUDA
                               && getenv("OPENNN_NO_CUDA_GRAPH") == nullptr;

            auto* adam = configure(training, batch);
            adam->set_cuda_graph(graph);
            adam->set_maximum_epochs(warmup + epochs);

            // The training owns the epoch loop, so epochs are timed from its
            // post-epoch callback. The wall clock at the edges of the timed
            // window is printed for the energy protocol, which integrates
            // board power between the two marks.
            const auto unix_now = []
            {
                return chrono::duration<double>(
                    chrono::system_clock::now().time_since_epoch()).count();
            };

            vector<double> epoch_seconds;
            auto previous_mark = clock_type::now();

            adam->post_epoch_callback = [&](Index epoch, float, float, Network*)
            {
                const auto now = clock_type::now();
                const double elapsed = chrono::duration<double>(now - previous_mark).count();
                previous_mark = now;

                if (epoch == warmup - 1)
                    cout << "TIMED_START_UNIX=" << fixed << setprecision(3)
                         << unix_now() << "\n" << defaultfloat;
                else if (epoch >= warmup)
                    epoch_seconds.push_back(elapsed);

                if (epoch == warmup + epochs - 1)
                    cout << "TIMED_END_UNIX=" << fixed << setprecision(3)
                         << unix_now() << "\n" << defaultfloat;
            };

            training.train();

            if (Index(epoch_seconds.size()) != epochs)
            {
                cerr << "epoch timing marks missing\n";
                return 1;
            }

            // Chronological first, so a slow epoch can be placed in time
            // against the runner's per-second activity samples.
            cout << "batch_" << batch << "_epoch_order=";
            for (size_t i = 0; i < epoch_seconds.size(); ++i)
                cout << (i ? "," : "") << epoch_seconds[i];
            cout << "\n";
            sort(epoch_seconds.begin(), epoch_seconds.end());
            const double median_epoch_s = epoch_seconds[epoch_seconds.size() / 2];

            // Count only the full batches processed during the epoch.
            const Index samples_per_epoch = (samples / batch) * batch;
            cout << "samples=" << samples_per_epoch << "\n";

            Evaluation analysis(network.get(), &test_dataset);

            analysis.set_batch_size(batch);

            cout << "batch_" << batch << "_samples_per_sec="
                 << long(double(samples_per_epoch) / median_epoch_s)
                 << " median_epoch_s=" << median_epoch_s << "\n"
                 << "batch_" << batch << "_epoch_times=";
            for (size_t i = 0; i < epoch_seconds.size(); ++i)
                cout << (i ? "," : "") << epoch_seconds[i];
            cout << "\n"
                 << "batch_" << batch << "_cuda_graph="
                 << (!graph ? "off"
                     : adam->get_cuda_graph_capture_failed() ? "failed" : "captured") << "\n"
                 << "batch_" << batch
                 << "_test_accuracy=" << analysis.calculate_binary_classification_tests()[0]
                 << " test_roc_auc=" << analysis.perform_roc_analysis().area_under_curve
                 << "\n" << flush;
        }
    }
    else if (mode == "infer")
    {
        if (argc < 3) return usage();

        const Index reps = argc > 3 ? stoll(argv[3]) : 1;
        const vector<Index> batches = parse_batches(argc > 4 ? argv[4] : "1024");
        const Options options = parse_options(argc, argv, 5);

        Configuration::instance().set(options.device, options.precision);
        cout << "baseline_rss_mib=" << resident_mb() << "\n";
        report_anonymous_baseline();
        cout << "engine=opennn\nmode=infer\ndevice="
             << (options.device == Device::CPU ? "cpu" : "cuda") << "\n";

        cout << "dataset_test=" << filesystem::absolute(argv[2]).string() << "\n" << flush;
        TabularDataset dataset(argv[2], ",", false, false);

        // Only the per-batch gather variant below reads the resident split.
        const bool per_batch_gather = options.device == Device::CUDA
                                      && getenv("OPENNN_DENSE_INFER_GATHER") != nullptr;

        if (per_batch_gather)
            dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

        dataset.set_sample_roles("Testing");

        if (per_batch_gather)
            dataset.enable_device_residency();

        const MatrixR& data = dataset.get_data();
        const Index samples = dataset.get_samples_number();
        const Index inputs_number = dataset.get_input_shape()[0];
        const MatrixR inputs = data.leftCols(inputs_number);

        auto network = build(Shape{inputs_number}, Shape{1}, options);
        cout << "parameters=" << network->get_parameters_number() << "\n" << flush;

        for (const Index batch : batches)
        {
            const Index processed = (samples / batch) * batch;
            cout << "samples=" << processed << "\n";
            ForwardPropagation forward_propagation(batch, network.get(),
                                                   ForwardPropagationMode::Inference);

            // Touching the output keeps LTO from deleting the forward pass.
            // Only CPU can read a scalar out of it: `as_matrix` requires CPU
            // FP32 storage, and on CUDA the outputs are still on the device,
            // where dereferencing one would add a synchronising copy per batch
            // to the very thing being timed.
            const bool on_cpu = options.device == Device::CPU;
            double sink = 0.0;

            // Device-resident batches on CUDA, host views on CPU: the same
            // slices either way, differing only in which side of the bus they
            // are already on when the clock starts.
            //
            // On CUDA the inputs alone are uploaded once, outside the clock and
            // in the network's own precision, into one buffer that every batch
            // is a view into -- the one copy of the split the PyTorch driver
            // holds as x[start:start + batch]. The alternative, kept behind
            // OPENNN_DENSE_INFER_GATHER=1, is the training-style path on the
            // resident split: fill() stages a batch's row indices,
            // upload_to_device_batch_async() copies them and gathers the rows
            // into the batch's fixed buffer. OPENNN_DENSE_INFER_GRAPH also
            // supports contiguous inputs: it copies each resident slice into
            // the same device buffer before replaying the forward graph.
            const bool graph = !on_cpu && getenv("OPENNN_NO_CUDA_GRAPH") == nullptr
                               && (per_batch_gather || getenv("OPENNN_DENSE_INFER_GRAPH") != nullptr);
            forward_propagation.set_cuda_graph(graph);

            Batch device_batch(batch, &dataset, network->get_config());
            vector<Index> indices(size_t(batch), Index(0));

            const Type input_type = on_cpu ? Type::FP32
                                           : device_batch.get_inputs().front().get_type();
            const Index row_bytes = inputs_number * type_bytes(input_type);
            Buffer resident(Device::CUDA);

#ifdef OPENNN_HAS_CUDA
            if (!on_cpu)
            {
                iota(indices.begin(), indices.end(), Index(0));
                device_batch.fill(indices, dataset.get_feature_selection(),
                                  FillMode::Inference);
                device_batch.upload_to_device_batch_async(device_batch,
                                                          device::get_compute_stream());
                // Deploy the parameters for inference before the warm-up: the
                // forward pass reads the bf16 mirror, so the fp32 master is
                // released rather than kept resident beside it -- the
                // footprint the PyTorch driver reaches with
                // model.to(torch.bfloat16).
                network->upload_parameters_bf16_inference();
                network->calculate_outputs_resident(device_batch.get_inputs(),
                                                    forward_propagation, true);
            }

            if (!on_cpu && !per_batch_gather)
            {
                const Index values = samples * inputs_number;
                vector<uint16_t> inputs_bf16;
                const void* source = inputs.data();

                if (input_type == Type::BF16)
                {
                    inputs_bf16.resize(size_t(values));
                    float_2_bfloat16_host(values, inputs.data(), inputs_bf16.data());
                    source = inputs_bf16.data();
                }

                resident.resize_bytes(samples * row_bytes, Device::CUDA);
                const DeviceStream stream = device::get_compute_stream();
                device::copy_async(resident.data(), source, samples * row_bytes,
                                   device::CopyKind::HostToDevice, stream);
                device::synchronize(stream);
            }
#endif

            const auto run_pass = [&]
            {
                for (Index i = 0; i + batch <= samples; i += batch)
                {
                    if (on_cpu)
                    {
                        TensorView view(const_cast<float*>(inputs.data()) + i * inputs_number,
                                        Shape{batch, inputs_number}, Type::FP32);
                        network->forward_propagate({view}, forward_propagation,
                                                   ForwardPropagationMode::Inference);
                        sink += forward_propagation.get_outputs().as_matrix()(0, 0);
                        continue;
                    }

                    if (per_batch_gather)
                    {
                        // The CPU is about to reuse the previous upload's pinned index buffer.
                        device_batch.wait_h2d_complete();
                        for (Index k = 0; k < batch; ++k) indices[size_t(k)] = i + k;
                        device_batch.fill(indices, dataset.get_feature_selection(),
                                          FillMode::Inference);
                        // On the compute stream, so the gather orders after
                        // the previous forward pass that reads the same buffer.
                        device_batch.upload_to_device_batch_async(device_batch,
                                                                  device::get_compute_stream());
                        network->calculate_outputs_resident(device_batch.get_inputs(),
                                                           forward_propagation, false);
                    }
                    else
                    {
                        TensorView view(static_cast<char*>(resident.data()) + i * row_bytes,
                                        Shape{batch, inputs_number}, input_type, Device::CUDA);
                        if (graph)
                        {
                            // Copy the next slice into the graph's fixed input on its own stream.
                            const auto& fixed_inputs = device_batch.get_inputs();
                            device::copy_async(fixed_inputs.front().get_data(), view.get_data(),
                                               batch * row_bytes, device::CopyKind::DeviceToDevice,
                                               device::get_compute_stream());
                            network->calculate_outputs_resident(fixed_inputs, forward_propagation, false);
                        }
                        else
                            network->calculate_outputs_resident({view}, forward_propagation, false);
                    }

                    (void)forward_propagation.get_outputs();
                }

                if (!on_cpu) device::synchronize(device::get_compute_stream());
            };

            run_pass();
            run_pass();

            vector<double> times;

            // The same marks train prints, for the same reason: energy is
            // integrated between them, so process startup and data loading
            // stay outside the window as they stay outside the timing.
            const auto unix_now = []
            {
                return chrono::duration<double>(
                    chrono::system_clock::now().time_since_epoch()).count();
            };

            cout << "TIMED_START_UNIX=" << fixed << setprecision(3)
                 << unix_now() << "\n" << defaultfloat << flush;

            for (Index r = 0; r < reps; ++r)
            {
                const auto t0 = clock_type::now();
                run_pass();
                times.push_back(chrono::duration<double>(clock_type::now() - t0).count());
            }

            cout << "TIMED_END_UNIX=" << fixed << setprecision(3)
                 << unix_now() << "\n" << defaultfloat << flush;

            (void)sink;

            cout << "batch_" << batch << "_pass_times=";
            for (size_t i = 0; i < times.size(); ++i) cout << (i ? "," : "") << times[i];
            cout << "\n";

            sort(times.begin(), times.end());
            const double median_pass_s = times[times.size() / 2];

            cout << "batch_" << batch << "_samples_per_sec=" << long(double(processed) / median_pass_s)
                 << " median_pass_s=" << median_pass_s << "\n"
                 << "batch_" << batch << "_cuda_graph="
                 << (!graph ? "off"
                     : forward_propagation.cuda_graph_failed ? "failed"
                     : forward_propagation.inference_graph_exec ? "captured" : "warming")
                 << "\n" << flush;
        }
    }
    else if (mode == "capacity")
    {
        if (argc < 3) return usage();

        const Index batch = argc > 3 ? stoll(argv[3]) : 1024;
        const Options options = parse_options(argc, argv, 4);

        Configuration::instance().set(options.device, options.precision);
        cout << "baseline_rss_mib=" << resident_mb() << "\n";
        report_anonymous_baseline();
        cout << "engine=opennn\nmode=capacity\ndevice="
             << (options.device == Device::CPU ? "cpu" : "cuda")
             << "\nbatch=" << batch << "\n";

        // One attempt, then exit: an out-of-memory fault leaves the CUDA
        // context unusable, so a second attempt here would measure the wreck
        // of the first. The runner re-launches and reads the exit code.
        try
        {
            cout << "dataset_train=" << filesystem::absolute(argv[2]).string() << "\n" << flush;
        TabularDataset dataset(argv[2], ",", false, false);
            dataset.set_sample_roles("Training");
            dataset.set_variable_scalers("None");

            auto network = build(dataset.get_input_shape(), dataset.get_target_shape(), options);

            Training training(network.get(), &dataset);
            configure(training, batch)->set_maximum_epochs(1);
            training.train();
        }
        catch (const exception& error)
        {
            cout << "fits=0\nreason=" << error.what() << "\nRESULT=ERROR\n" << flush;
            return 1;
        }

        cout << "fits=1\nRESULT=OK\n" << flush;
        return 0;
    }
    else if (mode == "export")
    {
        // The network infer runs, with the same seeded weights, written as ONNX
        // for the ONNX Runtime engine (dense_ort.py): the deployment path a
        // model trained in OpenNN takes to that runtime.
        if (argc < 4) return usage();

        const Index inputs_number = stoll(argv[3]);
        Options options = parse_options(argc, argv, 4);
        options.device = Device::CPU;

        Configuration::instance().set(options.device, Type::FP32);
        const auto network = build(Shape{inputs_number}, Shape{1}, options);
        save_onnx_model(*network, argv[2]);
        cout << "parameters=" << network->get_parameters_number() << "\n";
    }
    else
    {
        return usage();
    }

    // OPENNN_MEMORY_DEBUG=1 attributes the resident set member by member.
    if (memory_debug::enabled()) memory_debug::print(cout);

    cout << "RESULT=OK\n";

    return 0;
}
