// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// Writes every forward and backward plan of a few networks to text files under
// the test temporary directory (TEST_TMPDIR when set), one per network, device
// and type: opennn_plan_dump/<network>_<device>_<type>.txt. A file holds where
// each slot, input, delta and gradient view lands in its arena and how big it
// is, the arena peaks, the pooled lifetimes that carry the early-release steps,
// and the delta layout a training context plans next to the forward slots. Two
// builds that plan alike write the same bytes, so a change to the planning is
// checked by comparing the files of the builds before and after it. On CUDA the
// plans can depend on the kernel tuning caches, which both builds then have to
// share: under ctest each build tunes into its own test_tmp, so both need the
// same OPENNN_LT_PLAN_CACHE_DIR and OPENNN_CUDNN_PLAN_CACHE_DIR. Each plan is
// also checked for what holds whatever the planning chooses.

#include "tests/common/pch.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string_view>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/memory_pool.h"
#include "opennn/core/scaling_math.h"
#include "opennn/models/models.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"

#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/pooling_layer.h"
#endif

using namespace opennn;

namespace
{

// A buffer that a plan places views in, by the name the dump gives it.
struct Region
{
    string name;
    const uint8_t* base = nullptr;
    Index bytes = 0;
};

// One network to plan: how to build it, compiled and with its frozen layers
// set, the error of the loss that trains it, and the batch sizes to plan.
struct Subject
{
    string name;
    function<unique_ptr<Network>()> build;
    Loss::Error error = Loss::Error::MeanSquaredError;
    vector<Index> batches;
    string_view fp32_layer = {};
};

// memory_debug on and empty while in scope, and as it was again on exit.
class RecordedRows
{
public:
    RecordedRows() : was_enabled(memory_debug::enabled())
    {
        memory_debug::set_enabled(true);
        memory_debug::reset();
    }

    ~RecordedRows()
    {
        memory_debug::reset();
        memory_debug::set_enabled(was_enabled);
    }

    RecordedRows(const RecordedRows&) = delete;
    RecordedRows& operator=(const RecordedRows&) = delete;

private:
    bool was_enabled;
};

class PlanDumpTest : public ::testing::Test
{
protected:
    void TearDown() override { Configuration::instance().set(Device::CPU, Type::FP32); }
};

}

static Region region_of(const string& name, const Buffer& buffer)
{
    return {name, static_cast<const uint8_t*>(buffer.data()), buffer.byte_size()};
}

static string shape_text(const Shape& shape)
{
    if (shape.empty()) return "-";

    string text;
    for (size_t i = 0; i < shape.get_rank(); ++i)
        text += (i == 0 ? "" : "x") + to_string(shape[i]);
    return text;
}

static string type_text(Type type)
{
    switch (type)
    {
    case Type::FP32: return "fp32";
    case Type::BF16: return "bf16";
    case Type::INT8: return "int8";
    case Type::Auto: return "auto";
    }
    return "unknown";
}

// Where a view starts, as a region and the offset in it, so that the text does
// not depend on the addresses a run gets.
static string locate(const void* data, const vector<Region>& regions)
{
    if (!data) return "null";

    const auto* first = static_cast<const uint8_t*>(data);
    for (const Region& region : regions)
        if (region.base && first >= region.base && first < region.base + region.bytes)
            return format("{}+{}", region.name, first - region.base);
    return "elsewhere";
}

static string view_text(const TensorView& view, const vector<Region>& regions)
{
    return format("{} bytes={} shape={} {}", locate(view.get_data(), regions), view.byte_size(),
                  shape_text(view.get_shape()), type_text(view.get_type()));
}

static bool lies_within(const TensorView& view, const Region& region)
{
    const auto* first = static_cast<const uint8_t*>(view.get_data());
    return region.base && first >= region.base && first + view.byte_size() <= region.base + region.bytes;
}

static bool overlap(const TensorView& left, const TensorView& right)
{
    if (!left.get_data() || !right.get_data() || left.empty() || right.empty()) return false;

    const auto first = reinterpret_cast<uintptr_t>(left.get_data());
    const auto second = reinterpret_cast<uintptr_t>(right.get_data());
    return first < second + uintptr_t(right.byte_size()) && second < first + uintptr_t(left.byte_size());
}

// The rows memory_debug recorded for the forward and backward planning since
// the last call, sorted, as they print the same in any order.
static string take_rows()
{
    ostringstream printed;
    memory_debug::print(printed);
    memory_debug::reset();

    constexpr string_view prefix = "[MEMORY_DEBUG] ";
    vector<string> rows;
    istringstream lines(printed.str());
    for (string line; getline(lines, line);)
    {
        if (!line.starts_with(prefix)) continue;
        const string row = line.substr(prefix.size());
        if (row.starts_with("forward") || row.starts_with("backward")) rows.push_back(row);
    }
    ranges::sort(rows);

    string text;
    for (const string& row : rows) text += "  debug " + row + "\n";
    return text;
}

static void write_network(ostream& out, const Network& network)
{
    const auto& layers = network.get_layers();
    const auto& sources = network.get_source_layers();
    const auto edges = network.get_consumer_edges();

    out << format("network layers={} first_trainable={} last_trainable={}\n", layers.size(),
                  network.get_first_trainable_layer_index(), network.get_last_trainable_layer_index());

    for (size_t i = 0; i < layers.size(); ++i)
    {
        out << format("  layer {} {} {} trainable={} sources=", i, layers[i]->get_name(),
                      layers[i]->get_label(), layers[i]->get_is_trainable() ? 1 : 0);
        for (const Index source : sources[i]) out << source << ' ';
        out << "consumers=";
        if (i < edges.size())
            for (const auto& [consumer, input] : edges[i]) out << consumer << ':' << input << ' ';
        out << '\n';
    }
}

// The network's consumer edges are its source table read the other way round.
static void expect_consumer_edges_match_sources(const Network& network)
{
    const auto& sources = network.get_source_layers();
    vector<vector<pair<size_t, size_t>>> expected(sources.size());
    for (size_t consumer = 0; consumer < sources.size(); ++consumer)
        for (size_t input = 0; input < sources[consumer].size(); ++input)
            if (sources[consumer][input] >= 0)
                expected[size_t(sources[consumer][input])].push_back({consumer, input});

    EXPECT_EQ(network.get_consumer_edges(), expected);
}

static void write_forward(ostream& out, const ForwardPropagation& forward, const vector<Region>& regions)
{
    out << format("forward batch={} training={} arena={} owns={} start={} end={} first_trainable={} "
                  "final_output_layer={} binary_logits_layer={}\n",
                  forward.batch_size, is_training(forward.mode) ? 1 : 0, forward.arena.byte_size(),
                  forward.arena.owns_memory() ? 1 : 0, forward.get_execution_start_layer(),
                  forward.get_execution_end_layer(), forward.get_first_trainable_layer(),
                  forward.get_final_output_layer(), forward.binary_logits_layer);

    for (size_t i = 0; i < forward.slots.size(); ++i)
    {
        out << format("  layer {} unwritten={} scratch_only={} relu_backward={}\n", i,
                      forward.output_may_stay_unwritten(Index(i)) ? 1 : 0,
                      forward.output_holds_only_scratch(Index(i)) ? 1 : 0,
                      i < forward.relu_backward_by_layer.size()
                          ? static_cast<int>(forward.relu_backward_by_layer[i]) : -1);

        for (size_t j = 0; j < forward.slots[i].size(); ++j)
            if (forward.slots[i][j].get_data())
                out << format("    slot {} {}\n", j, view_text(forward.slots[i][j], regions));

        if (i < forward.inputs.size())
            for (size_t j = 0; j < forward.inputs[i].size(); ++j)
                out << format("    input {} {}\n", j, view_text(forward.inputs[i][j], regions));
    }

    for (const auto& [layer, input, external] : forward.external_inputs)
        out << format("  external layer={} input={} external={}\n", layer, input, external);
}

// The layer whose slots hold `layer`'s output in the plan: itself, or, for a
// layer planned without slots, what holds its first input. A negative value is
// external input -value - 1.
static Index holder_of(const ForwardPropagation& forward, const vector<vector<Index>>& sources, Index layer)
{
    while (layer >= 0 && forward.slots[size_t(layer)].size() <= 1)
        layer = sources[size_t(layer)].empty() ? Index(-1) : sources[size_t(layer)].front();
    return layer;
}

// In a training pass an output stays until the backwards that read it: that of
// its own trainable layer, and those of the trainable readers of any layer it
// holds the output of. No later layer of the pass may write over it before.
static void expect_backward_reads_kept(const Network& network, const ForwardPropagation& forward)
{
    const auto& layers = network.get_layers();
    const auto& sources = network.get_source_layers();
    const Index end = forward.get_execution_end_layer();
    vector<bool> kept(forward.slots.size(), false);

    for (Index i = max(forward.get_first_trainable_layer(), Index(0)); i <= end; ++i)
    {
        if (layers[size_t(i)]->backward_uses_forward_output()) kept[size_t(i)] = true;

        for (size_t j = 0; j < sources[size_t(i)].size(); ++j)
            if (const Index holder = holder_of(forward, sources, sources[size_t(i)][j]);
                holder >= 0 && layers[size_t(i)]->backward_uses_input(j))
                kept[size_t(holder)] = true;
    }

    for (Index producer = 0; producer <= end; ++producer)
    {
        const vector<TensorView>& slots = forward.slots[size_t(producer)];
        if (!kept[size_t(producer)] || slots.size() <= 1 || !slots.back().get_data()) continue;

        for (Index layer = producer + 1; layer <= end; ++layer)
            for (size_t j = 1; j < forward.slots[size_t(layer)].size(); ++j)
                EXPECT_FALSE(overlap(slots.back(), forward.slots[size_t(layer)][j]))
                    << format("slot {} of layer {} lies over the output of layer {}, which a backward reads",
                              j, layer, producer);
    }
}

// Every slot lies in the arena, every input is the output of the layer holding
// it or an external input, and no layer writes over an output that a later
// layer still reads in the pass or, in training, that a backward reads.
static void expect_forward_plan_holds(const Network& network, const ForwardPropagation& forward)
{
    const auto& sources = network.get_source_layers();
    const Region arena = region_of("fp", forward.arena);
    const Index end = forward.get_execution_end_layer();
    vector<Index> last_reader(forward.slots.size(), Index(-1));

    for (Index i = 0; i <= end; ++i)
    {
        const vector<TensorView>& slots = forward.slots[size_t(i)];
        for (size_t j = 1; j < slots.size(); ++j)
        {
            if (!slots[j].get_data()) continue;
            // An output kept only as the next layer's scratch has less room than its shape.
            const bool reduced = j + 1 == slots.size() && forward.output_holds_only_scratch(i);
            EXPECT_TRUE(reduced ? locate(slots[j].get_data(), {arena}) != "elsewhere" : lies_within(slots[j], arena))
                << format("slot {} of layer {} is outside the forward arena", j, i);
        }

        for (size_t j = 0; j < sources[size_t(i)].size(); ++j)
        {
            const Index source = sources[size_t(i)][j];
            const Index holder = holder_of(forward, sources, source);
            if (holder < 0)
            {
                const tuple<size_t, size_t, size_t> external{size_t(i), j, size_t(-holder - 1)};
                EXPECT_NE(ranges::find(forward.external_inputs, external), forward.external_inputs.end())
                    << format("input {} of layer {} reads external input {}", j, i, -holder - 1);
                continue;
            }

            const TensorView& held = forward.slots[size_t(holder)].back();
            const TensorView& input = forward.inputs[size_t(i)][j];
            EXPECT_EQ(input.get_data(), held.get_data())
                << format("input {} of layer {} is not the output of layer {}", j, i, holder);
            EXPECT_EQ(input.size(), held.size()) << format("input {} of layer {}", j, i);
            last_reader[size_t(holder)] = max(last_reader[size_t(holder)], i);
        }
    }

    for (Index producer = 0; producer <= end; ++producer)
    {
        const vector<TensorView>& slots = forward.slots[size_t(producer)];
        if (slots.size() <= 1 || !slots.back().get_data() || forward.output_holds_only_scratch(producer))
            continue;

        for (Index layer = producer + 1; layer <= last_reader[size_t(producer)]; ++layer)
        {
            const vector<TensorView>& written = forward.slots[size_t(layer)];
            for (size_t j = 1; j < written.size(); ++j)
                if (j + 1 < written.size() || !forward.output_holds_only_scratch(layer))
                    EXPECT_FALSE(overlap(slots.back(), written[j]))
                        << format("slot {} of layer {} lies over the output of layer {}, which layer {} reads",
                                  j, layer, producer, last_reader[size_t(producer)]);
        }
    }

    if (is_training(forward.mode)) expect_backward_reads_kept(network, forward);
}

static void write_backward(ostream& out, const Network& network, const BackPropagation& backward,
                           const vector<Region>& regions)
{
    out << format("backward batch={} arena={} gradient={} gradient_logical={} joint_gradient={}\n",
                  backward.batch_size, backward.arena.byte_size(), backward.gradient.byte_size(),
                  backward.gradient_logical_bytes(), backward.has_joint_gradient_arena() ? 1 : 0);

    const auto& sources = network.get_source_layers();
    for (size_t i = 0; i < backward.slots.size(); ++i)
    {
        out << format("  layer {} delta {}\n", i, i < backward.output_deltas.size()
                          ? view_text(backward.output_deltas[i], regions) : string("none"));

        for (size_t j = 0; j < backward.slots[i].size(); ++j)
            if (backward.slots[i][j].get_data())
                out << format("    slot {} {}\n", j, view_text(backward.slots[i][j], regions));

        for (size_t input = 0; i < sources.size() && input < sources[i].size(); ++input)
            if (const TensorView& addend = backward.input_delta_addend(i, input); addend.get_data())
                out << format("    addend {} {}\n", input, view_text(addend, regions));
    }

    const auto& slices = backward.get_gradient_slices();
    for (size_t k = 0; k < slices.size(); ++k)
        out << format("  gradient_slice {} parameter_offset={} {}\n", k, slices[k].parameter_offset,
                      view_text(slices[k].values, regions));
}

// Every delta lies in the arena that holds the deltas: the backward's own or,
// in a training context, the forward one.
static void expect_deltas_within(const BackPropagation& backward, const Region& region)
{
    for (size_t i = 0; i < backward.output_deltas.size(); ++i)
        if (backward.output_deltas[i].get_data())
            EXPECT_TRUE(lies_within(backward.output_deltas[i], region))
                << format("the delta of layer {} is outside the {} arena", i, region.name);

    for (size_t i = 0; i < backward.slots.size(); ++i)
        for (size_t j = 0; j < backward.slots[i].size(); ++j)
            if (backward.slots[i][j].get_data())
                EXPECT_TRUE(lies_within(backward.slots[i][j], region))
                    << format("backward slot {} of layer {} is outside the {} arena", j, i, region.name);
}

// What `plan` writes under `title`, followed by the rows it recorded, or why it
// could not plan. Returns the text without the rows.
static string write_pass(ostream& out, const string& title, const function<string()>& plan)
{
    const RecordedRows recorded;
    string text;
    try
    {
        text = plan();
    }
    catch (const exception& error)
    {
        text = format("  threw {}\n", error.what());
        ADD_FAILURE() << title << " threw: " << error.what();
    }
    out << "-- " << title << '\n' << text << take_rows();
    return text;
}

static string plan_context(Network& network, Loss& loss, Index batch, bool pre_scaled, bool joint_gradient)
{
    const TrainingContext context(batch, loss, pre_scaled, nullptr, joint_gradient);
    const vector<Region> regions{region_of("fp", context.forward.arena), region_of("bp", context.backward.arena),
                                 region_of("grad", context.backward.gradient)};

    ostringstream text;
    write_forward(text, context.forward, regions);
    write_backward(text, network, context.backward, regions);

    expect_forward_plan_holds(network, context.forward);
    EXPECT_EQ(context.backward.arena.byte_size(), 0) << "a training context plans its deltas in the forward arena";
    expect_deltas_within(context.backward, regions.front());
    return text.str();
}

// Every plan of the subject on the current configuration: inference with and
// without pre-scaled inputs, a training forward pass and a backward pass on
// their own, the delta layout, and the training contexts.
static string plan_subject(const Subject& subject)
{
    ostringstream out;
    const bool expect_rejection = !subject.fp32_layer.empty()
                               && Configuration::instance().resolve().training_type == Type::BF16;
    unique_ptr<Network> network;
    try
    {
        network = subject.build();
    }
    catch (const exception& error)
    {
        if (expect_rejection)
        {
            const string reason = format("{} layer supports FP32 activations only", subject.fp32_layer);
            EXPECT_TRUE(string_view(error.what()).starts_with(reason)) << error.what();
        }
        else
            ADD_FAILURE() << subject.name << " did not build: " << error.what();
        return format("build threw {}\n", error.what());
    }

    EXPECT_FALSE(expect_rejection) << subject.fp32_layer << " unexpectedly accepted BF16";
    write_network(out, *network);
    expect_consumer_edges_match_sources(*network);

    Loss loss(network.get(), nullptr);
    loss.set_error(subject.error);
    const Index last_read = loss.get_last_read_layer_index();
    const bool skips_first = network->get_layers().front()->skip_for_pre_scaled_input();
    out << format("loss last_read={}\n", last_read);

    for (const Index batch : subject.batches)
    {
        SCOPED_TRACE(format("batch {}", batch));
        out << format("== batch {}\n", batch);

        for (const bool pre_scaled : {false, true})
            if (!pre_scaled || skips_first)
                write_pass(out, format("inference pre_scaled={}", pre_scaled ? 1 : 0), [&]
                {
                    const ForwardPropagation forward(batch, network.get(), ForwardPropagationMode::Inference,
                                                     {}, pre_scaled);
                    ostringstream text;
                    write_forward(text, forward, {region_of("fp", forward.arena)});
                    expect_forward_plan_holds(*network, forward);
                    return text.str();
                });

        write_pass(out, "training forward", [&]
        {
            const ForwardPropagation forward(batch, network.get(), ForwardPropagationMode::Training,
                                             {}, false, last_read);
            ostringstream text;
            write_forward(text, forward, {region_of("fp", forward.arena)});
            expect_forward_plan_holds(*network, forward);
            return text.str();
        });

        write_pass(out, "backward", [&]
        {
            const BackPropagation backward(batch, loss);
            const vector<Region> regions{region_of("bp", backward.arena), region_of("grad", backward.gradient)};
            ostringstream text;
            write_backward(text, *network, backward, regions);
            expect_deltas_within(backward, regions.front());
            return text.str();
        });

        write_pass(out, "delta layout", [&]
        {
            const vector<MemoryPoolEntry> lifetimes = BackPropagation::make_co_planned_lifetimes(loss, batch);
            string text = format("  entries={}\n", lifetimes.size());
            for (size_t k = 0; k < lifetimes.size(); ++k)
            {
                const MemoryPoolEntry& entry = lifetimes[k];
                text += format("  entry {} bytes={} first={} last={}\n", k, entry.bytes,
                               entry.first_step, entry.last_step);
                EXPECT_GE(entry.bytes, 0);
                EXPECT_LE(entry.first_step, entry.last_step) << format("delta entry {}", k);
            }
            return text;
        });

        for (const bool pre_scaled : {false, true})
            for (const bool joint_gradient : {false, true})
            {
                if (pre_scaled && (!skips_first || joint_gradient)) continue;

                const string title = format("training context pre_scaled={} joint_gradient={}",
                                            pre_scaled ? 1 : 0, joint_gradient ? 1 : 0);
                const string planned = write_pass(out, title, [&]
                    { return plan_context(*network, loss, batch, pre_scaled, joint_gradient); });

                string replanned;
                try
                {
                    replanned = plan_context(*network, loss, batch, pre_scaled, joint_gradient);
                }
                catch (const exception& error)
                {
                    replanned = format("  threw {}\n", error.what());
                }
                EXPECT_EQ(replanned, planned) << title << " planned twice differs";
            }
    }

    return out.str();
}

static void dump_subjects(const string& configuration, const vector<Subject>& subjects)
{
    const filesystem::path directory = filesystem::path(::testing::TempDir()) / "opennn_plan_dump";
    filesystem::create_directories(directory);

    for (const Subject& subject : subjects)
    {
        SCOPED_TRACE(subject.name);
        const string text = plan_subject(subject);
        const filesystem::path file = directory / format("{}_{}.txt", subject.name, configuration);
        ofstream stream(file, ios::binary);
        stream << text;
        EXPECT_TRUE(stream.good()) << "could not write " << file.string();
        cout << "[plan dump] " << file.string() << '\n';
    }
}

static void freeze(Network& network, Index first, Index last)
{
    for (Index layer = first; layer < last; ++layer)
        network.get_layer(layer)->set_is_trainable(false);
}

// Scaling, Dense 3 -> 6 -> 5 -> 4 -> 2, and the Unscaling and Clamping after
// the layer the loss reads.
static unique_ptr<Network> build_approximation(const string& activation)
{
    return make_unique<ApproximationNetwork>(Shape{3}, Shape{6, 5, 4}, Shape{2}, activation);
}

// Layer 0 reaches an addition through a flatten layer, which has no slots, and
// through the Dense layer 2.
static unique_ptr<Network> build_flatten_branch()
{
    auto network = make_unique<Network>();
    const Index stem = network->add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    const Index flat = network->add_layer(make_unique<Flatten>(Shape{4}), {stem});
    const Index right = network->add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{4}, "Tanh"), {stem});
    const Index sum = network->add_layer(make_unique<Addition>(Shape{4}), {flat, right});
    network->add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"), {sum});
    network->compile();
    return network;
}

// A ReLU layer feeding a one-output layer, which CUDA fuses at compile time.
static unique_ptr<Network> build_relu_head()
{
    auto network = make_unique<Network>();
    network->add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "Tanh"));
    network->add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{4}, "ReLU"));
    network->add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{1}, "Identity"));
    network->compile();
    return network;
}

#ifndef OPENNN_NO_VISION

// A scaled 16x16 image, a stem convolution and a residual block of two, a 2x2
// max pooling, a 1x1 pooling and a flatten layer that plan no slots, and Dense
// layers joined by a second addition.
static unique_ptr<Network> build_residual_cnn()
{
    auto network = make_unique<Network>();
    network->add_layer(make_unique<Scaling>(Scaling::Direction::Direct, Shape{16, 16, 3}, "scaling"), {-1});
    const Index stem = network->add_layer(make_unique<Convolutional>(
        Shape{16, 16, 3}, Shape{3, 3, 3, 8}, "ReLU", Shape{1, 1}, "Same", BatchNormalization::Yes, "stem"));
    const Index branch = network->add_layer(make_unique<Convolutional>(
        Shape{16, 16, 8}, Shape{3, 3, 8, 8}, "ReLU", Shape{1, 1}, "Same", BatchNormalization::Yes, "branch_1"));
    const Index closing = network->add_layer(make_unique<Convolutional>(
        Shape{16, 16, 8}, Shape{3, 3, 8, 8}, "Identity", Shape{1, 1}, "Same", BatchNormalization::Yes, "branch_2"),
        {branch});
    network->add_layer(make_unique<Addition>(Shape{16, 16, 8}, "residual"), {stem, closing});
    network->add_layer(make_unique<Pooling>(Shape{16, 16, 8}, Shape{2, 2}, Shape{2, 2}, Shape{0, 0},
                                            PoolingMethod::MaxPooling, "pool"));
    network->add_layer(make_unique<Pooling>(Shape{8, 8, 8}, Shape{1, 1}, Shape{1, 1}, Shape{0, 0},
                                            PoolingMethod::MaxPooling, "identity_pool"));
    network->add_layer(make_unique<Flatten>(Shape{8, 8, 8}, "flatten"));
    const Index hidden = network->add_layer(make_unique<opennn::Dense>(
        Shape{512}, Shape{16}, "ReLU", BatchNormalization::No, "hidden"));
    const Index side = network->add_layer(make_unique<opennn::Dense>(
        Shape{16}, Shape{16}, "Identity", BatchNormalization::No, "side"));
    network->add_layer(make_unique<Addition>(Shape{16}, "join"), {hidden, side});
    network->add_layer(make_unique<opennn::Dense>(Shape{16}, Shape{2}, "Identity", BatchNormalization::No, "output"));
    network->compile();
    return network;
}

static unique_ptr<Network> build_yolo_v11n()
{
    return make_unique<Yolo>(Shape{64, 64, 3}, 2, vector<std::array<float, 2>>(9, {0.1f, 0.1f}), 2,
                             Yolo::Backbone::CSPDarknet53v11, Yolo::ClassActivation::Sigmoid,
                             Yolo::HeadStyle::FPNv8, Yolo::BodyActivation::SiLU, true, 16, Yolo::ModelSize::n);
}

#endif

static vector<Subject> subjects()
{
    vector<Subject> list{
        {"mlp_hole", []
         {
             auto network = build_approximation("ReLU");
             freeze(*network, 2, 3);
             return network;
         }, Loss::Error::MeanSquaredError, {1, 3}},
        {"mlp_frozen_prefix", []
         {
             auto network = build_approximation("Tanh");
             dynamic_cast<Scaling&>(*network->get_layer(Index(0))).set_scalers(ScalerMethod::None);
             freeze(*network, 1, 2);
             return network;
         }, Loss::Error::MeanSquaredError, {1, 3}},
        {"dense_flatten_branch", []
         {
             auto network = build_flatten_branch();
             freeze(*network, 0, 1);
             return network;
         }, Loss::Error::MeanSquaredError, {1, 3}},
        {"dense_relu_head", [] { return build_relu_head(); }, Loss::Error::MeanSquaredError, {1, 3}}};

    // On the host the first LSTM runs the GEMM path, which keeps its gates for
    // the backward only, and the second the per-sample kernels.
    list.push_back({"lstm_forecasting", []() -> unique_ptr<Network>
                    {
                        return make_unique<ForecastingNetwork>(Shape{4, 2}, Shape{100, 6}, Shape{1},
                                                               ForecastingNetwork::Cell::LSTM);
                    }, Loss::Error::MeanSquaredError, {1, 3}});

#ifndef OPENNN_NO_VISION
    list.push_back({"residual_cnn", [] { return build_residual_cnn(); }, Loss::Error::MeanSquaredError, {1, 3}});
    list.push_back({"residual_cnn_frozen_stem", []
                    {
                        auto network = build_residual_cnn();
                        freeze(*network, 1, 3);
                        return network;
                    }, Loss::Error::MeanSquaredError, {1, 3}});
    list.push_back({"residual_cnn_recomputed", []
                    {
                        auto network = build_residual_cnn();
                        network->set_training_activation_recomputation(true);
                        return network;
                    }, Loss::Error::MeanSquaredError, {1, 3}});
    list.push_back({"resnet18", []() -> unique_ptr<Network>
                    { return make_unique<ResNet>(ResNet::Depth::D18, Shape{32, 32, 3}, Shape{3}); },
                    Loss::Error::MeanSquaredError, {2}});
    list.push_back({"transformer", []() -> unique_ptr<Network>
                    { return make_unique<Transformer>(4, 4, 16, 16, 8, 2, 16, 1); },
                    Loss::Error::CrossEntropy3d, {1, 3}});
    list.push_back({"transformer_frozen_embeddings", []() -> unique_ptr<Network>
                    {
                        unique_ptr<Network> network = make_unique<Transformer>(4, 4, 16, 16, 8, 2, 16, 1);
                        freeze(*network, 0, 4);
                        return network;
                    }, Loss::Error::CrossEntropy3d, {1, 3}});
    list.push_back({"yolo_v11n", [] { return build_yolo_v11n(); }, Loss::Error::Yolo, {2}, "Concatenation"});
    list.push_back({"yolo_v11n_frozen_backbone", []
                    {
                        unique_ptr<Network> network = build_yolo_v11n();
                        const auto& layers = network->get_layers();
                        const auto head = ranges::find_if(layers, [](const unique_ptr<Layer>& layer)
                            { return layer->get_name() == "DetectionV8"; });
                        freeze(*network, 0, Index(head - layers.begin()));
                        return network;
                    }, Loss::Error::Yolo, {2}, "Concatenation"});
    list.push_back({"yolo_tiny_single", []() -> unique_ptr<Network>
                    {
                        return make_unique<Yolo>(Shape{64, 64, 3}, 2, vector<std::array<float, 2>>(3, {0.1f, 0.1f}), 2,
                                                 Yolo::Backbone::DarknetTiny, Yolo::ClassActivation::Softmax,
                                                 Yolo::HeadStyle::Single, Yolo::BodyActivation::ReLU);
                    }, Loss::Error::Yolo, {2}, "Detection"});
#endif

    return list;
}

TEST_F(PlanDumpTest, WritesEveryPlanOnTheCpu)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    dump_subjects("cpu_fp32", subjects());
}

TEST_F(PlanDumpTest, WritesEveryPlanOnCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        SCOPED_TRACE(type == Type::FP32 ? "FP32" : "BF16");
        Configuration::instance().set(Device::CUDA, type);
        dump_subjects(type == Type::FP32 ? "cuda_fp32" : "cuda_bf16", subjects());
    }
}

namespace
{

// A head on the first layers of a compiled backbone, whose consumer edges are
// checked before the compile that rebuilds them.
class HeadOnBackbone final : public Network
{
public:
    HeadOnBackbone(Network& backbone, Index last_layer)
    {
        extend_from(backbone, last_layer, [&]
        {
            add_layer(make_unique<Addition>(Shape{4}), {0, last_layer});
            add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
            expect_consumer_edges_match_sources(*this);
            compile();
        });
    }
};

}

// The consumer edges follow the source table through the changes no compile
// follows: added layers, a network taken over or cleared, a backbone cut for a
// new head.
TEST_F(PlanDumpTest, ConsumerEdgesFollowTheSourceTable)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{4}, "Tanh"), {-2});
    network.add_layer(make_unique<Addition>(Shape{4}), {0, 1});
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
    expect_consumer_edges_match_sources(network);

    Network taken;
    taken.steal_from(network);
    expect_consumer_edges_match_sources(taken);
    expect_consumer_edges_match_sources(network);

    taken.compile();
    HeadOnBackbone extended(taken, 2);
    expect_consumer_edges_match_sources(extended);

    extended.clear();
    expect_consumer_edges_match_sources(extended);
    extended.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{2}, "Identity"));
    expect_consumer_edges_match_sources(extended);
}

namespace
{

// A view of its input, as a Flatten layer is, but whose backward reads neither
// its input nor its output, as no shipped layer planned without slots does.
class BlindView final : public Layer
{
public:
    explicit BlindView(const Shape& shape)
        : Layer(LayerType::Flatten)
    {
        input_shape = shape;
        set_label("blind_view");
    }

    bool accepts_input_rank(Index rank) const override { return rank == 1; }
    Shape get_output_shape() const override { return input_shape; }
    vector<TensorSpec> get_forward_specs(Index) const override { return {}; }
    vector<TensorSpec> get_backward_specs(Index) const override { return {}; }
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return false; }
};

}

// The first Dense layer reaches the second through that view, and the second's
// backward reads its input: every training plan keeps the first one's output,
// and no later layer of the pass writes over it.
TEST_F(PlanDumpTest, KeepsAnOutputABackwardReadsThroughAView)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    plan_subject({"blind_view", []
        {
            auto network = make_unique<Network>();
            network->add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{8}, "Identity"));
            network->add_layer(make_unique<BlindView>(Shape{8}));
            for (const Index outputs : {8, 8, 2})
                network->add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{outputs}, "Identity"));
            network->compile();
            return network;
        }, Loss::Error::MeanSquaredError, {1, 3}});
}
