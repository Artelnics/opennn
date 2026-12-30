// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#ifndef OPENNN_NO_VISION

#include "opennn/core/device_backend.h"
#include "opennn/training/loss.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/tensor_types.h"
#include "opennn/training/kernel_losses.cuh"
#endif

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace opennn;

namespace
{

// One anchor-free head's outputs and target slots on the host.
struct V8Case
{
    YoloV8Head head;
    vector<float> output;
    vector<float> targets;

    float* cell(int image, int cell_index) { return output.data() + (Index(image) * head.cells() + cell_index) * head.channels(); }
    float* slot(int image, int slot_index) { return targets.data() + (Index(image) * head.slots + slot_index) * 5; }

    float loss(float* delta, const YoloLambdas& lambdas = {}) const
    {
        const float* data = output.data();
        return yolo_v8_kernel(&head, &data, &delta, 1, targets.data(), lambdas);
    }
};

V8Case make_case(int batch, int grid, int bins, int classes, int slots)
{
    V8Case c{{batch, grid, bins, classes, slots}, {}, {}};
    c.output.assign(size_t(batch) * size_t(c.head.cells() * c.head.channels()), 0.0f);
    c.targets.assign(size_t(batch) * size_t(slots) * 5, 0.0f);
    return c;
}

// Deterministic values in [0, 1): fractional parts of multiples of the golden ratio.
float fraction(Index k)
{
    const float x = 0.6180340f * float(k + 1);
    return x - std::floor(x);
}

float sigmoid(float z) { return 1.0f / (1.0f + std::exp(-z)); }

// Varied outputs: R = 1 boxes near the cell, R > 1 logits in [-2, 2], probabilities in (0.05, 0.95).
void fill_outputs(V8Case& c)
{
    const int box_channels = 4 * c.head.bins;
    for (size_t i = 0; i < c.output.size(); ++i)
    {
        const int channel = int(i % size_t(c.head.channels()));
        const float r = fraction(Index(i));
        c.output[i] = channel >= box_channels ? 0.05f + 0.9f * r
                    : c.head.bins > 1         ? 4.0f * r - 2.0f
                    : channel < 2             ? r
                                              : 0.1f + 0.5f * r;
    }
}

// The cells of an image whose owner class delta is negative, -q (1 - p), and whose other
// class deltas are p: the cells the given class owns.
vector<int> owned_cells(const V8Case& c, const vector<float>& delta, int image, int owner_class)
{
    vector<int> cells;
    const int box_channels = 4 * c.head.bins;
    for (int cell = 0; cell < c.head.cells(); ++cell)
    {
        const float* d = delta.data() + (Index(image) * c.head.cells() + cell) * c.head.channels() + box_channels;
        if (d[owner_class] < 0.0f) cells.push_back(cell);
    }
    return cells;
}

bool same_bits(const vector<float>& a, const vector<float>& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Boxes of up to about half the image in every slot but the last: they overlap, crowd the ten
// places of a box and share cells between slots.
V8Case crowded_case(int batch, int grid, int bins, int classes, int slots)
{
    V8Case c = make_case(batch, grid, bins, classes, slots);
    fill_outputs(c);
    for (int image = 0; image < batch; ++image)
        for (int s = 0; s + 1 < slots; ++s)
        {
            float* g = c.slot(image, s);
            const Index k = Index(image) * 17 + s * 5;
            g[0] = 0.1f + 0.8f * fraction(k);
            g[1] = 0.1f + 0.8f * fraction(k + 1);
            g[2] = 0.05f + 0.5f * fraction(k + 2);
            g[3] = 0.05f + 0.5f * fraction(k + 3);
            g[4] = float(1 + (s + image) % classes);
        }
    return c;
}

// Two heads of one batch that read the same targets: a crowded 12 x 12 grid and a 6 x 6 one.
vector<V8Case> two_heads(int bins)
{
    vector<V8Case> heads{crowded_case(2, 12, bins, 4, 6), make_case(2, 6, bins, 4, 6)};
    fill_outputs(heads.back());
    heads.back().targets = heads.front().targets;
    return heads;
}

// The error over the batch of heads that all read the first head's targets, and their deltas.
struct LossRun
{
    float error = 0.0f;
    vector<vector<float>> deltas;
};

// One CPU call over the heads, each delta poisoned with NaN beforehand.
LossRun cpu_loss(const vector<V8Case>& heads, const YoloLambdas& lambdas = {})
{
    vector<YoloV8Head> shapes;
    vector<const float*> outputs;
    LossRun run;
    for (const V8Case& c : heads)
    {
        shapes.push_back(c.head);
        outputs.push_back(c.output.data());
        run.deltas.emplace_back(c.output.size(), numeric_limits<float>::quiet_NaN());
    }
    vector<float*> deltas;
    for (vector<float>& delta : run.deltas) deltas.push_back(delta.data());
    run.error = yolo_v8_kernel(shapes.data(), outputs.data(), deltas.data(), int(heads.size()),
                               heads.front().targets.data(), lambdas)
              / float(heads.front().head.batch);
    return run;
}

}

// Equal IoUs, exact in binary, go to the lower cell, and a box twice in the targets to the
// lower slot.
TEST(YoloV8Loss, TiesGoToTheLowerCellAndSlot)
{
    for (const int bins : {1, 16})
    {
        SCOPED_TRACE("bins " + to_string(bins));
        V8Case c = make_case(1, 8, bins, 2, 4);
        for (int cell = 0; cell < c.head.cells(); ++cell)
        {
            float* o = c.cell(0, cell);
            if (bins == 1) { o[0] = 0.5f; o[1] = 0.5f; o[2] = 0.25f; o[3] = 0.25f; }
            o[4 * bins] = 0.5f;
            o[4 * bins + 1] = 0.5f;
        }
        const float box[5] = {0.5f, 0.5f, 1.0f, 1.0f, 1.0f};
        std::copy_n(box, 5, c.slot(0, 0));
        std::copy_n(box, 5, c.slot(0, 3));
        c.slot(0, 3)[4] = 2.0f;

        vector<float> delta(c.output.size());
        c.loss(delta.data());

        const vector<int> expected = bins == 1 ? vector<int>{9, 10, 11, 12, 13, 14, 17, 18, 19, 20}
                                               : vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        EXPECT_EQ(owned_cells(c, delta, 0, 0), expected);
        EXPECT_TRUE(owned_cells(c, delta, 0, 1).empty());
    }
}

// A NaN class field is an empty slot, and a class field past the head's matches no class.
TEST(YoloV8Loss, InvalidClassFieldsFollowTheSlotRules)
{
    V8Case c = make_case(2, 6, 4, 3, 3);
    fill_outputs(c);
    const float boxes[2][5] = {{0.45f, 0.5f, 0.5f, 0.4f, 2.0f}, {0.6f, 0.4f, 0.3f, 0.5f, 1.0f}};
    for (int image = 0; image < 2; ++image)
        for (int s = 0; s < 2; ++s) std::copy_n(boxes[s], 5, c.slot(image, s));

    vector<float> empty_delta(c.output.size());
    V8Case empty = c;
    std::fill_n(empty.slot(1, 1), 5, 0.0f);
    const float empty_error = empty.loss(empty_delta.data());

    V8Case nan_class = c;
    nan_class.slot(1, 1)[4] = numeric_limits<float>::quiet_NaN();
    vector<float> nan_delta(c.output.size());
    EXPECT_EQ(nan_class.loss(nan_delta.data()), empty_error);
    EXPECT_TRUE(same_bits(nan_delta, empty_delta));

    V8Case no_class = c;
    no_class.slot(0, 0)[4] = float(c.head.classes + 1);
    const float no_class_error = no_class.loss(nullptr);
    for (const float field : {float(c.head.classes + 5), 1e20f})
    {
        V8Case past = c;
        past.slot(0, 0)[4] = field;
        EXPECT_EQ(past.loss(nullptr), no_class_error);
    }
}

// A NaN centre with a finite size still has candidates; its DFL targets are NaN, and so is the
// error, without a read out of bounds.
TEST(YoloV8Loss, NanCentreGivesNanError)
{
    V8Case c = make_case(1, 5, 16, 2, 2);
    fill_outputs(c);
    const float box[5] = {numeric_limits<float>::quiet_NaN(), 0.5f, 0.4f, 0.4f, 1.0f};
    std::copy_n(box, 5, c.slot(0, 0));

    vector<float> delta(c.output.size());
    EXPECT_TRUE(std::isnan(c.loss(delta.data())));
}

// The deltas are those of the error: box outputs and DFL logits directly, class probabilities
// through their logits. The class term of an owner holds its IoU as a constant target, so the
// box check leaves it out.
TEST(YoloV8Loss, GradientMatchesFiniteDifferences)
{
    for (const int bins : {1, 4})
        for (const float gamma : {0.0f, 1.5f})
        {
            SCOPED_TRACE("bins " + to_string(bins) + " gamma " + to_string(gamma));
            V8Case c = make_case(2, 4, bins, 2, 2);
            const float boxes[2][5] = {{0.40f, 0.45f, 0.42f, 0.36f, 1.0f}, {0.60f, 0.55f, 0.38f, 0.44f, 2.0f}};
            for (int image = 0; image < 2; ++image) std::copy_n(boxes[image], 5, c.slot(image, 0));

            // Boxes a little off their targets and of about their shape, so that no edge sits on a
            // kink and the aspect term, whose weight the gradient holds constant, stays negligible.
            vector<float> logits(c.output.size(), 0.0f);
            for (int image = 0; image < 2; ++image)
                for (int cell = 0; cell < c.head.cells(); ++cell)
                {
                    float* o = c.cell(image, cell);
                    const float* g = boxes[image];
                    const int column = cell % c.head.grid, row = cell / c.head.grid;
                    const float jitter = 0.04f * (fraction(Index(image) * 97 + cell) - 0.5f);
                    if (bins == 1)
                    {
                        o[0] = g[0] * float(c.head.grid) - float(column) + 0.07f + jitter;
                        o[1] = g[1] * float(c.head.grid) - float(row) - 0.05f + jitter;
                        o[2] = g[2] * 0.8f;
                        o[3] = g[3] * 0.8f;
                    }
                    else
                    {
                        float distance[4];
                        yolo_dfl_targets(g, column, row, c.head.grid, bins, distance);
                        for (int side = 0; side < 4; ++side)
                            for (int i = 0; i < bins; ++i)
                            {
                                const float offset = float(i) - distance[side] - 0.15f - jitter;
                                o[side * bins + i] = -0.8f * offset * offset;
                            }
                    }
                    for (int k = 0; k < c.head.classes; ++k)
                    {
                        const float z = 3.0f * fraction(Index(image) * 131 + cell * 7 + k) - 1.5f;
                        logits[size_t((Index(image) * c.head.cells() + cell) * c.head.channels() + 4 * bins + k)] = z;
                        o[4 * bins + k] = sigmoid(z);
                    }
                }

            const YoloLambdas box_lambdas{.giou = 5.0f, .dfl = 1.5f, .noobj = 0.5f, .cls = 0.0f,
                                          .focal_gamma = gamma, .obj_focal_gamma = 0.0f};
            const YoloLambdas class_lambdas{.giou = 5.0f, .dfl = 1.5f, .noobj = 0.5f, .cls = 1.0f,
                                            .focal_gamma = gamma, .obj_focal_gamma = 0.0f};
            vector<float> box_delta(c.output.size()), class_delta(c.output.size());
            c.loss(box_delta.data(), box_lambdas);
            c.loss(class_delta.data(), class_lambdas);

            constexpr float step = 1e-2f;
            const float inv_batch = 1.0f / float(c.head.batch);
            float worst = 0.0f;
            for (size_t i = 0; i < c.output.size(); ++i)
            {
                const bool class_channel = int(i % size_t(c.head.channels())) >= 4 * bins;
                const YoloLambdas& lambdas = class_channel ? class_lambdas : box_lambdas;
                const float original = c.output[i];
                const auto error_at = [&](float offset)
                {
                    c.output[i] = class_channel ? sigmoid(logits[i] + offset) : original + offset;
                    const float error = c.loss(nullptr, lambdas);
                    c.output[i] = original;
                    return error;
                };
                const float numerical = (error_at(step) - error_at(-step)) / (2.0f * step) * inv_batch;
                const float analytical = class_channel ? class_delta[i] : box_delta[i];
                worst = std::max(worst, std::abs(numerical - analytical) / std::max(std::abs(analytical), 1e-2f));
            }
            EXPECT_LT(worst, 2e-2f);
        }
}

// Each image's terms add in cell order and the images in order, so that the thread count changes
// nothing, and every channel's delta is written, so that a delta buffer needs no clearing. The
// error does not depend on whether the deltas are asked for. Sixteen images give up to sixteen
// threads an image each; a team of one thread has nothing to compare.
TEST(YoloV8Loss, ResultIsIndependentOfThreadsAndDeltas)
{
    const int threads = get_threads_number();
    if (threads < 2) GTEST_SKIP() << "The CPU team has one thread.";

    V8Case c = crowded_case(16, 20, 16, 5, 6);

    vector<float> parallel_delta(c.output.size(), numeric_limits<float>::quiet_NaN());
    const float parallel_error = c.loss(parallel_delta.data());

    set_threads_number(1);
    vector<float> serial_delta(c.output.size(), numeric_limits<float>::quiet_NaN());
    const float serial_error = c.loss(serial_delta.data());
    set_threads_number(threads);

    EXPECT_EQ(serial_error, parallel_error);
    EXPECT_TRUE(same_bits(serial_delta, parallel_delta));
    EXPECT_TRUE(std::isfinite(parallel_error));
    for (const float d : parallel_delta) ASSERT_TRUE(std::isfinite(d));
    EXPECT_EQ(c.loss(nullptr), parallel_error);
}

// One call over two heads gives each head the deltas of a call of its own, and the sum of their
// errors.
TEST(YoloV8Loss, OneCallCoversSeveralHeads)
{
    const vector<V8Case> heads = two_heads(16);
    const LossRun together = cpu_loss(heads);

    float separate_error = 0.0f;
    for (size_t h = 0; h < heads.size(); ++h)
    {
        vector<float> delta(heads[h].output.size());
        separate_error += heads[h].loss(delta.data());
        EXPECT_TRUE(same_bits(together.deltas[h], delta));
    }
    EXPECT_FLOAT_EQ(together.error, separate_error / float(heads.front().head.batch));
}

#ifdef OPENNN_HAS_CUDA

static Buffer to_device(const vector<float>& host)
{
    Buffer buffer(Device::CUDA);
    const Index bytes = Index(host.size() * sizeof(float));
    buffer.resize_bytes(bytes, Device::CUDA);
    device::copy_async(buffer.data(), host.data(), bytes, device::CopyKind::HostToDevice,
                       device::get_compute_stream());
    return buffer;
}

// The CUDA error over the batch and, with deltas, the deltas of heads that all read the first
// head's targets, each poisoned with NaN beforehand.
static LossRun cuda_loss(const vector<V8Case>& heads, bool with_deltas, const YoloLambdas& lambdas = {})
{
    const auto stream = device::get_compute_stream();
    vector<YoloV8Head> shapes;
    vector<Buffer> outputs, deltas;
    vector<const float*> output_pointers;
    vector<float*> delta_pointers;
    for (const V8Case& c : heads)
    {
        shapes.push_back(c.head);
        outputs.push_back(to_device(c.output));
        deltas.push_back(to_device(vector<float>(c.output.size(), numeric_limits<float>::quiet_NaN())));
        output_pointers.push_back(outputs.back().as<float>());
        delta_pointers.push_back(with_deltas ? deltas.back().as<float>() : nullptr);
    }
    const Buffer targets = to_device(heads.front().targets);
    Buffer workspace(Device::CUDA);
    workspace.resize_bytes(yolo_v8_workspace_bytes(shapes.data(), int(shapes.size())), Device::CUDA);

    yolo_v8_loss_cuda(shapes.data(), output_pointers.data(), delta_pointers.data(), int(shapes.size()),
                      targets.as<float>(), workspace.data(), lambdas, workspace.as<float>());

    LossRun run;
    device::copy_async(&run.error, workspace.data(), Index(sizeof(float)), device::CopyKind::DeviceToHost, stream);
    for (size_t h = 0; h < heads.size(); ++h)
    {
        run.deltas.emplace_back(heads[h].output.size());
        device::copy_async(run.deltas.back().data(), deltas[h].data(), deltas[h].byte_size(),
                           device::CopyKind::DeviceToHost, stream);
    }
    device::synchronize(stream);
    return run;
}

// At most nine candidate cells a box and no two boxes of an image overlapping, so that every
// candidate is its box's owner whatever the rounding of the predicted boxes.
static V8Case separated_case(int bins)
{
    V8Case c = make_case(2, 10, bins, 3, 4);
    fill_outputs(c);
    const float centres[3][2] = {{0.25f, 0.25f}, {0.75f, 0.3f}, {0.45f, 0.75f}};
    for (int image = 0; image < 2; ++image)
        for (int s = 0; s < 3; ++s)
        {
            float* g = c.slot(image, s);
            g[0] = centres[s][0] + 0.02f * float(image);
            g[1] = centres[s][1];
            g[2] = 0.2f + 0.08f * fraction(Index(image) * 7 + s);
            g[3] = 0.2f + 0.08f * fraction(Index(image) * 7 + s + 3);
            g[4] = float(1 + s);
        }
    return c;
}

// The kernels run the CPU's functions. With one bin every assignment is the CPU's, and so, without
// focusing, is every class delta to the bit; the rest agrees to rounding. Two heads of one batch
// check that each keeps its own cells.
TEST(YoloV8Loss, CudaMatchesCpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    for (const int bins : {1, 16})
        for (const float gamma : {0.0f, 1.5f})
        {
            SCOPED_TRACE("bins " + to_string(bins) + " gamma " + to_string(gamma));
            const vector<V8Case> heads = bins == 1 ? two_heads(bins) : vector<V8Case>{separated_case(bins)};
            const YoloLambdas lambdas{.focal_gamma = gamma};
            const LossRun cuda = cuda_loss(heads, true, lambdas);
            const LossRun cpu = cpu_loss(heads, lambdas);

            for (size_t h = 0; h < heads.size(); ++h)
            {
                float worst = 0.0f;
                int class_bits = 0;
                for (size_t i = 0; i < cpu.deltas[h].size(); ++i)
                {
                    const float expected = cpu.deltas[h][i];
                    const float other = cuda.deltas[h][i];
                    worst = std::max(worst, std::abs(other - expected) / std::max(std::abs(expected), 1e-2f));
                    if (int(i % size_t(heads[h].head.channels())) >= 4 * bins && other != expected) ++class_bits;
                }
                EXPECT_LT(worst, 1e-4f);
                if (bins == 1 && gamma == 0.0f) EXPECT_EQ(class_bits, 0);
            }
            EXPECT_NEAR(cuda.error, cpu.error, 1e-4f * std::abs(cpu.error));
        }
}

// Two runs agree to the bit, every delta is written and the error does not depend on whether the
// deltas are asked for.
TEST(YoloV8Loss, CudaRunsAreRepeatableAndComplete)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const vector<V8Case> heads{crowded_case(3, 20, 16, 5, 6)};
    const LossRun first = cuda_loss(heads, true);
    const LossRun second = cuda_loss(heads, true);

    EXPECT_EQ(first.error, second.error);
    EXPECT_TRUE(same_bits(first.deltas[0], second.deltas[0]));
    EXPECT_TRUE(std::isfinite(first.error));
    for (const float d : first.deltas[0]) ASSERT_TRUE(std::isfinite(d));
    EXPECT_EQ(cuda_loss(heads, false).error, first.error);
}

#endif

#endif
