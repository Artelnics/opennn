// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/convolution_kernel.h"

#include "opennn/core/cuda/cudnn_frontend_utilities.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/cutlass_conv.cuh"
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_linear.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#endif
#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/profiler.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_operations.h"

namespace opennn
{

#ifdef OPENNN_HAS_CUDA

struct ConvolutionKernel::ConvGraphCache
{
    mutex access_mutex;

    // The backward graphs, each with the tensors its variant pack names. Where
    // cuDNN offers a fused form -- the weight gradient stored in fp32 by the
    // convolution itself, the residual delta added by the data gradient -- the
    // plain form is built beside it, because the engines behind the fused form
    // depend on the card: on Hopper only cuDNN's generic kernels served it, 8x
    // slower than the plain form and a separate pass. The first call outside
    // capture times both and keeps the faster; the fused form serves until then.
    struct WeightGradient
    {
        cudnn_frontend::GraphSlot slot;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> X, DY, DW;
        bool fp32_output = false;
    };

    struct DataGradient
    {
        cudnn_frontend::GraphSlot slot;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> W, DY, DX, R;
    };

    struct Entry
    {
        cudnn_frontend::GraphSlot fwd;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> fwd_X, fwd_W, fwd_S, fwd_B, fwd_R, fwd_Y;
        WeightGradient wgrad, wgrad_alternative;
        DataGradient dgrad, dgrad_alternative;
        device::CudaEvent fork_event, join_event;

        // Whether the data gradient was planned with an addend to read.
        bool dgrad_addend = false;

        // What a folded fp32 forward runs on, once measured: cuDNN's plan (-1)
        // or a CUTLASS tile.
        optional<int> forward_variant;
    };

    // Everything the graphs of an entry are built from. The backward graphs
    // share the entry of the training forward they follow.
    struct Key
    {
        Index batch;
        array<Index, 10> geometry;
        Type activations, weights;
        cudnn_frontend::PlanPolicy policy;
        bool tf32, use_bias, relu, residual = false, scaled = false;

        Key(const ConvolutionKernel& op, const TensorView& input, int64_t workspace_cap)
            : batch(input.get_shape()[0]), geometry(op.geometry()),
              activations(input.get_type()), weights(op.weights.get_type()),
              policy(cudnn_frontend::convolution_plan_policy(cudnn_frontend::PlanPolicy::Convolution, workspace_cap)),
              tf32(input.is_fp32() && device::allow_tf32()), use_bias(op.use_bias), relu(op.fuse_relu)
        {
        }

        auto operator<=>(const Key&) const = default;
    };

    map<Key, Entry> entries;
    bool disabled = false;
};

namespace cudnn_frontend
{
using namespace ::cudnn_frontend;

namespace
{

struct Dims
{
    int64_t batch, channels, height, width;
    int64_t kernels, kernel_height, kernel_width;
    int64_t output_height, output_width;
    int64_t padding_height, padding_width;
    int64_t row_stride, column_stride;
};

Dims make_dims(const ConvolutionKernel& op, int64_t batch)
{
    return {
        batch, op.kernel_channels, op.input_height, op.input_width,
        op.kernels_number, op.kernel_height, op.kernel_width,
        (op.input_height + 2 * op.padding_height - op.kernel_height) / op.row_stride + 1,
        (op.input_width + 2 * op.padding_width - op.kernel_width) / op.column_stride + 1,
        op.padding_height, op.padding_width,
        op.row_stride, op.column_stride
    };
}

template<typename Attributes>
Attributes conv_attributes(const Dims& d)
{
    return Attributes()
           .set_padding({d.padding_height, d.padding_width})
           .set_stride({d.row_stride, d.column_stride})
           .set_dilation({1, 1});
}

using ConvCache = ConvolutionKernel::ConvGraphCache;

void build_forward(ConvCache::Entry& entry, const Dims& d, const ConvCache::Key& key)
{
    auto graph = new_graph(key.activations);

    entry.fwd_X = nhwc_tensor(*graph, "X", d.batch, d.channels, d.height, d.width);
    entry.fwd_W = nhwc_tensor(*graph, "W", d.kernels, d.channels, d.kernel_height, d.kernel_width);

    entry.fwd_Y = graph->conv_fprop(entry.fwd_X, entry.fwd_W,
                                    conv_attributes<graph::Conv_fprop_attributes>(d));

    // A folded scale and shift are fp32. Without a scale the bias uses the graph's I/O type.
    if (key.scaled)
    {
        entry.fwd_S = per_channel_tensor(*graph, "S", d.kernels);
        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_S,
                                       graph::Pointwise_attributes().set_mode(PointwiseMode_t::MUL));
    }

    if (key.use_bias)
    {
        entry.fwd_B = key.scaled ? per_channel_tensor(*graph, "B", d.kernels)
                                 : nhwc_tensor(*graph, "B", 1, d.kernels, 1, 1);
        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_B,
                                       graph::Pointwise_attributes().set_mode(PointwiseMode_t::ADD));
    }

    // The residual add belongs in the graph, not after it. Left outside, it
    // was a separate streaming pass over the block output -- 26% of GPU time
    // once batch norm stopped being the headline -- reading two tensors and
    // writing a third that the convolution had just written.
    if (key.residual)
    {
        entry.fwd_R = nhwc_tensor(*graph, "R", d.batch, d.kernels,
                                  d.output_height, d.output_width);
        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_R,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::ADD));
    }

    if (key.relu)
        entry.fwd_Y = graph->pointwise(entry.fwd_Y,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::RELU_FWD));

    set_nhwc_output(entry.fwd_Y, d.batch, d.kernels, d.output_height, d.output_width);

    entry.fwd.build(graph, "forward", key.activations == Type::FP32, key.policy);
}

void build_wgrad(ConvCache::WeightGradient& wgrad, const Dims& d, const ConvCache::Key& key, bool fp32_output)
{
    auto graph = new_graph(key.activations);

    wgrad.DY = nhwc_tensor(*graph, "DY", d.batch, d.kernels, d.output_height, d.output_width);
    wgrad.X  = nhwc_tensor(*graph, "X", d.batch, d.channels, d.height, d.width);

    wgrad.DW = graph->conv_wgrad(wgrad.DY, wgrad.X, conv_attributes<graph::Conv_wgrad_attributes>(d));
    set_nhwc_output(wgrad.DW, d.kernels, d.channels, d.kernel_height, d.kernel_width);

    if (fp32_output)
        wgrad.DW->set_data_type(DataType_t::FLOAT);

    wgrad.fp32_output = fp32_output;
    wgrad.slot.build(graph, "wgrad", key.activations == Type::FP32, key.policy);
}

void build_dgrad(ConvCache::DataGradient& dgrad, const Dims& d, const ConvCache::Key& key, bool add_residual)
{
    auto graph = new_graph(key.activations);

    dgrad.DY = nhwc_tensor(*graph, "DY", d.batch, d.kernels, d.output_height, d.output_width);
    dgrad.W  = nhwc_tensor(*graph, "W", d.kernels, d.channels, d.kernel_height, d.kernel_width);
    dgrad.R  = nullptr;

    dgrad.DX = graph->conv_dgrad(dgrad.DY, dgrad.W, conv_attributes<graph::Conv_dgrad_attributes>(d));

    if (add_residual)
    {
        dgrad.DX->set_dim({d.batch, d.channels, d.height, d.width})
                 .set_stride(nhwc_strides(d.channels, d.height, d.width));
        dgrad.R  = nhwc_tensor(*graph, "R", d.batch, d.channels, d.height, d.width);
        dgrad.DX = graph->pointwise(dgrad.DX, dgrad.R,
                                    graph::Pointwise_attributes().set_mode(PointwiseMode_t::ADD));
    }

    set_nhwc_output(dgrad.DX, d.batch, d.channels, d.height, d.width);

    dgrad.slot.build(graph, "dgrad", key.activations == Type::FP32, key.policy);
}

// The CUTLASS kernels' view of a folded fp32 convolution, when they may
// serve it at all: fp32 throughout with TF32 allowed, which is what cuDNN's
// fp32 engines run as well, and every extent within an int. Channel counts and
// alignment are checked by the kernels, which decline what they cannot load.
optional<CutlassConvolutionShape> cutlass_shape(const ConvolutionKernel& op,
                                                const ConvCache::Key& key, const TensorView& output,
                                                const float* scale_shift_pairs,
                                                const TensorView* residual)
{
    if (!key.scaled || !key.tf32 || !scale_shift_pairs || cutlass_convolution_variant_count() == 0
        || !output.is_fp32() || key.weights != Type::FP32
        || (residual && (!residual->is_fp32() || residual->get_data() == output.get_data())))
        return nullopt;

    const Dims d = make_dims(op, key.batch);
    const array<int64_t, 13> extents = {d.batch, d.height, d.width, d.channels,
                                        d.kernels, d.kernel_height, d.kernel_width,
                                        d.padding_height, d.padding_width,
                                        d.row_stride, d.column_stride,
                                        d.output_height, d.output_width};
    for (const int64_t extent : extents)
        if (extent < 0 || extent > numeric_limits<int>::max()) return nullopt;

    return CutlassConvolutionShape{int(d.batch), int(d.height), int(d.width), int(d.channels),
                                   int(d.kernels), int(d.kernel_height), int(d.kernel_width),
                                   int(d.padding_height), int(d.padding_width),
                                   int(d.row_stride), int(d.column_stride),
                                   int(d.output_height), int(d.output_width)};
}

// With folded_bias alone, the weights already carry the normalization scale.
void run_convolution_forward(const ConvolutionKernel& op, int64_t workspace_cap,
                             const TensorView& input, TensorView& output,
                             void* weights, bool relu, const TensorView* folded_bias = nullptr,
                             const TensorView* folded_scale = nullptr,
                             const TensorView* residual = nullptr,
                             const float* scale_shift_pairs = nullptr)
{
    if (!frontend_enabled()
        || !run_frontend(*op.conv_graph_cache, "ConvolutionKernel", [&](auto& cache)
    {
        ConvCache::Key key(op, input, workspace_cap);
        key.use_bias = folded_bias || op.use_bias;
        key.relu = relu;
        key.residual = residual && residual->get_data();
        key.scaled = folded_scale != nullptr;

        auto& entry = detail::bounded_cache_entry(cache.entries, key, graph_cache_capacity);
        if (!entry.fwd)
        {
            entry.fwd.problem = op.describe(key.batch, key.activations)
                + format("{}{}{}{}", key.use_bias ? " bias" : "", key.relu ? " relu" : "",
                         key.residual ? " residual" : "", key.scaled ? " scaled" : "");
            build_forward(entry, make_dims(op, key.batch), key);
        }

        VariantPack tensors;
        tensors[entry.fwd_X] = input.get_data();
        tensors[entry.fwd_W] = weights;
        if (key.scaled) tensors[entry.fwd_S] = folded_scale->get_data();
        if (key.use_bias) tensors[entry.fwd_B] = (folded_bias ? *folded_bias : op.bias).get_data();
        if (key.residual) tensors[entry.fwd_R] = residual->get_data();
        tensors[entry.fwd_Y] = output.get_data();

        const auto run_cudnn = [&] {
            run_slot(entry.fwd, tensors,
                     folded_bias ? "ConvolutionKernel fwd folded" : "ConvolutionKernel fwd", true);
        };

        if (const auto shape = cutlass_shape(op, key, output, scale_shift_pairs, key.residual ? residual : nullptr))
        {
            const auto run_cutlass = [&](int tile) {
                return cutlass_convolution_forward(
                    tile, *shape, input.as<float>(), static_cast<const float*>(weights),
                    scale_shift_pairs, key.residual ? residual->as<float>() : nullptr,
                    output.as<float>(), relu, device::get_compute_stream());
            };

            // cuDNN runs fp32 convolutions with a fused scale, shift and
            // activation on runtime-fusion kernels, which on ResNet-50 at batch
            // 32 trail TF32 implicit-GEMM kernels by 10-35% a layer on an RTX
            // 3060 Laptop. Which CUTLASS tile serves a layer best, and whether
            // any beats cuDNN, depends on the layer, the batch and the card, so
            // each is timed once, outside capture, and cuDNN serves until then.
            if (!entry.forward_variant && device::variant_timing_allowed())
            {
                vector<float> milliseconds;
                entry.forward_variant = device::fastest_variant(run_cudnn, run_cutlass,
                                                                cutlass_convolution_variant_count(),
                                                                1.0f, &milliseconds);
                device::log_kernel_choice("ConvolutionKernel fwd folded CUTLASS", entry.fwd.problem,
                                          *entry.forward_variant < 0
                                              ? string("cuDNN")
                                              : format("CUTLASS tile {}", *entry.forward_variant),
                                          milliseconds);
            }

            if (entry.forward_variant.value_or(-1) >= 0 && run_cutlass(*entry.forward_variant))
                return;
        }

        run_cudnn();
    }))
        throw_frontend_unavailable("ConvolutionKernel: GPU convolution");
}

// Try the fused gradient first. Keep a plain candidate for timing only when
// both forms exist and timing is allowed. A required plain build may throw.
template<typename Gradient, typename Build>
void build_gradients(const ConvolutionKernel& op, const ConvCache::Key& key,
                     Gradient& chosen, Gradient& alternative, bool try_fused, Build build,
                     const char* kind, const char* suffix, const char* fallback)
{
    const auto dims = make_dims(op, key.batch);
    const auto problem = op.describe(key.batch, key.activations);
    const auto try_build = [&](Gradient& candidate, bool fused)
    {
        try
        {
            build(candidate, dims, key, fused);
            return true;
        }
        catch (const exception& e)
        {
            candidate = {};
            logging::debug() << "ConvolutionKernel " << kind << " " << problem << ": no engine ("
                             << e.what() << "); " << (fused ? fallback : "keeping fused graph") << ".\n";
            return false;
        }
    };

    if (try_fused && try_build(chosen, true))
    {
        chosen.slot.problem = problem + suffix;
        if (!device::deterministic_algorithms() && try_build(alternative, false))
            alternative.slot.problem = problem;
    }
    else
    {
        build(chosen, dims, key, false);
        chosen.slot.problem = problem;
    }
}

// Runs `chosen`, timing it first against `alternative` when there is one and
// timing is allowed, and keeping the faster. Every run writes the same result,
// so the timing runs leave nothing behind. The choice is logged once under
// `site`, with what `name` calls the winner and the times of the alternative
// and then of the first choice.
template<typename Graph, typename Name, typename Run>
void run_faster(const ConvolutionKernel& op, const TensorView& input, const char* site,
                Graph& chosen, Graph& alternative, const Name& name, const Run& run)
{
    if (alternative.slot && device::variant_timing_allowed())
    {
        vector<float> milliseconds;
        if (device::fastest_variant([&] { run(chosen); },
                                    [&](int) { run(alternative); return true; }, 1, 1.0f, &milliseconds) == 0)
            swap(chosen, alternative);
        alternative = {};
        device::log_kernel_choice(site, op.describe(input.get_shape()[0], input.get_type()),
                                  name(chosen), milliseconds);
    }
    run(chosen);
}

}

static void run_parameter_gradients(const ConvolutionKernel& op, ConvCache::Entry& entry,
                                    const ConvCache::Key& key, const TensorView& input,
                                    const TensorView& output_delta)
{
    using WeightGradient = ConvCache::WeightGradient;
    const TensorView& weight_gradient = op.weight_gradient;

    if (!entry.wgrad.slot)
        build_gradients(op, key, entry.wgrad, entry.wgrad_alternative, input.is_bf16(), build_wgrad,
                        "wgrad", " fp32 store", "BF16 store + widening cast per step");

    run_faster(op, input, "ConvolutionKernel wgrad store", entry.wgrad, entry.wgrad_alternative,
               [](const WeightGradient& wgrad)
               { return wgrad.fp32_output ? "FP32 store" : "BF16 store + widening cast"; },
               [&](WeightGradient& wgrad)
    {
        const bool widen = input.is_bf16() && !wgrad.fp32_output;
        bfloat16* dw_bf16 = widen ? ensure_bf16_gradient_workspace(weight_gradient.size()) : nullptr;

        VariantPack tensors;
        tensors[wgrad.DY] = output_delta.get_data();
        tensors[wgrad.X]  = input.get_data();
        tensors[wgrad.DW] = widen ? static_cast<void*>(dw_bf16) : weight_gradient.get_data();

        run_slot(wgrad.slot, tensors, "ConvolutionKernel wgrad", false);

        if (widen)
            cast_bf16_to_fp32(weight_gradient.size(), dw_bf16, weight_gradient.as<float>());
    });

    if (key.use_bias)
    {
        float* db = op.bias_gradient.as<float>();
        zero_floats_cuda(op.kernels_number, db);
        output_delta.dispatch([&]<typename T>()
        {
            bias_grad_sum_cuda(output_delta.size() / op.kernels_number, op.kernels_number, output_delta.as<T>(), db);
        });
    }
}

}

ConvolutionKernel::ConvolutionKernel()
    : conv_graph_cache(make_unique<ConvGraphCache>())
{
}
#else
ConvolutionKernel::ConvolutionKernel() = default;
#endif

ConvolutionKernel::~ConvolutionKernel() = default;

string ConvolutionKernel::describe(Index batch, Type activations) const
{
    return format("{}x{}x{} k{}x{}x{} s{}x{} p{}x{} batch {} {}",
                  input_height, input_width, kernel_channels,
                  kernel_height, kernel_width, kernels_number,
                  row_stride, column_stride, padding_height, padding_width,
                  batch, activations == Type::BF16 ? "bf16" : "fp32");
}

void ConvolutionKernel::forget_graphs()
{
#ifdef OPENNN_HAS_CUDA
    const lock_guard lock(conv_graph_cache->access_mutex);
    conv_graph_cache->entries.clear();
    conv_graph_cache->disabled = false;
#endif
}

unique_ptr<ConvolutionKernel> ConvolutionKernel::widened(const Shape& image, bool space_to_depth) const
{
    const Index halving = space_to_depth ? 2 : 1;

    auto built = make_unique<ConvolutionKernel>();
    built->compute_dtype = compute_dtype;
    built->weights_dtype = weights_dtype;
    built->use_bias = use_bias;
    built->fuse_relu = fuse_relu;
    built->input_height = image[0];
    built->input_width = image[1];
    built->kernel_channels = image[2];
    built->kernels_number = kernels_number;
    built->kernel_height = ceil_div(kernel_height, halving);
    built->kernel_width = ceil_div(kernel_width, halving);
    built->row_stride = space_to_depth ? 1 : row_stride;
    built->column_stride = space_to_depth ? 1 : column_stride;
    built->padding_height = space_to_depth ? 0 : padding_height;
    built->padding_width = space_to_depth ? 0 : padding_width;
    return built;
}

vector<ParameterSlot> ConvolutionKernel::parameter_slots()
{
    return {
        {.parameter = &bias, .gradient = &bias_gradient,
         .spec = {{kernels_number}, compute_dtype}, .present = use_bias},
        {.parameter = &weights, .gradient = &weight_gradient,
         .spec = {{kernels_number, kernel_height, kernel_width, kernel_channels}, weights_dtype},
         .quantization = {kernels_number, 0}, .scale = &weight_scale},
    };
}

void ConvolutionKernel::set_parameters_random()
{
    if (weights.empty()) return;
    set_random_uniform(weights.as_vector());
    if (!bias.empty()) bias.setZero();
}

void ConvolutionKernel::set_parameters_glorot()
{
    if (weights.empty()) return;
    const Index kernel_area = kernel_height * kernel_width;
    const float limit = glorot_limit(kernel_area * kernel_channels, kernel_area * kernels_number);
    set_random_uniform(weights.as_vector(), -limit, limit);
    if (!bias.empty()) bias.setZero();
}

void ConvolutionKernel::forward(const TensorView& input, TensorView& output,
                                const FoldedEpilogue* folded, const int64_t workspace_cap) const
{
    assert(!folded || (!input.is_cuda() && !use_bias && !fuse_relu));
    if (input.is_cuda()) apply_gpu(input, output, workspace_cap);
    else apply_cpu(input, output, folded);
}

void ConvolutionKernel::backward(const TensorView& input, const TensorView& output_delta,
                                 TensorView& input_delta, const TensorView& addend,
                                 const int64_t workspace_cap, const bool parameter_gradients) const
{
    if (output_delta.is_cuda())
        apply_delta_gpu(input, output_delta, input_delta, addend, workspace_cap, parameter_gradients);
    else
    {
        apply_delta_cpu(input, output_delta, input_delta, parameter_gradients);
        if (addend.get_data() && input_delta.get_data())
            input_delta.as_vector() += addend.as_vector();
    }
}

// The scratch of every CPU convolution a thread runs, which all the layers
// share, kept at the largest size asked for. Allocated per call, it would be
// mapped and page-faulted afresh every time: 7.4 MB a worker for ResNet-50's
// first layer. Each calling thread has its own, so concurrent networks never
// share one, and one per layer would hold every layer's at once. Its contents
// are scratch, so growing frees the old block before allocating the new one,
// and the two are never held together.
static float* convolution_scratch(Index count)
{
    static thread_local Buffer scratch;
    if (scratch.size_in_floats() < count) scratch.resize_bytes(0, Device::CPU);
    return scratch.ensure<float>(count);
}

// Gather copies images into patches; scatter accumulates their gradients back
// in the same window order, retaining the contiguous-row path in both cases.
template<bool scatter>
static void transform_patches(const ConvolutionKernel& kernel,
                              conditional_t<scatter, float, const float>* image,
                              Index output_height, Index output_width,
                              conditional_t<scatter, const float, float>* col)
{
    const Index channels = kernel.kernel_channels;
    const Index image_stride = kernel.input_width * channels;
    const Index patch_stride = kernel.kernel_width * channels;

    for (Index output_row = 0; output_row < output_height; ++output_row)
    {
        const Index top = output_row * kernel.row_stride - kernel.padding_height;
        for (Index output_column = 0; output_column < output_width; ++output_column)
        {
            // The intersection with the image is one contiguous span per row.
            const Index left = (output_column * kernel.column_stride - kernel.padding_width) * channels;
            const Index begin = max(Index(0), -left);
            const Index end = min(patch_stride, image_stride - left);

            for (Index row = top; row < top + kernel.kernel_height; ++row, col += patch_stride)
            {
                if (row < 0 || row >= kernel.input_height || begin >= end)
                {
                    if constexpr (!scatter) fill_n(col, patch_stride, 0.0f);
                    continue;
                }

                auto* pixels = image + row * image_stride + (left + begin);
                if constexpr (scatter)
                    Map<VectorR>(pixels, end - begin) += Map<const VectorR>(col + begin, end - begin);
                else
                {
                    if (begin > 0) fill_n(col, begin, 0.0f);
                    copy_n(pixels, end - begin, col + begin);
                    if (end < patch_stride) fill_n(col + end, patch_stride - end, 0.0f);
                }
            }
        }
    }
}

void ConvolutionKernel::apply_cpu(const TensorView& input, TensorView& output,
                                  const FoldedEpilogue* folded) const
{
    const Index batch_size = input.get_shape()[0];
    const Index output_height = output.get_shape()[1];
    const Index output_width = output.get_shape()[2];
    const Index output_positions = output_height * output_width;
    const Index patch_size = kernel_height * kernel_width * kernel_channels;
    const Index input_size = input_height * input_width * kernel_channels;

    const Map<const MatrixR> weights_matrix(weights.as<float>(), kernels_number, patch_size);
    const Map<const Matrix<float, 1, Dynamic>> bias_row(use_bias ? bias.as<float>() : nullptr,
                                                        use_bias ? kernels_number : 0);

    // Scratch for the whole team rather than `min(threads, batch)`: a smaller
    // team would make libgomp shrink its pool and rebuild it at the next full
    // region (see Backend::set_threads_number). Threads past the batch draw
    // no iterations.
    const Index col_size = output_positions * patch_size;
    const int workers = max(1, omp_get_max_threads());
    // Gathering writes the entire patch, including the zero-padded borders.
    float* const scratch = convolution_scratch(workers * col_size);

    #pragma omp parallel
    {
        float* const col_data =
            scratch + size_t(omp_get_thread_num()) * size_t(col_size);

        #pragma omp for schedule(static)
        for (Index image_index = 0; image_index < batch_size; ++image_index)
        {
            transform_patches<false>(*this, input.as<float>() + image_index * input_size,
                                     output_height, output_width, col_data);

            const Map<const MatrixR> col(col_data, output_positions, patch_size);
            Map<MatrixR> output_matrix(output.as<float>() + image_index * output_positions * kernels_number,
                                    output_positions, kernels_number);

            output_matrix.noalias() = col * weights_matrix.transpose();

            if (use_bias)
                output_matrix.rowwise() += bias_row;

            if (fuse_relu)
                output_matrix = output_matrix.cwiseMax(0.0f);

            // The affine, the residual and ReLU in one pass over the image's
            // output while the product has it in cache, rather than three
            // passes over the whole batch after the convolution.
            if (folded)
            {
                const Map<const Array<float, 1, Dynamic>> scale(folded->scale, kernels_number);
                const Map<const Array<float, 1, Dynamic>> shift(folded->shift, kernels_number);
                auto values = output_matrix.array();
                const auto affine = (values.rowwise() * scale).rowwise() + shift;

                if (folded->residual)
                {
                    const Map<const MatrixR> residual(
                        folded->residual + image_index * output_positions * kernels_number,
                        output_positions, kernels_number);
                    if (folded->relu) values = (affine + residual.array()).max(0.0f);
                    else values = affine + residual.array();
                }
                else if (folded->relu)
                    values = affine.max(0.0f);
                else
                    values = affine;
            }
        }
    }
}

void ConvolutionKernel::apply_delta_cpu(const TensorView& input,
                                  const TensorView& output_delta,
                                  TensorView& input_delta,
                                  const bool parameter_gradients) const
{
    const Index batch_size = output_delta.get_shape()[0];
    const Index output_height = output_delta.get_shape()[1];
    const Index output_width = output_delta.get_shape()[2];
    const Index output_positions = output_height * output_width;
    const Index patch_size = kernel_height * kernel_width * kernel_channels;
    const Index input_size = input_height * input_width * kernel_channels;

    const Map<const MatrixR> weights_matrix(weights.as<float>(), kernels_number, patch_size);

    const bool write_input_delta = !input_delta.empty();

    const int workers = max(1, omp_get_max_threads()); // whole team, as in the forward pass
    MatrixR bias_gradient_partials = MatrixR::Zero(use_bias && parameter_gradients ? workers : 0,
                                                   use_bias && parameter_gradients ? kernels_number : 0);

    // The scratch holds each worker's weight gradient sums, then each worker's
    // patches. On their own the sums would cost an allocation zeroed on one
    // thread every call, 151 MB at 16 workers for a 3x3 convolution over 512
    // channels, and on top of the scratch they would raise the peak it keeps.
    // A frozen layer takes no sums: it neither holds nor zeroes them.
    const Index gradient_size = parameter_gradients ? kernels_number * patch_size : 0;
    const Index col_size = output_positions * patch_size;
    float* const scratch = convolution_scratch(workers * (gradient_size + col_size));
    Map<MatrixR> weight_gradient_partials(scratch, workers, gradient_size);

    #pragma omp parallel
    {
        const int thread = omp_get_thread_num();
        // Once the weight gradient has consumed the patches, reuse them for the input gradient.
        Map<MatrixR> col(scratch + workers * gradient_size + thread * col_size, output_positions, patch_size);

        // All the sums are added, so those of workers that draw no image start
        // at zero too.
        #pragma omp for schedule(static)
        for (int worker = 0; worker < workers; ++worker)
            weight_gradient_partials.row(worker).setZero();

        #pragma omp for schedule(static)
        for (Index image_index = 0; image_index < batch_size; ++image_index)
        {
            const Map<const MatrixR> output_deltas(
                output_delta.as<float>() + image_index * output_positions * kernels_number,
                output_positions, kernels_number);

            if (parameter_gradients)
            {
                transform_patches<false>(*this, input.as<float>() + image_index * input_size,
                                         output_height, output_width, col.data());
                Map<MatrixR> weight_gradient_partial(weight_gradient_partials.row(thread).data(),
                                                     kernels_number, patch_size);
                weight_gradient_partial.noalias() += output_deltas.transpose() * col;

                if (use_bias)
                    bias_gradient_partials.row(thread) += output_deltas.colwise().sum();
            }

            if (write_input_delta)
            {
                col.noalias() = output_deltas * weights_matrix;

                float* const image_delta = input_delta.as<float>() + image_index * input_size;
                fill_n(image_delta, input_size, 0.0f);
                transform_patches<true>(*this, image_delta, output_height, output_width, col.data());
            }
        }
    }

    if (!parameter_gradients) return;

    weight_gradient.as_vector() = weight_gradient_partials.colwise().sum().transpose();

    if (use_bias)
        bias_gradient.as_vector() = bias_gradient_partials.colwise().sum().transpose();
}

#ifdef OPENNN_HAS_CUDA

double ConvolutionKernel::minimum_traffic_bytes(const TensorView& input,
                                                  const TensorView& output) const
{
    if (!profiler::is_enabled()) return 0.0;

    return double(type_bytes(input.get_type())) * double(input.size())
         + double(type_bytes(weights.get_type())) * double(weights.size())
         + double(type_bytes(output.get_type())) * double(output.size());
}

void ConvolutionKernel::apply_gpu(const TensorView& input, TensorView& output,
                                  const int64_t workspace_cap) const
{
    PROFILE_SCOPE_BYTES("op:conv_fwd", minimum_traffic_bytes(input, output));

    throw_if(!input.is_fp32() && !input.is_bf16(),
             "ConvolutionKernel: GPU convolution requires FP32 or BF16 input.");

    void* weights_data = weights.get_data();
    if (weights.is_int8())
    {
        throw_if(!input.is_bf16(), "ConvolutionKernel: INT8 kernels require BF16 activations.");
        weights_data = dequantize_int8_weights(weights, weight_scale, kernels_number, true).get_data();
    }

    cudnn_frontend::run_convolution_forward(*this, workspace_cap, input, output, weights_data, fuse_relu);
}

void ConvolutionKernel::apply_gpu_folded(const TensorView& input,
                                           const TensorView* folded_scale,
                                           const TensorView& folded_bias,
                                           bool relu, TensorView& output,
                                           const TensorView* residual,
                                           const float* scale_shift_pairs,
                                           const int64_t workspace_cap) const
{
    PROFILE_SCOPE_BYTES("op:conv_fwd", minimum_traffic_bytes(input, output));

    // Folding batch norm into the convolution is only a win if the convolution
    // it feeds is still cuDNN's. Routing it through a GEMM instead measured
    // 9.9 ms a call against cuDNN's 1.6 ms: a 1x1 convolution becomes an
    // extremely skinny matrix product (M ~ 400k, K = N = 64) and cuBLASLt has
    // nothing good for that shape. The forward graph already ends in pointwises,
    // so the per-channel scale and shift join them and the batch norm pass
    // disappears with no second copy of the weights. In bf16 the scale costs
    // cuDNN's precompiled engines, so weights deployed for bf16 inference
    // carry it themselves and the graph adds only the shift.
    // No fallback: without a plan it reports why and stops.
    cudnn_frontend::run_convolution_forward(*this, workspace_cap, input, output, weights.get_data(), relu,
                                            &folded_bias, folded_scale, residual, scale_shift_pairs);
}

void ConvolutionKernel::apply_delta_gpu(const TensorView& input,
                                  const TensorView& output_delta,
                                  TensorView& input_delta,
                                  const TensorView& addend,
                                  const int64_t workspace_cap,
                                  const bool parameter_gradients) const
{
    PROFILE_SCOPE("op:conv_bwd");

    assert(output_delta.get_type() == input.get_type());
    assert(weight_gradient.is_fp32());

    throw_if(!input.is_fp32() && !input.is_bf16(),
             "ConvolutionKernel: GPU convolution backward requires FP32 or BF16.");

    const bool ran = cudnn_frontend::frontend_enabled()
        && cudnn_frontend::run_frontend(*conv_graph_cache, "ConvolutionKernel", [&](ConvGraphCache& cache)
    {
        const ConvGraphCache::Key key(*this, input, workspace_cap);
        auto& entry = detail::bounded_cache_entry(cache.entries, key, cudnn_frontend::graph_cache_capacity);

        const bool writes_input_delta = input_delta.get_data() && input_delta.size() != 0;
        const bool fork_wgrad = device::lanes_available() > 1 && device::active_lane() == 0
            && writes_input_delta && parameter_gradients;
        ScopeExit lane_restore([armed = fork_wgrad] { if (armed) device::set_active_lane(0); });
        if (fork_wgrad)
        {
            if (!entry.fork_event) entry.fork_event.create();
            if (!entry.join_event) entry.join_event.create();
            device::record_event(entry.fork_event.get(), device::lane_stream(0));
            device::set_active_lane(1);
            device::stream_wait_event(device::lane_stream(1), entry.fork_event.get());
        }

        if (parameter_gradients)
            cudnn_frontend::run_parameter_gradients(*this, entry, key, input, output_delta);

        if (fork_wgrad)
        {
            device::record_event(entry.join_event.get(), device::lane_stream(1));
            device::set_active_lane(0);
        }

        if (writes_input_delta)
        {
            const bool want_add = addend.get_data() && addend.size() == input_delta.size();

            if (!entry.dgrad.slot || entry.dgrad_addend != want_add)
            {
                entry.dgrad = {};
                entry.dgrad_alternative = {};
                entry.dgrad_addend = want_add;
                cudnn_frontend::build_gradients(*this, key, entry.dgrad, entry.dgrad_alternative,
                                                want_add, cudnn_frontend::build_dgrad,
                                                "dgrad", " residual added", "residual delta added separately");
            }

            cudnn_frontend::run_faster(*this, input, "ConvolutionKernel dgrad residual",
                                       entry.dgrad, entry.dgrad_alternative,
                                       [](const ConvGraphCache::DataGradient& dgrad)
                                       { return dgrad.R ? "residual delta added in the graph"
                                                        : "residual delta added separately"; },
                                       [&](ConvGraphCache::DataGradient& dgrad)
            {
                cudnn_frontend::VariantPack dgrad_tensors;
                dgrad_tensors[dgrad.DY] = output_delta.get_data();
                dgrad_tensors[dgrad.W]  = weights.get_data();
                dgrad_tensors[dgrad.DX] = input_delta.get_data();
                if (dgrad.R) dgrad_tensors[dgrad.R] = addend.get_data();

                cudnn_frontend::run_slot(dgrad.slot, dgrad_tensors, "ConvolutionKernel dgrad", false);

                if (want_add && !dgrad.R)
                    add(input_delta, addend, input_delta);
            });
        }

        if (fork_wgrad)
            device::stream_wait_event(device::lane_stream(0), entry.join_event.get());
    });

    if (!ran) cudnn_frontend::throw_frontend_unavailable("ConvolutionKernel: GPU convolution backward");
}

#else

void ConvolutionKernel::apply_gpu(const TensorView&, TensorView&, int64_t) const                 OPENNN_CUDA_STUB_BODY(apply_gpu)
void ConvolutionKernel::apply_delta_gpu(const TensorView&, const TensorView&, TensorView&, const TensorView&, int64_t, bool) const OPENNN_CUDA_STUB_BODY(apply_delta_gpu)

#endif

}
