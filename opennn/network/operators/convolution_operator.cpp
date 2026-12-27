// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/operators/convolution_operator.h"

#include "opennn/core/cuda/cudnn_frontend_utilities.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/cutlass_conv.cuh"
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_quantization.cuh"
#endif
#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/profiler.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"

namespace opennn
{

#ifndef OPENNN_HAS_CUDA

struct ConvolutionOperator::ConvGraphCache
{
    mutex access_mutex;
    bool disabled = false;
};
#endif

#ifdef OPENNN_HAS_CUDA

struct ConvolutionOperator::ConvGraphCache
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
        bool adds = false;
    };

    struct Entry
    {
        cudnn_frontend::GraphSlot fwd, bgrad;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> fwd_X, fwd_W, fwd_S, fwd_B, fwd_R, fwd_Y;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> bgrad_DY, bgrad_DB;
        WeightGradient wgrad, wgrad_alternative;
        DataGradient dgrad, dgrad_alternative;
        device::CudaEvent fork_event, join_event;

        // What a folded fp32 forward runs on: cuDNN's plan (-1), a CUTLASS
        // tile, or not yet measured (-2).
        int forward_variant = -2;
    };

    unordered_map<Index, Entry> entries;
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

Dims make_dims(const ConvolutionOperator& op, int64_t batch)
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

vector<int64_t> krsc_strides(const Dims& d)
{
    return {d.kernel_height * d.kernel_width * d.channels, 1,
            d.kernel_width * d.channels, d.channels};
}

template<typename Attributes>
Attributes conv_attributes(const Dims& d)
{
    return Attributes()
           .set_padding({d.padding_height, d.padding_width})
           .set_stride({d.row_stride, d.column_stride})
           .set_dilation({1, 1});
}

shared_ptr<graph::Tensor_attributes>
krsc_tensor(graph::Graph& graph, const char* name, const Dims& d)
{
    return graph.tensor(graph::Tensor_attributes()
                        .set_name(name)
                        .set_dim({d.kernels, d.channels, d.kernel_height, d.kernel_width})
                        .set_stride(krsc_strides(d)));
}

void build_forward(ConvolutionOperator::ConvGraphCache::Entry& entry, const Dims& d,
                   bool fuse_relu, bool use_bias, Type dtype, bool fuse_residual = false,
                   bool batch_norm_folded = false)
{
    auto graph = new_graph(dtype);

    entry.fwd_X = nhwc_tensor(*graph, "X", d.batch, d.channels, d.height, d.width);
    entry.fwd_W = krsc_tensor(*graph, "W", d);

    entry.fwd_Y = graph->conv_fprop(entry.fwd_X, entry.fwd_W,
                                    conv_attributes<graph::Conv_fprop_attributes>(d));

    // Folded batch normalization scales the convolution output per channel and
    // shifts it, both in fp32, so the stored weights are convolved as they are.
    if (batch_norm_folded)
    {
        entry.fwd_S = per_channel_tensor(*graph, "S", d.kernels);
        entry.fwd_B = per_channel_tensor(*graph, "B", d.kernels);

        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_S,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::MUL));
        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_B,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::ADD));
    }
    else if (use_bias)
    {
        entry.fwd_B = graph->tensor(graph::Tensor_attributes()
                                    .set_name("B")
                                    .set_dim({1, d.kernels, 1, 1})
                                    .set_stride({d.kernels, 1, d.kernels, d.kernels}));

        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_B,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::ADD));
    }

    // The residual add belongs in the graph, not after it. Left outside, it
    // was a separate streaming pass over the block output -- 26% of GPU time
    // once batch norm stopped being the headline -- reading two tensors and
    // writing a third that the convolution had just written.
    if (fuse_residual)
    {
        entry.fwd_R = nhwc_tensor(*graph, "R", d.batch, d.kernels,
                                  d.output_height, d.output_width);
        entry.fwd_Y = graph->pointwise(entry.fwd_Y, entry.fwd_R,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::ADD));
    }

    if (fuse_relu)
        entry.fwd_Y = graph->pointwise(entry.fwd_Y,
                                       graph::Pointwise_attributes()
                                       .set_mode(PointwiseMode_t::RELU_FWD));

    set_nhwc_output(entry.fwd_Y, d.batch, d.kernels, d.output_height, d.output_width);

    entry.fwd.build(graph, "forward", dtype == Type::FP32);
}

void build_wgrad(ConvolutionOperator::ConvGraphCache::WeightGradient& wgrad, const Dims& d, Type dtype,
                 bool fp32_output)
{
    auto graph = new_graph(dtype);

    wgrad.DY = nhwc_tensor(*graph, "DY", d.batch, d.kernels, d.output_height, d.output_width);
    wgrad.X  = nhwc_tensor(*graph, "X", d.batch, d.channels, d.height, d.width);

    wgrad.DW = graph->conv_wgrad(wgrad.DY, wgrad.X, conv_attributes<graph::Conv_wgrad_attributes>(d));
    wgrad.DW->set_output(true)
             .set_dim({d.kernels, d.channels, d.kernel_height, d.kernel_width})
             .set_stride(krsc_strides(d));

    if (fp32_output)
        wgrad.DW->set_data_type(DataType_t::FLOAT);

    wgrad.fp32_output = fp32_output;
    wgrad.slot.build(graph, "wgrad", dtype == Type::FP32);
}

void build_bgrad(ConvolutionOperator::ConvGraphCache::Entry& entry, const Dims& d, Type dtype)
{
    auto graph = new_graph(dtype);

    entry.bgrad_DY = nhwc_tensor(*graph, "DY", d.batch, d.kernels, d.output_height, d.output_width);

    entry.bgrad_DB = graph->reduction(entry.bgrad_DY,
                                      graph::Reduction_attributes()
                                      .set_mode(ReductionMode_t::ADD));

    set_per_channel_output(entry.bgrad_DB, d.kernels);

    entry.bgrad.build(graph, "bgrad", dtype == Type::FP32);
}

void build_dgrad(ConvolutionOperator::ConvGraphCache::DataGradient& dgrad, const Dims& d, Type dtype,
                 bool add_residual)
{
    auto graph = new_graph(dtype);

    dgrad.DY = nhwc_tensor(*graph, "DY", d.batch, d.kernels, d.output_height, d.output_width);
    dgrad.W  = krsc_tensor(*graph, "W", d);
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

    dgrad.adds = add_residual;
    dgrad.slot.build(graph, "dgrad", dtype == Type::FP32);
}

string conv_timing_label(const ConvolutionOperator& op, const char* kind)
{
    return timing_label("{} {}x{}x{} k{}x{}x{} s{}", kind,
                                          op.input_height, op.input_width, op.kernel_channels,
                                          op.kernel_height, op.kernel_width, op.kernels_number,
                                          op.row_stride);
}

// The CUTLASS kernels' view of a folded fp32 convolution, when they may
// serve it at all: fp32 throughout with TF32 allowed, which is what cuDNN's
// fp32 engines run as well, and every extent within an int. Channel counts and
// alignment are checked by the kernels, which decline what they cannot load.
optional<CutlassConvolutionShape> cutlass_shape(const ConvolutionOperator& op,
                                                const TensorView& input, const TensorView& output,
                                                const float* scale_shift_pairs,
                                                const TensorView* residual)
{
    static const bool enabled = env_flag_enabled("OPENNN_CUTLASS_CONVOLUTION", true);

    if (!enabled || !scale_shift_pairs || cutlass_convolution_variant_count() == 0
        || !device::allow_tf32()
        || !input.is_fp32() || !output.is_fp32() || !op.weights.is_fp32()
        || (residual && (!residual->is_fp32() || residual->get_data() == output.get_data())))
        return nullopt;

    const Dims d = make_dims(op, input.get_shape()[0]);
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

// A folded batch normalization adds bias as its shift. folded_scale, when
// given, is its per-channel fp32 scale, and bias the fp32 shift; without it
// the weights already carry the scale and bias is in the activations' type.
bool run_convolution_forward(const ConvolutionOperator& op,
                             const TensorView& input, TensorView& output,
                             void* weights, const TensorView& bias,
                             bool relu, bool folded = false,
                             const TensorView* folded_scale = nullptr,
                             const TensorView* residual = nullptr,
                             const float* scale_shift_pairs = nullptr)
{
    return frontend_enabled()
        && run_frontend(*op.conv_graph_cache, "ConvolutionOperator", [&](auto& cache)
    {
        const Index batch = input.get_shape()[0];
        const bool scaled = folded_scale != nullptr;
        const bool use_bias = folded || op.use_bias;
        const bool with_residual = residual && residual->get_data();

        // Folded variants use negative keys, offset per graph -- with or
        // without the scale, with or without the residual -- so that all of
        // them can coexist with the ordinary forward graph.
        const Index variant = (with_residual ? 1 : 0) + (scaled ? 0 : 2);
        const Index key = !folded ? batch : -batch - variant * (Index(1) << 20);
        auto& entry = detail::bounded_cache_entry(cache.entries, key, graph_cache_capacity);
        if (!entry.fwd.graph)
            build_forward(entry, make_dims(op, batch), relu, use_bias, input.get_type(),
                          with_residual, scaled);

        VariantPack tensors;
        tensors[entry.fwd_X] = input.get_data();
        tensors[entry.fwd_W] = weights;
        if (scaled) tensors[entry.fwd_S] = folded_scale->get_data();
        if (use_bias) tensors[entry.fwd_B] = bias.get_data();
        if (with_residual) tensors[entry.fwd_R] = residual->get_data();
        tensors[entry.fwd_Y] = output.get_data();

        const auto run_cudnn = [&] {
            run_slot(entry.fwd, tensors,
                     folded ? "ConvolutionOperator fwd folded" : "ConvolutionOperator fwd",
                     conv_timing_label(op, folded ? "conv_fwd_folded" : "conv_fwd"), true);
        };

        const optional<CutlassConvolutionShape> shape =
            folded && scaled
                ? cutlass_shape(op, input, output, scale_shift_pairs, with_residual ? residual : nullptr)
                : nullopt;

        if (shape)
        {
            const auto run_cutlass = [&](int tile) {
                return cutlass_convolution_forward(
                    tile, *shape, input.as<float>(), static_cast<const float*>(weights),
                    scale_shift_pairs, with_residual ? residual->as<float>() : nullptr,
                    output.as<float>(), relu, device::get_compute_stream());
            };

            // cuDNN runs fp32 convolutions with a fused scale, shift and
            // activation on runtime-fusion kernels, which on ResNet-50 at batch
            // 32 trail TF32 implicit-GEMM kernels by 10-35% a layer on an RTX
            // 3060 Laptop. Which CUTLASS tile serves a layer best, and whether
            // any beats cuDNN, depends on the layer, the batch and the card, so
            // each is timed once, outside capture, and cuDNN serves until then.
            if (entry.forward_variant == -2 && device::variant_timing_allowed())
                entry.forward_variant = device::fastest_variant(run_cudnn, run_cutlass,
                                                                cutlass_convolution_variant_count());

            if (entry.forward_variant >= 0 && run_cutlass(entry.forward_variant))
                return;
        }

        run_cudnn();
    });
}

template<typename Build>
bool build_preferred(const ConvolutionOperator& op, const char* kind, int64_t batch,
                     const char* consequence, Build&& build)
{
    try
    {
        build();
        return true;
    }
    catch (const exception& e)
    {
        if (frontend_verbose())
            logging::warning() << "ConvolutionOperator " << kind << " "
                 << op.input_height << "x" << op.input_width << "x" << op.kernel_channels
                 << " k" << op.kernel_height << "x" << op.kernel_width << "x" << op.kernels_number
                 << " batch " << batch << ": no engine (" << e.what() << "); "
                 << consequence << ".\n";
        return false;
    }
}

// Runs `chosen`, timing it first against `alternative` when there is one and
// timing is allowed, and keeping the faster. Every run writes the same result,
// so the timing runs leave nothing behind.
template<typename Graph, typename Run>
void run_faster(Graph& chosen, Graph& alternative, const Run& run)
{
    if (alternative.slot && device::variant_timing_allowed())
    {
        if (device::fastest_variant([&] { run(chosen); },
                                    [&](int) { run(alternative); return true; }, 1) == 0)
            swap(chosen, alternative);
        alternative = {};
    }
    run(chosen);
}

}

}

#endif

ConvolutionOperator::ConvolutionOperator()
    : conv_graph_cache(make_unique<ConvGraphCache>())
{
}

ConvolutionOperator::~ConvolutionOperator() = default;

vector<Operator::ParameterSlot> ConvolutionOperator::parameter_slots()
{
    return {
        {.parameter = &bias, .gradient = &bias_gradient,
         .spec = {{kernels_number}, compute_dtype}, .present = use_bias},
        {.parameter = &weights, .gradient = &weight_gradient,
         .spec = {{kernels_number, kernel_height, kernel_width, kernel_channels}, weights_dtype},
         .quantization = {kernels_number, 0}, .scale = &weight_scale},
    };
}

void ConvolutionOperator::link_parameters(span<const TensorView> views)
{
    if (link_slots(views, &ParameterSlot::parameter)) weights_relinked = true;
}

void ConvolutionOperator::set_parameters_random()
{
    if (weights.empty()) return;
    set_random_uniform(weights.as_vector());
    if (!bias.empty()) bias.setZero();
}

void ConvolutionOperator::set_parameters_glorot()
{
    if (weights.empty()) return;
    const Index kernel_area = kernel_height * kernel_width;
    const float limit = glorot_limit(kernel_area * kernel_channels, kernel_area * kernels_number);
    set_random_uniform(weights.as_vector(), -limit, limit);
    if (!bias.empty()) bias.setZero();
}

void ConvolutionOperator::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode  )
{
    const TensorView& input = get_input(forward_propagation, layer);
    TensorView& output      = get_output(forward_propagation, layer);

    if (input.is_cuda()) apply_gpu(input, output);
    else                  apply_cpu(input, output);
}

void ConvolutionOperator::back_propagate(ForwardPropagation& forward_propagation, BackPropagation& back_propagation, size_t layer) const
{
    auto& backward_slots = back_propagation.slots[layer];

    const TensorView& input        = get_input(forward_propagation, layer);
    const TensorView& output_delta = get_output_delta(back_propagation, layer);

    TensorView empty_input_delta;
    TensorView& input_delta = slot_or(backward_slots, input_delta_slots, 0,
                                      empty_input_delta);
    const TensorView& addend = back_propagation.input_delta_addend(layer, 0);

    if (output_delta.is_cuda())
        apply_delta_gpu(input, output_delta, input_delta, addend);
    else
    {
        apply_delta_cpu(input, output_delta, input_delta);
        if (addend.get_data() && input_delta.get_data())
            input_delta.as_vector() += addend.as_vector();
    }
}

// Gather copies images into patches; scatter accumulates their gradients back
// in the same window order, retaining the contiguous-row path in both cases.
template<bool scatter>
static void transform_patches(conditional_t<scatter, float, const float>* image,
            Index input_height, Index input_width, Index channels,
            Index kernel_height, Index kernel_width,
            Index padding_height, Index padding_width,
            Index row_stride, Index column_stride,
            Index output_height, Index output_width,
            conditional_t<scatter, const float, float>* col)
{
    const Index patch_size = kernel_height * kernel_width * channels;
    const auto transfer = [](auto* patch, auto* pixels, Index count) {
        if constexpr (scatter)
            Map<VectorR>(pixels, count) += Map<const VectorR>(patch, count);
        else
            copy_n(pixels, count, patch);
    };

    for (Index output_row = 0; output_row < output_height; ++output_row)
        for (Index output_column = 0; output_column < output_width; ++output_column)
        {
            auto* patch = col + (output_row * output_width + output_column) * patch_size;
            const Index first_input_column = output_column * column_stride - padding_width;

            for (Index kernel_row = 0; kernel_row < kernel_height; ++kernel_row)
            {
                const Index input_row = output_row * row_stride + kernel_row - padding_height;
                auto* patch_row = patch + kernel_row * kernel_width * channels;

                if (input_row < 0 || input_row >= input_height)
                {
                    if constexpr (!scatter) fill_n(patch_row, kernel_width * channels, 0.0f);
                    continue;
                }

                auto* image_row = image + input_row * input_width * channels;

                if (first_input_column >= 0 && first_input_column + kernel_width <= input_width)
                {
                    transfer(patch_row, image_row + first_input_column * channels, kernel_width * channels);
                    continue;
                }

                for (Index kernel_column = 0; kernel_column < kernel_width; ++kernel_column)
                {
                    const Index input_column = first_input_column + kernel_column;
                    if (input_column < 0 || input_column >= input_width)
                    {
                        if constexpr (!scatter)
                            fill_n(patch_row + kernel_column * channels, channels, 0.0f);
                    }
                    else
                        transfer(patch_row + kernel_column * channels,
                                 image_row + input_column * channels, channels);
                }
            }
        }
}

void ConvolutionOperator::apply_cpu(const TensorView& input, TensorView& output) const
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
    vector<float> scratch(size_t(workers) * size_t(col_size));

    #pragma omp parallel
    {
        float* const col_data =
            scratch.data() + size_t(omp_get_thread_num()) * size_t(col_size);

        #pragma omp for schedule(static)
        for (Index image_index = 0; image_index < batch_size; ++image_index)
        {
            transform_patches<false>(input.as<float>() + image_index * input_size,
                   input_height, input_width, kernel_channels,
                   kernel_height, kernel_width, padding_height, padding_width,
                   row_stride, column_stride, output_height, output_width,
                   col_data);

            const Map<const MatrixR> col(col_data, output_positions, patch_size);
            Map<MatrixR> output_matrix(output.as<float>() + image_index * output_positions * kernels_number,
                                    output_positions, kernels_number);

            output_matrix.noalias() = col * weights_matrix.transpose();

            if (use_bias)
                output_matrix.rowwise() += bias_row;

            if (fuse_relu)
                output_matrix = output_matrix.cwiseMax(0.0f);
        }
    }
}

void ConvolutionOperator::apply_delta_cpu(const TensorView& input,
                                  const TensorView& output_delta,
                                  TensorView& input_delta) const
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
    MatrixR weight_gradient_partials = MatrixR::Zero(workers, kernels_number * patch_size);
    MatrixR bias_gradient_partials = MatrixR::Zero(use_bias ? workers : 0,
                                                   use_bias ? kernels_number : 0);

    const Index col_size = output_positions * patch_size;
    const Index scratch_stride = write_input_delta ? 2 * col_size : col_size;
    vector<float> scratch(size_t(workers) * size_t(scratch_stride));

    #pragma omp parallel
    {
        const int thread = omp_get_thread_num();
        float* const col_data =
            scratch.data() + size_t(thread) * size_t(scratch_stride);
        float* const delta_col_data = write_input_delta ? col_data + col_size : nullptr;

        Map<MatrixR> weight_gradient_partial(weight_gradient_partials.row(thread).data(),
                                          kernels_number, patch_size);

        #pragma omp for schedule(static)
        for (Index image_index = 0; image_index < batch_size; ++image_index)
        {
            transform_patches<false>(input.as<float>() + image_index * input_size,
                   input_height, input_width, kernel_channels,
                   kernel_height, kernel_width, padding_height, padding_width,
                   row_stride, column_stride, output_height, output_width,
                   col_data);

            const Map<const MatrixR> col(col_data, output_positions, patch_size);
            const Map<const MatrixR> output_deltas(
                output_delta.as<float>() + image_index * output_positions * kernels_number,
                output_positions, kernels_number);

            weight_gradient_partial.noalias() += output_deltas.transpose() * col;

            if (use_bias)
                bias_gradient_partials.row(thread) += output_deltas.colwise().sum();

            if (write_input_delta)
            {
                Map<MatrixR> delta_col(delta_col_data, output_positions, patch_size);
                delta_col.noalias() = output_deltas * weights_matrix;

                float* const image_delta = input_delta.as<float>() + image_index * input_size;
                fill_n(image_delta, input_size, 0.0f);
                transform_patches<true>(image_delta,
                       input_height, input_width, kernel_channels,
                       kernel_height, kernel_width, padding_height, padding_width,
                       row_stride, column_stride, output_height, output_width,
                       delta_col_data);
            }
        }
    }

    weight_gradient.as_vector() = weight_gradient_partials.colwise().sum().transpose();

    if (use_bias)
        bias_gradient.as_vector() = bias_gradient_partials.colwise().sum().transpose();
}

#ifdef OPENNN_HAS_CUDA

double ConvolutionOperator::minimum_traffic_bytes(const TensorView& input,
                                                  const TensorView& output) const
{
    if (!profiler::is_enabled()) return 0.0;

    return double(type_bytes(input.get_type())) * double(input.size())
         + double(type_bytes(weights.get_type())) * double(weights.size())
         + double(type_bytes(output.get_type())) * double(output.size());
}

void ConvolutionOperator::apply_gpu(const TensorView& input, TensorView& output) const
{
    PROFILE_SCOPE_BYTES("op:conv_fwd", minimum_traffic_bytes(input, output));

    throw_if(!input.is_fp32() && !input.is_bf16(),
             "ConvolutionOperator: GPU convolution requires FP32 or BF16 input.");

    void* weights_data = weights.get_data();
    if (weights.is_int8())
    {
        throw_if(weight_scale.empty() || !input.is_bf16(),
                 "ConvolutionOperator: INT8 kernels require BF16 activations and a per-kernel scale vector.");
        bfloat16* dequantized = ensure_int8_dequant_workspace(weights.size());
        w8_dequant_cuda<bfloat16>(kernels_number, weights.size() / kernels_number, true,
                                  weights.as<int8_t>(), weight_scale.as<float>(), dequantized);
        weights_data = dequantized;
    }

    const bool ran = cudnn_frontend::run_convolution_forward(
        *this, input, output, weights_data, bias, fuse_relu);

    if (!ran) cudnn_frontend::throw_frontend_unavailable("ConvolutionOperator: GPU convolution");
}

void ConvolutionOperator::apply_gpu_folded(const TensorView& input,
                                           const TensorView* folded_scale,
                                           const TensorView& folded_bias,
                                           bool relu, TensorView& output,
                                           const TensorView* residual,
                                           const float* scale_shift_pairs) const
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
    const bool ran = cudnn_frontend::run_convolution_forward(
        *this, input, output, weights.get_data(), folded_bias, relu, true, folded_scale, residual,
        scale_shift_pairs);

    // Same answer as apply_gpu and the backward pass: when no plan is available,
    // say whether the card is too old or the plan could not be built, and stop.
    //
    // This used to fall back to linear_forward, which could not work: the folded
    // weights carry the convolution's own shape, and that is always rank 4 - see
    // parameter_specs - while linear_forward requires a matrix. The fallback
    // therefore only ever produced "linear_forward: weights must be a matrix",
    // with nothing in it about cuDNN, the GPU or the compute capability. On a
    // pre-Ampere card every convolution with folded batch normalisation reached
    // it, which is every convolution in a YOLO network.
    if (!ran)
        cudnn_frontend::throw_frontend_unavailable("ConvolutionOperator: GPU convolution");
}

void ConvolutionOperator::apply_delta_gpu(const TensorView& input,
                                  const TensorView& output_delta,
                                  TensorView& input_delta,
                                  const TensorView& addend) const
{
    PROFILE_SCOPE("op:conv_bwd");

    assert(output_delta.get_type() == input.get_type());
    assert(weight_gradient.is_fp32());

    throw_if(!input.is_fp32() && !input.is_bf16(),
             "ConvolutionOperator: GPU convolution backward requires FP32 or BF16.");

    const bool ran = cudnn_frontend::frontend_enabled()
        && cudnn_frontend::run_frontend(*conv_graph_cache, "ConvolutionOperator", [&](ConvGraphCache& cache)
    {
        const Index batch = input.get_shape()[0];
        const Type type = input.get_type();
        auto& entry = detail::bounded_cache_entry(cache.entries, batch, cudnn_frontend::graph_cache_capacity);
        const auto dims = cudnn_frontend::make_dims(*this, batch);

        const bool fork_wgrad = device::lanes_available() > 1 && device::active_lane() == 0
            && input_delta.get_data() && input_delta.size() != 0;
        ScopeExit lane_restore([armed = fork_wgrad] { if (armed) device::set_active_lane(0); });
        if (fork_wgrad)
        {
            if (!entry.fork_event) entry.fork_event.create();
            if (!entry.join_event) entry.join_event.create();
            device::record_event(entry.fork_event.get(), device::lane_stream(0));
            device::set_active_lane(1);
            device::stream_wait_event(device::lane_stream(1), entry.fork_event.get());
        }

        if (!entry.wgrad.slot)
        {
            if (input.is_bf16()
                && cudnn_frontend::build_preferred(*this, "wgrad", batch, "BF16 store + widening cast per step",
                       [&] { cudnn_frontend::build_wgrad(entry.wgrad, dims, type, true); }))
                cudnn_frontend::build_preferred(*this, "wgrad", batch, "FP32 store kept untimed",
                    [&] { cudnn_frontend::build_wgrad(entry.wgrad_alternative, dims, type, false); });
            else
                cudnn_frontend::build_wgrad(entry.wgrad, dims, type, false);
        }

        cudnn_frontend::run_faster(entry.wgrad, entry.wgrad_alternative, [&](ConvGraphCache::WeightGradient& wgrad)
        {
            const bool widen = input.is_bf16() && !wgrad.fp32_output;
            bfloat16* dw_bf16 = widen ? ensure_bf16_gradient_workspace(weight_gradient.size()) : nullptr;

            cudnn_frontend::VariantPack tensors;
            tensors[wgrad.DY] = output_delta.get_data();
            tensors[wgrad.X]  = input.get_data();
            tensors[wgrad.DW] = widen ? static_cast<void*>(dw_bf16) : weight_gradient.get_data();

            cudnn_frontend::run_slot(wgrad.slot, tensors, "ConvolutionOperator wgrad",
                                     cudnn_frontend::conv_timing_label(*this, "conv_wgrad"), false);

            if (widen)
                cast_bf16_to_fp32(weight_gradient.size(), dw_bf16, weight_gradient.as<float>());
        });

        if (use_bias)
        {
            if (!entry.bgrad.graph) cudnn_frontend::build_bgrad(entry, dims, type);

            cudnn_frontend::VariantPack bgrad_tensors;
            bgrad_tensors[entry.bgrad_DY] = output_delta.get_data();
            bgrad_tensors[entry.bgrad_DB] = bias_gradient.get_data();

            cudnn_frontend::run_slot(entry.bgrad, bgrad_tensors, "ConvolutionOperator bgrad",
                                     cudnn_frontend::conv_timing_label(*this, "conv_bgrad"), false);
        }

        if (fork_wgrad)
        {
            device::record_event(entry.join_event.get(), device::lane_stream(1));
            device::set_active_lane(0);
        }

        if (input_delta.get_data() && input_delta.size() != 0)
        {
            const bool want_add = addend.get_data() && addend.size() == input_delta.size();

            if (!entry.dgrad.slot)
            {
                if (want_add
                    && cudnn_frontend::build_preferred(*this, "dgrad", batch, "residual delta added separately",
                           [&] { cudnn_frontend::build_dgrad(entry.dgrad, dims, type, true); }))
                    cudnn_frontend::build_preferred(*this, "dgrad", batch, "residual addition kept fused",
                        [&] { cudnn_frontend::build_dgrad(entry.dgrad_alternative, dims, type, false); });
                else
                    cudnn_frontend::build_dgrad(entry.dgrad, dims, type, false);
            }

            // Timing reruns the addition, which is only harmless when it does not read its own output.
            if (addend.get_data() == input_delta.get_data())
                entry.dgrad_alternative = {};

            cudnn_frontend::run_faster(entry.dgrad, entry.dgrad_alternative, [&](ConvGraphCache::DataGradient& dgrad)
            {
                cudnn_frontend::VariantPack dgrad_tensors;
                dgrad_tensors[dgrad.DY] = output_delta.get_data();
                dgrad_tensors[dgrad.W]  = weights.get_data();
                dgrad_tensors[dgrad.DX] = input_delta.get_data();
                if (dgrad.adds) dgrad_tensors[dgrad.R] = addend.get_data();

                cudnn_frontend::run_slot(dgrad.slot, dgrad_tensors, "ConvolutionOperator dgrad",
                                         cudnn_frontend::conv_timing_label(*this, "conv_dgrad"), false);

                if (want_add && !dgrad.adds)
                    add(input_delta, addend, input_delta);
            });
        }

        if (fork_wgrad)
            device::stream_wait_event(device::lane_stream(0), entry.join_event.get());
    });

    if (!ran) cudnn_frontend::throw_frontend_unavailable("ConvolutionOperator: GPU convolution backward");
}

#else

void ConvolutionOperator::apply_gpu(const TensorView&, TensorView&) const                          OPENNN_CUDA_STUB_BODY(apply_gpu)
void ConvolutionOperator::apply_delta_gpu(const TensorView&, const TensorView&, TensorView&, const TensorView&) const OPENNN_CUDA_STUB_BODY(apply_delta_gpu)

#endif

}
