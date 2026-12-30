// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/string_utilities.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_normalization.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/core/profiler.h"
#endif

namespace opennn
{

static void validate_convolution_configuration(const Shape& input_shape,
                                               const Shape& kernel_shape,
                                               const Shape& stride_shape,
                                               const string& convolution_type,
                                               bool batch_normalization,
                                               bool residual,
                                               const string& label)
{
    throw_if(input_shape.get_rank() != 3,
             "Convolutional layer '{}': input shape must have 3 dimensions, read {}.",
             label, input_shape.get_rank());
    throw_if(kernel_shape.get_rank() != 4,
             "Convolutional layer '{}': kernel shape must have 4 dimensions, read {}.",
             label, kernel_shape.get_rank());
    throw_if(stride_shape.get_rank() != 2,
             "Convolutional layer '{}': stride must have 2 dimensions, read {}.",
             label, stride_shape.get_rank());

    throw_if(kernel_shape[0] <= 0 || kernel_shape[1] <= 0
             || kernel_shape[2] <= 0 || kernel_shape[3] <= 0,
             "Convolutional layer '{}': every kernel dimension must be positive, read {}.",
             label, shape_to_string(kernel_shape));
    throw_if(stride_shape[0] <= 0 || stride_shape[1] <= 0,
             "Convolutional layer '{}': stride must be positive, read {}.",
             label, shape_to_string(stride_shape));

    throw_if(kernel_shape[2] != input_shape[2],
             "Convolutional layer '{}': kernel channels ({}) must match input channels ({}).",
             label, kernel_shape[2], input_shape[2]);
    throw_if(stride_shape[0] > input_shape[0] || stride_shape[1] > input_shape[1],
             "Convolutional layer '{}': stride {} cannot be bigger than input shape {}.",
             label, shape_to_string(stride_shape), shape_to_string(input_shape));

    throw_if(!contains({"Valid", "Same"}, convolution_type),
             "Convolutional layer '{}': convolution type must be 'Valid' or 'Same', read '{}'.",
             label, convolution_type);
    throw_if(convolution_type == "Valid"
             && (kernel_shape[0] > input_shape[0] || kernel_shape[1] > input_shape[1]),
             "Convolutional layer '{}': kernel shape {} cannot be bigger than input shape {} "
             "with Valid convolution.",
             label, shape_to_string(kernel_shape), shape_to_string(input_shape));
    throw_if(convolution_type == "Same"
             && (kernel_shape[0] % 2 == 0 || kernel_shape[1] % 2 == 0),
             "Convolutional layer '{}': kernel height and width must be odd with Same convolution, "
             "read {}.",
             label, shape_to_string(kernel_shape));
    throw_if(residual && !batch_normalization,
             "Convolutional layer '{}': a residual input requires batch normalization.",
             label);
}

template<typename Visit>
static void for_each_kernel_weight(const ConvolutionKernel& convolution, Visit&& visit)
{
    const Index O  = convolution.kernels_number;
    const Index kH = convolution.kernel_height;
    const Index kW = convolution.kernel_width;
    const Index I  = convolution.kernel_channels;

    for (Index o = 0; o < O; ++o)
        for (Index h = 0; h < kH; ++h)
            for (Index w = 0; w < kW; ++w)
                for (Index i = 0; i < I; ++i)
                    visit(o*kH*kW*I + h*kW*I + w*I + i, o*I*kH*kW + i*kH*kW + h*kW + w, o);
}

Convolutional::Convolutional(const Shape& new_input_shape,
                             const Shape& new_kernel_shape,
                             const string& new_activation_function,
                             const Shape& new_stride_shape,
                             const string& new_convolution_type,
                             BatchNormalization new_batch_normalization,
                             const string& new_label)
    : Layer(LayerType::Convolutional)
{
    set(new_input_shape,
        new_kernel_shape,
        new_activation_function,
        new_stride_shape,
        new_convolution_type,
        new_batch_normalization,
        new_label);
}

Shape Convolutional::get_output_shape() const
{
    return { get_output_height(), get_output_width(), convolution.kernels_number };
}

Index Convolutional::get_output_height() const
{
    return use_padding
        ? ceil_div(convolution.input_height, convolution.row_stride)
        : (convolution.input_height - convolution.kernel_height) / convolution.row_stride + 1;
}

Index Convolutional::get_output_width() const
{
    return use_padding
        ? ceil_div(convolution.input_width, convolution.column_stride)
        : (convolution.input_width - convolution.kernel_width) / convolution.column_stride + 1;
}

Index Convolutional::get_padding_height() const
{
    if (!use_padding) return 0;

    const Index total_padding =
        max(Index(0), (get_output_height() - 1) * convolution.row_stride + convolution.kernel_height - convolution.input_height);

    return (total_padding + 1) / 2;
}

Index Convolutional::get_padding_width() const
{
    if (!use_padding) return 0;

    const Index total_padding =
        max(Index(0), (get_output_width() - 1) * convolution.column_stride + convolution.kernel_width - convolution.input_width);

    return (total_padding + 1) / 2;
}

vector<TensorSpec> Convolutional::get_forward_specs(Index batch_size) const
{
    const Shape output_shape = {batch_size, get_output_height(), get_output_width(), convolution.kernels_number};
    const Type act = compute_dtype;

    const Shape convolution_view_shape = batch_norm.active() ? output_shape          : Shape{};
    const TensorSpec stats = batch_norm.saved_statistic();

    // Only the CUDA batch normalization writes and reads the ReLU bitmask.
    const bool relu_mask = batch_norm.fuse_relu && compute_device == Device::CUDA
        && convolution.kernels_number % 8 == 0;
    const Shape relu_mask_shape = relu_mask
        ? Shape{batch_size, get_output_height(), get_output_width(), convolution.kernels_number / 8}
        : Shape{};

    // One image of the widened input in its largest layout.
    Index widened_size = 0;
#ifdef OPENNN_HAS_CUDA
    if (widens_input())
        for (const auto& candidate : widened_convolutions)
            widened_size = max(widened_size, candidate.image.size());
#endif
    const Shape widened_input_shape = widened_size > 0 ? Shape{batch_size, widened_size} : Shape{};

    // Folded inference convolves straight into the output and never writes
    // ConvolutionView; the unfolded fallback does. Recomputing activations,
    // a training pass convolves the input into it again for the backward.
    return {
            {.shape = convolution_view_shape, .dtype = act,
             .inference_elidable = folds_inference(compute_device),
             .recomputable = batch_norm.active()},
            stats, stats,
            {relu_mask_shape,        Type::INT8, ForwardSlotKind::TrainingOnly},
            {widened_input_shape,    act,        ForwardSlotKind::InferenceOnly},
            {output_shape,           act},
    };
}

bool Convolutional::widens_input() const noexcept
{
#ifdef OPENNN_HAS_CUDA
    return compute_device == Device::CUDA && !widened_convolutions.empty();
#else
    return false;
#endif
}

#ifdef OPENNN_HAS_CUDA
void Convolutional::configure_widened()
{
    widened_convolutions.clear();
    widened_choices.clear();

    // Device placement can change without reconfiguring the layer. Prepare
    // the CUDA layouts here and reserve their input only on that device.
    if (!folds_inference(Device::CUDA) || convolution.kernel_channels >= 4) return;

    // Pad one to three channels to four for vector loads. This first candidate
    // also serves during capture, before any choice has been timed.
    widened_convolutions.emplace_back().image = {convolution.input_height, convolution.input_width, 4};
    if (convolution.row_stride != 2 || convolution.column_stride != 2
        || convolution.kernel_height < 2 || convolution.kernel_width < 2)
        return;

    // With stride two, a half-sized kernel can read 2x2 blocks as channels.
    // The fastest alignment and placement of the scale vary by card and batch.
    const Index height = get_output_height() + ceil_div(convolution.kernel_height, Index(2)) - 1;
    const Index width = get_output_width() + ceil_div(convolution.kernel_width, Index(2)) - 1;
    for (const Index multiple : {Index(4), Index(16)})
    {
        const Index channels = ceil_div(4 * convolution.kernel_channels, multiple) * multiple;
        const auto append = [&](bool scaled)
        {
            auto& candidate = widened_convolutions.emplace_back();
            candidate.image = {height, width, channels};
            candidate.space_to_depth = true;
            candidate.scale_in_weights = scaled;
        };
        append(false);
        if (weights_dtype == Type::BF16 && compute_dtype == Type::BF16) append(true);
    }
}
#endif

vector<TensorSpec> Convolutional::get_backward_specs(Index batch_size) const
{
    vector<TensorSpec> specs = {{Shape{batch_size}.append(get_input_shape()), compute_dtype}};

    if (get_residual())
        specs.push_back({Shape{batch_size}.append(get_output_shape()), compute_dtype});

    return specs;
}

void Convolutional::set_residual(bool new_residual)
{
    throw_if(new_residual && !batch_norm.active(),
             "Convolutional: a residual input requires batch normalization.");

    batch_norm.fuse_add = new_residual;

    configure_convolution();
}

void Convolutional::configure_convolution()
{
    mark_parameter_layout_changed();
    convolution.use_bias = !batch_norm.active();

    convolution.padding_height = get_padding_height();
    convolution.padding_width  = get_padding_width();

    convolution.compute_dtype = compute_dtype;
    convolution.weights_dtype = weights_dtype;

    const bool relu = activation_function == ActivationFunction::ReLU;
    convolution.fuse_relu = relu && !batch_norm.active();
    batch_norm.fuse_relu = relu && batch_norm.active();

    // What was built for the previous configuration only holds memory.
    convolution.forget_graphs();
    batch_norm.forget_graphs();
    batch_norm.invalidate_inference_cache();
#ifdef OPENNN_HAS_CUDA
    folded_versions = {};
    configure_widened();
#endif
}

void Convolutional::set(const Shape& new_input_shape,
                        const Shape& new_kernel_shape,
                        const string& new_activation_function,
                        const Shape& new_stride_shape,
                        const string& new_convolution_type,
                        BatchNormalization new_batch_normalization,
                        const string& new_label)
{
    const bool use_batch_normalization = new_batch_normalization == BatchNormalization::Yes;

    validate_convolution_configuration(new_input_shape,
                                       new_kernel_shape,
                                       new_stride_shape,
                                       new_convolution_type,
                                       use_batch_normalization,
                                       get_residual(),
                                       new_label);

    convolution.input_height    = new_input_shape[0];
    convolution.input_width     = new_input_shape[1];

    convolution.kernel_height   = new_kernel_shape[0];
    convolution.kernel_width    = new_kernel_shape[1];
    convolution.kernel_channels = new_kernel_shape[2];
    convolution.kernels_number  = new_kernel_shape[3];

    convolution.row_stride      = new_stride_shape[0];
    convolution.column_stride   = new_stride_shape[1];

    use_padding     = (new_convolution_type == "Same");

    set_label(new_label);

    batch_norm.set_enabled(use_batch_normalization, convolution.kernels_number);
    set_activation_function(new_activation_function);
}

void Convolutional::apply_input_shape(const Shape& new_input_shape)
{
    throw_if(new_input_shape.get_rank() != 3, "Input shape rank must be 3.");

    convolution.input_height = new_input_shape[0];
    convolution.input_width = new_input_shape[1];
    convolution.kernel_channels = new_input_shape[2];

    configure_convolution();
}

void Convolutional::set_activation_function(const string& new_activation_function)
{
    const auto function = activation_function_from_string(new_activation_function);
    throw_if(function == ActivationFunction::Softmax,
             "Softmax is not a valid activation for a convolutional layer.");
    throw_if(activation_needs_input(function),
             "Convolutional: input-derivative activations (e.g. GELU, SiLU) are not supported; "
             "use a standalone Activation layer after the convolution.");

    activation_function = function;
    configure_convolution();
}

void Convolutional::set_batch_normalization(bool new_batch_normalization)
{
    throw_if(get_residual() && !new_batch_normalization,
             "Convolutional layer '{}': a residual input requires batch normalization.", label);
    batch_norm.set_enabled(new_batch_normalization, convolution.kernels_number);
    configure_convolution();
}

void Convolutional::read_JSON_body(const Json* convolutional_layer_element)
{
    const auto read_index = [&](const char* field) { return read_json_index(convolutional_layer_element, field); };

    batch_norm.fuse_add = read_json_bool(convolutional_layer_element, "Residual");

    set(get_input_shape(),
        Shape{read_index("KernelsHeight"), read_index("KernelsWidth"),
              read_index("KernelsChannels"), read_index("KernelsNumber")},
        read_json_string(convolutional_layer_element, "Activation", activation_function_to_string(get_activation_function())),
        string_to_shape(read_json_string(convolutional_layer_element, "StrideDimensions")),
        read_json_string(convolutional_layer_element, "Convolution"),
        read_json_bool(convolutional_layer_element, "BatchNormalization")
            ? BatchNormalization::Yes : BatchNormalization::No,
        label);
    batch_norm.from_JSON(convolutional_layer_element);
}

void Convolutional::write_JSON_body(Json& json) const
{
    json.set({
        {"KernelsNumber", get_kernels_number()},
        {"KernelsHeight", get_kernel_height()},
        {"KernelsWidth", get_kernel_width()},
        {"KernelsChannels", get_kernel_channels()},
        {"StrideDimensions", shape_to_string({get_row_stride(), get_column_stride()})},
        {"Convolution", use_padding ? "Same" : "Valid"},
        {"BatchNormalization", batch_norm.active()},
        {"Residual", get_residual()}
    });
    batch_norm.to_JSON(json);
    json.set("Activation", activation_function_to_string(activation_function));
}

void Convolutional::load_darknet_weights(FILE* f)
{
    throw_if(!f, "Convolutional::load_darknet_weights: the weights file is not open.");

    // Read the whole record before changing any parameter. A short read
    // must leave the layer and its cached inference coefficients in sync.
    const size_t filters = size_t(convolution.kernels_number);
    const size_t header = (batch_norm.active() ? 4 : 1) * filters;
    const size_t weights = filters * convolution.kernel_channels * convolution.kernel_height * convolution.kernel_width;
    vector<float> record(header + weights);
    throw_if(fread(record.data(), sizeof(float), record.size(), f) != record.size(),
             "Convolutional::load_darknet_weights: incomplete Darknet record.");

    // Both formats store kernels in OIHW order.
    const float* kernel = record.data() + header;
    if (!batch_norm.active()) return load_onnx_conv_bias(record.data(), kernel);

    // Keep the learned shift and scale. The source domain's statistics
    // produced NaNs on validation, so let training estimate them again.
    float* const mean = record.data() + 2 * filters;
    float* const variance = mean + filters;
    fill_n(mean, filters, 0.0f);
    fill_n(variance, filters, 1.0f);
    load_conv_batch_normalization(kernel, record.data() + filters, record.data(), mean, variance);
}

void Convolutional::load_onnx_folded_conv_bn(const float* kernel_nchw,
                                             const float* folded_bias)
{
    // BN is folded into the ONNX conv.bias. An identity BN keeps the combined
    // computation equivalent: BN(x) = 1*(x-0)/sqrt(1+eps) + folded_bias ≈ x + folded_bias.
    const vector<float> ones(size_t(convolution.kernels_number), 1.0f);
    const vector<float> zeros(size_t(convolution.kernels_number), 0.0f);
    load_conv_batch_normalization(kernel_nchw, ones.data(), folded_bias, zeros.data(), ones.data());
}

void Convolutional::load_conv_batch_normalization(const float* kernel_oihw,
                                                  const float* gamma,
                                                  const float* beta,
                                                  const float* running_mean,
                                                  const float* running_variance)
{
    throw_if(!batch_norm.active(),
             "Convolutional layer '{}': load_conv_batch_normalization requires batch normalization.",
             label);

    const Index O = convolution.kernels_number;

    float* const weights = convolution.weights.as<float>();
    for_each_kernel_weight(convolution, [&](Index ohwi, Index oihw, Index)
                           { weights[ohwi] = kernel_oihw[oihw]; });

    copy_n(gamma,            O, batch_norm.gamma.as<float>());
    copy_n(beta,             O, batch_norm.beta.as<float>());
    copy_n(running_mean,     O, batch_norm.running_mean.as<float>());
    copy_n(running_variance, O, batch_norm.running_variance.as<float>());
    invalidate_folded();
}

void Convolutional::get_folded_parameters(vector<float>& kernel_oihw, vector<float>& bias) const
{
    const Index O  = convolution.kernels_number;
    const Index kH = convolution.kernel_height;
    const Index kW = convolution.kernel_width;
    const Index I  = convolution.kernel_channels;

    const auto check_view = [&](const TensorView& view, Index expected_size)
    {
        throw_if(!view.get_data() || view.get_type() != Type::FP32 || view.is_cuda()
                 || view.size() != expected_size,
                 "Convolutional layer '{}': parameters must be FP32 and on the host.", label);
    };

    check_view(convolution.weights, O * kH * kW * I);

    VectorR scale = VectorR::Ones(O);

    if (batch_norm.active())
    {
        VectorR shift;
        batch_norm.host_affine(scale, shift);
        bias.assign(shift.data(), shift.data() + O);
    }
    else
    {
        check_view(convolution.bias, O);
        bias.assign(convolution.bias.as<float>(), convolution.bias.as<float>() + O);
    }

    const float* src = convolution.weights.as<float>();
    kernel_oihw.resize(size_t(O * I * kH * kW));
    for_each_kernel_weight(convolution, [&](Index ohwi, Index oihw, Index o)
                           { kernel_oihw[size_t(oihw)] = src[ohwi] * scale(o); });
}

string Convolutional::write_expression(const vector<string>& inputs, const vector<string>& outputs) const
{
    const Shape shape = get_input_shape();
    const Shape output = get_output_shape();
    throw_if(get_residual() || ssize(inputs) != shape.size() || ssize(outputs) != output.size(),
             "Convolutional::write_expression: expected a single input and matching tensor dimensions.");
    vector<float> kernel, bias;
    get_folded_parameters(kernel, bias);
    const string activation = activation_function_to_string(get_activation_function());
    ostringstream code;
    code.precision(numeric_limits<float>::max_digits10);
    for (Index y = 0; y < output[0]; ++y)
        for (Index x = 0; x < output[1]; ++x)
            for (Index filter = 0; filter < output[2]; ++filter)
            {
                code << outputs[(y * output[1] + x) * output[2] + filter] << " = "
                     << activation << "(" << bias[filter];
                for (Index ky = 0; ky < get_kernel_height(); ++ky)
                    for (Index kx = 0; kx < get_kernel_width(); ++kx)
                    {
                        const Index iy = y * get_row_stride() + ky - get_padding_height();
                        const Index ix = x * get_column_stride() + kx - get_padding_width();
                        if (iy < 0 || iy >= shape[0] || ix < 0 || ix >= shape[1]) continue;
                        for (Index channel = 0; channel < shape[2]; ++channel)
                        {
                            const Index weight = ((filter * shape[2] + channel) * get_kernel_height() + ky)
                                               * get_kernel_width() + kx;
                            code << " + (" << kernel[weight] << "*" << inputs[(iy * shape[1] + ix) * shape[2] + channel] << ")";
                        }
                    }
                code << ");\n";
            }
    return code.str();
}

void Convolutional::load_onnx_conv_bias(const float* bias, const float* kernel_nchw)
{
    std::copy(bias, bias + convolution.kernels_number, convolution.bias.as<float>());

    float* dst = convolution.weights.as<float>();
    for_each_kernel_weight(convolution, [&](Index ohwi, Index oihw, Index) { dst[ohwi] = kernel_nchw[oihw]; });

    invalidate_folded();
}

void Convolutional::reinit_onnx_cls_out(float prior_bias)
{
    fill_n(convolution.bias.as<float>(), convolution.bias.size(), prior_bias);
    fill_n(convolution.weights.as<float>(), convolution.weights.size(), 0.0f);

    invalidate_folded();
}

vector<ParameterSlot> Convolutional::parameter_slots()
{
    auto slots = convolution.parameter_slots();
    const auto normalization = batch_norm.parameter_slots();
    slots.insert(slots.end(), normalization.begin(), normalization.end());
    return slots;
}

void Convolutional::on_parameters_linked()
{
    invalidate_folded();
#ifdef OPENNN_HAS_CUDA
    // A rebind can change the storage type without changing the layer's shape.
    if (ranges::any_of(widened_convolutions, [&](const WidenedConvolution& candidate)
        { return candidate.convolution && candidate.convolution->weights.get_type() != convolution.weights.get_type(); }))
        configure_widened();
#endif
}

void Convolutional::set_parameters_random()
{
    convolution.set_parameters_random();
    if (batch_norm.active()) batch_norm.init_defaults();
    invalidate_folded();
}

void Convolutional::set_parameters_glorot()
{
    convolution.set_parameters_glorot();
    if (batch_norm.active()) batch_norm.init_defaults();
    invalidate_folded();
}

void Convolutional::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode pass)
{
#ifdef OPENNN_HAS_CUDA
    // A pass that trains the layer leaves its fold stale, also for the
    // propagation of a training run begun before it that holds the layer
    // frozen ahead of its first trainable layer, which would otherwise keep
    // the fold (ForwardPropagation::cache_holds). It is a step of a run, not a
    // write from outside one, so no invalidation is counted.
    if (is_training(pass))
        folded_versions = {};
    else if (forward_propagate_folded(forward_propagation, layer))
        return;

    // Any pass but the folded one would apply batch normalization on top of
    // the scale the weights already carry.
    throw_if(scale_in_weights,
             "Convolutional layer '{}': its weights were deployed for inference with batch "
             "normalization folded in; recompile the network to train it.", label);
#endif

    auto& slots = forward_propagation.slots[layer];
    const auto& inputs = forward_propagation.inputs[layer];
    TensorView& output = slots[Output];

    // Inference on the host applies the batch normalization, the residual and
    // ReLU in the convolution's epilogue and never writes ConvolutionView,
    // which the arena then leaves out (folds_inference).
    if (!is_training(pass) && !inputs[Input].is_cuda() && folds_inference(Device::CPU))
    {
        // The epilogue reads the residual with the output's layout.
        throw_if(get_residual() && (inputs[1].get_shape() != output.get_shape() || inputs[1].get_type() != output.get_type()
                              || inputs[1].is_cuda()),
                 "Convolutional layer '{}': its residual input does not match its output.", label);
        batch_norm.key_inference_cache(forward_propagation, layer);
        const auto [scale, shift] = batch_norm.inference_affine();
        const ConvolutionKernel::FoldedEpilogue folded{scale.data(), shift.data(),
                                                       get_residual() ? inputs[1].as<float>() : nullptr,
                                                       batch_norm.fuse_relu};
        convolution.forward(inputs[Input], output, &folded);
    }
    else
    {
        const int64_t workspace_cap = forward_propagation.get_conv_workspace_cap();
        TensorView& product = batch_norm.active() ? slots[ConvolutionView] : output;
        convolution.forward(inputs[Input], product, nullptr, workspace_cap);
        if (batch_norm.active())
        {
            const bool wrote_mask = batch_norm.forward(product, output, slots[BatchNormMean],
                slots[BatchNormInverseVariance], is_training(pass), workspace_cap,
                get_residual() ? inputs[1] : TensorView{}, slots[ReluMask]);
            forward_propagation.relu_backward_by_layer[layer] = wrote_mask ? ReluBackward::OwnMask : ReluBackward::Pending;
        }
    }

    if (activation_function != ActivationFunction::ReLU)
        activation_forward(output, activation_function);
}

void Convolutional::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    const auto& slots = fp.slots[layer];
    TensorView& delta = bp.output_deltas[layer];
    auto& gradients = bp.slots[layer];

    // A frozen layer whose inputs all come from outside the trainable range
    // has no backward slots: no layer reads its input delta.
    if (gradients.size() <= InputDelta) return;

    const int64_t workspace_cap = fp.get_conv_workspace_cap();
    if (fp.needs_recomputation(layer))
        convolution.forward(fp.inputs[layer][Input], fp.slots[layer][ConvolutionView], nullptr, workspace_cap);

    if (!batch_norm.fuse_relu) activation_backward(slots[Output], delta, activation_function);
    if (batch_norm.active())
    {
        const bool has_mask = fp.relu_backward_by_layer[layer] == ReluBackward::OwnMask;
        batch_norm.backward(slots[ConvolutionView], slots[Output], slots[BatchNormMean],
                            slots[BatchNormInverseVariance], delta, get_is_trainable(), workspace_cap,
                            get_residual() ? gradients[ResidualDelta] : TensorView{},
                            has_mask ? slots[ReluMask] : TensorView{});
    }

    convolution.backward(fp.inputs[layer][Input], delta, gradients[InputDelta],
                         bp.input_delta_addend(layer, 0), workspace_cap, get_is_trainable());
}

bool Convolutional::forward_propagate_widened(ForwardPropagation& forward_propagation, size_t layer,
                                              const function<bool(TensorView&, const SpaceToDepth*)>& fill)
{
#ifdef OPENNN_HAS_CUDA
    return forward_propagate_folded(forward_propagation, layer, &fill);
#else
    (void)forward_propagation; (void)layer; (void)fill;
    return false;
#endif
}

#ifdef OPENNN_HAS_CUDA

// folded_parameters holds the fp32 scale and shift, then, for bf16 weights,
// the shift again in bf16, for convolutions whose weights carry the scale,
// or, for fp32 weights, the scale and shift interleaved for the CUTLASS
// convolution's epilogue.
static Index folded_tail_offset(Index kernels)
{
    return get_aligned_bytes(2 * kernels * Index(sizeof(float)));
}

void Convolutional::on_inference_deployment(bool deployed)
{
    scale_in_weights = false;
    invalidate_folded();

    // Only aligned bf16 convolutions benefit from storing the scale in the
    // weights. For other shapes cuDNN's shift-only engines can be much slower.
    if (!deployed || !batch_norm.active() || weights_dtype != Type::BF16 || convolution.kernel_channels % 8 != 0
        || !convolution.weights.is_bf16() || !convolution.weights.is_cuda()
        || !batch_norm.running_variance.is_cuda())
        return;

    scale_in_weights = true;
    update_folded_parameters();

    const Index kernels = convolution.kernels_number;
    batchnorm_scale_weights_cuda(kernels, convolution.weights.size() / kernels,
                                 folded_parameters.as<float>(),
                                 convolution.weights.as<bfloat16>());

    // The weights without the scale are gone, so every later fold has to give
    // this scale again (check_deployed_scale).
    deployed_scale.resize(kernels);
    device::copy_async(deployed_scale.data(), folded_parameters.as<float>(), kernels * Index(sizeof(float)),
                       device::CopyKind::DeviceToHost, device::get_compute_stream());
    verified_versions = {};
}

// The batch normalization reduced to one fp32 scale and shift per channel and,
// for bf16 weights, the shift again in bf16 after them: the shift-only graph
// of weights that carry the scale adds it in the activations' type.
void Convolutional::update_folded_parameters()
{
    PROFILE_SCOPE_HOST("conv:bn_fold");
    const Index kernels = convolution.kernels_number;

    // The callers fold fp32 or bf16 weights only.
    const bool shift_bf16 = convolution.weights.is_bf16();
    const bool pairs = convolution.weights.is_fp32();

    const Index tail_bytes = shift_bf16 ? kernels * Index(sizeof(bfloat16)) : 2 * kernels * Index(sizeof(float));
    folded_parameters.resize_bytes(folded_tail_offset(kernels) + tail_bytes, Device::CUDA);

    float* const scale = folded_parameters.as<float>();
    float* const shift = scale + kernels;
    char* const tail = folded_parameters.as<char>() + folded_tail_offset(kernels);

    batchnorm_scale_shift_cuda(kernels,
                               batch_norm.gamma.as<float>(), batch_norm.beta.as<float>(),
                               batch_norm.running_mean.as<float>(),
                               batch_norm.running_variance.as<float>(),
                               BN_EPSILON, scale, shift,
                               pairs ? reinterpret_cast<float*>(tail) : nullptr);

    if (shift_bf16)
        cast_fp32_to_bf16(kernels, shift, reinterpret_cast<bfloat16*>(tail),
                          device::get_compute_stream());
}

// New variances or gammas give a fold another scale, which weights that carry
// the deployed one cannot take. Compared on the host once per change of the
// network's versions.
void Convolutional::check_deployed_scale(const array<uint64_t, 2>& versions)
{
    if (versions[0] != 0 && versions == verified_versions) return;

    VectorR scale(deployed_scale.size());
    const DeviceStream stream = device::get_compute_stream();
    device::copy_async(scale.data(), folded_parameters.as<float>(), scale.size() * Index(sizeof(float)),
                       device::CopyKind::DeviceToHost, stream);
    device::synchronize(stream);

    throw_if(memcmp(scale.data(), deployed_scale.data(), size_t(scale.size()) * sizeof(float)) != 0,
             "Convolutional layer '{}': its batch normalization scale changed after a bf16 inference "
             "deployment multiplied the old one into its weights. Load the network, change its "
             "statistics and deploy it again.", label);

    verified_versions = versions;
}

// One graph: convolution, folded batch normalization, residual, activation.
// The add used to be its own pass over the block output and became the
// largest kernel in the network once the fold removed batch norm. Weights
// that carry the scale leave the graph only the shift, in bf16.
void Convolutional::apply_folded(const ConvolutionKernel& folded, const TensorView& input,
                                 bool weights_carry_scale, ForwardPropagation& forward_propagation,
                                 size_t layer)
{
    const Index kernels = convolution.kernels_number;
    char* const tail = folded_parameters.as<char>() + folded_tail_offset(kernels);

    TensorView& output = forward_propagation.slots[layer][Output];
    const TensorView* const shortcut = batch_norm.fuse_add ? &forward_propagation.inputs[layer][1] : nullptr;
    const int64_t workspace_cap = forward_propagation.get_conv_workspace_cap();

    if (weights_carry_scale)
    {
        const TensorView shift(tail, Shape{kernels}, Type::BF16, Device::CUDA);
        folded.apply_gpu_folded(input, nullptr, shift, batch_norm.fuse_relu, output, shortcut, nullptr,
                                workspace_cap);
        return;
    }

    const TensorView scale(folded_parameters.as<float>(), Shape{kernels}, Type::FP32, Device::CUDA);
    const TensorView shift(folded_parameters.as<float>() + kernels, Shape{kernels}, Type::FP32, Device::CUDA);
    const float* const scale_shift_pairs =
        convolution.weights.is_fp32() ? reinterpret_cast<const float*>(tail) : nullptr;

    folded.apply_gpu_folded(input, &scale, shift, batch_norm.fuse_relu, output, shortcut, scale_shift_pairs,
                            workspace_cap);
}

// Images [n, h, w, c] into `to` [n, h', w', c']: in space-to-depth layout
// with `blocks`, else with the channels padded with zeros.
static void widen_cuda(const TensorView& from, const Shape& from_shape, TensorView& to,
                       const SpaceToDepth* blocks)
{
    const Shape& to_shape = to.get_shape();
    from.dispatch([&]<typename T>() {
        if (blocks)
            space_to_depth_cuda<T>(from_shape[0], from_shape[1], from_shape[2], to_int(from_shape[3]),
                                   blocks->pad_top, blocks->pad_left, to_shape[1], to_shape[2],
                                   to_int(to_shape[3]), from.as<T>(), to.as<T>());
        else
            pad_channels_cuda<T>(from_shape[0] * from_shape[1] * from_shape[2], to_int(from_shape[3]),
                                 to_int(to_shape[3]), from.as<T>(), to.as<T>());
    });
}

const ConvolutionKernel& Convolutional::widened_convolution(WidenedConvolution& widened)
{
    const ConvolutionKernel& source = convolution;
    if (!widened.convolution)
        widened.convolution = source.widened(widened.image, widened.space_to_depth);

    ConvolutionKernel& target = *widened.convolution;

    if (widened.weights_stale)
    {
        const Type type = source.weights.get_type();
        const Index kernels = source.kernels_number;
        const Shape shape{kernels, target.kernel_height, target.kernel_width, target.kernel_channels};
        widened.weights.resize_bytes(shape.size() * type_bytes(type), Device::CUDA);
        target.weights = TensorView(widened.weights.data(), shape, type, Device::CUDA);

        const SpaceToDepth unpadded{};
        widen_cuda(source.weights, {kernels, source.kernel_height, source.kernel_width, source.kernel_channels},
                   target.weights, widened.space_to_depth ? &unpadded : nullptr);

        if (widened.scale_in_weights)
            batchnorm_scale_weights_cuda(kernels, shape.size() / kernels, folded_parameters.as<float>(),
                                         target.weights.as<bfloat16>());

        widened.weights_stale = false;
    }

    return target;
}

Convolutional::WidenedConvolution& Convolutional::select_widened(ForwardPropagation& fp, size_t layer)
{
    if (widened_convolutions.size() == 1) return widened_convolutions.front();

    const TensorView& input = fp.inputs[layer][Input];
    const Index batch = input.get_shape()[0];
    const int chosen = device::kept_choice(widened_choices, batch, 0, [&]
    {
        // Time only the convolution. The selected input is filled after timing.
        const auto run = [&](size_t index)
        {
            auto& candidate = widened_convolutions[index];
            apply_folded(widened_convolution(candidate), candidate.input(fp.slots[layer][WidenedInput]),
                         candidate.scale_in_weights, fp, layer);
        };

        vector<float> milliseconds;
        const int choice = 1 + device::fastest_variant([&] { run(0); },
            [&](int variant) { run(size_t(variant) + 1); return true; },
            int(widened_convolutions.size()) - 1, 1.0f, &milliseconds);
        const auto& winner = widened_convolutions[size_t(choice)];
        device::log_kernel_choice("Convolutional widened input", convolution.describe(batch, input.get_type()),
                                  format("{} channels{}{}", winner.image[2],
                                         winner.space_to_depth ? ", space-to-depth" : "",
                                         winner.scale_in_weights ? ", scale in the weights" : ""),
                                  milliseconds);
        return choice;
    });
    return widened_convolutions[size_t(chosen)];
}

bool Convolutional::forward_propagate_folded(ForwardPropagation& fp, size_t layer,
                                             const function<bool(TensorView&, const SpaceToDepth*)>* fill)
{
    const TensorView& input = fp.inputs[layer][Input];
    if (!input.is_cuda() || !folds_inference(Device::CUDA)) return false;

    const TensorView& slot = fp.slots[layer][WidenedInput];
    const bool widen = widens_input() && !slot.empty();
    if (fill && !widen) return false;

    if (!fp.cache_holds(layer, folded_versions))
    {
        const array<uint64_t, 2> versions{fp.get_parameters_version(), fp.get_states_version()};
        update_folded_parameters();
        if (scale_in_weights) check_deployed_scale(versions);
        // A training arena can run inference without a widened input. The
        // next widened pass must still rebuild its copy of the weights.
        for (auto& candidate : widened_convolutions) candidate.weights_stale = true;
        folded_versions = versions;
    }

    throw_if(scale_in_weights && !input.is_bf16(),
             "Convolutional layer '{}': weights deployed for bf16 inference need bf16 inputs.", label);

    if (widen)
    {
        auto& candidate = select_widened(fp, layer);
        TensorView widened = candidate.input(slot);
        const SpaceToDepth blocks{convolution.padding_height, convolution.padding_width};
        const auto* transform = candidate.space_to_depth ? &blocks : nullptr;
        if (fill)
        {
            if (!(*fill)(widened, transform)) return false;
        }
        else
            widen_cuda(input, input.get_shape(), widened, transform);

        apply_folded(widened_convolution(candidate), widened, candidate.scale_in_weights, fp, layer);
    }
    else
        apply_folded(convolution, input, scale_in_weights, fp, layer);

    if (!batch_norm.fuse_relu) activation_forward(fp.slots[layer][Output], activation_function);
    return true;
}

#endif

}
