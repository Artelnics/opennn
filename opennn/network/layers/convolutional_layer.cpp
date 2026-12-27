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
static void for_each_kernel_weight(const ConvolutionOperator& convolution, Visit&& visit)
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
    operators = {&convolution, &batch_norm, &activation_operator};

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
    const Shape bn_stat_shape          = batch_norm.active() ? Shape{convolution.kernels_number} : Shape{};

    const bool relu_mask = batch_norm.active() && batch_norm.fuse_relu && convolution.kernels_number % 8 == 0;
    const Shape relu_mask_shape = relu_mask
        ? Shape{batch_size, get_output_height(), get_output_width(), convolution.kernels_number / 8}
        : Shape{};

    // One image of the widened input in its largest layout.
    Index widened_size = 0;
    for (const WidenedLayout& layout : widened_layouts())
        widened_size = max(widened_size, widened_image_shape(layout).size());
    const Shape padded_input_shape = widened_size > 0 ? Shape{batch_size, widened_size} : Shape{};

    return {
                                     {convolution_view_shape, act},
                                     {bn_stat_shape,          Type::FP32},
                                     {bn_stat_shape,          Type::FP32},
                                     {relu_mask_shape,        Type::INT8},
                                     {padded_input_shape,     act},
                                     {output_shape,           act},
    };
}

Index Convolutional::padded_input_channels() const noexcept
{
#ifdef OPENNN_HAS_CUDA
    const Index channels = convolution.kernel_channels;
    if (compute_device != Device::CUDA || !batch_norm.active() || channels <= 0 || channels >= 4
        || (weights_dtype != Type::FP32 && weights_dtype != Type::BF16))
        return 0;
    return 4;
#else
    return 0;
#endif
}

vector<Convolutional::WidenedLayout> Convolutional::widened_layouts() const
{
    const Index padded_channels = padded_input_channels();
    if (padded_channels == 0) return {};

    vector<WidenedLayout> layouts = {{padded_channels, false, false}};

    // A stride-2 convolution also reads its input in space-to-depth layout,
    // with four times the channels and half the kernel. ResNet-50's 7x7 first
    // layer in bf16 at batch 512 on an H100 took 3.39 ms widened, 2.61 ms over
    // 12 channels, 1.75 ms over 16 and 1.33 ms over 16 with the scale in the
    // weights; at batch 128 on an RTX 3060 Laptop 3.28, 2.39, 2.72 and 4.60 ms.
    // Which serves best depends on the card and the batch, so each is timed.
    if (convolution.row_stride != 2 || convolution.column_stride != 2
        || convolution.kernel_height < 2 || convolution.kernel_width < 2)
        return layouts;

    const bool bf16 = weights_dtype == Type::BF16 && compute_dtype == Type::BF16;
    for (const Index multiple : {Index(4), Index(16)})
    {
        const Index channels = ceil_div(4 * convolution.kernel_channels, multiple) * multiple;
        layouts.push_back({channels, true, false});
        if (bf16) layouts.push_back({channels, true, true});
    }
    return layouts;
}

Shape Convolutional::widened_image_shape(const WidenedLayout& layout) const
{
    if (!layout.space_to_depth)
        return {convolution.input_height, convolution.input_width, layout.channels};

    // The two-by-two blocks the halved kernel reads for the layer's output.
    return {get_output_height() + ceil_div(convolution.kernel_height, Index(2)) - 1,
            get_output_width() + ceil_div(convolution.kernel_width, Index(2)) - 1,
            layout.channels};
}

vector<TensorSpec> Convolutional::get_backward_specs(Index batch_size) const
{
    vector<TensorSpec> specs = {{Shape{batch_size}.append(get_input_shape()), compute_dtype}};

    if (residual)
        specs.push_back({Shape{batch_size}.append(get_output_shape()), compute_dtype});

    return specs;
}

void Convolutional::set_residual(bool new_residual)
{
    throw_if(new_residual && !batch_norm.active(),
             "Convolutional: a residual input requires batch normalization.");

    residual = new_residual;

    update_convolution_operator();
}

void Convolutional::update_convolution_operator()
{
    convolution.use_bias = !batch_norm.active();

    convolution.padding_height = get_padding_height();
    convolution.padding_width  = get_padding_width();

    convolution.output_slots = batch_norm.active()
        ? vector<size_t>{ConvolutionView}
        : vector<size_t>{Output};

    if (batch_norm.active())
    {
        batch_norm.input_slots  = {ConvolutionView};
        batch_norm.output_slots = {Output, BatchNormMean, BatchNormInverseVariance, ReluMask};
    }

    activation_operator.input_slots  = {Output};
    activation_operator.output_slots = {Output};

    const bool relu = (activation_operator.activation_function == ActivationFunction::ReLU);
    const bool fuse_bn_relu = relu && batch_norm.active();
    const bool fuse_bn_add  = residual && batch_norm.active();

    convolution.fuse_relu = relu && !batch_norm.active();
    batch_norm.fuse_relu          = fuse_bn_relu;
    batch_norm.fuse_add           = fuse_bn_add;
    batch_norm.residual_delta_slot = fuse_bn_add ? 2 : 0;
    activation_operator.forward_fused      = relu;
    activation_operator.backward_fused     = fuse_bn_relu;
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
                                       residual,
                                       new_label);

    convolution.input_height    = new_input_shape[0];
    convolution.input_width     = new_input_shape[1];
    input_channels  = new_input_shape[2];

    convolution.kernel_height   = new_kernel_shape[0];
    convolution.kernel_width    = new_kernel_shape[1];
    convolution.kernel_channels = new_kernel_shape[2];
    convolution.kernels_number  = new_kernel_shape[3];

    convolution.row_stride      = new_stride_shape[0];
    convolution.column_stride   = new_stride_shape[1];

    use_padding     = (new_convolution_type == "Same");

    set_label(new_label);

    set_activation_function(new_activation_function);

    batch_norm.set_enabled(use_batch_normalization, convolution.kernels_number);

    update_convolution_operator();
}

void Convolutional::apply_input_shape(const Shape& new_input_shape)
{
    throw_if(new_input_shape.get_rank() != 3, "Input shape rank must be 3.");

    convolution.input_height = new_input_shape[0];
    convolution.input_width = new_input_shape[1];
    input_channels = new_input_shape[2];

    update_convolution_operator();
}

void Convolutional::set_activation_function(const string& new_activation_function)
{
    apply_activation(ActivationOperator::from_string(new_activation_function));
}

void Convolutional::apply_activation(ActivationFunction function)
{
    throw_if(function == ActivationFunction::Softmax,
             "Softmax is not a valid activation for a convolutional layer.");
    throw_if(activation_needs_input(function),
             "Convolutional: input-derivative activations (e.g. GELU, SiLU) are not supported; "
             "use a standalone Activation layer after the convolution.");

    activation_operator.set_activation_function(function);
    update_convolution_operator();
}

void Convolutional::set_batch_normalization(bool new_batch_normalization)
{
    batch_norm.set_enabled(new_batch_normalization, convolution.kernels_number);
    update_convolution_operator();
}

void Convolutional::read_JSON_body(const Json* convolutional_layer_element)
{
    const auto read_index = [&](const char* field) { return read_json_index(convolutional_layer_element, field); };

    // The activation follows from the operator's own JSON; set() validates the
    // residual input against the batch normalization read here.
    residual = read_json_bool(convolutional_layer_element, "Residual");

    set(get_input_shape(),
        Shape{read_index("KernelsHeight"), read_index("KernelsWidth"),
              read_index("KernelsChannels"), read_index("KernelsNumber")},
        ActivationOperator::to_string(get_activation_function()),
        string_to_shape(read_json_string(convolutional_layer_element, "StrideDimensions")),
        read_json_string(convolutional_layer_element, "Convolution"),
        read_json_bool(convolutional_layer_element, "BatchNormalization")
            ? BatchNormalization::Yes : BatchNormalization::No,
        label);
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
        {"Residual", residual}
    });
}

void Convolutional::load_darknet_weights(FILE* f)
{
    throw_if(!f, "Convolutional::load_darknet_weights: the weights file is not open.");

    const auto read_floats = [f](float* destination, Index count, const char* part)
    {
        throw_if(fread(destination, sizeof(float), size_t(count), f) != size_t(count),
                 "Convolutional::load_darknet_weights: cannot read the {} of the Darknet record.",
                 part);
    };

    const Index filters  = convolution.kernels_number;
    const Index height   = convolution.kernel_height;
    const Index width    = convolution.kernel_width;
    const Index channels = convolution.kernel_channels;

    if (batch_norm.active())
    {
        const Index features = batch_norm.features;

        read_floats(batch_norm.beta.as<float>(),             features, "batch normalization shifts");
        read_floats(batch_norm.gamma.as<float>(),            features, "batch normalization scales");
        read_floats(batch_norm.running_mean.as<float>(),     features, "batch normalization running means");
        read_floats(batch_norm.running_variance.as<float>(), features, "batch normalization running variances");

        // Pretrained running statistics describe the source domain, not ours, and
        // produced NaN on the first validation pass; the EMA re-learns them.
        fill_n(batch_norm.running_mean.as<float>(), features, 0.0f);
        fill_n(batch_norm.running_variance.as<float>(), features, 1.0f);
    }
    else
        read_floats(convolution.bias.as<float>(), filters, "biases");

    // Darknet stores kernels as [F][C][R][S]; OpenNN keeps them as [F][R][S][C].
    vector<float> darknet_weights(size_t(filters * channels * height * width));
    read_floats(darknet_weights.data(), ssize(darknet_weights), "weights");

    float* const weights = convolution.weights.as<float>();
    for_each_kernel_weight(convolution, [&](Index ohwi, Index oihw, Index)
                           { weights[ohwi] = darknet_weights[size_t(oihw)]; });

    if (batch_norm.active())
        batch_norm.invalidate_inference_cache();

    invalidate_folded();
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
    batch_norm.invalidate_inference_cache();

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

    vector<float> scale(size_t(O), 1.0f);
    bias.assign(size_t(O), 0.0f);

    if (batch_norm.active())
    {
        for (const TensorView* view : {&batch_norm.gamma, &batch_norm.beta,
                                       &batch_norm.running_mean, &batch_norm.running_variance})
            check_view(*view, O);

        const float* gamma    = batch_norm.gamma.as<float>();
        const float* beta     = batch_norm.beta.as<float>();
        const float* mean     = batch_norm.running_mean.as<float>();
        const float* variance = batch_norm.running_variance.as<float>();

        for (Index o = 0; o < O; ++o)
        {
            scale[size_t(o)] = gamma[o] / sqrt(max(variance[o], 0.0f) + BN_EPSILON);
            bias[size_t(o)]  = beta[o] - mean[o] * scale[size_t(o)];
        }
    }
    else if (convolution.use_bias)
    {
        check_view(convolution.bias, O);
        copy(convolution.bias.as<float>(), convolution.bias.as<float>() + O, bias.begin());
    }

    const float* src = convolution.weights.as<float>();
    kernel_oihw.resize(size_t(O * I * kH * kW));
    for_each_kernel_weight(convolution, [&](Index ohwi, Index oihw, Index o)
                           { kernel_oihw[size_t(oihw)] = src[ohwi] * scale[size_t(o)]; });
}

string Convolutional::write_expression(const vector<string>& inputs, const vector<string>& outputs) const
{
    const Shape shape = get_input_shape();
    const Shape output = get_output_shape();
    throw_if(get_residual() || ssize(inputs) != shape.size() || ssize(outputs) != output.size(),
             "Convolutional::write_expression: expected a single input and matching tensor dimensions.");
    throw_if(get_activation_function() == ActivationFunction::Softmax,
             "Convolutional::write_expression: spatial softmax is not supported.");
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

void Convolutional::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode pass)
{
#ifdef OPENNN_HAS_CUDA
    if (is_training(pass))
        folded_dirty = true;
    else if (forward_propagate_folded(forward_propagation, layer))
        return;

    // Any pass but the folded one would apply batch normalization on top of
    // the scale the weights already carry.
    throw_if(scale_in_weights,
             "Convolutional layer '{}': its weights were deployed for inference with batch "
             "normalization folded in; recompile the network to train it.", label);
#endif

    Layer::forward_propagate(forward_propagation, layer, pass);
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

void Convolutional::recompute_forward_slot(ForwardPropagation& forward_propagation,
                                           size_t layer)
{
    throw_if(!batch_norm.active(),
             "Convolutional::recompute_forward_slot requires batch normalization.");
    convolution.forward_propagate(forward_propagation, layer, ForwardPropagationMode::Training);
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
    folded_dirty = true;

    // bf16 weights only. In fp32 cuDNN runs the scale-and-shift graph on TF32
    // engines that beat the shift-only graph's: ResNet-50 at batch 1 runs 30%
    // faster with it. INT8 weights are dequantized per call, outside the
    // folded pass. Inputs whose channels are not a multiple of 8, like an
    // image network's three, keep the scale too: their shift-only graph gets a
    // generic engine without tensor cores, nearly twice as slow on ResNet-50's
    // first layer.
    if (!deployed || !batch_norm.active() || !convolution.weights.is_bf16()
        || !convolution.weights.is_cuda() || !batch_norm.running_variance.is_cuda()
        || convolution.kernel_channels % 8 != 0)
        return;

    scale_in_weights = true;
    update_folded_parameters();

    const Index kernels = convolution.kernels_number;
    batchnorm_scale_weights_cuda(kernels, convolution.weights.size() / kernels,
                                 folded_parameters.as<float>(),
                                 convolution.weights.as<bfloat16>());
}

// The batch normalization reduced to one fp32 scale and shift per channel and,
// for bf16 weights, the shift again in bf16 after them: the shift-only graph
// of weights that carry the scale adds it in the activations' type.
void Convolutional::update_folded_parameters()
{
    const Index kernels = convolution.kernels_number;

    const bool shift_bf16 = convolution.weights.is_bf16();
    const bool pairs = convolution.weights.is_fp32();

    folded_parameters.resize_bytes(shift_bf16
                                       ? folded_tail_offset(kernels) + kernels * Index(sizeof(bfloat16))
                                   : pairs
                                       ? folded_tail_offset(kernels) + 2 * kernels * Index(sizeof(float))
                                       : 2 * kernels * Index(sizeof(float)),
                                   Device::CUDA);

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

    folded_dirty = false;
}

// One graph: convolution, folded batch normalization, residual, activation.
// The add used to be its own pass over the block output and became the
// largest kernel in the network once the fold removed batch norm. Weights
// that carry the scale leave the graph only the shift, in bf16.
void Convolutional::apply_folded(const ConvolutionOperator& folded, const TensorView& input,
                                 bool weights_carry_scale, ForwardPropagation& forward_propagation,
                                 size_t layer)
{
    const Index kernels = convolution.kernels_number;
    char* const tail = folded_parameters.as<char>() + folded_tail_offset(kernels);

    TensorView& output = batch_norm.get_output(forward_propagation, layer);
    const TensorView* const residual = batch_norm.fuse_add ? &forward_propagation.inputs[layer][1] : nullptr;

    if (weights_carry_scale)
    {
        const TensorView shift(tail, Shape{kernels}, Type::BF16, Device::CUDA);
        folded.apply_gpu_folded(input, nullptr, shift, batch_norm.fuse_relu, output, residual, nullptr);
        return;
    }

    const TensorView scale(folded_parameters.as<float>(), Shape{kernels}, Type::FP32, Device::CUDA);
    const TensorView shift(folded_parameters.as<float>() + kernels, Shape{kernels}, Type::FP32, Device::CUDA);
    const float* const scale_shift_pairs =
        convolution.weights.is_fp32() ? reinterpret_cast<const float*>(tail) : nullptr;

    folded.apply_gpu_folded(input, &scale, shift, batch_norm.fuse_relu, output, residual, scale_shift_pairs);
}

// What the widened convolutions are built from: the layer's convolution
// geometry and its weights' type.
static array<Index, 14> widened_source_of(const ConvolutionOperator& op)
{
    return {op.input_height, op.input_width, op.kernels_number, op.kernel_height, op.kernel_width,
            op.kernel_channels, op.row_stride, op.column_stride, op.padding_height, op.padding_width,
            Index(op.use_bias), Index(op.fuse_relu), Index(op.compute_dtype), Index(op.weights.get_type())};
}

const ConvolutionOperator& Convolutional::widened_convolution(const WidenedLayout& layout, size_t index)
{
    const ConvolutionOperator& source = convolution;
    WidenedConvolution& widened = widened_convolutions[index];

    if (!widened.convolution)
    {
        auto built = make_unique<ConvolutionOperator>();
        tie(built->kernels_number, built->kernel_height, built->kernel_width, built->row_stride,
            built->column_stride, built->padding_height, built->padding_width,
            built->use_bias, built->fuse_relu, built->compute_dtype) =
            tie(source.kernels_number, source.kernel_height, source.kernel_width, source.row_stride,
                source.column_stride, source.padding_height, source.padding_width,
                source.use_bias, source.fuse_relu, source.compute_dtype);

        const Shape image = widened_image_shape(layout);
        built->input_height = image[0];
        built->input_width = image[1];
        built->kernel_channels = layout.channels;

        if (layout.space_to_depth)
        {
            built->kernel_height = ceil_div(source.kernel_height, Index(2));
            built->kernel_width = ceil_div(source.kernel_width, Index(2));
            built->row_stride = built->column_stride = 1;
            built->padding_height = built->padding_width = 0;
        }
        widened.convolution = move(built);
    }

    ConvolutionOperator& target = *widened.convolution;

    if (widened.weights_stale)
    {
        const Type type = source.weights.get_type();
        const Index kernels = source.kernels_number;
        const Shape shape{kernels, target.kernel_height, target.kernel_width, layout.channels};
        widened.weights.resize_bytes(shape.size() * type_bytes(type), Device::CUDA);
        target.weights = TensorView(widened.weights.data(), shape, type, Device::CUDA);

        source.weights.dispatch([&]<typename T>() {
            if (layout.space_to_depth)
                space_to_depth_cuda<T>(kernels, source.kernel_height, source.kernel_width,
                                       to_int(source.kernel_channels), 0, 0,
                                       target.kernel_height, target.kernel_width, to_int(layout.channels),
                                       source.weights.as<T>(), target.weights.as<T>());
            else
                pad_channels_cuda<T>(kernels * source.kernel_height * source.kernel_width,
                                     to_int(source.kernel_channels), to_int(layout.channels),
                                     source.weights.as<T>(), target.weights.as<T>());
        });

        if (layout.scale_in_weights)
            batchnorm_scale_weights_cuda(kernels, shape.size() / kernels, folded_parameters.as<float>(),
                                         target.weights.as<bfloat16>());

        widened.weights_stale = false;
    }

    return target;
}

bool Convolutional::forward_propagate_folded(ForwardPropagation& forward_propagation, size_t layer,
                                             const function<bool(TensorView&, const SpaceToDepth*)>* fill_widened_input)
{
    // No longer restricted to 1x1: the fold scales the convolution output per
    // channel inside the cuDNN forward graph, which convolves any shape. The restriction existed
    // because the old folded path was a GEMM, which only expresses a pointwise
    // convolution.
    if (!batch_norm.active())
        return false;

    const TensorView& input = convolution.get_input(forward_propagation, layer);

    if (!input.is_cuda() || !(input.is_fp32() || input.is_bf16())
        || !(convolution.weights.is_fp32() || convolution.weights.is_bf16()))
        return false;

    // An input of one to three channels is widened, by fill_widened_input
    // when given and otherwise copied, in the layout timed fastest.
    const vector<WidenedLayout> layouts = scale_in_weights ? vector<WidenedLayout>{} : widened_layouts();
    const TensorView& padded_slot = forward_propagation.slots[layer][PaddedInput];
    const bool widen = !layouts.empty() && !padded_slot.empty();
    if (fill_widened_input && !widen) return false;

    if (convolution.weights_relinked)
    {
        convolution.weights_relinked = false;
        folded_dirty = true;
    }

    // Only the per-channel scale and shift are folded, in fp32; the weights are
    // convolved as stored. Folding into a rescaled copy of the weights kept a
    // second set of convolution weights resident through inference. Weights
    // deployed for bf16 inference are the exception: they are the only copy,
    // so they took the scale in place, and only the shift remains.
    const bool weights_changed = folded_dirty;
    if (folded_dirty)
        update_folded_parameters();

    throw_if(scale_in_weights && !input.is_bf16(),
             "Convolutional layer '{}': weights deployed for bf16 inference need bf16 inputs.",
             label);

    if (!widen)
    {
        apply_folded(convolution, input, scale_in_weights, forward_propagation, layer);
        activation_operator.forward_propagate(forward_propagation, layer, ForwardPropagationMode::Inference);
        return true;
    }

    const array<Index, 14> source = widened_source_of(convolution);
    if (source != widened_source || widened_convolutions.size() != layouts.size())
    {
        widened_convolutions.clear();
        widened_choices.clear();
        widened_source = source;
    }
    widened_convolutions.resize(layouts.size());
    if (weights_changed)
        for (WidenedConvolution& widened : widened_convolutions) widened.weights_stale = true;

    const Shape& shape = input.get_shape();
    const auto widened_input = [&](size_t index) {
        return padded_slot.reshape_prefix(Shape{shape[0]}.append(widened_image_shape(layouts[index])));
    };
    const auto convolve = [&](size_t index) {
        apply_folded(widened_convolution(layouts[index], index), widened_input(index),
                     layouts[index].scale_in_weights, forward_propagation, layer);
    };

    // Timed once per batch size over whatever the slot holds, which does not
    // change the time; the first layout serves until then.
    const size_t chosen = layouts.size() == 1 ? 0 : size_t(device::kept_choice(widened_choices, shape[0], 0, [&] {
        return 1 + device::fastest_variant([&] { convolve(0); },
                                           [&](int variant) { convolve(size_t(variant) + 1); return true; },
                                           int(layouts.size()) - 1);
    }));

    TensorView widened = widened_input(chosen);
    const SpaceToDepth blocks{convolution.padding_height, convolution.padding_width};
    const SpaceToDepth* const space_to_depth = layouts[chosen].space_to_depth ? &blocks : nullptr;

    if (fill_widened_input)
    {
        if (!(*fill_widened_input)(widened, space_to_depth)) return false;
    }
    else
        input.dispatch([&]<typename T>() {
            if (space_to_depth)
                space_to_depth_cuda<T>(shape[0], shape[1], shape[2], to_int(shape[3]),
                                       blocks.pad_top, blocks.pad_left,
                                       widened.get_shape()[1], widened.get_shape()[2],
                                       to_int(widened.get_shape()[3]), input.as<T>(), widened.as<T>());
            else
                pad_channels_cuda<T>(shape[0] * shape[1] * shape[2], to_int(shape[3]),
                                     to_int(widened.get_shape()[3]), input.as<T>(), widened.as<T>());
        });

    convolve(chosen);

    activation_operator.forward_propagate(forward_propagation, layer, ForwardPropagationMode::Inference);

    return true;
}

#endif

}
