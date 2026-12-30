// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/batch_norm.h"
#include "opennn/network/forward_propagation.h"

#include "opennn/core/cuda/cudnn_frontend_utilities.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_normalization.cuh"
#endif
#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/log.h"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_operations.h"

namespace opennn
{

void BatchNorm::set(Index new_features, float new_momentum)
{
    throw_if(new_momentum < 0.0f || new_momentum >= 1.0f,
             "BatchNorm momentum must be in [0, 1).");
    features = new_features;
    momentum = new_momentum;
    invalidate_inference_cache();
    forget_graphs();
}

vector<TensorSpec> BatchNorm::state_specs() const
{
    if (!active()) return {};
    return vector<TensorSpec>(2, {{features}, Type::FP32});
}

// Declared absent when inactive, so that linking clears the views a
// previous configuration left pointing into the old parameters.
vector<ParameterSlot> BatchNorm::parameter_slots()
{
    const TensorSpec spec{Shape{features}, Type::FP32};

    return {
        {.parameter = &gamma, .gradient = &gamma_gradient, .spec = spec, .present = active()},
        {.parameter = &beta,  .gradient = &beta_gradient,  .spec = spec, .present = active()},
    };
}

void BatchNorm::link_states(span<const TensorView> views)
{
    const bool linked = views.size() >= 2;
    running_mean = linked ? views[0] : TensorView{};
    running_variance = linked ? views[1] : TensorView{};
    invalidate_inference_cache();
}

void BatchNorm::init_defaults()
{
    if (gamma.get_data()) gamma.as_vector().setOnes();
    if (beta.get_data())  beta.as_vector().setZero();
    initialize_states();
}

void BatchNorm::initialize_states()
{
    if (running_mean.get_data())     running_mean.as_vector().setZero();
    if (running_variance.get_data()) running_variance.as_vector().setOnes();
    invalidate_inference_cache();
}

void BatchNorm::to_JSON(Json& w) const
{
    if (!active()) return;

    w.set("Momentum", momentum);

    if (running_mean.get_data())
        w.set("RunningMeans", vector_to_string(running_mean.as_vector()));
    if (running_variance.get_data())
        w.set("RunningVariances", vector_to_string(running_variance.as_vector()));
}

void BatchNorm::from_JSON(const Json* parent)
{
    if (parent && parent->has("Momentum"))
        momentum = read_json_float(parent, "Momentum");
}

void BatchNorm::load_state_from_JSON(const Json* parent)
{
    if (!parent) return;
    invalidate_inference_cache();

    VectorR tmp;
    if (parent->has("RunningMeans"))
    {
        string_to_vector(read_json_string(parent, "RunningMeans"), tmp);
        if (running_mean.get_data() && tmp.size() == running_mean.size())
            running_mean.as_vector() = tmp;
    }
    if (parent->has("RunningVariances"))
    {
        string_to_vector(read_json_string(parent, "RunningVariances"), tmp);
        if (running_variance.get_data() && tmp.size() == running_variance.size())
            running_variance.as_vector() = tmp;
    }
}

void BatchNorm::key_inference_cache(const ForwardPropagation& fp, size_t layer)
{
    if (fp.cache_holds(layer, inference_cache_versions)) return;
    inference_cache_versions = {fp.get_parameters_version(), fp.get_states_version()};
    invalidate_inference_cache();
}

pair<const VectorR&, const VectorR&> BatchNorm::inference_affine()
{
    if (inference_cache_dirty)
    {
        host_affine(inference_scale, inference_shift);
        inference_cache_dirty = false;
    }
    return {inference_scale, inference_shift};
}

void BatchNorm::host_affine(VectorR& scale, VectorR& shift) const
{
    for (const TensorView* view : {&gamma, &beta, &running_mean, &running_variance})
        throw_if(!view->get_data() || !view->is_fp32() || view->is_cuda() || view->size() != features,
                 "BatchNorm: host inference requires one FP32 parameter or statistic per feature.");

    const Index count = features;
    const float* gammas = gamma.as<float>();
    const float* betas = beta.as<float>();
    const float* means = running_mean.as<float>();
    const float* variances = running_variance.as<float>();

    scale.resize(count);
    shift.resize(count);

    for (Index i = 0; i < count; ++i)
    {
        scale(i) = gammas[i] / sqrt(max(variances[i], 0.0f) + BN_EPSILON);
        shift(i) = betas[i] - means[i] * scale(i);
    }
}

static void apply_affine_cpu(const TensorView& input, TensorView& output, const VectorR& scale, const auto& shift)
{
    const MatrixMap x = input.as_flat_matrix();
    MatrixMap y = output.as_flat_matrix();
    const auto scale_t = scale.transpose().array();
    const auto shift_t = shift.transpose().array();

    #pragma omp parallel for
    for (Index i = 0; i < x.rows(); ++i)
        y.row(i).array() = x.row(i).array() * scale_t + shift_t;
}

bool BatchNorm::forward(const TensorView& input, TensorView& output, TensorView& mean,
                        TensorView& inv_variance, bool training, int64_t workspace_cap,
                        const TensorView& residual, TensorView mask)
{
    if (training) invalidate_inference_cache();
    if (input.is_cuda())
    {
        if (training) return apply_training_gpu(input, mean, inv_variance, output, residual, mask, workspace_cap);
        apply_inference_gpu(input, output, residual);
        return false;
    }

    if (training) apply_training_cpu(input, mean, inv_variance, output);
    else
    {
        const auto [scale, shift] = inference_affine();
        apply_affine_cpu(input, output, scale, shift);
    }
    if (fuse_add) add(output, residual, output);
    if (fuse_relu) activation_forward(output, ActivationFunction::ReLU);
    return false;
}

// The shortcut branches after the activation derivative, before normalization.
void BatchNorm::prepare_delta(const TensorView& output, TensorView& delta, TensorView& residual_delta) const
{
    if (fuse_relu) activation_backward(output, delta, ActivationFunction::ReLU);
    if (fuse_add && !residual_delta.empty()) copy(delta, residual_delta);
}

void BatchNorm::backward(const TensorView& input, const TensorView& output,
                         const TensorView& mean, const TensorView& inverse_variance,
                         TensorView& delta, bool trainable, int64_t workspace_cap,
                         TensorView residual_delta, const TensorView& mask) const
{
    if (delta.empty()) return;
    if (delta.is_cuda())
        apply_delta_gpu(input, output, mean, inverse_variance, mask, delta, residual_delta, workspace_cap);
    else
    {
        prepare_delta(output, delta, residual_delta);
        apply_delta_cpu(input, mean, inverse_variance, delta);
    }

    // Even frozen layers need both reductions for dx. Optimizers read the whole gradient.
    if (!trainable)
    {
        gamma_gradient.setZero();
        beta_gradient.setZero();
    }
}

void BatchNorm::apply_training_cpu(const TensorView& input,
                                   TensorView& mean, TensorView& inverse_variance,
                                   TensorView& output)
{
    const MatrixMap input_matrix = input.as_flat_matrix();
    MatrixMap output_matrix = output.as_flat_matrix();

    VectorMap means = mean.as_vector();
    VectorMap inverse_variances = inverse_variance.as_vector();
    VectorMap running_means = running_mean.as_vector();
    VectorMap running_variances = running_variance.as_vector();

    means.noalias() = input_matrix.colwise().mean();
    output_matrix.noalias() = input_matrix.rowwise() - means.transpose();

    inverse_variances.noalias() = output_matrix.array().square().colwise().mean().matrix();

    const float batch_rows = float(output_matrix.rows());
    const float unbias = batch_rows > 1.0f ? batch_rows / (batch_rows - 1.0f) : 1.0f;

    running_means     = running_means     * (1.0f - momentum) + means             * momentum;
    running_variances = running_variances * (1.0f - momentum) + inverse_variances * unbias * momentum;

    inverse_variances.array() = 1.0f / (inverse_variances.array().max(0.0f) + BN_EPSILON).sqrt();
    const VectorR scale = inverse_variances.array() * gamma.as_vector().array();
    apply_affine_cpu(output, output, scale, beta.as_vector());
}

void BatchNorm::apply_delta_cpu(const TensorView& input,
                                const TensorView& mean,
                                const TensorView& inverse_variance,
                                TensorView& delta) const
{
    const Index effective_batch_size = input.size() / gamma.size();
    const float N     = static_cast<float>(effective_batch_size);
    const float inv_N = 1.0f / N;

    const MatrixMap input_matrix = input.as_flat_matrix();
    MatrixMap deltas             = delta.as_flat_matrix();

    const VectorMap means             = mean.as_vector();
    const VectorMap inverse_variances = inverse_variance.as_vector();
    const VectorMap gammas            = gamma.as_vector();

    VectorMap gamma_gradients = gamma_gradient.as_vector();
    VectorMap beta_gradients  = beta_gradient.as_vector();

    beta_gradients.noalias() = deltas.colwise().sum();

    const auto means_t            = means.transpose().array();
    const auto inverse_variances_t = inverse_variances.transpose().array();

    gamma_gradients.noalias() = (deltas.array()
                                 * ((input_matrix.rowwise() - means.transpose()).array().rowwise()
                                    * inverse_variances_t)
                                ).matrix().colwise().sum();

    const VectorR delta_scale =
        (gammas.array() * inverse_variances.array() * inv_N).matrix();

    const auto delta_scale_t       = delta_scale.transpose().array();
    const auto beta_gradient_t     = beta_gradients.transpose().array();
    const auto gamma_gradient_t    = gamma_gradients.transpose().array();

    #pragma omp parallel for
    for (Index i = 0; i < effective_batch_size; ++i)
    {
        auto       deltas_row = deltas.row(i).array();
        const auto x_hat_row  = (input_matrix.row(i).array() - means_t) * inverse_variances_t;

        deltas_row = delta_scale_t * (N * deltas_row - beta_gradient_t - x_hat_row * gamma_gradient_t);
    }
}

#ifdef OPENNN_HAS_CUDA

struct BatchNorm::BatchNormalizationGraphCache
{
    mutex access_mutex;

    struct Entry
    {
        cudnn_frontend::GraphSlot fwd, bwd;

        shared_ptr<cudnn_frontend::graph::Tensor_attributes> fwd_X, fwd_Scale, fwd_Bias,
            fwd_PrevMean, fwd_PrevVar, fwd_Eps, fwd_Mom, fwd_Residual,
            fwd_Y, fwd_Mean, fwd_InvVar, fwd_NextMean, fwd_NextVar;

        shared_ptr<cudnn_frontend::graph::Tensor_attributes> bwd_DY, bwd_Y, bwd_X, bwd_Scale,
            bwd_Bias, bwd_Mean, bwd_InvVar, bwd_DPre, bwd_DX, bwd_DScale, bwd_DBias;

        // A frozen shortcut has no residual delta, even when the forward adds a residual.
        optional<pair<device::BatchNormBackwardRung, bool>> backward_request;

        bool fuses_relu() const { return bwd_Bias || bwd_Y; }
    };

    // Everything the graphs of an entry are built from; the backward graph
    // shares the entry of the training forward it follows.
    struct Key
    {
        Index batch, channels, spatial;
        Type dtype;
        bool fuse_relu, fuse_add;
        cudnn_frontend::PlanPolicy policy;

        Key(const BatchNorm& layer, const TensorView& input, int64_t workspace_cap)
            : batch(input.get_shape()[0]), channels(layer.features), spatial(input.size() / (batch * channels)),
              dtype(input.get_type()), fuse_relu(layer.fuse_relu), fuse_add(layer.fuse_add),
              policy(cudnn_frontend::convolution_plan_policy(cudnn_frontend::PlanPolicy::BatchNorm, workspace_cap))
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

using BNCache = BatchNorm::BatchNormalizationGraphCache;

static void build_bn_forward(BNCache::Entry& entry, const BNCache::Key& key)
{
    const auto& [batch, channels, spatial, dtype, fuse_relu, fuse_add, policy] = key;
    auto graph = new_graph(dtype);

    entry.fwd_X        = nhwc_tensor(*graph, "X", batch, channels, spatial, 1);
    entry.fwd_Scale    = per_channel_tensor(*graph, "SCALE", channels);
    entry.fwd_Bias     = per_channel_tensor(*graph, "BIAS", channels);
    entry.fwd_PrevMean = per_channel_tensor(*graph, "PREV_MEAN", channels);
    entry.fwd_PrevVar  = per_channel_tensor(*graph, "PREV_VAR", channels);
    entry.fwd_Eps      = scalar_tensor(*graph, "BN_EPSILON", DataType_t::FLOAT, true);
    entry.fwd_Mom      = scalar_tensor(*graph, "MOMENTUM", DataType_t::FLOAT, true);

    auto attributes = graph::Batchnorm_attributes()
                      .set_epsilon(entry.fwd_Eps)
                      .set_previous_running_stats(entry.fwd_PrevMean, entry.fwd_PrevVar, entry.fwd_Mom);

    auto [Y, mean, inv_variance, next_mean, next_var] =
        graph->batchnorm(entry.fwd_X, entry.fwd_Scale, entry.fwd_Bias, attributes);

    if (fuse_add)
    {
        entry.fwd_Residual = nhwc_tensor(*graph, "RESIDUAL", batch, channels, spatial, 1);
        Y = graph->pointwise(Y, entry.fwd_Residual,
                             graph::Pointwise_attributes()
                             .set_mode(PointwiseMode_t::ADD));
    }

    if (fuse_relu)
        Y = graph->pointwise(Y, graph::Pointwise_attributes()
                                .set_mode(PointwiseMode_t::RELU_FWD));

    set_nhwc_output(Y, batch, channels, spatial, 1);
    set_per_channel_output(mean, channels);
    set_per_channel_output(inv_variance, channels);
    set_per_channel_output(next_mean, channels);
    set_per_channel_output(next_var, channels);

    entry.fwd_Y        = Y;
    entry.fwd_Mean     = mean;
    entry.fwd_InvVar   = inv_variance;
    entry.fwd_NextMean = next_mean;
    entry.fwd_NextVar  = next_var;

    entry.fwd.build(graph, "batchnorm forward", false, policy);
}

static void build_bn_backward(BNCache::Entry& entry, const BNCache::Key& key,
                              device::BatchNormBackwardRung rung, bool has_residual)
{
    using Rung = device::BatchNormBackwardRung;
    const auto& [batch, channels, spatial, input_type, relu, add, policy] = key;
    const Type dtype = rung == Rung::StagedFp32 ? Type::FP32 : input_type;
    // Without a fork, the graph can reconstruct ReLU's input only when there was no residual.
    const bool fork_residual_delta = rung == Rung::Auto && relu && has_residual;
    const bool fuse_relu = rung != Rung::PlainNative && relu && (!add || fork_residual_delta);
    auto graph = new_graph(dtype);

    // A plan rebuilt for another residual setting keeps nothing of the last one.
    entry.bwd_Y = entry.bwd_DPre = entry.bwd_Bias = nullptr;

    entry.bwd_DY     = nhwc_tensor(*graph, "DY", batch, channels, spatial, 1);
    entry.bwd_X      = nhwc_tensor(*graph, "X", batch, channels, spatial, 1);
    entry.bwd_Scale  = per_channel_tensor(*graph, "SCALE", channels);
    entry.bwd_Mean   = per_channel_tensor(*graph, "MEAN", channels);
    entry.bwd_InvVar = per_channel_tensor(*graph, "INV_VARIANCE", channels);

    auto delta_in = entry.bwd_DY;

    if (fuse_relu)
    {
        shared_ptr<graph::Tensor_attributes> relu_reference;
        if (fork_residual_delta)
        {
            entry.bwd_Y = nhwc_tensor(*graph, "Y", batch, channels, spatial, 1);
            relu_reference = entry.bwd_Y;
        }
        else
        {
            entry.bwd_Bias = per_channel_tensor(*graph, "BIAS", channels);
            relu_reference =
                graph->batchnorm_inference(entry.bwd_X, entry.bwd_Mean, entry.bwd_InvVar,
                                           entry.bwd_Scale, entry.bwd_Bias,
                                           graph::Batchnorm_inference_attributes());
        }

        delta_in = graph->pointwise(entry.bwd_DY, relu_reference,
                                    graph::Pointwise_attributes()
                                    .set_mode(PointwiseMode_t::RELU_BWD));

        if (fork_residual_delta)
        {
            set_nhwc_output(delta_in, batch, channels, spatial, 1);
            entry.bwd_DPre = delta_in;
        }
    }

    auto attributes = graph::Batchnorm_backward_attributes()
                      .set_saved_mean_and_inv_variance(entry.bwd_Mean, entry.bwd_InvVar);

    auto [DX, dscale, dbias] = graph->batchnorm_backward(delta_in, entry.bwd_X, entry.bwd_Scale, attributes);

    set_nhwc_output(DX, batch, channels, spatial, 1);
    set_per_channel_output(dscale, channels);
    set_per_channel_output(dbias, channels);

    entry.bwd_DX     = DX;
    entry.bwd_DScale = dscale;
    entry.bwd_DBias  = dbias;

    entry.bwd.build(graph, "batchnorm backward", false, policy);
}

}

void BatchNorm::apply_inference_gpu(const TensorView& input, TensorView& output,
                                    const TensorView& residual)
{
    PROFILE_SCOPE("op:bn_infer_fwd");

    input.dispatch([&]<typename T>()
    {
        batchnorm_inference_cuda<T>(input.size(), features,
                                    input.as<T>(),
                                    fuse_add ? residual.as<T>() : nullptr,
                                    gamma.as<float>(), beta.as<float>(),
                                    running_mean.as<float>(), running_variance.as<float>(),
                                    BN_EPSILON, fuse_relu,
                                    output.as<T>());
    });
}

bool BatchNorm::apply_training_gpu(const TensorView& input,
                                   TensorView& mean, TensorView& inverse_variance,
                                   TensorView& output,
                                   const TensorView& residual,
                                   TensorView& mask,
                                   const int64_t workspace_cap)
{
    PROFILE_SCOPE("op:bn_fwd");

    const bool bf16 = input.is_bf16();
    const Type graph_dtype = input.get_type();

    throw_if(!input.is_fp32() && !bf16,
             "BatchNorm: GPU training forward requires FP32 or BF16.");

    using Rung = device::BatchNormForwardRung;
    const auto rung = device::rung<Rung>();
    const bool own_kernel = rung == Rung::OwnKernel ? features % 8 == 0
                          : rung == Rung::Auto && fuse_relu && !mask.empty();
    const Index rows = input.size() / features;

    // The rung, the mask and the card decide the forward, not a timing: the
    // trace names the path that ran, once per shape and path, with no times,
    // for the thread's first 64 of them.
    const auto trace = [&](int path)
    {
        if (!logging::enabled(logging::Level::Debug)) return;
        constexpr string_view paths[] = {"own fused kernel", "cuDNN graph", "cuDNN legacy forward"};
        static thread_local std::set<tuple<Index, Index, Type, bool, bool, bool, int>> traced;
        if (traced.size() < 64
            && traced.insert(tuple{rows, features, graph_dtype, fuse_relu, fuse_add, mask.empty(), path}).second)
            device::log_kernel_choice("BatchNorm forward",
                                      format("features={} rows={} {}{}{}{}", features, rows, bf16 ? "bf16" : "fp32",
                                             fuse_relu ? " relu" : "", fuse_add ? " residual" : "",
                                             mask.empty() ? "" : " mask"),
                                      paths[path]);
    };

    if (own_kernel)
    {
        trace(0);
        float* partials = ensure_bf16_to_fp32_workspace(
            (2 * batchnorm_partial_rows(rows) + 2) * features);
        uint8_t* mask_bits = fuse_relu && !mask.empty() ? mask.as<uint8_t>() : nullptr;

        input.dispatch([&]<typename T>()
        {
            batchnorm_forward_fused_cuda<T>(
                rows, features,
                input.as<T>(), fuse_add ? residual.as<T>() : nullptr,
                gamma.as<float>(), beta.as<float>(), BN_EPSILON, momentum,
                output.as<T>(), mean.as<float>(), inverse_variance.as<float>(),
                running_mean.as<float>(), running_variance.as<float>(),
                fuse_relu, mask_bits, partials);
        });
        return mask_bits != nullptr;
    }

    const bool ran = cudnn_frontend::bn_frontend_enabled()
        && cudnn_frontend::run_frontend(*bn_graph_cache, "BatchNorm", [&](BatchNormalizationGraphCache& cache)
    {
        const BatchNormalizationGraphCache::Key key(*this, input, workspace_cap);
        auto& entry = detail::bounded_cache_entry(cache.entries, key, cudnn_frontend::graph_cache_capacity);
        if (!entry.fwd) cudnn_frontend::build_bn_forward(entry, key);

        float epsilon_value = BN_EPSILON;
        float momentum_value = momentum;

        cudnn_frontend::VariantPack tensors{
            {entry.fwd_X,        input.get_data()},
            {entry.fwd_Scale,    gamma.get_data()},
            {entry.fwd_Bias,     beta.get_data()},
            {entry.fwd_PrevMean, running_mean.get_data()},
            {entry.fwd_PrevVar,  running_variance.get_data()},
            {entry.fwd_Eps,      &epsilon_value},
            {entry.fwd_Mom,      &momentum_value},
            {entry.fwd_Y,        output.get_data()},
            {entry.fwd_Mean,     mean.get_data()},
            {entry.fwd_InvVar,   inverse_variance.get_data()},
            {entry.fwd_NextMean, running_mean.get_data()},
            {entry.fwd_NextVar,  running_variance.get_data()}
        };

        if (fuse_add) tensors.emplace(entry.fwd_Residual, residual.get_data());

        cudnn_frontend::run_slot(entry.fwd, tensors, "BatchNorm fwd", true);
    });

    // A graph that throws disables the layer's frontend, so that this call and
    // every later one take cuDNN's legacy forward.
    trace(ran ? 1 : 2);
    if (ran) return false;

    CHECK_CUDNN(cudnnBatchNormalizationForwardTraining(
        device::get_cudnn_handle(),
        CUDNN_BATCHNORM_SPATIAL,
        &one, &zero,
        input.get_descriptor(),  input.get_data(),
        output.get_descriptor(), output.get_data(),
        gamma.get_descriptor(),  gamma.get_data(), beta.get_data(),
        double(momentum),
        running_mean.get_data(), running_variance.get_data(),
        BN_EPSILON,
        mean.get_data(),
        inverse_variance.get_data()));
    if (fuse_add)  add(output, residual, output);
    if (fuse_relu) activation_forward(output, ActivationFunction::ReLU);
    return false;
}

void BatchNorm::apply_delta_own_kernel_gpu(
    const TensorView& input,
    const TensorView& output,
    const TensorView& mean,
    const TensorView& inverse_variance,
    const uint8_t* mask_bits,
    TensorView& delta,
    TensorView& residual_delta) const
{
    const Index rows = input.size() / features;

    float* partials = ensure_bf16_to_fp32_workspace(
        2 * batchnorm_partial_rows(rows) * features);

    const bool has_residual = fuse_add && !residual_delta.empty();

    input.dispatch([&]<typename T>()
    {
        batchnorm_backward_fused_cuda<T>(
            rows, features,
            input.as<T>(), delta.as<T>(),
            fuse_relu ? output.as<T>() : nullptr,
            mask_bits,
            gamma.as<float>(), fuse_add ? nullptr : beta.as<float>(),
            mean.as<float>(), inverse_variance.as<float>(),
            has_residual ? residual_delta.as<T>() : nullptr,
            gamma_gradient.as<float>(), beta_gradient.as<float>(),
            partials);
    });
}

// Which backward a layer runs, written once per shape and winner on each
// thread, for the thread's first 64 of them. The rung and what cuDNN builds
// decide it, not a timing, so the trace has no times. A cuDNN graph without
// the layer's ReLU or residual leaves them to separate kernels.
static void log_backward_choice(const BatchNorm& layer, const TensorView& input,
                                bool has_residual, bool relu_from_mask,
                                const BatchNorm::BatchNormalizationGraphCache::Entry* graph = nullptr,
                                bool stage_fp32 = false)
{
    if (!logging::enabled(logging::Level::Debug)) return;

    const Index features = layer.features, rows = input.size() / features, batch = input.get_shape()[0];
    const Type input_type = input.get_type();
    const bool fuse_relu = layer.fuse_relu;
    const string winner = graph
        ? format("{}cuDNN graph{}{}", stage_fp32 ? "fp32-staged " : "",
                 graph->fuses_relu() ? " with fused ReLU" : "",
                 graph->bwd_DPre ? " and residual fork" : "")
        : (relu_from_mask ? "own fused kernel with the forward ReLU mask" : "own fused kernel");

    static thread_local std::set<tuple<Index, Index, int64_t, Type, bool, bool, string>> traced;
    if (traced.size() >= 64 || !traced.insert(tuple{features, rows, batch, input_type, fuse_relu, has_residual,
                                                    winner}).second) return;

    device::log_kernel_choice("BatchNorm backward",
                              format("features={} rows={} batch={} {}{}{}", features, rows, batch,
                                     input_type == Type::BF16 ? "bf16" : "fp32", fuse_relu ? " relu" : "",
                                     has_residual ? " residual" : ""),
                              winner);
}

void BatchNorm::apply_delta_gpu(
    const TensorView& input,
    const TensorView& output,
    const TensorView& mean,
    const TensorView& inverse_variance,
    const TensorView& mask,
    TensorView& delta,
    TensorView& residual_delta,
    const int64_t workspace_cap) const
{
    PROFILE_SCOPE("op:bn_bwd");

    const bool bf16 = input.is_bf16();
    const bool has_residual = fuse_add && !residual_delta.empty();

    throw_if(!input.is_fp32() && !bf16,
             "BatchNorm: GPU backward requires FP32 or BF16.");

    if (cudnn_frontend::bn_frontend_enabled())
    {
        using Rung = device::BatchNormBackwardRung;
        const auto rung = device::rung<Rung>();
        bool executed = false;
        const auto run_graph = [&](auto& cache)
        {
            const BatchNormalizationGraphCache::Key key(*this, input, workspace_cap);
            auto& entry = detail::bounded_cache_entry(cache.entries, key, cudnn_frontend::graph_cache_capacity);
            const bool stage_fp32 = bf16 && rung == Rung::StagedFp32;
            const pair request{rung, has_residual};
            if (entry.backward_request != request)
            {
                entry.backward_request.reset();
                entry.bwd = {};
                try
                {
                    cudnn_frontend::build_bn_backward(entry, key, rung, has_residual);
                    log_backward_choice(*this, input, has_residual, false, &entry, stage_fp32);
                }
                catch (const exception&)
                {
                    if (rung != Rung::Auto || device::cuda_allocation_growth_forbidden()) throw;
                    entry.bwd = {};
                }
                entry.backward_request = request;
            }

            if (!entry.bwd) return;
            // With a residual, a fused ReLU graph also writes the shortcut delta.
            if (!entry.fuses_relu()) prepare_delta(output, delta, residual_delta);

            void* x_ptr = input.get_data();
            void* dy_ptr = delta.get_data();

            // An fp32 graph over bf16 tensors: x and dy are staged in fp32, and dx, written over
            // the staged dy, goes back to bf16 afterwards.
            const Index elements = delta.size();
            float* const staged = stage_fp32 ? ensure_bf16_to_fp32_workspace(2 * elements) : nullptr;

            if (stage_fp32)
            {
                cast_bf16_to_fp32(elements, static_cast<const bfloat16*>(input.get_data()), staged);
                cast_bf16_to_fp32(elements, static_cast<const bfloat16*>(delta.get_data()), staged + elements);
                x_ptr = staged;
                dy_ptr = staged + elements;
            }

            cudnn_frontend::VariantPack tensors{
                {entry.bwd_DY,     dy_ptr},
                {entry.bwd_X,      x_ptr},
                {entry.bwd_Scale,  gamma.get_data()},
                {entry.bwd_Mean,   mean.get_data()},
                {entry.bwd_InvVar, inverse_variance.get_data()},
                {entry.bwd_DX,     dy_ptr},
                {entry.bwd_DScale, gamma_gradient.get_data()},
                {entry.bwd_DBias,  beta_gradient.get_data()}
            };

            if (entry.bwd_Bias)
                tensors.emplace(entry.bwd_Bias, beta.get_data());

            if (entry.bwd_DPre)
            {
                tensors.emplace(entry.bwd_Y, output.get_data());
                tensors.emplace(entry.bwd_DPre, residual_delta.get_data());
            }

            cudnn_frontend::run_slot(entry.bwd, tensors, "BatchNorm bwd", true);

            if (stage_fp32)
                cast_fp32_to_bf16(elements, staged + elements, static_cast<bfloat16*>(delta.get_data()),
                                  device::get_compute_stream());
            executed = true;
        };

        if (rung != Rung::OwnKernel)
            cudnn_frontend::run_frontend(*bn_graph_cache, "BatchNorm", run_graph);
        if (executed) return;

        // Run outside the frontend lock. A native kernel failure must never retry an in-place delta.
        const bool relu_from_mask = fuse_relu && !mask.empty();
        log_backward_choice(*this, input, has_residual, relu_from_mask);
        return apply_delta_own_kernel_gpu(input, output, mean, inverse_variance,
                                          relu_from_mask ? mask.as<uint8_t>() : nullptr, delta, residual_delta);
    }

    prepare_delta(output, delta, residual_delta);

    CHECK_CUDNN(cudnnBatchNormalizationBackward(
        device::get_cudnn_handle(),
        CUDNN_BATCHNORM_SPATIAL,
        &one, &zero, &one, &zero,
        input.get_descriptor(), input.get_data(),
        delta.get_descriptor(), delta.get_data(),
        delta.get_descriptor(), delta.get_data(),
        gamma.get_descriptor(), gamma.get_data(),
        gamma_gradient.get_data(),
        beta_gradient.get_data(),
        BN_EPSILON,
        mean.get_data(),
        inverse_variance.get_data()));
}

#else

void BatchNorm::apply_inference_gpu(const TensorView&, TensorView&, const TensorView&)                 OPENNN_CUDA_STUB_BODY(apply_inference_gpu)
bool BatchNorm::apply_training_gpu (const TensorView&, TensorView&, TensorView&, TensorView&,
                                                     const TensorView&, TensorView&, int64_t)                    OPENNN_CUDA_STUB_BODY(apply_training_gpu)
void BatchNorm::apply_delta_gpu    (const TensorView&, const TensorView&,
                                                     const TensorView&, const TensorView&, const TensorView&,
                                                     TensorView&, TensorView&, int64_t) const                   OPENNN_CUDA_STUB_BODY(apply_delta_gpu)

#endif

BatchNorm::BatchNorm()
#ifdef OPENNN_HAS_CUDA
    : bn_graph_cache(make_unique<BatchNormalizationGraphCache>())
#endif
{
}

BatchNorm::~BatchNorm() = default;

void BatchNorm::forget_graphs()
{
#ifdef OPENNN_HAS_CUDA
    const lock_guard lock(bn_graph_cache->access_mutex);
    bn_graph_cache->entries.clear();
    bn_graph_cache->disabled = false;
#endif
}

}
