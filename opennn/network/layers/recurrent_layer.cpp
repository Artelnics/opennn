// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/recurrent_layer.h"

#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/parallel_algorithms.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/layers/kernel_recurrent.cuh"
#include "opennn/core/cuda/kernel_linear.cuh"

namespace opennn
{

// Both CPU passes run on one team, the full one, each member's products on its
// own thread: a product that sized a team of its own would change the team
// size, and libgomp then destroys threads and creates them again for the next
// full team (see Backend::set_threads_number). A member's share of `count`
// items: the first count % team members take one more than the rest, so the
// members with a share are the first min(count, team).
static pair<Index, Index> member_share(Index count)
{
    const Index team = omp_get_num_threads();
    const Index member = omp_get_thread_num();
    const Index base = count / team;
    const Index extra = count % team;
    return {member * base + min(member, extra), base + (member < extra ? 1 : 0)};
}

// A pass's products that need no step order stay with the members that own
// the samples, one sample's on the calling thread, unless sharing them gives
// each member SHARED_ROWS rows and takes SHARING_GAIN multiply-adds off the
// busiest one: every member reads the whole weights, then waits at a barrier.
static constexpr Index SHARED_ROWS = 4;
static constexpr Index SHARING_GAIN = Index(1) << 20;

static bool shares_products(Index batch_size, Index time_steps, Index row_multiply_adds)
{
    const Index team = max(1, omp_get_max_threads());
    const Index busiest = (batch_size + team - 1) / team;
    return batch_size * time_steps >= SHARED_ROWS * team
        && (busiest * team - batch_size) * time_steps * row_multiply_adds >= SHARING_GAIN * team;
}

// Each member's partial gradients are kept while all of them take no more
// floats than the sequence deltas or than this.
static constexpr Index PARTIAL_FLOATS = Index(1) << 20;

vector<ParameterSlot> Recurrent::parameter_slots()
{
    return {
        {&bias,              &bias_gradient,             {{output_features},                  compute_dtype}},
        {&input_weights,     &input_weight_gradient,     {{input_shape[1], output_features},  compute_dtype}},
        {&recurrent_weights, &recurrent_weight_gradient, {{output_features, output_features}, compute_dtype}},
    };
}

void Recurrent::set_parameters_random()
{
    if (!input_weights.empty())     set_random_uniform(input_weights.as_vector());
    if (!recurrent_weights.empty()) set_random_uniform(recurrent_weights.as_vector());
    if (!bias.empty())              bias.setZero();
}

void Recurrent::set_parameters_glorot()
{
    if (!input_weights.empty())
    {
        const float limit = glorot_limit(input_shape[1], output_features);
        set_random_uniform(input_weights.as_vector(), -limit, limit);
    }
    if (!recurrent_weights.empty())
        set_random_orthogonal(recurrent_weights.as_matrix());
    if (!bias.empty()) bias.setZero();
}

void Recurrent::set_parameters_pytorch()
{
    const float limit = pytorch_limit(output_features);
    if (!input_weights.empty())     set_random_uniform(input_weights.as_vector(), -limit, limit);
    if (!recurrent_weights.empty()) set_random_uniform(recurrent_weights.as_vector(), -limit, limit);
    if (!bias.empty())              set_random_uniform(bias.as_vector(), -limit, limit);
}

bool Recurrent::runs_on_cudnn() const
{
#ifdef OPENNN_HAS_CUDA
    return get_compute_device() == Device::CUDA
        && is_one_of(activation, ActivationFunction::Tanh, ActivationFunction::ReLU)
        && (compute_dtype != Type::BF16 || cudnn_rnn_supports_bf16());
#else
    return false;
#endif
}

void Recurrent::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode pass)
{
    const TensorView& input = fp.inputs[layer][Input];
    auto& slots = fp.slots[layer];
    if (input.is_cuda())
        return apply_gpu(input, slots, fp.layer_state_storage[layer], is_training(pass), fp.get_parameters_version());

    apply_cpu(input, slots);
}

void Recurrent::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    auto& gradients = bp.slots[layer];
    if (gradients.size() <= CudnnInputDelta) return;

    const auto& slots = fp.slots[layer];
    const TensorView& input = fp.inputs[layer][Input];
    const TensorView& output_delta = bp.output_deltas[layer];
    if (output_delta.is_cuda())
        return apply_delta_gpu(input, output_delta, slots, gradients,
                               fp.layer_state_storage[layer], bp.layer_scratch_storage[layer]);

    apply_delta_cpu(input, output_delta, slots, gradients, bp.layer_scratch_storage[layer]);
}

namespace
{

using StridedMap      = Eigen::Map<MatrixR, 0, Eigen::OuterStride<>>;
using ConstStridedMap = Eigen::Map<const MatrixR, 0, Eigen::OuterStride<>>;

// Step t of a batch-major [batch, time, features] sequence: a batch x features
// matrix whose rows lie time x features apart.
StridedMap step_of(float* sequence, Index t, Index batch, Index time_steps, Index features)
{
    return StridedMap(sequence + t * features, batch, features,
                      Eigen::OuterStride<>(time_steps * features));
}

ConstStridedMap step_of(const float* sequence, Index t, Index batch, Index time_steps, Index features)
{
    return ConstStridedMap(sequence + t * features, batch, features,
                           Eigen::OuterStride<>(time_steps * features));
}

void activate_in_place(ActivationFunction activation, StridedMap values)
{
    using enum ActivationFunction;
    switch (activation)
    {
    case Tanh:
        values.array() = values.array().tanh();
        break;
    case Sigmoid:
        values.array() = (1.0f + (-values.array()).exp()).inverse();
        break;
    case ReLU:
        values.array() = values.array().max(0.0f);
        break;
    case Identity:
        break;
    case Softmax:
    case LeakyReLU:
    case GELU:
    case GELUTanh:
    case SiLU:
        throw runtime_error("Recurrent: unsupported activation.");
    }
}

// delta *= f'(h), every allowed activation's derivative taken from its
// output h, so the forward pass stores the hidden states and nothing else.
template<typename Outputs, typename Deltas>
void multiply_by_derivative(ActivationFunction activation, const Outputs& h, Deltas delta)
{
    using enum ActivationFunction;
    if (activation == Tanh)
        delta.array() *= 1.0f - h.array().square();
    else if (activation == Sigmoid)
        delta.array() *= h.array() * (1.0f - h.array());
    else if (activation == ReLU)
        delta.array() *= (h.array() > 0.0f).template cast<float>();
}

}

void Recurrent::apply_cpu(const TensorView& input, vector<TensorView>& slots) const
{
    const Index T = input_shape[0];
    const Index F = input_shape[1];
    const Index H = output_features;
    const Index batch_size = input.get_shape()[0];
    if (!input.get_data() || H == 0 || T == 0) return;

    TensorView& output = slots[Output];
    // The output holds the hidden states when it is the whole sequence.
    float* const hidden = (return_sequences ? output : slots[HiddenStates]).as<float>();
    float* const last_step = return_sequences ? nullptr : output.as<float>();
    const float* const input_data = input.as<float>();
    const MatrixMap w_in = input_weights.as_matrix();
    const MatrixMap w_rec = recurrent_weights.as_matrix();
    const VectorMap b = bias.as_vector();

    // The input projection has no step order: shared, each member takes rows
    // of the whole batch's. A step needs only the same samples' previous
    // step, so then each member runs its samples' steps without waiting.
    const bool shared = shares_products(batch_size, T, F * H);
    const auto forward = [&]
    {
        const auto [first, count] = member_share(batch_size);
        const auto [row, rows] = shared ? member_share(batch_size * T) : pair{first * T, count * T};

        Eigen::Map<MatrixR> projection(hidden + row * H, rows, H);
        projection.noalias() = Eigen::Map<const MatrixR>(input_data + row * F, rows, F) * w_in;
        projection.rowwise() += b.transpose();

        if (shared)
        {
            #pragma omp barrier
        }

        if (count == 0) return;

        float* const own = hidden + first * T * H;
        for (Index t = 0; t < T; ++t)
        {
            StridedMap h_t = step_of(own, t, count, T, H);
            if (t > 0)
                h_t.noalias() += step_of(own, t - 1, count, T, H) * w_rec;
            activate_in_place(activation, h_t);
        }

        if (last_step)
            Eigen::Map<MatrixR>(last_step + first * H, count, H)
                = step_of(static_cast<const float*>(own), T - 1, count, T, H);
    };

    PROFILE_SCOPE_HOST("rnn_cpu:forward");

    // One sample's unshared products run on the calling thread, Eigen's too,
    // as a team of one: libgomp keeps its threads, and inside a caller's own
    // parallel region the shares and barriers are still this pass's.
    if (batch_size == 1 && !shared)
    {
        const EigenSingleThreadScope single_thread;
        #pragma omp parallel if(false)
        forward();
        return;
    }

    #pragma omp parallel
    forward();
}

void Recurrent::apply_delta_cpu(const TensorView& input,
                                const TensorView& output_delta,
                                const vector<TensorView>& slots,
                                vector<TensorView>& gradients,
                                Buffer& cpu_scratch) const
{
    const Index T = input_shape[0];
    const Index F = input_shape[1];
    const Index H = output_features;
    const Index batch_size = input.get_shape()[0];
    const Index rows = batch_size * T;
    if (!input.get_data() || !output_delta.get_data() || H == 0 || T == 0) return;

    const float* const hidden = (return_sequences ? slots[Output] : slots[HiddenStates]).as<float>();
    const float* const output_delta_data = output_delta.as<float>();
    float* const sequence_delta = gradients[SequenceDelta].as<float>();

    const TensorView& input_delta = gradients[InputDelta];
    float* const input_delta_data = !input_delta.empty() && input_delta.get_data()
                                  ? input_delta.as<float>() : nullptr;

    const MatrixMap w_in = input_weights.as_matrix();
    const MatrixMap w_rec = recurrent_weights.as_matrix();

    // The products after the steps take rows of the whole batch when shared,
    // else each member's own samples' rows, one sample's on the calling
    // thread. Each member's rows go into its partials while all of them fit,
    // else each member takes slices of each gradient over the whole batch.
    const bool shared = shares_products(batch_size, T, H * (2 * F + H));
    const bool calling_thread = batch_size == 1 && !shared;
    const Index shares = shared ? rows : batch_size;
    const Index partial_floats = min<Index>(max(1, omp_get_max_threads()), shares) * (H + F * H + H * H);
    const bool with_partials = !calling_thread && partial_floats <= max(rows * H, PARTIAL_FLOATS);

    // Every sample's carry into the step before, then the partials.
    float* const carries = cpu_scratch.ensure<float>(batch_size * H + (with_partials ? partial_floats : 0));
    float* const partials = with_partials ? carries + batch_size * H : nullptr;

    // Samples [first, first + count), back through their steps, a step's
    // delta needing only the same samples' carry from the step after.
    const auto through_time = [&](Index first, Index count)
    {
        float* const own_delta = sequence_delta + first * T * H;
        const float* const own_hidden = hidden + first * T * H;
        Eigen::Map<MatrixR> carry(carries + first * H, count, H);

        for (Index t = T; t-- > 0;)
        {
            StridedMap delta_t = step_of(own_delta, t, count, T, H);

            if (return_sequences)
            {
                const ConstStridedMap external = step_of(output_delta_data + first * T * H, t, count, T, H);
                if (t == T - 1) delta_t = external;
                else            delta_t = carry + external;
            }
            else if (t == T - 1)
                delta_t = Eigen::Map<const MatrixR>(output_delta_data + first * H, count, H);
            else
                delta_t = carry;

            multiply_by_derivative(activation, step_of(own_hidden, t, count, T, H), delta_t);

            if (t > 0)
                carry.noalias() = delta_t * w_rec.transpose();
        }
    };

    const auto backward = [&]
    {
        const auto [first, count] = member_share(batch_size);
        if (count > 0) through_time(first, count);

        // Rows of the whole batch and slices of a gradient read every delta.
        if (shared || !with_partials)
        {
            #pragma omp barrier
        }

        const auto [row, row_count] = shared ? member_share(rows) : pair{first * T, count * T};
        if (input_delta_data)
            Eigen::Map<MatrixR>(input_delta_data + row * F, row_count, F).noalias()
                = Eigen::Map<const MatrixR>(sequence_delta + row * H, row_count, H) * w_in.transpose();

        parameter_gradients_cpu(input.as<float>(), hidden, sequence_delta, batch_size,
                                row, row_count, shares, partials);
    };

    PROFILE_SCOPE_HOST("rnn_cpu:backward");

    if (calling_thread)
    {
        const EigenSingleThreadScope single_thread;
        #pragma omp parallel if(false)
        backward();
        return;
    }

    #pragma omp parallel
    backward();
}

void Recurrent::parameter_gradients_cpu(const float* input, const float* hidden, float* sequence_delta,
                                        Index batch_size, Index row, Index count, Index shares,
                                        float* partials) const
{
    // A frozen layer stops at the input delta. Every member of the team
    // returns here, so none waits at the barriers below.
    if (!get_is_trainable()) return;

    const Index T = input_shape[0];
    const Index F = input_shape[1];
    const Index H = output_features;
    const Index rows = batch_size * T;

    // Every row of the batch: its input, its state and its delta.
    const Eigen::Map<const MatrixR> inputs(input, rows, F);
    const Eigen::Map<const MatrixR> hidden_states(hidden, rows, H);
    Eigen::Map<MatrixR> deltas(sequence_delta, rows, H);
    VectorMap bias_sum = bias_gradient.as_vector();
    MatrixMap input_weight_sum = input_weight_gradient.as_matrix();
    MatrixMap recurrent_weight_sum = recurrent_weight_gradient.as_matrix();

    // Columns [column, column + columns) of the recurrent weight gradient over
    // rows [first_row, end). The first step has no previous state: with its
    // deltas zeroed, one product of each state with the next row's delta
    // leaves out the pairs that straddle two samples.
    const auto recurrent_gradient = [&](Index first_row, Index end, Index column, Index columns, auto gradient)
    {
        for (Index first_step = (first_row + T - 1) / T * T; first_step < end; first_step += T)
            deltas.row(first_step).segment(column, columns).setZero();

        const Index first = max<Index>(first_row, 1);
        if (first >= end) gradient.setZero();
        else              gradient.noalias() = hidden_states.middleRows(first - 1, end - first).transpose()
                                             * deltas.block(first, column, end - first, columns);
    };

    if (partials)
    {
        // The member's rows into its partials; then, once every member's are
        // in, its slice of their sum over the members with rows, the first
        // min(shares, team).
        const Index starts[] = {0, H, H + F * H, H + F * H + H * H};
        float* const sums[] = {bias_sum.data(), input_weight_sum.data(), recurrent_weight_sum.data()};
        const Index partial_values = starts[3];
        const Index contributors = min<Index>(omp_get_num_threads(), shares);

        if (count > 0)
        {
            float* const own = partials + omp_get_thread_num() * partial_values;
            const auto own_deltas = deltas.middleRows(row, count);
            Eigen::Map<VectorR>(own, H).noalias() = own_deltas.colwise().sum().transpose();
            Eigen::Map<MatrixR>(own + starts[1], F, H).noalias()
                = inputs.middleRows(row, count).transpose() * own_deltas;
            recurrent_gradient(row, row + count, 0, H, Eigen::Map<MatrixR>(own + starts[2], H, H));
        }

        #pragma omp barrier

        const auto [begin, values] = member_share(partial_values);
        for (int part = 0; part < 3; ++part)
        {
            const Index first = max(begin, starts[part]);
            const Index length = min(begin + values, starts[part + 1]) - first;
            if (length <= 0) continue;

            Eigen::Map<VectorR> sum(sums[part] + first - starts[part], length);
            sum.setZero();
            for (Index contributor = 0; contributor < contributors; ++contributor)
                sum += Eigen::Map<const VectorR>(partials + contributor * partial_values + first, length);
        }
        return;
    }

    // Without partials, a slice of each gradient over the whole batch: of the
    // bias and recurrent weights by columns, of the input weights along their
    // longer side, so the larger of the inputs and the deltas is read once.
    const auto [column, columns] = member_share(H);
    bias_sum.segment(column, columns).noalias() = deltas.middleCols(column, columns).colwise().sum().transpose();

    if (F > H)
    {
        const auto [feature, features] = member_share(F);
        input_weight_sum.middleRows(feature, features).noalias()
            = inputs.middleCols(feature, features).transpose() * deltas;
    }
    else
        input_weight_sum.middleCols(column, columns).noalias()
            = inputs.transpose() * deltas.middleCols(column, columns);

    // Zeroing the first steps' deltas waits for every member's reads of them.
    #pragma omp barrier

    recurrent_gradient(0, rows, column, columns, recurrent_weight_sum.middleCols(column, columns));
}

#ifdef OPENNN_HAS_CUDA

static CudnnRnnState::CudnnRnnDims cudnn_dims(const Shape& input_shape, Index output_features,
                                              bool return_sequences, ActivationFunction activation,
                                              Type dtype)
{
    return {input_shape[1], output_features, input_shape[0], return_sequences,
            {activation == ActivationFunction::ReLU ? CUDNN_RNN_RELU : CUDNN_RNN_TANH, dtype}};
}

// A propagation planned while the activation had the layer on the other path
// holds that path's slots.
static void throw_if_planned_for_other_path(bool planned_for_cudnn, bool runs_on_cudnn)
{
    throw_if(planned_for_cudnn != runs_on_cudnn,
             "Recurrent: the propagation was planned for {} and the layer now runs on {}; "
             "plan it again after changing the activation.",
             planned_for_cudnn ? "cuDNN" : "its own kernels",
             runs_on_cudnn ? "cuDNN" : "its own kernels");
}

void Recurrent::apply_gpu(const TensorView& input, vector<TensorView>& slots, Buffer& forward_state,
                          bool is_training, uint64_t parameters_version) const
{
    const Index time_steps = input_shape[0];
    const Index input_features = input_shape[1];
    const Index batch_size = input.get_shape()[0];
    if (!input.get_data() || output_features == 0 || time_steps == 0 || batch_size == 0) return;

    throw_if(input.get_type() != compute_dtype,
             "Recurrent CUDA: input dtype does not match recurrent compute dtype.");

    TensorView& output = slots[Output];
    const bool cudnn_path = runs_on_cudnn();
    throw_if_planned_for_other_path(!slots[CudnnOutputSequence].empty(), cudnn_path);

    if (cudnn_path)
    {
        const TensorView* weights[2] = {&input_weights, &recurrent_weights};
        const TensorView* biases[2] = {&bias, nullptr};
        return cudnn.drive_cudnn_forward_(
            cudnn_dims(input_shape, output_features, return_sequences, activation, compute_dtype),
            {2, weights, biases}, input, output,
            slots[CudnnInputSequence], slots[CudnnOutputSequence],
            forward_state, is_training, parameters_version);
    }

    TensorView& hidden_states = return_sequences ? output : slots[HiddenStates];

    output.dispatch([&]<typename Scalar>()
    {
        // Without sequences the last step lands in the output as well.
        Scalar* const last = return_sequences ? nullptr : output.as<Scalar>();

        for (Index t = 0; t < time_steps; ++t)
            rnn_forward_step_cuda<Scalar>(batch_size, time_steps, t,
                                          input_features, output_features,
                                          input.as<Scalar>(),
                                          input_weights.as<Scalar>(),
                                          recurrent_weights.as<Scalar>(),
                                          bias.as<Scalar>(),
                                          hidden_states.as<Scalar>(),
                                          t == time_steps - 1 ? last : nullptr,
                                          static_cast<int>(activation));
    });
}

void Recurrent::apply_delta_gpu(const TensorView& input, const TensorView& output_delta,
                                const vector<TensorView>& slots, vector<TensorView>& gradients,
                                const Buffer& forward_state, Buffer& backward_scratch) const
{
    const Index time_steps = input_shape[0];
    const Index input_features = input_shape[1];
    const Index batch_size = input.get_shape()[0];
    if (!input.get_data() || !output_delta.get_data()
        || output_features == 0 || time_steps == 0 || batch_size == 0) return;

    TensorView& input_delta = gradients[InputDelta];
    TensorView& sequence_delta = gradients[SequenceDelta];
    const bool cudnn_path = runs_on_cudnn();
    throw_if_planned_for_other_path(!gradients[CudnnInputDelta].empty(), cudnn_path);
    // A frozen layer computes the data delta alone: cuDNN is named no gradient
    // regions, and the kernels below skip every gradient product.
    const bool trains = get_is_trainable();

    if (cudnn_path)
    {
        const TensorView* weight_gradients[2] = {&input_weight_gradient, &recurrent_weight_gradient};
        const TensorView* bias_gradients[2] = {&bias_gradient, nullptr};
        return cudnn.drive_cudnn_backward_(
            cudnn_dims(input_shape, output_features, return_sequences, activation, compute_dtype),
            {trains ? 2 : 0, weight_gradients, bias_gradients}, input, output_delta,
            slots[CudnnInputSequence], slots[CudnnOutputSequence],
            input_delta, sequence_delta, gradients[CudnnInputDelta],
            forward_state, backward_scratch);
    }

    const TensorView& hidden_states = return_sequences ? slots[Output] : slots[HiddenStates];
    const Index H = output_features;
    const Index rows = batch_size * time_steps;
    const int H_int = to_int(H);
    const int batch_int = to_int(batch_size);
    const int row_stride = to_int(time_steps * H);

    output_delta.dispatch([&]<typename Scalar>()
    {
        Scalar* const delta = sequence_delta.as<Scalar>();
        const Scalar* const hidden = hidden_states.as<Scalar>();
        const cudaDataType_t type = output_delta.cuda_dtype();

        // Back through time, each step's delta then two products over its
        // strided rows: h_{t-1}^T delta_t into the recurrent weight gradient,
        // and delta_t U^T into delta_{t-1}'s place, where the next step adds
        // its own output delta to it.
        for (Index t = time_steps; t-- > 0;)
        {
            rnn_backward_step_cuda<Scalar>(batch_size, time_steps, t, H,
                                           output_delta.as<Scalar>(), return_sequences,
                                           hidden, delta, static_cast<int>(activation));
            if (t == 0) break;

            Scalar* const delta_t = delta + t * H;

            if (trains)
                gemm_strided_batched_cuda(CUBLAS_OP_N, CUBLAS_OP_T, H_int, H_int, batch_int,
                                          delta_t, type, row_stride, 0,
                                          hidden + (t - 1) * H, type, row_stride, 0,
                                          recurrent_weight_gradient.get_data(),
                                          recurrent_weight_gradient.cuda_dtype(), H_int, 0,
                                          1, 1.0f, t == time_steps - 1 ? 0.0f : 1.0f);

            gemm_strided_batched_cuda(CUBLAS_OP_T, CUBLAS_OP_N, H_int, batch_int, H_int,
                                      recurrent_weights.get_data(), recurrent_weights.cuda_dtype(), H_int, 0,
                                      delta_t, type, row_stride, 0,
                                      delta + (t - 1) * H, type, row_stride, 0,
                                      1, 1.0f, 0.0f);
        }

        if (trains && time_steps == 1) recurrent_weight_gradient.set_zero_async();

        // The rest over every batch x time row at once.
        const TensorView delta_rows = sequence_delta.reshape({rows, H});

        if (trains)
        {
            bias_gradient.set_zero_async();
            bias_grad_sum_cuda<Scalar>(rows, H, delta, bias_gradient.as<float>());

            multiply(input.reshape({rows, input_features}), Transpose::Yes, delta_rows, Transpose::No,
                     const_cast<TensorView&>(input_weight_gradient), 1.0f, 0.0f);
        }

        if (input_delta.get_data() && !input_delta.empty())
        {
            TensorView input_delta_rows = input_delta.reshape({rows, input_features});
            multiply(delta_rows, Transpose::No, input_weights, Transpose::Yes,
                     input_delta_rows, 1.0f, 0.0f);
        }
    });
}

#else

void Recurrent::apply_gpu(const TensorView&, vector<TensorView>&, Buffer&, bool, uint64_t) const
    OPENNN_CUDA_STUB_BODY(apply_gpu)

void Recurrent::apply_delta_gpu(const TensorView&, const TensorView&, const vector<TensorView>&,
                                vector<TensorView>&, const Buffer&, Buffer&) const
    OPENNN_CUDA_STUB_BODY(apply_delta_gpu)

#endif

Recurrent::Recurrent(const Shape& new_input_shape,
                     const Shape& new_output_shape,
                     const string& new_activation_function,
                     const string& new_label)
    : Layer(LayerType::Recurrent)
{
    set(new_input_shape, new_output_shape, new_activation_function, new_label);
}

vector<TensorSpec> Recurrent::get_forward_specs(Index batch_size) const
{
    const Index time_steps = input_shape[0];
    const bool cudnn_path = runs_on_cudnn();
    const CudnnSequenceSpecs cudnn_specs = cudnn_sequence_specs(
        batch_size, time_steps, input_shape[1], output_features,
        return_sequences, cudnn_path, compute_dtype);

    // cuDNN keeps its own hidden states, and the layer's kernels keep them in
    // the output when it is the whole sequence.
    const bool hidden_states = !cudnn_path && !return_sequences;

    return {
        {hidden_states ? Shape{batch_size, time_steps, output_features} : Shape{}, compute_dtype},
        cudnn_specs.input_sequence,
        cudnn_specs.output_sequence,
        cudnn_specs.output,
    };
}

vector<TensorSpec> Recurrent::get_backward_specs(Index batch_size) const
{
    if (!can_train()) return {};

    const Index time_steps = input_shape[0];
    const CudnnSequenceSpecs cudnn_specs = cudnn_sequence_specs(
        batch_size, time_steps, input_shape[1], output_features,
        return_sequences, runs_on_cudnn(), compute_dtype);

    // Every step's delta: time-major for cuDNN, batch-major for the layer's
    // GPU kernels and its CPU pass.
    return {
        {Shape{batch_size}.append(get_input_shape()), compute_dtype},
        {Shape{batch_size, time_steps, output_features}, compute_dtype},
        cudnn_specs.input_sequence,
    };
}

void Recurrent::set(const Shape& new_input_shape,
                    const Shape& new_output_shape,
                    const string& new_activation_function,
                    const string& new_label)
{
    mark_parameter_layout_changed();
    set_label(new_label);
    set_activation_function(new_activation_function);

    check_input_rank(new_input_shape);
    check_rank(new_output_shape, {1}, "Recurrent", "output");
    throw_if(!new_input_shape.empty() && new_output_shape.empty(),
             "Recurrent \"{}\": the output shape, the number of hidden units, is missing.", new_label);

    input_shape = new_input_shape;
    output_features = new_output_shape.empty() ? 0 : new_output_shape[0];
}

void Recurrent::set_output_shape(const Shape& new_output_shape)
{
    mark_parameter_layout_changed();
    check_rank(new_output_shape, {1, 2}, "Recurrent", "output");
    throw_if(new_output_shape.get_rank() == 2 && !input_shape.empty()
             && new_output_shape[0] != input_shape[0],
             "Recurrent: an output sequence of {} steps does not match the input's {}.",
             new_output_shape[0], input_shape[0]);
    output_features = new_output_shape.empty() ? 0 : new_output_shape.back();
}

void Recurrent::set_activation_function(const string& name)
{
    const ActivationFunction fn = activation_function_from_string(name);
    using enum ActivationFunction;
    throw_if(!is_one_of(fn, Identity, Sigmoid, Tanh, ReLU),
             "Recurrent: unsupported activation (use Tanh, Sigmoid, ReLU or Identity).");
    activation = fn;
}

void Recurrent::read_JSON_body(const Json* recurrent_layer_element)
{
    set_activation_function(read_json_string(recurrent_layer_element, "Activation"));

    // The output dimensions are read before the flag that decides their rank,
    // so the two must agree; a file without the flag takes it from them.
    const string output_dimensions = read_json_string(recurrent_layer_element, "OutputDimensions");
    const Shape output_shape = string_to_shape(output_dimensions);
    return_sequences = read_json_bool(recurrent_layer_element, "ReturnSequences",
                                      output_shape.get_rank() == 2);

    throw_if(get_output_shape() != output_shape,
             "Recurrent \"{}\": OutputDimensions \"{}\" do not agree with ReturnSequences {}.",
             get_label(), output_dimensions, return_sequences);
}

void Recurrent::write_JSON_body(Json& json) const
{
    json.set("Activation", get_activation_function());
    json.set("ReturnSequences", return_sequences);
}

string Recurrent::write_expression(const vector<string>& feature_names,
                                   const vector<string>& output_names) const
{
    if (!bias.get_data() || !input_weights.get_data() || !recurrent_weights.get_data())
        return {};

    const VectorMap biases_map      = bias.as_vector();
    const MatrixMap input_w_map     = input_weights.as_matrix();
    const MatrixMap recurrent_w_map = recurrent_weights.as_matrix();

    const string& activation_name = activation_function_to_string(activation);

    const auto step_var = [&](Index t, Index j) -> string {
        const string internal = format("recurrent_hidden_step_{}_neuron_{}", t, j);
        if (return_sequences)
        {
            const Index linear = t * output_features + j;
            if (linear < ssize(output_names)) return output_names[linear];
            return internal;
        }
        if (t == input_shape[0] - 1)
        {
            if (j < ssize(output_names)) return output_names[j];
            return format("recurrent_output_{}", j);
        }
        return internal;
    };

    ostringstream buffer;
    buffer.precision(10);

    for (Index time_step = 0; time_step < input_shape[0]; ++time_step)
    {
        for (Index j = 0; j < output_features; ++j)
        {
            const string current_var = step_var(time_step, j);
            buffer << current_var << " = " << activation_name << "( " << biases_map(j);

            for (Index i = 0; i < input_shape[1]; ++i)
            {
                const Index feature_index = time_step * input_shape[1] + i;
                if (feature_index < ssize(feature_names))
                    buffer << " + (" << feature_names[feature_index] << "*" << input_w_map(i, j) << ")";
            }

            if (time_step > 0)
                for (Index prev_j = 0; prev_j < output_features; ++prev_j)
                    buffer << " + (" << step_var(time_step - 1, prev_j)
                           << "*" << recurrent_w_map(prev_j, j) << ")";

            buffer << " );\n";
        }
    }

    return buffer.str();
}

}
