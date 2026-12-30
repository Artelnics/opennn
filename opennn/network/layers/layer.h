// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/layers/parameter_slot.h"
#include "opennn/core/enum_map.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"

#include <ranges>
#include <utility>

namespace opennn
{

enum class BatchNormalization { No, Yes };
// Untrainable layers have no backward pass and stay frozen whatever set_is_trainable says.
enum class Trainability { Frozen, Trainable, Untrainable };
enum class LayerType;
class Json;
struct LinearProjection;

inline void check_rank(const Shape& shape, initializer_list<int> allowed,
                       const char* layer, const char* what)
{
    if (shape.empty()) return;
    if (ranges::any_of(allowed, [&](int r){ return int(shape.get_rank()) == r; })) return;

    string allowed_str;
    for (int r : allowed)
        allowed_str += format("{}{}", allowed_str.empty() ? "" : "/", r);

    throw runtime_error(format("{} layer supports {} rank {} (got {}).",
                               layer, what, allowed_str, shape.get_rank()));
}

class Layer
{

public:

    struct TiedWeight
    {
        const Layer* source = nullptr;
        size_t spec_index = 0;
        size_t source_spec_index = 0;
    };

    Layer(const Layer&) = delete;
    virtual ~Layer() = default;

    const string& get_label() const noexcept { return label; }

    const string& get_name() const;

    LayerType get_type() const noexcept { return layer_type; }

    virtual bool accepts_input_rank(Index) const { return false; }

    void set_input_shape(const Shape& new_input_shape)
    {
        check_input_rank(new_input_shape);
        mark_parameter_layout_changed();
        apply_input_shape(new_input_shape);
    }

    virtual void set_output_shape(const Shape&) {}

    void set_label(string new_label) { label = std::move(new_label); }

    Index get_parameters_number() const;
    // Aligned FP32 elements, including the logical space of tied weights.
    Index get_linked_parameters_size() const;
    vector<TensorSpec> get_parameter_specs() const;
    vector<SlotQuantization> get_parameter_quantization() const;
    virtual vector<ParameterSlot> parameter_slots() { return {}; }
    virtual vector<TensorSpec> get_state_specs() const { return {}; }
    virtual vector<LinearProjection*> get_projections() { return {}; }
    virtual bool has_active_dropout() const noexcept { return false; }

    virtual void initialize_states() {}
    virtual void set_parameters_random() {}
    virtual void set_parameters_glorot() {}
    virtual void set_parameters_pytorch() { set_parameters_glorot(); }

    // Spec i plans slot i + 1 (slot 0 names the input), and its kind and flags
    // tell the forward planner how to hold that slot.
    virtual vector<TensorSpec> get_forward_specs(Index batch_size) const
    {
        return {{Shape{batch_size}.append(get_output_shape()), compute_dtype}};
    }
    virtual vector<TensorSpec> get_backward_specs(Index batch_size) const
    {
        if (!can_train()) return {};
        return {{Shape{batch_size}.append(get_input_shape()), compute_dtype}};
    }

    virtual bool backward_uses_forward_output() const noexcept { return true; }
    virtual bool backward_uses_input(size_t) const noexcept { return true; }
    virtual bool preserves_output_delta_during_backward() const noexcept { return false; }
    virtual bool allows_input_delta_alias() const noexcept { return false; }

    virtual bool folds_input_delta_addend(size_t) const noexcept { return false; }

    virtual Shape get_input_shape() const noexcept { return input_shape; }

    virtual Shape get_output_shape() const = 0;

    virtual ActivationFunction get_output_activation() const { return ActivationFunction::Identity; }

    virtual Index get_sources_number() const noexcept { return 1; }

    virtual bool allows_successors() const noexcept { return true; }
    virtual bool is_recurrent() const noexcept { return false; }
    virtual bool skip_for_pre_scaled_input() const noexcept { return false; }
    virtual bool uses_sequence_position() const noexcept { return false; }

    virtual bool allows_bf16_input_cast(size_t) const noexcept { return true; }

    Index get_inputs_number() const noexcept { return get_input_shape().size(); }

    Index get_outputs_number() const { return get_output_shape().size(); }

    virtual void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) {}
    virtual void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const {}

    virtual void from_JSON(const Json&);

    virtual void read_JSON_body(const Json*) {}

    void load_state_from_JSON(const Json&);

    void to_JSON(Json&) const;

    virtual void write_JSON_body(Json&) const {}

    virtual string write_expression(const vector<string>&  ,
                                    const vector<string>&  ) const { return {}; }

    bool can_train() const noexcept { return has_backward; }
    bool get_is_trainable() const noexcept { return is_trainable && has_backward; }
    void set_is_trainable(bool trainable) noexcept;

    Type get_compute_dtype() const noexcept { return compute_dtype; }
    Device get_compute_device() const noexcept { return compute_device; }

    void set_compute_dtype(Type new_compute_dtype)
    {
        weights_dtype = new_compute_dtype;
        compute_dtype = activation_dtype(new_compute_dtype);
        on_compute_dtype_changed();
    }

    void set_compute_device(Device new_compute_device) { compute_device = new_compute_device; }

    virtual void on_compute_dtype_changed() {}

    // true: the parameters were just written to inference-only device storage
    // -- the fp32 master is released and nothing reads them back -- so a layer
    // may rewrite its own there into a faster inference form. false: that
    // storage is gone and the parameters are an ordinary copy again.
    virtual void on_inference_deployment(bool) {}

    virtual float* link_states(float*, Device);

    float* link_gradients(float*, Device);

    vector<TensorView>& get_parameter_views()
    {
        mark_parameter_layout_changed();
        return parameters;
    }
    const vector<TensorView>& get_parameter_views() const noexcept { return parameters; }

    vector<TensorView>& get_parameter_scales() { return parameter_scales; }
    const vector<TensorView>& get_parameter_scales() const noexcept { return parameter_scales; }

    void link_parameters(span<const TensorView> views);
    void bind_parameters(span<const ParameterSlot> slots);
    virtual void link_states(span<const TensorView>) {}

    virtual TiedWeight get_tied_weight() const { return {}; }
    virtual void set_tied_weight(const TiedWeight& tied_weight)
    {
        throw_if(tied_weight.source,
                 "{} layer does not support tied weights.", get_name());
    }

private:

    friend class Network;
    Network* owning_network = nullptr;

    const LayerType layer_type;

protected:

    // Call in setters that can change the shapes or presence of parameter slots.
    void mark_parameter_layout_changed() const noexcept;

    virtual void apply_input_shape(const Shape& new_input_shape)
    {
        input_shape = new_input_shape;
    }

    // An empty shape passes: the layer is not configured yet.
    void check_input_rank(const Shape& shape) const
    {
        throw_if(!shape.empty() && !accepts_input_rank(shape.get_rank()),
                 "{} layer does not accept an input of rank {}.", get_name(), shape.get_rank());
    }

    static bool refresh_feature_storage(Buffer& storage, bool& dirty, Device device,
                                        Index features, Index columns,
                                        const function<void(float*)>& fill);

    // The on_compute_dtype_changed of a layer whose kernels are FP32 only.
    void require_fp32_compute() const
    {
        throw_if(compute_dtype != Type::FP32,
                 "{} layer supports FP32 activations only; compile the network with Type::FP32.",
                 get_name());
    }

    Layer(LayerType type, Trainability trainability = Trainability::Trainable)
        : layer_type(type),
          is_trainable(trainability == Trainability::Trainable),
          has_backward(trainability != Trainability::Untrainable) {}

    enum Forward {Input, Output};
    enum Backward {OutputDelta, InputDelta};

    string label = "my_layer";

    bool is_trainable = true;
    bool has_backward = true;

    Shape input_shape;

    Type compute_dtype = Type::FP32;
    Type weights_dtype = Type::FP32;
    Device compute_device = Device::CPU;

    vector<TensorView> parameters;
    vector<TensorView> parameter_scales;
    vector<TensorView> states;

    virtual void read_state(const Json*) {}

    virtual void on_parameters_linked() {}

private:
    vector<ParameterSlot> declared_slots() const
    {
        // A description takes member addresses without modifying their views.
        return const_cast<Layer*>(this)->parameter_slots();
    }
};

}
