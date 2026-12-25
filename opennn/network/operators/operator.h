// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/enum_map.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"

namespace opennn
{

class Json;

inline bool link_views(span<const TensorView> views, initializer_list<TensorView*> targets)
{
    if (views.size() < targets.size()) return false;

    size_t index = 0;
    for (TensorView* target : targets) *target = views[index++];
    return true;
}

class Operator
{
public:
    virtual ~Operator() = default;

    struct SlotQuantization { Index channels = 0; int axis = 0; };

    // One trainable tensor as the layout reserves it, the gradient that shadows
    // it and, for a weight an INT8 deployment quantizes, its per-channel scale,
    // in the order the layout hands the views over. An operator that declares
    // its slots here gets its parameter specs, its quantization and every link
    // step from the base. They used to be written separately per operator, each
    // restating the same use_bias / RMS / positional condition, so they could
    // drift: the embedding once took the positional table's scale for its own.
    struct ParameterSlot
    {
        TensorView* parameter = nullptr;
        TensorView* gradient  = nullptr;
        TensorSpec spec;

        // Whether the layout supplies this slot at all. An absent slot is
        // reset so a projection that drops its bias, or an RMS norm that has
        // no beta, cannot keep a stale view. The exception is a view another
        // link step owns: the embedding's positional table is a state when it
        // is not a trained parameter, and link_states has already filled it.
        bool present = true;
        bool retain_when_absent = false;

        // No channels: never quantized, so the slot has no scale to link.
        SlotQuantization quantization = {};
        TensorView* scale = nullptr;
    };

    virtual vector<ParameterSlot> parameter_slots() { return {}; }

    vector<TensorSpec> parameter_specs() const
    {
        vector<TensorSpec> specs;
        for (const ParameterSlot& slot : declared_slots())
            if (slot.present) specs.push_back(slot.spec);
        return specs;
    }

    virtual vector<TensorSpec> state_specs() const { return {}; }

    vector<SlotQuantization> parameter_quantization() const
    {
        vector<SlotQuantization> quantization;
        for (const ParameterSlot& slot : declared_slots())
            if (slot.present) quantization.push_back(slot.quantization);
        return quantization;
    }

    virtual void link_parameters(span<const TensorView> views) { link_slots(views, &ParameterSlot::parameter); }
    virtual void link_gradients (span<const TensorView> views) { link_slots(views, &ParameterSlot::gradient); }
    virtual void link_states    (span<const TensorView>) {}
    virtual void link_parameter_scales(span<const TensorView> views) { link_slots(views, &ParameterSlot::scale); }

    // Returns whether the layout supplied a view for every present slot, which
    // the operators that do more than link act on. A slot with nothing to
    // receive the view, a gradient for an inference-only weight or the scale
    // of one never quantized, still consumes it.
    bool link_slots(span<const TensorView> views, TensorView* ParameterSlot::* member)
    {
        const vector<ParameterSlot> slots = parameter_slots();

        size_t needed = 0;
        for (const ParameterSlot& slot : slots) needed += slot.present ? 1 : 0;
        if (views.size() < needed) return false;

        size_t index = 0;
        for (const ParameterSlot& slot : slots)
        {
            TensorView* const target = slot.*member;
            if (slot.present)
            {
                const TensorView& view = views[index++];
                if (target) *target = view;
            }
            else if (target && !slot.retain_when_absent)
                *target = {};
        }

        return true;
    }

    virtual void initialize_states() {}

    virtual void set_weights_dtype(Type new_weights_dtype) { weights_dtype = new_weights_dtype; }

    virtual void set_parameters_random() {}
    virtual void set_parameters_glorot() {}

    virtual void set_parameters_pytorch() { set_parameters_glorot(); }

    virtual void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) {}
    virtual void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const {}

    virtual void to_JSON  (Json&) const {}
    virtual void from_JSON(const Json*)       {}
    virtual void load_state_from_JSON(const Json*) {}

    Type compute_dtype = Type::FP32;
    Type weights_dtype = Type::FP32;

    vector<size_t> input_slots = {0};
    vector<size_t> output_slots = {1};

    vector<size_t> input_delta_slots = {1};
    vector<size_t> output_delta_slots = {0};

    TensorView& get_input(ForwardPropagation& forward_propagation, size_t layer, size_t slot_index = 0) const noexcept
    {
        const size_t slot = input_slots[slot_index];
        return slot == 0 ? forward_propagation.inputs[layer][0] : forward_propagation.slots[layer][slot];
    }

    vector<TensorView>& get_inputs(ForwardPropagation& forward_propagation, size_t layer) const noexcept
    {
        return forward_propagation.inputs[layer];
    }

    TensorView& get_output(ForwardPropagation& forward_propagation, size_t layer, size_t slot_index = 0) const noexcept
    {
        return forward_propagation.slots[layer][output_slots[slot_index]];
    }

    TensorView& get_output_delta(BackPropagation& back_propagation, size_t layer, size_t slot_index = 0) const noexcept
    {
        const size_t slot = output_delta_slots[slot_index];
        return slot == 0 ? back_propagation.output_deltas[layer] : back_propagation.slots[layer][slot];
    }

    TensorView& get_input_delta(BackPropagation& back_propagation, size_t layer, size_t slot_index = 0) const noexcept
    {
        return back_propagation.slots[layer][input_delta_slots[slot_index]];
    }

private:

    // The slots read for their specs and quantization only: building them
    // takes the members' addresses and writes nothing.
    vector<ParameterSlot> declared_slots() const { return const_cast<Operator*>(this)->parameter_slots(); }
};

}
