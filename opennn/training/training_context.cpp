// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/training_context.h"
#include "opennn/training/loss.h"
#include "opennn/network/network.h"

namespace opennn
{

TrainingContext::TrainingContext(const Index batch_size, Loss& loss,
                                 const bool inputs_pre_scaled,
                                 TrainingContext* share_memory_with,
                                 const bool joint_gradient_arena)
{
    Network* const network = loss.get_network();
    shared_memory = share_memory_with != nullptr;

    throw_if(!network, "TrainingContext: the loss has no neural network.");
    throw_if(share_memory_with == this, "TrainingContext: a context cannot share with itself.");

    const bool use_joint_gradient_arena =
        joint_gradient_arena
        || (share_memory_with
            && share_memory_with->backward.has_joint_gradient_arena());

    auto layout = backward.prepare(batch_size, loss, true);
    if (use_joint_gradient_arena)
        backward.append_gradient_lifetimes(layout.lifetimes);

    const size_t deltas = layout.entries.size();
    const auto offsets = forward.set(
        batch_size, network, share_memory_with ? &share_memory_with->forward.arena : nullptr,
        ForwardPropagationMode::Training, {}, inputs_pre_scaled, loss.get_last_read_layer_index(),
        layout.lifetimes, layout.lifetimes.size() > deltas);
    forward.start_training_run();
    if (loss.wants_binary_logits())
        forward.enable_binary_logits(share_memory_with
            ? &share_memory_with->forward.binary_logits_storage : nullptr);

    throw_if(share_memory_with && forward.arena.owns_memory(),
             "TrainingContext: {} samples did not fit in the arena of the {}-sample "
             "context offered and allocated one of their own, which the steady-state "
             "allocation guard forbids.",
             batch_size, share_memory_with->forward.batch_size);

    // The shared plan places forward slots first, then deltas and optional gradients.
    throw_if(offsets.size() < layout.lifetimes.size(), "TrainingContext: missing backward offsets.");
    const auto positions = span<const Index>(offsets).last(layout.lifetimes.size());
    Buffer* const gradient = share_memory_with && !use_joint_gradient_arena
        ? &share_memory_with->backward.gradient : nullptr;
    backward.arena.resize_bytes(0, network->get_device());
    backward.setup_gradient(gradient, &forward.arena, positions.subspan(deltas));
    backward.bind_deltas(layout, positions.first(deltas), forward.arena);
}

}
