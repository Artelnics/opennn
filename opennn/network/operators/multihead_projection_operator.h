// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/operators/operator.h"
#include "opennn/network/operators/combination_operator.h"

namespace opennn
{

void split_heads(const TensorView&, TensorView&);
void concatenate_heads(const TensorView&, TensorView&);

// Whether the heads stay in [batch, sequence, heads, head dimension] order, as
// the projection GEMM writes them, rather than being permuted to [batch, heads,
// sequence, head dimension]. always is set when fused attention reads them in
// place; the materialized products read them in place too in inference of one
// sample on the GPU, where one launch serves all the heads: 5% faster on an
// RTX 3060 Laptop, while at 8 samples the launch per head was slower.
bool heads_interleaved(bool always, const TensorView& input, ForwardPropagationMode);

class MultiHeadProjectionOperator : public CombinationOperator
{
public:
    size_t input_view_index = 0;

    size_t scratch_slot = 0;

    size_t input_delta_slot_self  = 0;
    size_t input_delta_slot_cross = 0;
    bool accumulate_input_delta_self  = false;
    bool accumulate_input_delta_cross = false;

    bool interleaved_heads = false;

    void set(Index, Index, Index, Type);

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;
};

}
