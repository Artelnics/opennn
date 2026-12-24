// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/operator.h"

#ifdef OPENNN_HAS_CUDA
struct MaxPoolGeometry;
#endif

namespace opennn
{

void pooling_2d_forward(const TensorView&, TensorView&, TensorView&,
                        Index, Index, Index,
                        Index, Index,
                        Index, Index,
                        Index, Index,
                        bool max_pooling);
void pooling_2d_backward(const TensorView&, const TensorView&,
                         TensorView&,
                         Index, Index, Index,
                         Index, Index,
                         Index, Index,
                         Index, Index,
                         bool max_pooling);

struct PoolOperator : Operator
{
    enum Method { Max, Average };

    Index input_height = 0;
    Index input_width = 0;
    Index input_channels = 0;

    Index pool_height = 1;
    Index pool_width = 1;
    Index row_stride = 1;
    Index column_stride = 1;
    Index padding_height = 0;
    Index padding_width = 0;

    Method method = Max;

    Index get_output_height() const noexcept;
    Index get_output_width() const noexcept;

    void refresh_descriptor();

    void set(Index, Index, Index,
             Index, Index,
             Index, Index,
             Index, Index,
             Method);

    PoolOperator() = default;
    PoolOperator(const PoolOperator&) = delete;
    PoolOperator& operator=(const PoolOperator&) = delete;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

#ifdef OPENNN_HAS_CUDA
    DnnPoolingDescriptor get_pooling_descriptor() const;

    bool own_max_pooling(const TensorView& input, const TensorView& mask) const noexcept;
    ::MaxPoolGeometry max_pool_geometry(const TensorView& input) const noexcept;

private:

    CudnnDescriptor<DnnPoolingDescriptor> pooling_descriptor;
#endif
};

enum class PoolingMethod
{
    MaxPooling,
    AveragePooling,
    FirstToken
};

const string& pooling_method_to_string(PoolingMethod);
PoolingMethod string_to_pooling_method(const string&);

class Pooling final : public Layer
{
public:

    Pooling(const Shape& = {2, 2, 1},
            const Shape& = { 2, 2 },
            const Shape& = { 2, 2 },
            const Shape& = { 0, 0 },
            PoolingMethod = PoolingMethod::MaxPooling,
            const string& = "pooling_layer");

    Shape get_input_shape() const noexcept override
    { return {pool.input_height, pool.input_width, pool.input_channels}; }
    Shape get_output_shape() const override;

    Index get_output_height() const;
    Index get_output_width() const;

    Index get_pool_height() const noexcept { return pool.pool_height; }
    Index get_pool_width() const noexcept { return pool.pool_width; }

    Index get_row_stride() const noexcept { return pool.row_stride; }
    Index get_column_stride() const noexcept { return pool.column_stride; }

    Index get_padding_height() const noexcept { return pool.padding_height; }
    Index get_padding_width() const noexcept { return pool.padding_width; }

    PoolingMethod get_pooling_method() const noexcept
    { return pool.method == PoolOperator::Max ? PoolingMethod::MaxPooling : PoolingMethod::AveragePooling; }

    bool is_passthrough() const noexcept;

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void set(const Shape& = { 0, 0, 0 },
             const Shape& = { 1, 1 },
             const Shape& = { 1, 1 },
             const Shape& = { 0, 0 },
             PoolingMethod = PoolingMethod::MaxPooling,
             const string& = "pooling_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void apply_input_shape(const Shape&) override;
    void set_pooling_method(PoolingMethod);
    void set_pooling_method(const string&);

    void read_JSON_body(const Json*) override;
    string write_expression(const vector<string>&, const vector<string>&) const override;
    void write_JSON_body(JsonWriter&) const override;

private:

    PoolOperator pool;

    enum Forward {Input, MaximalIndices, Output};

    ForwardSlotKind get_forward_slot_kind(size_t slot) const override
    {
        return slot == MaximalIndices ? ForwardSlotKind::TrainingOnly : ForwardSlotKind::Pooled;
    }

    void update_pool_operator();
};

}
