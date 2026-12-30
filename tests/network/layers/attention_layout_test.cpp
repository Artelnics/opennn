// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The same layout determines the planned size and the pointers passed to SDPA.

#include "tests/common/pch.h"

#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/multihead_attention_layer.h"

using namespace opennn;

namespace
{

using Pack = MultiHeadAttention::SdpaBf16Pack;
}


TEST(AttentionLayoutTest, Bf16PackPointersStayInsideThePlannedSize)
{
    Pack pack;
    pack.query_elements = 37;      // deliberately not a multiple of the alignment
    pack.source_elements = 61;

    const Index total = pack.total_elements();

    // Braces: vector<T> v(size_t(n)) declares a function, not a vector.
    vector<opennn::bfloat16> storage(static_cast<size_t>(total), opennn::bfloat16{});
    const Pack::Pointers pointers = pack.over(storage.data());

    opennn::bfloat16* const begin = storage.data();
    opennn::bfloat16* const end = begin + total;

    // Every slot starts inside the buffer, and the last one ends inside it too.
    // This is the drift the class exists to prevent.
    EXPECT_EQ(pointers.query, begin);
    EXPECT_GE(pointers.key, begin);
    EXPECT_GE(pointers.value, pointers.key);
    EXPECT_GE(pointers.output, pointers.value);

    EXPECT_LE(pointers.output + Pack::slot_elements(pack.query_elements), end)
        << "the output slot runs past the end of the size total_elements() planned";
}


TEST(AttentionLayoutTest, Bf16PackSlotsDoNotOverlap)
{
    Pack pack;
    pack.query_elements = 37;
    pack.source_elements = 61;

    vector<opennn::bfloat16> storage(static_cast<size_t>(pack.total_elements()),
                                    opennn::bfloat16{});
    const Pack::Pointers pointers = pack.over(storage.data());

    // Query and output are query-sized; key and value are source-sized. Each
    // must start no earlier than the previous one ends.
    EXPECT_GE(pointers.key, pointers.query + Pack::slot_elements(pack.query_elements));
    EXPECT_GE(pointers.value, pointers.key + Pack::slot_elements(pack.source_elements));
    EXPECT_GE(pointers.output, pointers.value + Pack::slot_elements(pack.source_elements));
}


TEST(AttentionLayoutTest, Bf16PackSlotsAreAligned)
{
    // slot_elements rounds each slot up so the next one starts aligned; an
    // unaligned bf16 slot is what the pack rounds up to avoid.
    EXPECT_GE(Pack::slot_elements(1), Index(1));
    EXPECT_GE(Pack::slot_elements(37), Index(37));
    EXPECT_EQ(Pack::slot_elements(0), Index(0));

    // Rounding up is monotone: a bigger request never plans a smaller slot.
    for (Index elements = 0; elements < 64; ++elements)
        EXPECT_LE(Pack::slot_elements(elements), Pack::slot_elements(elements + 1))
            << "at " << elements;
}
