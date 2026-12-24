// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn
{

class Network;

// A network written as an ONNX model (IR 7, opset 13), encoded directly so that
// no onnx dependency is needed. The graph has one float input "input"
// [batch, inputs] or [batch, height, width, channels] for an image classifier,
// and one float output "output" [batch, outputs]. Image classifiers include
// preprocessing, convolution, max pooling, flattening and dense layers.
// The input and output feature names are stored as
// the "input_names" and "output_names" metadata entries.

struct OnnxModel
{
    string bytes;
    vector<string> layers;
    Index nodes_number = 0;
};

// Supports sequential networks with FP32 parameters and YOLOv8 detection graphs.
// Unsupported layers are identified by name in the export error.
OnnxModel build_onnx_model(const Network&, const vector<string>& class_names = {});

void save_onnx_model(const Network&, const filesystem::path&, const vector<string>& class_names = {});

}
