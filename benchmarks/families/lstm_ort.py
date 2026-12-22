#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""ONNX Runtime LSTM benchmark matching lstm.py's infer mode.

The network is lstm.py's Forecaster -- one LSTM layer and a linear head on its
last hidden state -- written directly as an ONNX graph with seeded weights.
ONNX Runtime is an inference engine, so infer is the only mode.

  lstm_ort.py infer <csv> [reps] [batch,...] [hidden] [past] [dev] [prec]
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from common import report_anonymous_baseline  # noqa: E402

SEED = 42

def resident_mib() -> float:
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return 0.0

def load_windows(path: str, past: int) -> np.ndarray:
    """lstm.py's inference windows: raw float32 rows, `past` at a time."""
    print(f"dataset_test={Path(path).resolve()}", flush=True)
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    values = np.asarray(rows[1:], dtype=np.float32)
    count = len(values) - past
    windows = np.lib.stride_tricks.sliding_window_view(values, past, axis=0)
    return np.ascontiguousarray(windows[:count].transpose(0, 2, 1))

def write_model(path: str, features: int, hidden: int) -> int:
    """[batch, past, features] -> LSTM -> last hidden state -> Linear(hidden, 1)."""
    rng = np.random.default_rng(SEED)
    bound = 1.0 / np.sqrt(hidden)
    uniform = lambda *shape: rng.uniform(-bound, bound, shape).astype(np.float32)
    w, r = uniform(1, 4 * hidden, features), uniform(1, 4 * hidden, hidden)
    b = np.concatenate([uniform(1, 4 * hidden), np.zeros((1, 4 * hidden), np.float32)], axis=1)
    head_w, head_b = uniform(1, hidden), uniform(1)
    initializers = [numpy_helper.from_array(a, n) for a, n in
                    ((w, "W"), (r, "R"), (b, "B"), (head_w, "head_w"), (head_b, "head_b"),
                     (np.array([-1, hidden], np.int64), "flat"))]
    nodes = [
        helper.make_node("Transpose", ["input"], ["time_major"], perm=[1, 0, 2]),
        helper.make_node("LSTM", ["time_major", "W", "R", "B"], ["", "last"], hidden_size=hidden),
        helper.make_node("Reshape", ["last", "flat"], ["state"]),
        helper.make_node("Gemm", ["state", "head_w", "head_b"], ["output"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "forecaster",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", "past", features])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 1])], initializers)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return sum(a.size for a in (w, r, b, head_w, head_b))

def session_for(path: str, device: str, precision: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    threads = os.environ.get("OMP_NUM_THREADS")
    if threads:
        options.intra_op_num_threads = int(threads)
    if device == "cpu":
        return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    ort.preload_dlls()
    cuda = {"device_id": "0", "use_tf32": "0" if precision == "strict" else "1",
            "do_copy_in_default_stream": "1"}
    session = ort.InferenceSession(path, options, providers=[("CUDAExecutionProvider", cuda)])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("cuda requested but ONNX Runtime fell back to " + session.get_providers()[0])
    return session

def infer(argv: list[str]) -> int:
    def at(index: int, default: str) -> str:
        return argv[index] if len(argv) > index else default

    reps = int(at(3, "1"))
    batches = [int(b) for b in at(4, "256").split(",") if b]
    hidden, past = int(at(5, "128")), int(at(6, "24"))
    device, precision = at(7, "cuda"), at(8, "fp32")
    if precision == "bf16":
        raise SystemExit("onnxruntime: the LSTM runs fp32 only")

    print(f"baseline_rss_mib={resident_mib():.1f}")
    report_anonymous_baseline()
    x = load_windows(argv[2], past)
    print(f"engine=onnxruntime\nmode=infer\ndevice={device}")
    samples, _, features = x.shape

    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "lstm.onnx")
        parameters = write_model(path, features, hidden)
        session = session_for(path, device, precision)
    print(f"samples={samples} inputs={features} past={past} hidden={hidden} parameters={parameters}", flush=True)

    location = "cpu" if device == "cpu" else "cuda"
    queued = ort.RunOptions()
    queued.add_run_config_entry("disable_synchronize_execution_providers", "1")
    waited = ort.RunOptions()

    for batch in batches:
        processed = (samples // batch) * batch
        window = np.ascontiguousarray(x[:batch])
        # As lstm.py: one window, on the device, run processed // batch times.
        resident = ort.OrtValue.ortvalue_from_numpy(window, location, 0)
        output = ort.OrtValue.ortvalue_from_shape_and_type([batch, 1], np.float32, location, 0)
        binding = session.io_binding()
        binding.bind_ortvalue_input("input", resident)
        binding.bind_ortvalue_output("output", output)
        runs = processed // batch

        def run_pass():
            for i in range(runs):
                session.run_with_iobinding(binding, waited if i == runs - 1 else queued)

        session.run_with_iobinding(binding)
        run_pass()

        print(f"TIMED_START_UNIX={time.time():.3f}", flush=True)
        times = []
        for _ in range(reps):
            mark = time.perf_counter()
            run_pass()
            times.append(time.perf_counter() - mark)
        print(f"TIMED_END_UNIX={time.time():.3f}", flush=True)
        times.sort()
        median = times[len(times) // 2]
        print(f"batch_{batch}_samples_per_sec={int(processed / median)}"
              f" median_pass_s={median:.6g}", flush=True)

    print("RESULT=OK")
    return 0

def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "infer":
        return infer(sys.argv)
    print(f"onnxruntime runs inference only; mode {mode!r} is not available", file=sys.stderr)
    print("RESULT=ERROR")
    return 2

if __name__ == "__main__":
    sys.exit(main())
