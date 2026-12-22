#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""The LSTM family in JAX, the counterpart of lstm.cpp, lstm.py and lstm_tf.py.

LSTM forecasting on UCI Beijing PM2.5, predicting the next hourly reading
from a window of past ones.

  lstm_jax.py train    <csv> <csv> [epochs] [batch,...] [hidden] [past] [dev] [prec]
  lstm_jax.py infer    <csv>       [reps]   [batch,...] [hidden] [past] [dev] [prec]
  lstm_jax.py capacity <csv>       [batch]              [hidden] [past] [dev] [prec]

Flax's documented recurrent layer, `nn.RNN` over `nn.OptimizedLSTMCell`, which
XLA compiles as a loop over the window. The cell has one bias per gate, like
OpenNN's and Keras's LSTM, so the parameter count matches.
"""

from __future__ import annotations

import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import jax_engine as engine  # noqa: E402


def load_series(path: str, past: int, *,
                standardize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Windows of `past` hourly rows, predicting the next target -- lstm.py's loader."""
    engine.report_opened(path)

    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))

    values = np.asarray(rows[1:], dtype=np.float32)
    features, target = values, values[:, -1:]

    if standardize:
        mean, std = features.mean(axis=0), features.std(axis=0)
        features = (features - mean) / np.where(std > 1.0e-12, std, 1.0)

    count = len(values) - past
    windows = np.lib.stride_tricks.sliding_window_view(features, past, axis=0)
    windows = np.ascontiguousarray(windows[:count].transpose(0, 2, 1))

    return windows, np.ascontiguousarray(target[past:past + count])


def build(past: int, features: int, opts: dict, compute, param):
    """The LSTM family and its parameters. Nothing else here constructs the network."""
    import flax.linen as nn

    jnp = engine.jnp

    class Forecaster(nn.Module):
        @nn.compact
        def __call__(self, x):
            cell = nn.OptimizedLSTMCell(opts["hidden"], dtype=compute, param_dtype=param)
            _, last = nn.RNN(cell, return_carry=True)(x)[0]
            return nn.Dense(1, dtype=compute, param_dtype=param)(last)

    model = Forecaster()
    params = model.init(engine.key(), jnp.zeros((1, past, features), compute))
    return model, params


def parse_opts(argv: list[str], first: int) -> dict:
    def at(index: int, default: str) -> str:
        return argv[index] if len(argv) > index else default

    device = at(first + 2, "cuda")
    precision = at(first + 3, "fp32")
    engine.start(device, precision)

    return {"hidden": int(at(first, "128")), "past": int(at(first + 1, "24")),
            "device": device, "precision": precision}


def header(mode: str, opts: dict) -> None:
    engine.report_baselines()
    print(f"engine=jax\nmode={mode}\ndevice={opts['device']}")
    engine.report_blas()


def describe(samples: int, features: int, params, opts: dict) -> None:
    print(f"samples={samples} inputs={features} past={opts['past']} "
          f"hidden={opts['hidden']} "
          f"parameters={engine.parameters(params)}", flush=True)


def training_step(model):
    import optax

    jax, jnp = engine.jax, engine.jnp
    # torch.optim.Adam's defaults, as the PyTorch driver uses them.
    optimizer = optax.adam(learning_rate=1.0e-3, eps=1.0e-8)

    def loss_fn(params, inputs, targets):
        predictions = model.apply(params, inputs).astype(jnp.float32)
        return jnp.mean((predictions - targets) ** 2)

    @partial(jax.jit, donate_argnums=(0, 1))
    def step(params, state, inputs, targets):
        gradients = jax.grad(loss_fn)(params, inputs, targets)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), state

    return optimizer, step


def train_like(argv: list[str], mode: str) -> int:
    epochs = int(argv[4]) if len(argv) > 4 else 1
    batches = engine.batches_of(argv[5] if len(argv) > 5 else "256")
    opts = parse_opts(argv, 6)
    compute, param, policy = engine.dtypes(opts["precision"], "train")

    header(mode, opts)
    print(f"dtype_policy={policy}")
    windows, targets = load_series(argv[2], opts["past"])
    warmup = 2 if mode == "train" else 0

    for batch in batches:
        model, params = build(opts["past"], windows.shape[2], opts, compute, param)
        if batch == batches[0]:
            describe(windows.shape[0], windows.shape[2], params, opts)
        optimizer, step = training_step(model)
        state = optimizer.init(params)

        x, y = engine.pieces(windows, batch), engine.pieces(targets, batch)
        whole = len(x) * batch

        def run_epoch():
            nonlocal params, state
            for inputs, outputs in zip(x, y):
                params, state = step(params, state, inputs, outputs)
            engine.sync(params)

        times = engine.timed(warmup, epochs, run_epoch, f"batch_{batch}_epoch_order")
        median = engine.median(times)
        print(f"batch_{batch}_samples_per_sec={int(whole / median)}"
              f" median_epoch_s={median:.6g}")
        print(f"batch_{batch}_epoch_times={','.join(f'{t:.6g}' for t in sorted(times))}")
        print(f"batch_{batch}_mode=jit", flush=True)

    print("RESULT=OK")
    return 0


def infer(argv: list[str]) -> int:
    reps = int(argv[3]) if len(argv) > 3 else 1
    batches = engine.batches_of(argv[4] if len(argv) > 4 else "256")
    opts = parse_opts(argv, 5)
    compute, param, policy = engine.dtypes(opts["precision"], "infer")
    jax = engine.jax

    header("infer", opts)
    print(f"dtype_policy={policy}")
    windows, _ = load_series(argv[2], opts["past"], standardize=False)

    for batch in batches:
        model, params = build(opts["past"], windows.shape[2], opts, compute, param)
        if batch == batches[0]:
            describe(windows.shape[0], windows.shape[2], params, opts)
        forward = jax.jit(model.apply)
        processed = (windows.shape[0] // batch) * batch
        # The first batch, read again and again -- what both other drivers do.
        window = jax.device_put(windows[:batch].astype(compute))

        def run_pass():
            output = None
            for _ in range(processed // batch):
                output = forward(params, window)
            engine.sync(output)

        engine.sync(forward(params, window))
        times = engine.timed(1, reps, run_pass, f"batch_{batch}_pass_times")
        median = engine.median(times)
        print(f"batch_{batch}_samples_per_sec={int(processed / median)}"
              f" median_pass_s={median:.6g}", flush=True)
        print(f"batch_{batch}_mode=jit", flush=True)

    print("RESULT=OK")
    return 0


def capacity(argv: list[str]) -> int:
    batch = int(argv[3]) if len(argv) > 3 else 256
    opts = parse_opts(argv, 4)
    compute, param, _ = engine.dtypes(opts["precision"], "train")

    header("capacity", opts)
    print(f"batch={batch}")

    try:
        windows, targets = load_series(argv[2], opts["past"])
        model, params = build(opts["past"], windows.shape[2], opts, compute, param)
        describe(windows.shape[0], windows.shape[2], params, opts)
        optimizer, step = training_step(model)
        state = optimizer.init(params)
        params, state = step(params, state, engine.jax.device_put(windows[:batch]),
                             engine.jax.device_put(targets[:batch]))
        engine.sync(params)
    except Exception as error:      # noqa: BLE001 -- only allocation failures are OOM
        if not engine.is_oom(error):
            raise
        return engine.oom_exit(error)

    print("fits=1\nRESULT=OK", flush=True)
    return 0


def main() -> int:
    argv = sys.argv
    mode = argv[1] if len(argv) > 1 else ""

    if mode in ("train", "quality") and len(argv) > 3:
        return train_like(argv, mode)
    if mode == "infer" and len(argv) > 2:
        return infer(argv)
    if mode == "capacity" and len(argv) > 2:
        return capacity(argv)

    return engine.usage(__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
