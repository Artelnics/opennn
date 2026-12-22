#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""JAX dense benchmark matching dense.cpp and dense.py. Modes: train, infer,
capacity and quality, with the same positional arguments and `key=value` output.

  dense_jax.py train    <train_csv> <test_csv> [epochs] [batch,...] [hidden] [layers] [act] [dev] [prec]
  dense_jax.py infer    <test_csv>             [reps]   [batch,...] [hidden] [layers] [act] [dev] [prec]
  dense_jax.py capacity <train_csv>            [batch]              [hidden] [layers] [act] [dev] [prec]

Flax and Optax as their documentation writes them (see tools/jax_engine.py):
a `jax.jit` training step and forward pass. The work matches the other
engines: the same network, Adam with the PyTorch driver's hyperparameters,
data in file order, whole batches only, the same warm-up.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import jax_engine as engine  # noqa: E402
from common import binary_metrics  # noqa: E402


def load_csv(path: str, role: str = "input") -> tuple[np.ndarray, np.ndarray]:
    """Parse float32 inputs and targets from the same CSV supplied to OpenNN."""
    import pandas as pd

    engine.report_opened(path, role)
    frame = pd.read_csv(path, header=None, dtype=np.float32)

    data = np.ascontiguousarray(frame.to_numpy(dtype=np.float32))
    return data[:, :-1], data[:, -1:]


def build(features: int, opts: dict, compute, param):
    """The dense family and its parameters. Nothing else here constructs the network."""
    import flax.linen as nn

    jnp = engine.jnp
    activation = nn.relu if opts["activation"] == "relu" else jnp.tanh

    class DenseNetwork(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(opts["layers"]):
                x = activation(nn.Dense(opts["hidden"], dtype=compute, param_dtype=param)(x))
            return nn.Dense(1, dtype=compute, param_dtype=param)(x)

    model = DenseNetwork()
    params = model.init(engine.key(), jnp.zeros((1, features), compute))
    return model, params


def parse_opts(argv: list[str], first: int) -> dict:
    """Trailing options, positional and shared by every mode -- the same five
    in the same order as dense.cpp."""
    def at(index: int, default: str) -> str:
        return argv[index] if len(argv) > index else default

    device = at(first + 3, "cuda")
    precision = at(first + 4, "fp32")
    engine.start(device, precision)

    return {
        "hidden": int(at(first, "1024")),
        "layers": int(at(first + 1, "2")),
        "activation": at(first + 2, "relu").lower(),
        "device": device,
        "precision": precision,
    }


def header(mode: str, opts: dict) -> None:
    engine.report_baselines()
    print(f"engine=jax\nmode={mode}\ndevice={opts['device']}")
    engine.report_blas()


def training_step(model):
    """One Adam step on one batch already on the device."""
    import optax

    jax, jnp = engine.jax, engine.jnp
    # torch.optim.Adam's defaults, which the PyTorch driver uses.
    optimizer = optax.adam(learning_rate=1.0e-3, eps=1.0e-8)

    def loss_fn(params, inputs, targets):
        logits = model.apply(params, inputs).astype(jnp.float32)
        return optax.sigmoid_binary_cross_entropy(logits, targets).mean()

    @partial(jax.jit, donate_argnums=(0, 1))
    def step(params, state, inputs, targets):
        gradients = jax.grad(loss_fn)(params, inputs, targets)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), state

    return optimizer, step


def train_like(argv: list[str], mode: str) -> int:
    """train and quality: the same loop, differing only in warmup."""
    epochs = int(argv[4]) if len(argv) > 4 else 1
    batches = engine.batches_of(argv[5] if len(argv) > 5 else "1024")
    opts = parse_opts(argv, 6)
    compute, param, policy = engine.dtypes(opts["precision"], "train")

    header(mode, opts)
    x_np, y_np = load_csv(argv[2], "train")
    xt_np, yt_np = load_csv(argv[3], "test")
    print(f"dtype_policy={policy}")
    warmup = 2 if mode == "train" else 0

    for batch in batches:
        model, params = build(x_np.shape[1], opts, compute, param)
        if batch == batches[0]:
            print(f"parameters={engine.parameters(params)}", flush=True)
        optimizer, step = training_step(model)
        state = optimizer.init(params)

        # Whole batches only, the rule dense.cpp and dense.py apply.
        x, y = engine.pieces(x_np, batch), engine.pieces(y_np, batch)
        whole = len(x) * batch
        print(f"samples={whole}")

        def run_epoch():
            nonlocal params, state
            for inputs, targets in zip(x, y):
                params, state = step(params, state, inputs, targets)
            engine.sync(params)

        times = engine.timed(warmup, epochs, run_epoch, f"batch_{batch}_epoch_order")
        median = engine.median(times)
        del x, y
        metrics = evaluate(model, params, xt_np, yt_np, batch)

        print(f"batch_{batch}_samples_per_sec={int(whole / median)}"
              f" median_epoch_s={median:.6g}")
        print(f"batch_{batch}_epoch_times={','.join(f'{t:.6g}' for t in sorted(times))}")
        print(f"batch_{batch}_mode=jit")
        print(f"batch_{batch}_test_accuracy={metrics['test_accuracy']:.6g}"
              f" test_roc_auc={metrics['test_roc_auc']:.6g}", flush=True)

    print("RESULT=OK")
    return 0


def evaluate(model, params, xt_np: np.ndarray, yt_np: np.ndarray, batch: int) -> dict:
    processed = (xt_np.shape[0] // batch) * batch
    forward = engine.jax.jit(model.apply)
    logits = [forward(params, piece) for piece in engine.pieces(xt_np, batch)]
    logits = np.concatenate([np.asarray(chunk, dtype=np.float32) for chunk in logits])
    return binary_metrics(yt_np[:processed], 1.0 / (1.0 + np.exp(-logits)))


def infer(argv: list[str]) -> int:
    reps = int(argv[3]) if len(argv) > 3 else 1
    batches = engine.batches_of(argv[4] if len(argv) > 4 else "1024")
    opts = parse_opts(argv, 5)
    compute, param, policy = engine.dtypes(opts["precision"], "infer")

    header("infer", opts)
    x_np, _ = load_csv(argv[2], "test")
    print(f"dtype_policy={policy}")

    # One copy of the split on the device, in the precision the model reads.
    samples = x_np.shape[0]

    for batch in batches:
        model, params = build(x_np.shape[1], opts, compute, param)
        if batch == batches[0]:
            print(f"parameters={engine.parameters(params)}", flush=True)
        forward = engine.jax.jit(model.apply)
        x = engine.pieces(x_np.astype(compute), batch)
        processed = len(x) * batch
        print(f"samples={processed}")

        def run_pass():
            output = None
            for piece in x:
                output = forward(params, piece)
            engine.sync(output)

        times = engine.timed(2, reps, run_pass, f"batch_{batch}_pass_times")
        median = engine.median(times)
        print(f"batch_{batch}_samples_per_sec={int(processed / median)}"
              f" median_pass_s={median:.6g}", flush=True)
        print(f"batch_{batch}_mode=jit", flush=True)

    print("RESULT=OK")
    return 0


def capacity(argv: list[str]) -> int:
    """One attempt, then exit -- the contract the other drivers honour."""
    batch = int(argv[3]) if len(argv) > 3 else 1024
    opts = parse_opts(argv, 4)
    compute, param, _ = engine.dtypes(opts["precision"], "train")

    header("capacity", opts)
    x_np, y_np = load_csv(argv[2])
    print(f"batch={batch}")

    try:
        model, params = build(x_np.shape[1], opts, compute, param)
        optimizer, step = training_step(model)
        state = optimizer.init(params)
        params, state = step(params, state, engine.jax.device_put(x_np[:batch]),
                             engine.jax.device_put(y_np[:batch]))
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
