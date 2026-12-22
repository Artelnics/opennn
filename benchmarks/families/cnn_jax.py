#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""The CNN family in JAX, the counterpart of cnn.cpp and cnn.py.

ResNet-50 v1.5 -- bottleneck blocks [3,4,6,3] over widths [64,128,256,512],
the stride in the 3x3 convolution -- with batch normalization and a 1000-way
head, written as the Flax ImageNet example writes it.

  cnn_jax.py train    <train_dir> <test_dir> [epochs] [batch,...] [size] [dev] [prec]
  cnn_jax.py infer    <test_dir>             [reps]   [batch,...] [size] [dev] [prec]
  cnn_jax.py capacity <train_dir>            [batch]              [size] [dev] [prec]

Images come from OpenNN's pre-decoded cache, `<dir>/.cache/images.bin` (uint8
HWC per image in sorted-folder/sorted-file order), read per batch as OpenNN
reads it -- the counterpart of cnn.py's PT_INPUT=cache. OpenNN must have opened
the folder at this size once; run.py runs it first. Labels are the sorted
class folders, as both other engines number them.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import jax_engine as engine  # noqa: E402

CLASSES = 1000
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class CachedImages:
    """OpenNN's image cache and the labels of its samples, read a batch at a time."""

    def __init__(self, path: str, size: int):
        root = Path(path)
        folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        labels = []
        for index, folder in enumerate(folders):
            count = sum(1 for f in folder.iterdir()
                        if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
            labels += [index] * count
        self.labels = np.asarray(labels, dtype=np.int32)
        self.shape = (size, size, 3)
        cache = root / ".cache" / "images.bin"
        expected = len(self.labels) * size * size * 3
        if not cache.exists() or cache.stat().st_size < expected:
            raise SystemExit(f"{cache}: missing or short; run OpenNN on {root} at {size} first")
        engine.report_opened(str(root))
        self.images = np.memmap(cache, dtype=np.uint8, mode="r",
                                shape=(len(self.labels), *self.shape))

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, index: int, batch: int):
        rows = slice(index * batch, (index + 1) * batch)
        return np.array(self.images[rows]), self.labels[rows]


def build(size: int, compute, param):
    """The CNN family and its parameters. Nothing else here constructs the network."""
    import flax.linen as nn

    jnp = engine.jnp

    class Bottleneck(nn.Module):
        filters: int
        strides: int

        @nn.compact
        def __call__(self, x, train: bool):
            conv = partial(nn.Conv, use_bias=False, dtype=compute, param_dtype=param)
            norm = partial(nn.BatchNorm, use_running_average=not train, momentum=0.9,
                           epsilon=1.0e-5, dtype=compute, param_dtype=param)
            y = nn.relu(norm()(conv(self.filters, (1, 1))(x)))
            y = conv(self.filters, (3, 3), (self.strides, self.strides),
                     padding=((1, 1), (1, 1)))(y)
            y = nn.relu(norm()(y))
            y = norm(scale_init=nn.initializers.zeros_init())(conv(4 * self.filters, (1, 1))(y))
            if x.shape != y.shape:
                x = norm()(conv(4 * self.filters, (1, 1), (self.strides, self.strides))(x))
            return nn.relu(x + y)

    class ResNet50(nn.Module):
        @nn.compact
        def __call__(self, images, train: bool):
            x = images.astype(compute) / 255.0
            x = nn.Conv(64, (7, 7), (2, 2), padding=((3, 3), (3, 3)), use_bias=False,
                        dtype=compute, param_dtype=param)(x)
            x = nn.relu(nn.BatchNorm(use_running_average=not train, momentum=0.9,
                                     epsilon=1.0e-5, dtype=compute, param_dtype=param)(x))
            x = nn.max_pool(x, (3, 3), (2, 2), padding=((1, 1), (1, 1)))
            for stage, blocks in enumerate((3, 4, 6, 3)):
                for block in range(blocks):
                    x = Bottleneck(64 * 2 ** stage, 2 if stage > 0 and block == 0 else 1)(x, train)
            x = jnp.mean(x, axis=(1, 2))
            return nn.Dense(CLASSES, dtype=compute, param_dtype=param)(x)

    model = ResNet50()
    variables = model.init(engine.key(), jnp.zeros((1, size, size, 3), jnp.uint8), train=False)
    return model, variables["params"], variables["batch_stats"]


def parse_opts(argv: list[str], first: int) -> dict:
    def at(index: int, default: str) -> str:
        return argv[index] if len(argv) > index else default

    device = at(first + 1, "cuda")
    precision = at(first + 2, "fp32")
    engine.start(device, precision)
    return {"size": int(at(first, "224")), "device": device, "precision": precision}


def header(mode: str, opts: dict) -> None:
    engine.report_baselines()
    print(f"engine=jax\nmode={mode}\ndevice={opts['device']}")
    engine.report_blas()


def training_step(model):
    """One Adam step on one batch already on the device, batch statistics updated."""
    import optax

    jax, jnp = engine.jax, engine.jnp
    optimizer = optax.adam(learning_rate=1.0e-3, eps=1.0e-8)

    def loss_fn(params, batch_stats, images, labels):
        logits, updates = model.apply({"params": params, "batch_stats": batch_stats},
                                      images, train=True, mutable=["batch_stats"])
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits.astype(jnp.float32), labels).mean()
        return loss, updates["batch_stats"]

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def step(params, batch_stats, state, images, labels):
        (_, batch_stats), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
            params, batch_stats, images, labels)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), batch_stats, state

    return optimizer, step


def train(argv: list[str]) -> int:
    epochs = int(argv[4]) if len(argv) > 4 else 1
    batches = engine.batches_of(argv[5] if len(argv) > 5 else "128")
    opts = parse_opts(argv, 6)
    compute, param, policy = engine.dtypes(opts["precision"], "train")
    jax = engine.jax

    header("train", opts)
    images = CachedImages(argv[2], opts["size"])
    print(f"dtype_policy={policy}")

    for batch in batches:
        steps = len(images) // batch
        print(f"samples={steps * batch}")
        model, params, batch_stats = build(opts["size"], compute, param)
        if batch == batches[0]:
            print(f"parameters={engine.parameters(params)}", flush=True)
        optimizer, step = training_step(model)
        state = optimizer.init(params)

        # Read per batch, as OpenNN reads its cache: the read of the next
        # batch overlaps the step in flight, since dispatch is asynchronous.
        def run_epoch():
            nonlocal params, batch_stats, state
            for index in range(steps):
                pixels, labels = images.batch(index, batch)
                params, batch_stats, state = step(params, batch_stats, state,
                                                  jax.device_put(pixels), jax.device_put(labels))
            engine.sync(params)

        times = engine.timed(2, epochs, run_epoch, f"batch_{batch}_epoch_order")
        median = engine.median(times)
        print(f"batch_{batch}_samples_per_sec={int(steps * batch / median)}"
              f" median_epoch_s={median:.6g}")
        print(f"batch_{batch}_epoch_times={','.join(f'{t:.6g}' for t in sorted(times))}")
        print(f"batch_{batch}_mode=jit", flush=True)

    print("RESULT=OK")
    return 0


def infer(argv: list[str]) -> int:
    reps = int(argv[3]) if len(argv) > 3 else 1
    batches = engine.batches_of(argv[4] if len(argv) > 4 else "128")
    opts = parse_opts(argv, 5)
    compute, param, policy = engine.dtypes(opts["precision"], "infer")
    jax = engine.jax

    header("infer", opts)
    images = CachedImages(argv[2], opts["size"])
    print(f"dtype_policy={policy}")
    model, params, batch_stats = build(opts["size"], compute, param)
    print(f"parameters={engine.parameters(params)}", flush=True)
    variables = {"params": params, "batch_stats": batch_stats}
    forward = jax.jit(partial(model.apply, train=False))

    for batch in batches:
        processed = (len(images) // batch) * batch
        print(f"samples={processed}", flush=True)
        # One batch, read once and replayed, as cnn.cpp and cnn.py time it.
        pixels = jax.device_put(images.batch(0, batch)[0])

        def run_pass():
            output = None
            for _ in range(processed // batch):
                output = forward(variables, pixels)
            engine.sync(output)

        times = engine.timed(1, reps, run_pass, f"batch_{batch}_pass_times")
        median = engine.median(times)
        print(f"batch_{batch}_samples_per_sec={int(processed / median)}"
              f" median_pass_s={median:.6g}", flush=True)
        print(f"batch_{batch}_mode=jit", flush=True)

    print("RESULT=OK")
    return 0


def capacity(argv: list[str]) -> int:
    """One attempt, then exit -- the contract the other drivers honour."""
    batch = int(argv[3]) if len(argv) > 3 else 128
    opts = parse_opts(argv, 4)
    compute, param, _ = engine.dtypes(opts["precision"], "train")

    header("capacity", opts)
    images = CachedImages(argv[2], opts["size"])
    print(f"batch={batch}")

    try:
        model, params, batch_stats = build(opts["size"], compute, param)
        optimizer, step = training_step(model)
        state = optimizer.init(params)
        pixels, labels = images.batch(0, batch)
        params, batch_stats, state = step(params, batch_stats, state,
                                          engine.jax.device_put(pixels),
                                          engine.jax.device_put(labels))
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

    if mode == "train" and len(argv) > 3:
        return train(argv)
    if mode == "infer" and len(argv) > 2:
        return infer(argv)
    if mode == "capacity" and len(argv) > 2:
        return capacity(argv)

    return engine.usage(__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
