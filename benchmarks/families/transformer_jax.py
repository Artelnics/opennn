#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""The transformer family in JAX, the counterpart of transformer.cpp,
transformer.py and transformer_tf.py.

Encoder-decoder, d_model 512, 8 heads, feed-forward 2048, 6 layers -- the
"Attention Is All You Need" base model -- with scaled token embeddings,
sinusoidal positions and a final projection to the vocabulary.

  transformer_jax.py train    <corpus> <corpus> [epochs] [batch,...] [d_model] [layers] [dev] [prec]
  transformer_jax.py infer    <corpus>          [reps]   [batch,...] [d_model] [layers] [dev] [prec]
  transformer_jax.py capacity <corpus>          [batch]              [d_model] [layers] [dev] [prec]

Flax's `MultiHeadDotProductAttention`, `LayerNorm` and `Dense`, in the post-norm
arrangement the other drivers use, with no final stack norm and no dropout.
Attention runs through `jax.nn.dot_product_attention`, which picks cuDNN's
fused attention on the GPU where it applies and XLA's otherwise; padding is
given to it as sequence lengths (the corpus pads at the end) and the decoder's
self-attention is causal.
"""

from __future__ import annotations

import math
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import jax_engine as engine  # noqa: E402
from translation_corpus import load_corpus  # noqa: E402

LAYER_NORM_EPSILON = 1.0e-6
# None lets JAX choose; "xla" or "cudnn" force one implementation.
ATTENTION = os.environ.get("JAX_ATTENTION") or None


def positional_table(length: int, d_model: int) -> np.ndarray:
    """transformer.py's PositionalEncoding, as a constant."""
    position = np.arange(length, dtype=np.float32)[:, None]
    divisor = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-math.log(10000.0) / d_model))
    table = np.zeros((length, d_model), dtype=np.float32)
    table[:, 0::2] = np.sin(position * divisor)
    table[:, 1::2] = np.cos(position * divisor)
    return table[None]


def build(corpus, opts: dict, compute, param):
    """The transformer family and its parameters. Nothing else here constructs the network."""
    import flax.linen as nn

    jax, jnp = engine.jax, engine.jnp
    d_model, layers = opts["d_model"], opts["layers"]
    heads = max(1, d_model // 64)
    width = 4 * d_model
    common = {"dtype": compute, "param_dtype": param}

    def lengths(tokens):
        return jnp.sum(tokens != 0, axis=-1).astype(jnp.int32)

    def attention(query_lengths, key_lengths, causal):
        def attend(query, key, value, **_):
            return jax.nn.dot_product_attention(
                query, key, value, is_causal=causal, implementation=ATTENTION,
                query_seq_lengths=query_lengths, key_value_seq_lengths=key_lengths)
        return attend

    def mha(query_lengths, key_lengths, causal=False):
        return nn.MultiHeadDotProductAttention(
            num_heads=heads, qkv_features=d_model, out_features=d_model,
            attention_fn=attention(query_lengths, key_lengths, causal), **common)

    def norm():
        return nn.LayerNorm(epsilon=LAYER_NORM_EPSILON, **common)

    def feed_forward(x):
        return nn.Dense(d_model, **common)(nn.relu(nn.Dense(width, **common)(x)))

    class Embedding(nn.Module):
        vocabulary: int
        sequence: int

        @nn.compact
        def __call__(self, tokens):
            x = nn.Embed(self.vocabulary, d_model, **common)(tokens) * math.sqrt(d_model)
            table = positional_table(self.sequence + 1, d_model)[:, :tokens.shape[1]]
            return x + jnp.asarray(table, x.dtype)

    class Transformer(nn.Module):
        @nn.compact
        def __call__(self, source, target):
            source_lengths, target_lengths = lengths(source), lengths(target)

            memory = Embedding(corpus.source_vocabulary, corpus.source.shape[1])(source)
            for _ in range(layers):
                attended = mha(source_lengths, source_lengths)(memory, memory)
                memory = norm()(memory + attended)
                memory = norm()(memory + feed_forward(memory))

            x = Embedding(corpus.target_vocabulary, corpus.decoder.shape[1])(target)
            for _ in range(layers):
                attended = mha(target_lengths, target_lengths, causal=True)(x, x)
                x = norm()(x + attended)
                attended = mha(target_lengths, source_lengths)(x, memory)
                x = norm()(x + attended)
                x = norm()(x + feed_forward(x))

            return nn.Dense(corpus.target_vocabulary, **common)(x)

    model = Transformer()
    params = model.init(engine.key(), jnp.ones((1, corpus.source.shape[1]), jnp.int32),
                        jnp.ones((1, corpus.decoder.shape[1]), jnp.int32))
    return model, params


def parse_opts(argv: list[str], first: int) -> dict:
    def at(index: int, default: str) -> str:
        return argv[index] if len(argv) > index else default

    device = at(first + 2, "cuda")
    precision = at(first + 3, "fp32")
    engine.start(device, precision)

    return {"d_model": int(at(first, "512")), "layers": int(at(first + 1, "6")),
            "device": device, "precision": precision}


def header(mode: str, opts: dict) -> None:
    engine.report_baselines()
    print(f"engine=jax\nmode={mode}\ndevice={opts['device']}")
    engine.report_blas()
    print(f"dropout=0.0 attention={ATTENTION or 'auto'}")


def report(batch: int, seconds: list[float], sequences: int, tokens_per_sequence: int) -> None:
    median = engine.median(seconds)
    print(f"batch_{batch}_samples_per_sec={int(sequences / median)}"
          f" median_epoch_s={median:.6g}")
    print(f"batch_{batch}_tokens_per_sec={int(sequences * tokens_per_sequence / median)}")
    print(f"batch_{batch}_epoch_times={','.join(f'{t:.6g}' for t in sorted(seconds))}", flush=True)


def training_step(model):
    import optax

    jax, jnp = engine.jax, engine.jnp
    # transformer.py's optimiser: Adam, lr 1e-4, torch's default epsilon.
    optimizer = optax.adam(learning_rate=1.0e-4, eps=1.0e-8)

    def loss_fn(params, source, decoder, target):
        logits = model.apply(params, source, decoder).astype(jnp.float32)
        losses = optax.softmax_cross_entropy_with_integer_labels(logits, target)
        valid = (target != 0).astype(jnp.float32)
        return jnp.sum(losses * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    @partial(jax.jit, donate_argnums=(0, 1))
    def step(params, state, source, decoder, target):
        gradients = jax.grad(loss_fn)(params, source, decoder, target)
        updates, state = optimizer.update(gradients, state, params)
        return optax.apply_updates(params, updates), state

    return optimizer, step


def train_like(argv: list[str], mode: str) -> int:
    epochs = int(argv[4]) if len(argv) > 4 else 1
    batches = engine.batches_of(argv[5] if len(argv) > 5 else "32")
    opts = parse_opts(argv, 6)
    compute, param, policy = engine.dtypes(opts["precision"], "train")
    jax = engine.jax

    header(mode, opts)
    print(f"dtype_policy={policy}")
    corpus = load_corpus(argv[2])
    sequence = corpus.source.shape[1]
    warmup = 1 if mode == "train" else 0

    for batch in batches:
        model, params = build(corpus, opts, compute, param)
        if batch == batches[0]:
            print(f"parameters={engine.parameters(params)}", flush=True)
        optimizer, step = training_step(model)
        state = optimizer.init(params)

        rows = list(zip(*(engine.pieces(a, batch)
                          for a in (corpus.source, corpus.decoder, corpus.target))))
        whole = len(rows) * batch

        def run_epoch():
            nonlocal params, state
            for source, decoder, target in rows:
                params, state = step(params, state, source, decoder, target)
            engine.sync(params)

        times = engine.timed(warmup, epochs, run_epoch, f"batch_{batch}_epoch_order")
        print(f"batch_{batch}_mode=jit")
        report(batch, times, whole, sequence)

    print("RESULT=OK")
    return 0


def infer(argv: list[str]) -> int:
    reps = int(argv[3]) if len(argv) > 3 else 1
    batches = engine.batches_of(argv[4] if len(argv) > 4 else "32")
    opts = parse_opts(argv, 5)
    compute, param, policy = engine.dtypes(opts["precision"], "infer")
    jax = engine.jax

    header("infer", opts)
    print(f"dtype_policy={policy}")
    corpus = load_corpus(argv[2])
    sequence = corpus.source.shape[1]

    for batch in batches:
        model, params = build(corpus, opts, compute, param)
        if batch == batches[0]:
            print(f"parameters={engine.parameters(params)}", flush=True)
        forward = jax.jit(model.apply)
        processed = (corpus.source.shape[0] // batch) * batch
        # The first batch, read again and again -- what the other drivers do.
        s, t = jax.device_put(corpus.source[:batch]), jax.device_put(corpus.decoder[:batch])

        def run_pass():
            output = None
            for _ in range(processed // batch):
                output = forward(params, s, t)
            engine.sync(output)

        times = engine.timed(1, reps, run_pass, f"batch_{batch}_pass_times")
        print(f"batch_{batch}_mode=jit")
        report(batch, times, processed, sequence)

    print("RESULT=OK")
    return 0


def capacity(argv: list[str]) -> int:
    batch = int(argv[3]) if len(argv) > 3 else 32
    opts = parse_opts(argv, 4)
    compute, param, _ = engine.dtypes(opts["precision"], "train")
    jax = engine.jax

    header("capacity", opts)
    print(f"batch={batch}")

    try:
        corpus = load_corpus(argv[2])
        model, params = build(corpus, opts, compute, param)
        print(f"parameters={engine.parameters(params)}", flush=True)
        optimizer, step = training_step(model)
        state = optimizer.init(params)
        rows = (jax.device_put(a[:batch]) for a in (corpus.source, corpus.decoder, corpus.target))
        params, state = step(params, state, *rows)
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
