#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""The transformer family in PyTorch, defined once, driven four ways.

The counterpart of transformer.cpp. Encoder-decoder, d_model 512, 8
heads, feed-forward 2048, 6 layers -- the "Attention Is All You Need" base
model -- with scaled token embeddings, sinusoidal positions and a final
projection to the vocabulary, which is what transformer.cpp builds.

  transformer.py train    <corpus> <corpus> [epochs] [batch,...] [d_model] [layers] [dev] [prec]
  transformer.py infer    <corpus>          [reps]   [batch,...] [d_model] [layers] [dev] [prec]
  transformer.py capacity <corpus>          [batch]              [d_model] [layers] [dev] [prec]

The corpus loader reproduces TextDataset's independent source and target
vocabularies, padding and shifted decoder inputs on the prepared WMT pairs.

Started by torchrun with several processes, train runs data parallel with
DistributedDataParallel, one process per GPU (tools/torch_data_parallel.py).
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from common import report_anonymous_baseline  # noqa: E402
from torch_data_parallel import DataParallel  # noqa: E402
from translation_corpus import load_corpus  # noqa: E402

SEED = 42
DROPOUT = float(os.environ.get("PT_DROPOUT", "0"))
INFER_CAST = os.environ.get("PT_INFER_CAST", "weights")

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        divisor = torch.exp(torch.arange(0, d_model, 2).float()
                            * (-math.log(10000.0) / d_model))
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x):
        return x + self.encoding[:, : x.size(1)]

class Seq2Seq(nn.Module):
    def __init__(self, corpus, d_model: int, layers: int):
        super().__init__()
        heads = max(1, d_model // 64)
        self.scale = math.sqrt(d_model)
        self.source_embedding = nn.Embedding(corpus.source_vocabulary, d_model)
        self.target_embedding = nn.Embedding(corpus.target_vocabulary, d_model)
        self.positions = PositionalEncoding(d_model, max(corpus.source.shape[1], corpus.decoder.shape[1]))
        # Encoder and decoder built directly rather than through
        # nn.Transformer, which appends a final LayerNorm to each stack.
        # Those two norms are 2 * (512 weight + 512 bias) = 2,048 parameters
        # OpenNN's Transformer does not have, and two extra normalisations per
        # forward pass over every position. norm=None drops them, so the two
        # engines run the same graph rather than merely a similar one.
        encoder_layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model,
                                                   dropout=DROPOUT, batch_first=True, layer_norm_eps=1e-6)
        decoder_layer = nn.TransformerDecoderLayer(d_model, heads, 4 * d_model,
                                                   dropout=DROPOUT, batch_first=True, layer_norm_eps=1e-6)
        self.encoder = nn.TransformerEncoder(encoder_layer, layers, norm=None, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, layers, norm=None)
        self.output = nn.Linear(d_model, corpus.target_vocabulary)

    def forward(self, source, target):
        s = self.positions(self.source_embedding(source) * self.scale)
        t = self.positions(self.target_embedding(target) * self.scale)
        causal = torch.ones((t.size(1), t.size(1)), dtype=torch.bool, device=t.device).triu(1)
        source_padding = source == 0
        memory = self.encoder(s, src_key_padding_mask=source_padding)
        decoded = self.decoder(t, memory, tgt_mask=causal, tgt_is_causal=True,
                               tgt_key_padding_mask=target == 0, memory_key_padding_mask=source_padding)
        return self.output(decoded)

def report_blas() -> None:
    """Which BLAS this engine dispatches to, printed like OpenNN prints it.

    PyTorch's is fixed at build time -- the wheels are MKL-backed -- while
    OpenNN's is chosen at runtime. Recording both is what stops a comparison
    quietly turning into Eigen against MKL.
    """
    settings = torch.__config__.show()
    match = re.search(r"BLAS_INFO=(\w+)", settings)

    print(f"blas={match.group(1) if match else 'unknown'}")


def build(corpus, opts: dict) -> nn.Module:
    torch.manual_seed(SEED)
    return Seq2Seq(corpus, opts["d_model"], opts["layers"]).to(opts["device"])


def resident_mib() -> float:
    """Read process resident memory in MiB from Linux procfs; return zero when unavailable.
    """
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return 0.0

def parse_opts(argv: list[str], first: int) -> dict:
    def at(index: int, default: str) -> str:
        return argv[index] if len(argv) > index else default

    device = at(first + 2, "cuda")
    precision = at(first + 3, "fp32")

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available")

    # The runner pins CPU work to performance cores and sets a matched thread
    # count for both engines; honour it, or this side quietly takes every
    # logical CPU and the comparison becomes a thread-count comparison.
    threads = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))

    allow_tf32 = precision != "strict"
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32

    return {"d_model": int(at(first, "512")), "layers": int(at(first + 1, "6")),
            "device": device, "precision": precision,
            "autocast": precision == "bf16"}

def autocast_ctx(opts: dict):
    if not opts["autocast"]:
        return contextlib.nullcontext()
    return torch.autocast(device_type=opts["device"], dtype=torch.bfloat16)

def compiled(fn, opts: dict, default: str):
    """Use torch.compile on CUDA and eager on CPU. PT_COMPILE_MODE overrides the supplied
    mode; eager disables compilation.
    """
    mode = os.environ.get("PT_COMPILE_MODE", default)
    if mode == "eager" or opts["device"] != "cuda":
        return fn, "eager"
    return torch.compile(fn, mode=None if mode == "default" else mode, dynamic=False), f"compile:{mode}"

def batches_of(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]

def sync(opts: dict) -> None:
    if opts["device"] == "cuda":
        torch.cuda.synchronize()

def place(corpus, opts: dict) -> tuple[list[torch.Tensor], str]:
    """The token arrays where training reads them, and which place that is.

    On the GPU when they take at most a quarter of its free memory; a larger
    corpus stays in pinned host memory as int32 and each batch is copied over,
    as OpenNN's TextDataset feeds its batches.
    """
    arrays = (corpus.source, corpus.decoder, corpus.target)
    if opts["device"] != "cuda" or sum(a.size for a in arrays) * 8 <= torch.cuda.mem_get_info()[0] // 4:
        return [torch.from_numpy(a).long().to(opts["device"]) for a in arrays], opts["device"]
    # Straight into pinned buffers: a contiguous copy first would hold the
    # corpus twice, for each process.
    pinned = [torch.empty(a.shape, dtype=torch.int32, pin_memory=True) for a in arrays]
    for buffer, a in zip(pinned, arrays):
        buffer.copy_(torch.from_numpy(a))
    return pinned, "host"

def on_device(rows: torch.Tensor, opts: dict) -> torch.Tensor:
    if rows.device.type == opts["device"]:
        return rows
    return rows.to(opts["device"], non_blocking=True).long()

def report(batch: int, seconds: list[float], sequences: int, tokens_per_sequence: int) -> None:
    seconds = sorted(seconds)
    median = seconds[len(seconds) // 2]
    print(f"batch_{batch}_samples_per_sec={int(sequences / median)}"
          f" median_epoch_s={median:.6g}")
    print(f"batch_{batch}_tokens_per_sec={int(sequences * tokens_per_sequence / median)}")
    print(f"batch_{batch}_epoch_times={','.join(f'{t:.6g}' for t in seconds)}", flush=True)

def train_like(argv: list[str], mode: str) -> int:
    epochs = int(argv[4]) if len(argv) > 4 else 1
    batches = batches_of(argv[5] if len(argv) > 5 else "32")
    opts = parse_opts(argv, 6)
    parallel = DataParallel(opts["device"])

    print(f"baseline_rss_mib={resident_mib():.1f}")
    report_anonymous_baseline()
    print(f"engine=pytorch\nmode={mode}\ndevice={opts['device']}")
    report_blas()
    corpus = load_corpus(argv[2])
    tokens, corpus_on = place(corpus, opts)
    print(f"corpus_on={corpus_on}")
    sequence = tokens[0].shape[1]
    vocab = corpus.target_vocabulary
    warmup = 1 if mode == "train" else 0

    for batch in batches:
        parallel.share(batch)  # stops a global batch that does not split evenly
        model = build(corpus, opts)
        if batch == batches[0]:
            print(f"parameters={sum(p.numel() for p in model.parameters())}", flush=True)
        trained = parallel.wrap(model)
        loss_fn = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)
        ctx = autocast_ctx(opts)

        def step(s, d, t):
            optimizer.zero_grad(set_to_none=True)
            with ctx:
                logits = trained(s, d)
                loss = loss_fn(logits.reshape(-1, vocab), t.reshape(-1))
            loss.backward()
            optimizer.step()

        step_fn, how = compiled(step, opts, "max-autotune-no-cudagraphs")
        starts = range(0, tokens[0].shape[0] - batch + 1, batch)

        def run_epoch():
            trained.train()
            for start in starts:
                part = parallel.part(start, batch)
                step_fn(*(on_device(rows[part], opts) for rows in tokens))
            sync(opts)

        for _ in range(warmup):
            run_epoch()

        print(f"TIMED_START_UNIX={time.time():.3f}", flush=True)
        times = []
        for _ in range(epochs):
            mark = time.perf_counter()
            run_epoch()
            times.append(time.perf_counter() - mark)
        print(f"TIMED_END_UNIX={time.time():.3f}", flush=True)

        print(f"batch_{batch}_mode={how}")
        report(batch, times, len(list(starts)) * batch, sequence)

    parallel.close()
    print("RESULT=OK")
    return 0

def infer(argv: list[str]) -> int:
    reps = int(argv[3]) if len(argv) > 3 else 1
    batches = batches_of(argv[4] if len(argv) > 4 else "32")
    opts = parse_opts(argv, 5)

    print(f"baseline_rss_mib={resident_mib():.1f}")
    report_anonymous_baseline()
    print(f"engine=pytorch\nmode=infer\ndevice={opts['device']}")
    report_blas()
    corpus = load_corpus(argv[2])
    source, target = (torch.from_numpy(a).long().to(opts["device"]) for a in (corpus.source, corpus.decoder))
    sequence = source.shape[1]

    for batch in batches:
        model = build(corpus, opts).eval()
        weights_bf16 = opts["autocast"] and INFER_CAST == "weights"
        if weights_bf16:
            model = model.to(torch.bfloat16)
            opts = dict(opts, autocast=False)
        if batch == batches[0]:
            print(f"parameters={sum(p.numel() for p in model.parameters())}", flush=True)
        forward, _ = compiled(model, opts, "max-autotune-no-cudagraphs")
        processed = (source.shape[0] // batch) * batch

        s, t = source[:batch], target[:batch]

        def run_pass():
            with torch.no_grad(), autocast_ctx(opts):
                for _ in range(processed // batch):
                    forward(s, t)
            sync(opts)

        run_pass()

        print(f"TIMED_START_UNIX={time.time():.3f}", flush=True)
        times = []
        for _ in range(reps):
            mark = time.perf_counter()
            run_pass()
            times.append(time.perf_counter() - mark)
        print(f"TIMED_END_UNIX={time.time():.3f}", flush=True)

        report(batch, times, processed, sequence)

    print("RESULT=OK")
    return 0

def capacity(argv: list[str]) -> int:
    batch = int(argv[3]) if len(argv) > 3 else 32
    opts = parse_opts(argv, 4)

    print(f"baseline_rss_mib={resident_mib():.1f}")
    report_anonymous_baseline()
    print(f"engine=pytorch\nmode=capacity\ndevice={opts['device']}\nbatch={batch}")
    report_blas()

    try:
        corpus = load_corpus(argv[2])
        s, t, labels = (torch.from_numpy(a[:batch]).long().to(opts["device"])
                        for a in (corpus.source, corpus.decoder, corpus.target))
        vocab = corpus.target_vocabulary
        model = build(corpus, opts)
        print(f"parameters={sum(p.numel() for p in model.parameters())}", flush=True)
        loss_fn = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)

        with autocast_ctx(opts):
            loss = loss_fn(model(s, t).reshape(-1, vocab), labels.reshape(-1))
        loss.backward()
        optimizer.step()
        sync(opts)
    except torch.cuda.OutOfMemoryError as error:
        print(f"fits=0\nreason={error}\nRESULT=OOM", flush=True)
        return 1
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        print(f"fits=0\nreason={error}\nRESULT=OOM", flush=True)
        return 1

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

    print(__doc__, file=sys.stderr)
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
