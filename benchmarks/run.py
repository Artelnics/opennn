#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Run benchmark families with shared provenance, memory and energy monitoring. Use --batch
N, a comma-separated sweep, or N:OOM. See PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from common import (  # noqa: E402
    BENCHMARKS,
    clocks_locked,
    combine_gpu_summaries,
    tree_anonymous_rss_mib,
    core_layout,
    cpu_state,
    physical_cores,
    Monitor,
    agrees,
    file_info,
    find_binary,
    framework_versions,
    git_metadata,
    gpu_state,
    HOST_BASELINE_FIELD,
    HOST_MEMORY_METRIC,
    result_destination,
    cpu_busy_fraction,
    ForeignActivity,
    BUSY_THRESHOLD,
    session_id,
    wait_for_idle,
)

KEY_VALUE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")

BENCH_DATA = Path(os.environ.get("OPENNN_BENCH_DATA",
                                 str(Path.home() / "opennn-benchmark-data")))

# Per-family data paths and model options; executable names follow the family.
FAMILIES = {
    "dense": {
        "data": lambda root: {"train": root / "higgs/higgs_train_250k.csv",
                              "test": root / "higgs/higgs_test.csv"},
        "options": lambda a: [str(a.hidden), str(a.layers), a.activation],
    },
    "cnn": {
        "data": lambda root: {"train": root / "imagenet_subset/train"},
        "options": lambda a: [str(a.image_size)],
    },
    "transformer": {
        "data": lambda root: {"train": root / "wmt14/wmt14_pairs.txt"},
        "options": lambda a: [str(a.d_model), str(a.transformer_layers)],
    },
    "lstm": {
        "data": lambda root: {"train": root / "beijing_pm25/beijing_pm25_forecasting.csv"},
        "options": lambda a: [str(a.lstm_hidden), str(a.past)],
    },
}

# The Python engines, their driver suffix and the variable naming their
# interpreter. Each framework may live in its own environment -- TensorFlow and
# PyTorch pin different CUDA wheels -- so each can name its own interpreter;
# by default both use the runner's.
PYTHON_ENGINES = {
    "pytorch": ("", "OPENNN_BENCH_PYTORCH_PYTHON"),
    "tensorflow": ("_tf", "OPENNN_BENCH_TF_PYTHON"),
    "jax": ("_jax", "OPENNN_BENCH_JAX_PYTHON"),
    # Inference only, on the model OpenNN exports (families/<family>_ort.py).
    "onnxruntime": ("_ort", "OPENNN_BENCH_ORT_PYTHON"),
}

def engine_python(engine: str) -> str:
    return os.environ.get(PYTHON_ENGINES[engine][1]) or sys.executable

# A data-parallel cell starts one process per GPU: OpenNN through its launcher,
# PyTorch through torchrun. Only these drivers train data parallel.
DATA_PARALLEL_LAUNCHER = BENCHMARKS.parent / "tools" / "launch_data_parallel.sh"
DATA_PARALLEL_ENGINES = {"opennn", "pytorch"}
DATA_PARALLEL_FAMILIES = set(FAMILIES)

def engine_command(family: str, engine: str, gpus: int = 1) -> list[str]:
    """OpenNN is a compiled program, PyTorch and TensorFlow scripts; all take the same tail."""
    if engine == "opennn":
        path, found = find_binary(f"{family}_opennn")
        if not found:
            raise SystemExit(f"{family}_opennn not built (looked at {path})")
        if gpus > 1:
            return [str(DATA_PARALLEL_LAUNCHER), str(gpus), path]
        return [path]

    if engine not in PYTHON_ENGINES:
        raise SystemExit(f"unknown engine {engine!r}: expected opennn, "
                         + ", ".join(PYTHON_ENGINES))
    script = BENCHMARKS / "families" / f"{family}{PYTHON_ENGINES[engine][0]}.py"
    if not script.exists():
        raise SystemExit(f"{script} does not exist")
    if gpus > 1:
        return [engine_python(engine), "-m", "torch.distributed.run", "--standalone",
                f"--nproc-per-node={gpus}", str(script)]
    return [engine_python(engine), str(script)]

def engine_arguments(mode: str, data: dict, batch: int, args) -> list[str]:
    """The positional tail both engines share, so neither is special-cased."""
    options = [*FAMILIES[args.family]["options"](args), args.device, args.precision]

    if mode == "infer":
        return [mode, str(data.get("test", data["train"])), str(args.repeats),
                str(batch), *options]
    return [mode, str(data["train"]), str(data.get("test", data["train"])),
            str(args.epochs), str(batch), *options]

def engine_library_path(family: str, engine: str) -> str | None:
    """Loader path an OpenNN launch needs for cuDNN's own libraries.

    The executable finds libcudnn through its RUNPATH, but cuDNN 9 then loads
    its engine libraries (libcudnn_engines_precompiled, ...) with dlopen,
    which does not see the executable's RUNPATH. Without them convolutions
    and attention find no execution plan at all. The directory the
    executable's own libcudnn resolves from is therefore added, for OpenNN
    launches only: the Python engines bring their own cuDNN wheels, and a
    process-wide path would make them load OpenNN's instead.
    OPENNN_BENCH_OPENNN_LIBRARY_PATH overrides it; an empty value disables it.
    """
    if engine != "opennn":
        return None
    explicit = os.environ.get("OPENNN_BENCH_OPENNN_LIBRARY_PATH")
    if explicit is not None:
        return explicit or None
    path, found = find_binary(f"{family}_opennn")
    if not found:
        return None
    try:
        listing = subprocess.run(["ldd", path], capture_output=True, text=True,
                                 timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"libcudnn\.so\.\d+\s+=>\s+(\S+)", listing)
    return str(Path(match.group(1)).parent) if match else None

def nccl_provenance(family: str, engines: list[str], launches: list[dict]) -> dict:
    """The NCCL each engine averaged gradients with: OpenNN links the system's
    library, PyTorch's wheel ships its own."""
    versions: dict = {}
    if "opennn" in engines:
        path, found = find_binary(f"{family}_opennn")
        listing = (subprocess.run(["ldd", path], capture_output=True, text=True,
                                  timeout=30).stdout if found else "")
        match = re.search(r"libnccl\.so\S*\s+=>\s+(\S+)", listing)
        versions["opennn"] = os.path.realpath(match.group(1)) if match else None
    if "pytorch" in engines:
        versions["pytorch"] = next((item["fields"].get("nccl_version") for item in launches
                                    if item["engine"] == "pytorch"), None)
    return versions

def engine_frameworks(engines: list[str]) -> dict:
    """Framework provenance, each probed in the interpreter its engine actually ran."""
    versions = framework_versions()
    for engine in engines:
        if engine not in PYTHON_ENGINES or engine_python(engine) == sys.executable:
            continue
        name = "torch" if engine == "pytorch" else engine
        probed = framework_versions(engine_python(engine))
        for key in [k for k in versions if k.startswith(name)]:
            del versions[key]
        versions.update({k: v for k, v in probed.items() if k.startswith(name)})
        versions[f"{name}_python_executable"] = engine_python(engine)
    return versions

def rungs(spec: str) -> tuple[list[int], bool]:
    """`--batch` in its three forms. Returns the rungs and whether to sweep to OOM."""
    if spec.endswith(":OOM"):
        return [int(spec[:-4])], True
    return [int(part) for part in spec.split(",") if part], False

def cpu_pinning(threads: int | None) -> tuple[list[str], dict[str, str], dict]:
    """Pin CPU runs to detected performance cores. Apply an explicit thread count to both
    engines, or retain each engine's default.
    """
    environment: dict[str, str] = {}
    if threads:
        environment = {name: str(threads) for name in
                       ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "OPENNN_THREADS", "TORCH_NUM_THREADS",
                        "TF_NUM_INTRAOP_THREADS")}
        environment.update({
            "OMP_DYNAMIC": "FALSE",
            "MKL_DYNAMIC": "FALSE",
            "OPENNN_OMP_DYNAMIC": "0",
        })

    layout = core_layout()
    cores = layout["performance"]

    if not cores:
        return [], environment, {
            "pinned": False,
            "reason": "no per-core frequency data",
            "threads": threads or "engine default",
        }

    span = f"{cores[0]}-{cores[-1]}" if cores == list(range(cores[0], cores[-1] + 1)) \
        else ",".join(str(c) for c in cores)

    count = threads

    environment.setdefault("GOMP_SPINCOUNT", "300000")

    return (["taskset", "-c", span], environment,
            {"pinned": True, "cores": span,
             "threads": count or "engine default",
             "omp_wait": "GOMP_SPINCOUNT=" + environment["GOMP_SPINCOUNT"],
             "excluded_efficiency_cores": layout["efficiency"]})

# What a launch wrote to stderr is kept whether or not it failed. The text
# worth having is printed by runs that succeed: both graph-capture paths report
# why capture was refused and then carry on eagerly (network.cpp,
# optimizer.cpp), so gating this on a nonzero return code threw away the reason
# behind every `cuda_graph="failed"` the artifacts record.
#
# Head *and* tail, not the tail alone. Those messages are printed at the first
# capture attempt, inside warmup, so on a run that goes on to say anything else
# -- a torch warning per epoch -- a tail-only excerpt would push the one line
# that matters out. Both ends are bounded, so a chatty engine cannot grow the
# artifact: the cost is at most ~4 kB per launch either way.
STDERR_HEAD_BYTES = 2000
STDERR_TAIL_BYTES = 2000

def stderr_excerpt(text: str) -> str:
    """Bounded excerpt of a launch's stderr, keeping both ends."""
    if len(text) <= STDERR_HEAD_BYTES + STDERR_TAIL_BYTES:
        return text
    elided = len(text) - STDERR_HEAD_BYTES - STDERR_TAIL_BYTES
    return (text[:STDERR_HEAD_BYTES]
            + f"\n... [{elided:,} bytes elided] ...\n"
            + text[-STDERR_TAIL_BYTES:])

def failure_kind(returncode: int, stdout: str, stderr: str) -> str | None:
    """Only allocation errors bound capacity; signals and Windows crashes do not."""
    fields = dict(KEY_VALUE.findall(stdout))
    if returncode < 0 or returncode >= 0x80000000:
        return "crash"
    if returncode == 0:
        failed = fields.get("fits") == "0" or fields.get("RESULT") in ("ERROR", "OOM")
        return "error" if failed else None
    evidence = stdout + "\n" + stderr
    allocation_error = re.search(
        r"CUDA out of memory|CUDA error: out of memory|cudaErrorMemoryAllocation|"
        r"CUDA_ERROR_OUT_OF_MEMORY|out of memory[^\n]*cudaMalloc|"
        r"ResourceExhaustedError|RESOURCE_EXHAUSTED|OOM when allocating|"
        r"std::bad_alloc|bad allocation|DefaultCPUAllocator[^\n]*can't allocate memory|"
        r"(?:^|\n)MemoryError(?::|\s*$)", evidence, re.IGNORECASE)
    return "oom" if fields.get("RESULT") == "OOM" or allocation_error else "error"


def capacity_summary(launches: list[dict]) -> dict:
    successful = [item["batch"] for item in launches if item["fits"]]
    failure = next((item for item in launches if not item["fits"]), None)
    valid = bool(successful and failure and failure.get("failure_kind") == "oom")
    return {
        "max_batch": max(successful) if successful else None,
        "frontier_valid": valid,
        "frontier_note": ("largest tested batch before a confirmed allocation failure" if valid
                          else "capacity unknown: no successful batch or no confirmed OOM"),
    }


def launch(command: list[str], quiet_wait: bool, device: str = "cuda",
           threads: int | None = None,
           watched_cores: list[int] | None = None,
           library_path: str | None = None,
           gpus: int = 1) -> dict:
    """One execution, fully instrumented.

    The monitor samples for the whole process; energy is integrated only
    between the marks the engine prints around its timed region, so warmup and
    data loading are excluded from the energy figure as they are from the
    throughput one. Foreign CPU activity is watched the same way -- every
    second of the process, judged over the timed window -- and reported in
    `foreign_activity` for the caller's quiet gate.
    """
    if quiet_wait:
        if device == "cuda":
            wait_for_idle(seconds=30.0, gpus=gpus)
        else:
            time.sleep(float(os.environ.get("OPENNN_BENCH_CPU_SETTLE", "8")))

    prefix: list[str] = []
    environment = dict(os.environ)
    pinning: dict = {"pinned": False}

    if device != "cuda":
        prefix, extra, pinning = cpu_pinning(threads)
        environment.update(extra)

    if library_path:
        inherited = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = (f"{library_path}:{inherited}" if inherited
                                          else library_path)

    # The first `gpus` cards in PCI bus order, the order the monitors read them in.
    rank_logs = tempfile.TemporaryDirectory(prefix="opennn-dp-") if gpus > 1 else None
    if gpus > 1:
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in range(gpus))
        environment["OPENNN_DP_LOG_DIR"] = rank_logs.name

    with ExitStack() as stack:
        monitors = [stack.enter_context(Monitor(device=device, gpu_index=gpu))
                    for gpu in range(gpus if device == "cuda" else 1)]
        monitor = monitors[0]
        started = time.perf_counter()

        # Popen rather than run(), so a launch can be watched for its peak
        # resident set while it is alive -- there is nothing to read once it
        # has exited. A CPU launch is the driver alone, read every 20 ms; a
        # CUDA launch is read every 100 ms as a whole process tree, since a
        # data-parallel one keeps a copy of the data in each GPU's process.
        process = subprocess.Popen(prefix + command, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True,
                                   env=environment)
        host_peak_mib = 0.0
        with ForeignActivity(process.pid, watched_cores) as foreign:
            try:
                while True:
                    if device != "cuda":
                        monitor.watch_rss(process.pid)
                    else:
                        host_peak_mib = max(host_peak_mib, tree_anonymous_rss_mib(process.pid))
                    remaining = 14400 - (time.perf_counter() - started)
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, 14400)
                    try:
                        stdout, stderr = process.communicate(
                            timeout=min(0.02 if device != "cuda" else 0.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
                wall = time.perf_counter() - started
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise

    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    fields = dict(KEY_VALUE.findall(completed.stdout))

    def mark(name: str) -> float | None:
        try:
            return float(fields[name])
        except (KeyError, ValueError):
            return None

    start, end = mark("TIMED_START_UNIX"), mark("TIMED_END_UNIX")

    instruments = combine_gpu_summaries([item.summary(start, end) for item in monitors])
    if device == "cuda":
        # The host's share of a GPU launch, for machines whose RAM bounds the data.
        instruments["host_peak_anonymous_rss_mib"] = round(host_peak_mib, 1)

    # OpenNN's other ranks write only to their logs; keep the end of each.
    other_ranks = {}
    if rank_logs is not None:
        for log in sorted(Path(rank_logs.name).glob("rank*.log")):
            if log.name != "rank0.log":
                other_ranks[log.stem] = stderr_excerpt(log.read_text(errors="replace"))
        rank_logs.cleanup()
    activity = foreign.worst(start, end)

    if instruments.get("memory_metric") == HOST_MEMORY_METRIC:
        baseline = mark(HOST_BASELINE_FIELD)
        if baseline is not None:
            instruments["baseline_mib"] = round(baseline, 1)
            instruments["workload_mib"] = round(max(instruments["peak_mib"] - baseline, 0.0), 1)
        else:
            instruments["workload_note"] = (
                f"no {HOST_BASELINE_FIELD}: peak_mib is the whole process, "
                "framework baseline included. The baseline the drivers do "
                "print is a total-RSS reading, which is not commensurable "
                f"with {HOST_MEMORY_METRIC}")

    throughput = next((int(v) for k, v in fields.items()
                       if k.endswith("_samples_per_sec")), 0)
    failure = failure_kind(completed.returncode, stdout, stderr)

    return {
        "command": prefix + command,
        "library_path": library_path,
        "pinning": pinning,
        "returncode": completed.returncode,
        "wall_seconds": round(wall, 3),
        "process_lifetime_seconds": wall,
        "process_time_scope": "before_Popen_to_exit_and_output_collection_includes_teardown",
        "failure_kind": failure,
        "samples_per_sec": throughput,
        "fits": failure is None,
        "quality": {k: float(v) for k, v in fields.items()
                    if k.endswith(("_test_accuracy", "test_roc_auc", "test_log_loss"))
                    and _is_number(v)},
        "instruments": instruments,
        "foreign_activity": activity,
        "timed_window": {"start_unix": start, "end_unix": end},
        # Which BLAS the engine dispatched to. OpenNN defaults to Eigen and its
        # driver opts into MKL, so this is a property of the run rather than of
        # the binary, and comparing an Eigen number against an MKL one measures
        # the BLAS instead of the engine.
        "blas": fields.get("blas"),
        "fields": fields,
        "stderr_excerpt": stderr_excerpt(completed.stderr),
        "other_ranks_excerpt": other_ranks or None,
    }

def format_wh(value: float | None) -> str:
    """Energy, or why there isn't one. A run whose timed window was too short
    to sample has no energy figure, and printing 0.0000 Wh would assert one."""
    return f"{value:.5f} Wh" if value is not None else "-- Wh"

def watt_hours(instruments: dict) -> str:
    return format_wh(instruments.get("energy_wh"))

def median_energy(launches: list[dict]) -> float | None:
    values = sorted(l["instruments"]["energy_wh"] for l in launches
                    if l["instruments"].get("energy_wh") is not None)
    return values[len(values) // 2] if values else None

def note_activity(outcome: dict) -> None:
    """Say so at once when a launch was disturbed; the artifact records it
    either way and the gate below files the cell."""
    activity = outcome["foreign_activity"]
    if activity["max"] > BUSY_THRESHOLD:
        print(f"    foreign activity {activity['max']:.1%} during the "
              f"{activity['window']} window of {outcome.get('engine', '?')}")

def busiest_second(launches: list[dict]) -> tuple[float, float | None]:
    """The worst foreign second over every launch's timed window."""
    peak, at = 0.0, None
    for outcome in launches:
        activity = outcome.get("foreign_activity") or {}
        if activity.get("max", 0.0) > peak:
            peak, at = activity["max"], activity.get("at")
    return peak, at

def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def measurement_gates(launches, family, mode, tolerance):
    """Compare like batches, checking every successful repetition."""
    shape_keys = {"parameters", "samples", "sequence", "decoder_sequence", "input_vocab", "target_vocab",
                  "hidden", "inputs", "past"}
    required = {"parameters", "samples"}
    if family == "transformer":
        required.update(("sequence", "decoder_sequence", "input_vocab", "target_vocab"))
    quality_required = family == "dense" and mode == "train"
    shapes, reference, accuracies, rates = {}, {}, {}, {}
    shape_ok = True
    for item in launches:
        if not item["fits"]:
            continue
        engine, batch = item["engine"], str(item["batch"])
        shape = {k: v for k, v in item["fields"].items() if k in shape_keys}
        shapes.setdefault(engine, shape)
        expected = reference.setdefault(batch, shape)
        if (shape != expected or any(not shape.get(key, "").isdigit()
                                     or int(shape[key]) <= 0 for key in required)):
            shape_ok = False
        if quality_required:
            value = item["quality"].get(f"batch_{batch}_test_accuracy")
            accuracies.setdefault(batch, []).append(
                value if value is not None and math.isfinite(value) else None)
        rates.setdefault((engine, batch), []).append(item["samples_per_sec"])

    quality_ok = all(None not in values and agrees(values, tolerance)
                     for values in accuracies.values())
    coefficients = {}
    for (engine, batch), values in rates.items():
        if len(values) >= 2 and min(values) > 0:
            cv = statistics.stdev(values) / statistics.mean(values)
            coefficients.setdefault(engine, {})[batch] = cv
    stable = all(cv <= 0.03 for batches in coefficients.values() for cv in batches.values())
    return ({"agrees": bool(reference) and shape_ok, "reported": shapes},
            {"agrees": not quality_required or bool(accuracies) and quality_ok,
             "applicable": quality_required, "tolerance": tolerance, "accuracies": accuracies},
            {"agrees": stable, "cv_by_engine_and_batch": coefficients, "limit": 0.03})

def main() -> int:
    from experiment import SPECIALIZED_FAMILIES, dispatch
    specialized = dispatch(sys.argv[1:])
    if specialized is not None:
        return specialized
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", default="dense", choices=sorted(FAMILIES.keys() | SPECIALIZED_FAMILIES.keys()),
                        help="Specialized families expose their own options with --family NAME --help")
    parser.add_argument("--mode", default="train", choices=("train", "infer"))
    parser.add_argument("--engines", default="opennn,pytorch",
                        help="comma-separated: opennn, pytorch, tensorflow, jax")
    parser.add_argument("--batch", default="8192",
                        help="8192 | 1024,8192 | 1024:OOM")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "bf16", "strict"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--epochs", type=int, default=5, help="timed epochs per launch")
    parser.add_argument("--repeats", type=int, default=5, help="timed passes, infer")
    parser.add_argument("--rounds", type=int, default=3, help="launches per engine, order rotated")
    parser.add_argument("--gpus", type=int, default=1,
                        help="CUDA training data parallel on the first N GPUs, one process "
                             "each; --batch is the global batch (opennn and pytorch)")
    parser.add_argument("--warmup-rounds", type=int, default=0,
                        help="untimed launches per engine first, at one epoch or pass, so "
                             "on-disk plan and compile caches are filled before round 1; "
                             "recorded apart and kept out of the summary and the gates")
    parser.add_argument("--hidden", type=int, default=1024, help="dense")
    parser.add_argument("--layers", type=int, default=2, help="dense")
    parser.add_argument("--activation", default="relu", choices=("relu", "tanh"))
    parser.add_argument("--d-model", type=int, default=512,
                        help="transformer; heads and feed-forward follow it")
    parser.add_argument("--transformer-layers", type=int, default=6, help="transformer")
    parser.add_argument("--image-size", type=int, default=224, help="cnn")
    parser.add_argument("--lstm-hidden", type=int, default=128, help="lstm")
    parser.add_argument("--past", type=int, default=24, help="lstm window")
    parser.add_argument("--tolerance", type=float, default=0.02,
                        help="cross-engine quality agreement band")
    parser.add_argument("--label", default="")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads; default is one per physical P-core")
    parser.add_argument("--no-wait", action="store_true",
                        help="skip the cooldown between launches")
    parser.add_argument("--train-data", default=None,
                        help="training input in place of the family's default -- e.g. the "
                             "full HIGGS file, so a GPU dense epoch is long enough to amortize "
                             "per-epoch work and to sample power. Every engine reads it, and "
                             "the artifact records its identity")
    args = parser.parse_args()

    data = FAMILIES[args.family]["data"](BENCH_DATA)
    if args.train_data:
        data["train"] = Path(args.train_data).resolve()
    missing = [str(p) for p in data.values() if not Path(p).exists()]
    if missing:
        raise SystemExit("missing dataset:\n  " + "\n  ".join(missing)
                         + "\n\nprepare it with: python prepare.py " + args.family)

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    start_batch, to_oom = rungs(args.batch)
    if (not engines or not start_batch or min(start_batch) < 1
            or min(args.epochs, args.repeats, args.rounds, args.gpus) < 1 or args.warmup_rounds < 0):
        parser.error("provide at least one engine, a positive batch and positive work counts")
    if args.gpus > 1:
        if (args.device != "cuda" or args.mode != "train" or to_oom
                or args.family not in DATA_PARALLEL_FAMILIES
                or not set(engines) <= DATA_PARALLEL_ENGINES):
            parser.error("--gpus above 1 measures CUDA training throughput, "
                         "with the opennn and pytorch engines")
        if any(batch % args.gpus for batch in start_batch):
            parser.error(f"every batch must split evenly over the {args.gpus} GPUs")
        # Every OpenNN process opens the same image cache; two that build it at
        # once would write the same file.
        if (args.family == "cnn" and "opennn" in engines
                and not (Path(data["train"]) / ".cache" / "images.bin").exists()):
            parser.error("build OpenNN's image cache first: run this cnn cell on one GPU, "
                         "with the same --image-size")
        available = len(subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True,
                                       text=True).stdout.splitlines())
        if available < args.gpus:
            parser.error(f"--gpus {args.gpus}, but nvidia-smi lists {available}")
    git = git_metadata()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print(f"=== {args.family} {args.mode} {args.precision} {args.device}"
          f"{f' x{args.gpus} GPUs' if args.gpus > 1 else ''} ===")

    watched_cores = core_layout()["performance"] if args.device != "cuda" else None
    # The first second after start-up is this process's own work: the thread
    # pool numpy starts on import keeps cores busy after the import returns.
    # Read first, that second measured 7-12% on a machine whose next second
    # read 3%, so every cell of two overnight sessions went to scratch with
    # the timed windows at 0.5% or less. Discard it and read the next one.
    cpu_busy_fraction(cores=watched_cores)
    busy_before = cpu_busy_fraction(cores=watched_cores)
    machine_busy = busy_before > BUSY_THRESHOLD

    if machine_busy:
        print(f"  machine not quiet: {busy_before:.1%} busy before launch "
              f"(threshold {BUSY_THRESHOLD:.1%}) -> results/scratch/")

    dataset_info = {name: file_info(Path(path)) for name, path in data.items()}
    launches: list[dict] = []
    warmup_launches: list[dict] = []

    # The work is shortened, not the shapes: a cache entry is keyed by the
    # graph, which epochs and passes do not change.
    warmup_args = argparse.Namespace(**{**vars(args), "epochs": 1, "repeats": 1})
    for index in range(args.warmup_rounds if not to_oom else 0):
        print(f"  warm-up {index + 1} (untimed)")
        for engine in engines:
            for batch in start_batch:
                outcome = launch(engine_command(args.family, engine, args.gpus)
                                 + engine_arguments(args.mode, data, batch, warmup_args),
                                 not args.no_wait, args.device, args.threads, watched_cores,
                                 engine_library_path(args.family, engine), args.gpus)
                outcome.update(engine=engine, batch=batch, round=0)
                warmup_launches.append(outcome)
                print(f"    {engine:<8} b{batch:<7} "
                      + ("OK" if outcome["returncode"] == 0 else f"rc={outcome['returncode']}"))

    if to_oom:
        # Capacity: double until a launch fails, per engine. The last rung that
        # fits is the frontier, and its run carries speed, memory and energy
        # like any other.
        for engine in engines:
            batch = start_batch[0]
            while True:
                print(f"  {engine:<8} batch {batch:>9,} ... ", end="", flush=True)
                outcome = launch(engine_command(args.family, engine)
                                 + engine_arguments(args.mode, data, batch, args),
                                 not args.no_wait, args.device, args.threads,
                                 watched_cores,
                                 engine_library_path(args.family, engine))
                outcome.update(engine=engine, batch=batch, round=1)
                launches.append(outcome)

                # A crash is not a capacity limit. An engine that dies on a
                # signal has not told us the batch was too large -- it has told
                # us it is broken -- and reporting that batch as the frontier
                # would publish a bug as a measurement.
                crashed = outcome["failure_kind"] == "crash"
                print("fits" if outcome["fits"]
                      else f"failed: {outcome['failure_kind']} (rc={outcome['returncode']})")
                if crashed:
                    outcome["crashed"] = True
                note_activity(outcome)
                if not outcome["fits"]:
                    break
                batch *= 2
    else:
        for index in range(args.rounds):
            order = engines[index % len(engines):] + engines[: index % len(engines)]
            print(f"  round {index + 1} ({' -> '.join(order)})")

            for engine in order:
                for batch in start_batch:
                    outcome = launch(engine_command(args.family, engine, args.gpus)
                                     + engine_arguments(args.mode, data, batch, args),
                                     not args.no_wait, args.device, args.threads,
                                     watched_cores,
                                     engine_library_path(args.family, engine), args.gpus)
                    outcome.update(engine=engine, batch=batch, round=index + 1)
                    launches.append(outcome)

                    instruments = outcome["instruments"]
                    status = "OK" if outcome["returncode"] == 0 else f"rc={outcome['returncode']}"
                    host = instruments.get("host_peak_anonymous_rss_mib")
                    print(f"    {engine:<8} b{batch:<7} "
                          f"{outcome['samples_per_sec']:>12,}/s  "
                          f"{instruments.get('workload_mib', instruments['peak_mib']):>7.0f} MiB  "
                          f"{watt_hours(instruments):>9}  {status}"
                          + (f"  host {host:,.0f} MiB" if host is not None else ""))
                    note_activity(outcome)

    summary: dict = {}
    for engine in engines:
        ok = [l for l in launches if l["engine"] == engine and l["fits"]]
        if not ok:
            if to_oom:
                summary[engine] = capacity_summary([l for l in launches if l["engine"] == engine])
            continue

        rates = sorted(l["samples_per_sec"] for l in ok)
        entry = {
            "median_samples_per_sec": rates[len(rates) // 2],
            "min_samples_per_sec": rates[0],
            "max_samples_per_sec": rates[-1],
            "peak_mib": max(l["instruments"]["peak_mib"] for l in ok),
            "workload_mib": max(l["instruments"].get("workload_mib",
                                                     l["instruments"]["peak_mib"]) for l in ok),
            "energy_wh": median_energy(ok),
            "launches": len(ok),
        }
        hosts = [l["instruments"]["host_peak_anonymous_rss_mib"] for l in ok
                 if "host_peak_anonymous_rss_mib" in l["instruments"]]
        if hosts:
            entry["host_peak_anonymous_rss_mib"] = max(hosts)
        if to_oom:
            entry.update(capacity_summary([l for l in launches if l["engine"] == engine]))
        summary[engine] = entry

    shape_gate, quality_gate, stability_gate = measurement_gates(
        launches, args.family, args.mode, args.tolerance)

    busy_after = cpu_busy_fraction(cores=watched_cores)
    busy_during, busy_during_at = busiest_second(launches)

    if busy_after > BUSY_THRESHOLD:
        print(f"\n  machine became busy during the run: {busy_after:.1%}")

    machine_busy = (machine_busy or busy_after > BUSY_THRESHOLD
                    or busy_during > BUSY_THRESHOLD)

    capacity_valid = not to_oom or all(stats["frontier_valid"] for stats in summary.values())
    checks = {
        "capacity": capacity_valid,
        "launches": all(item["fits"] or (to_oom and item["failure_kind"] == "oom")
                        for item in warmup_launches + launches),
        "timing": all(item["samples_per_sec"] > 0
                      and item["timed_window"]["start_unix"] is not None
                      and item["timed_window"]["end_unix"] is not None
                      and item["timed_window"]["end_unix"] > item["timed_window"]["start_unix"]
                      for item in launches if item["fits"]),
        "shape": shape_gate["agrees"], "quality": quality_gate["agrees"],
        "stability": stability_gate["agrees"],
        "unthrottled": not any(
            item["instruments"].get("telemetry", {}).get(key)
            for item in launches for key in ("thermal_throttled", "power_throttled")),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    artifact = {
        "schema_version": 1,
        "benchmark_id": (f"{args.device}-{args.family}-{args.mode}"
                         + (f"-{args.gpus}gpu" if args.gpus > 1 else "")),
        "run_id": run_id,
        "session_id": session_id(),
        "label": args.label,
        "configuration": vars(args) | {"data_root": str(BENCH_DATA)},
        "git": git,
        "machine": gpu_state(),
        "machine_gpus": ([gpu_state(gpu) for gpu in range(args.gpus)]
                         if args.gpus > 1 else None),
        "nccl": nccl_provenance(args.family, engines, launches) if args.gpus > 1 else None,
        # Direct P2P or NVLink between the cards, or the host in between.
        "gpu_topology": (subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True,
                                        text=True).stdout if args.gpus > 1 else None),
        "cpu": cpu_state(),
        "frameworks": engine_frameworks(engines),
        "datasets": dataset_info,
        "clocks_locked": clocks_locked(args.gpus),
        "machine_quiet": {"busy_before": round(busy_before, 4),
                          "busy_after": round(busy_after, 4),
                          "busy_during_max": round(busy_during, 4),
                          "busy_during_at": busy_during_at,
                          "threshold": BUSY_THRESHOLD,
                          "quiet": not machine_busy},
        "quality_gate": quality_gate,
        "shape_gate": shape_gate,
        "stability_gate": stability_gate,
        "failed_checks": failed_checks,
        "summary": summary,
        "launches": launches,
        "warmup_launches": warmup_launches,
    }

    name = f"{artifact['benchmark_id']}{'-' + args.label if args.label else ''}-{run_id}.json"
    path = result_destination(git.get("dirty"), args.device, machine_busy or bool(failed_checks),
                              args.gpus) / name
    path.write_text(json.dumps(artifact, indent=2, default=str))

    print()
    for engine, stats in summary.items():
        if "median_samples_per_sec" not in stats:
            print(f"  {engine}: {stats['frontier_note']}")
            continue
        line = (f"  {engine:<8} {stats['median_samples_per_sec']:>12,}/s  "
                f"{stats.get('workload_mib', stats['peak_mib']):>7.0f} MiB  "
                f"{format_wh(stats['energy_wh']):>9}")
        if "max_batch" in stats:
            line += f"  max batch {stats['max_batch']:,}"
            if not stats["frontier_valid"]:
                line += " (capacity unknown; diagnostic only)"
        print(line)

    # Every engine against the first one listed (OpenNN by default), so a
    # three-engine cell prints both ratios rather than none.
    measured = [name for name, stats in summary.items() if "median_samples_per_sec" in stats]
    if len(measured) >= 2 and not failed_checks:
        reference = measured[0]
        for other in measured[1:]:
            ratio = (summary[reference]["median_samples_per_sec"]
                     / max(summary[other]["median_samples_per_sec"], 1))
            print(f"  {reference} / {other} = {ratio:.3f}x")

    if not shape_gate["agrees"]:
        print("\n  SHAPE GATE FAILED: engines report different tensor shapes --")
        for engine, reported in shape_gate["reported"].items():
            print(f"    {engine:<8} {reported}")
        print("    the throughput numbers above are not measuring the same work")

    if not quality_gate["agrees"]:
        print(f"\n  QUALITY GATE FAILED: accuracies disagree beyond {args.tolerance:.0%}"
              f" -- the speed numbers above are not a like-for-like comparison")
    if git.get("dirty") is not False:
        print("\n  dirty or unknown tree -> results/scratch/, not the evidence store")
    elif machine_busy:
        # The largest of the three readings, because any can be what tripped
        # the threshold: `busy_before` catches a machine that was already
        # working, `busy_after` a sync client that woke mid-cell, and the
        # per-second watch anything in between. Naming none was a NameError
        # on the one path where the warning matters, so a busy clean-tree run
        # printed a traceback instead of its reason.
        print(f"\n  machine was {max(busy_before, busy_after, busy_during):.1%} "
              "busy -> results/scratch/, not the evidence store")
    elif args.device == "cuda" and not clocks_locked(args.gpus):
        print("\n  clocks unlocked -> results/scratch/. Provisional: margins under"
              "\n  ~2% are not resolvable while the clock floats.")

    if failed_checks:
        print("  failed checks: " + ", ".join(failed_checks))
    print(f"\nwrote {path}")
    if not capacity_valid:
        return 3
    return int(bool(failed_checks))

if __name__ == "__main__":
    raise SystemExit(main())
