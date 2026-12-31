#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Plan, prepare or run CPU, one-GPU and two-GPU training comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tools"))
from scaling_data import prepare

DATA = Path(os.environ.get("OPENNN_BENCH_DATA", Path.home() / "opennn-benchmark-data")).resolve()
RESULTS = Path(os.environ.get("OPENNN_BENCH_RESULTS", HERE.parent.parent / "opennn-benchmark-results")).resolve()
# File, usable samples, fixed global batch, initial BF16 batch per GPU, model options.
MODELS = {
    "dense": ("higgs-524288.csv", 524288, 16384, 262144, ["--hidden", "4096", "--layers", "4"]),
    "lstm": ("electricity-131072.csv", 131072, 4096, 16384, ["--lstm-hidden", "512", "--past", "24"]),
    "cnn": ("imagenet-1024/train", 1024, 128, 256, ["--image-size", "224"]),
    "transformer": ("wmt14-4096.txt", 4096, 64, 256, ["--d-model", "512", "--transformer-layers", "6"]),
}
SETUPS = {"cpu": 0, "one": 1, "strong": 2, "weak": 2}
ENGINES = ("opennn", "pytorch", "tensorflow")


def matrix(args):
    for series in ("fixed", "max"):
        if args.series not in ("all", series):
            continue
        for family, (name, samples, fixed, maximum, options) in MODELS.items():
            if args.family not in ("all", family):
                continue
            batch = fixed if series == "fixed" else maximum
            if batch % 2 or samples % (2 * batch):
                raise ValueError(f"Invalid batch for {family}")
            yield dict(series=series, family=family, samples=samples, batch=batch,
                       data=str(args.subsets / name), options=options, cells={})


def command(row, setup, engines, args, label, probe=False):
    gpus = SETUPS[setup]
    batch = row["batch"] * (2 if setup == "weak" else 1)
    precision = "bf16" if gpus and row["series"] == "max" else "fp32"
    scope = (["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={args.memory_gib}G",
              "-p", "MemorySwapMax=0"] if args.memory_gib else [])
    return [*scope, sys.executable, "-B", "-u", str(HERE / "run.py"),
            "--engines", ",".join(engines), "--mode", "train", "--family", row["family"],
            "--train-data", row["data"], "--device", "cuda" if gpus else "cpu",
            "--precision", precision, "--batch", str(batch), "--epochs", "1",
            "--rounds", "1" if probe else "3", "--warmup-rounds", "0" if probe else "1",
            "--label", label, *row["options"],
            *(["--gpus", str(gpus)] if gpus else ["--threads", str(args.threads)])]


# NVIDIA lists these small desktop graphics contexts as compute clients too.
# Keep utilization and total memory gates active even for a known client.
DESKTOP_CLIENTS = {
    "/usr/bin/ptyxis",
    "/usr/libexec/gnome-control-center-global-shortcuts-provider",
}


def idle_blockers(cpu, cards, clients):
    reasons = []
    if cpu >= 0.03:
        reasons.append(f"CPU {cpu:.2%} (limit <3%)")
    for index, (utilization, memory) in enumerate(cards[:2]):
        if utilization >= 10 or memory >= 1500:
            reasons.append(f"GPU {index}: {utilization}% and {memory} MiB (limits <10%, <1500 MiB)")
    for line in clients.splitlines():
        if not line.strip():
            continue
        details = line.partition(",")[2]
        name, _, memory = details.rpartition(",")
        if name.strip() in DESKTOP_CLIENTS and memory.strip().isdigit() and int(memory) <= 64:
            continue
        reasons.append(f"GPU client: {line.strip()}")
    return reasons


def idle_reading():
    from common import cpu_busy_fraction

    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()
    if len(rows) < 2:
        raise SystemExit("Two GPUs are required")
    cards = [tuple(map(int, row.split(","))) for row in rows[:2]]
    clients = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
         "--format=csv,noheader,nounits"], text=True)
    cpu = cpu_busy_fraction(seconds=1.0)
    detail = ", ".join(f"GPU {i} {u}% {m} MiB" for i, (u, m) in enumerate(cards))
    return idle_blockers(cpu, cards, clients), f"CPU {cpu:.2%}, {detail}"


def wait_idle(log=None):
    print("Waiting for three idle CPU and GPU readings...", flush=True)
    streak = 0
    for attempt in range(120):
        reasons, detail = idle_reading()
        streak = 0 if reasons else streak + 1
        status = " | ".join(reasons) if reasons else f"idle {streak}/3: {detail}"
        if log is not None:
            log.write(status + "\n")
        if not reasons or attempt % 10 == 0:
            print(status, flush=True)
        if streak == 3:
            return
        time.sleep(2)
    raise SystemExit(f"Idle timeout. Last reading: {status}. Completed cells are saved.")


def launch(row, setup, engines, args, folder, probe=False):
    label = folder.name + ("-probe" if probe else "-" + row["series"])
    cmd = command(row, setup, engines, args, label, probe)
    env = dict(os.environ, OPENNN_BENCH_SESSION=folder.name, OPENNN_BENCH_RESULTS=str(RESULTS),
               OPENNN_BENCH_DATA=str(DATA), PT_INPUT="jpeg", PT_WORKERS="8", PT_DROPOUT="0")
    env.pop("PT_COMPILE_MODE", None)
    if args.bin_dir:
        env[f"OPENNN_{row['family'].upper()}_OPENNN_BIN"] = str(args.bin_dir / (row["family"] + "_opennn"))
    path = None
    with (folder / "session.log").open("a", buffering=1) as log:
        wait_idle(log)
        log.write(shlex.join(cmd) + "\n")
        with subprocess.Popen(cmd, cwd=HERE.parent, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                if line.startswith("wrote "):
                    path = Path(line[6:].strip())
    if not path or not path.is_file():
        return {}, ""
    artifact = json.loads(path.read_text())
    if artifact["session_id"] != folder.name or artifact["label"] != label:
        raise ValueError(f"Unexpected result file: {path}")
    return artifact, os.path.relpath(path, folder)


def matching_work(trial, row, engine, setup):
    fields = trial["fields"]
    return (fields.get("samples") == str(row["samples"])
            and (engine != "tensorflow" or fields.get("tf_replicas") == str(max(1, SETUPS[setup]))))


def calibrate(row, engine, args, folder):
    """Probe one engine with one GPU and both GPUs at the same local batch."""
    initial = batch = row["batch"]
    best = None
    row.setdefault("probes", [])
    while 2 <= batch <= row["samples"] // 2:
        for setup in ("one", "weak"):
            a, path = launch(dict(row, batch=batch), setup, [engine], args, folder, probe=True)
            trial = a["launches"][0] if a.get("launches") else {}
            fits = (trial.get("fits") and trial["samples_per_sec"] > 0
                    and matching_work(trial, row, engine, setup)
                    and a["shape_gate"]["agrees"] and a["quality_gate"]["agrees"])
            state = "fits" if fits else trial.get("failure_kind") or "error"
            row["probes"].append(dict(engine=engine, gpus=SETUPS[setup], per_gpu=batch, state=state, path=path))
            if not fits:
                break
        if fits:
            best = batch
            if batch < initial:
                break
            batch *= 2
        elif state == "oom" and best is None:
            batch //= 2
        else:
            break
    row[f"largest_{engine}_batch_tested"] = best
    return best


def common_batch(row, args, folder):
    limits = {}
    for engine in args.engines:
        limit = row["batch"] if engine == "opennn" else calibrate(row, engine, args, folder)
        if limit:
            limits[engine] = limit
    if limits:
        row["batch"] = min(limits.values())
    return list(limits)


def summarize(row, setup, engines, args, artifact, path):
    if not artifact:
        return dict(status="missing artifact", engines={})
    a = artifact
    cfg = a["configuration"]
    gpus = SETUPS[setup]
    batch = row["batch"] * (2 if setup == "weak" else 1)
    hashes = {k: v.get("sha256") or v.get("manifest_rows_sha256") for k, v in a["datasets"].items()}
    common = (cfg["family"] == row["family"] and cfg["mode"] == "train" and cfg["epochs"] == 1
              and int(cfg["batch"]) == batch and cfg["engines"].split(",") == list(engines)
              and cfg["device"] == ("cuda" if gpus else "cpu") and cfg["gpus"] == max(1, gpus)
              and cfg["precision"] == ("bf16" if gpus and row["series"] == "max" else "fp32")
              and (gpus or cfg["threads"] == args.threads) and hashes and all(hashes.values())
              and a["shape_gate"]["agrees"] and a["quality_gate"]["agrees"])
    issues = list(a["failed_checks"])
    if a["git"].get("dirty") is not False:
        issues.append("uncommitted changes")
    if not a["machine_quiet"]["quiet"]:
        issues.append("busy")
    if gpus and not a["clocks_locked"]:
        issues.append("unlocked clocks")
    results = {}
    for engine in engines:
        runs = [x for x in a["launches"] if x["engine"] == engine]
        warm = [x for x in a["warmup_launches"] if x["engine"] == engine]
        shape = a["shape_gate"]["reported"].get(engine)
        valid = (common and shape and len(runs) == 3 and len(warm) == 1
                 and all(x["fits"] and x["samples_per_sec"] > 0 and x["batch"] == batch
                         and matching_work(x, row, engine, setup) for x in runs + warm)
                 and not set(issues).intersection(("timing", "stability", "unthrottled")))
        if not valid:
            issues.append(f"{engine} incomplete or incompatible")
        stats = a["summary"].get(engine, {})
        results[engine] = dict(rate=stats.get("median_samples_per_sec") if valid else None,
                               signature=[hashes, shape, a["git"]["commit"]],
                               memory=stats.get("workload_mib"), energy=stats.get("energy_wh"))
    return dict(status=", ".join(issues) or "OK", path=path, engines=results)


def ratio(top, bottom):
    return round(top / bottom, 4) if top and bottom else None


def table(folder, name, title, headers, rows):
    with (folder / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)

    def line(values):
        return "| " + " | ".join("—" if v is None else str(v) for v in values) + " |"

    return ["## " + title, "", line(headers), "|" + "---|" * len(headers), *map(line, rows), ""]


def report(folder, rows, args):
    lines = [f"# Training throughput · {folder.name}", "",
             f"CPU with {args.threads} threads, one GPU and two GPUs. Median samples/s.",
             "Fixed uses FP32. Max compares BF16 GPUs with an FP32 CPU.",
             "B is the global batch on one GPU. Two GPUs take B/2 each for strong scaling and B each for weak scaling.",
             "† Diagnostic. Missing or incompatible measurements have no ratio.", ""]
    scaling, comparison, resources, links = [], [], [], []
    for row in rows:
        cells = [row["cells"].get(k, {}) for k in SETUPS]
        marked = any(cell and cell["status"] != "OK" for cell in cells)
        prefix = [row["family"] + (" †" if marked else ""), row["series"], row["batch"]]
        rates = {}
        for engine in args.engines:
            stats = [cell.get("engines", {}).get(engine, {}) for cell in cells]
            signatures = {json.dumps(s["signature"], sort_keys=True) for s in stats if s.get("rate")}
            values = [s.get("rate") for s in stats] if len(signatures) <= 1 else [None] * 4
            rates[engine] = values
            cpu, one, strong, weak = values
            scaling.append([*prefix, engine, *values, ratio(one, cpu), ratio(strong, cpu),
                            ratio(weak, cpu), ratio(strong, one), ratio(weak, one)])
            for setup, s in zip(SETUPS, stats):
                if s:
                    resources.append([*prefix, engine, setup, s["memory"], s["energy"], s["rate"]])
        for left, right in combinations(rates, 2):
            values = [ratio(x, y) for x, y in zip(rates[left], rates[right])]
            comparison.append([*prefix, f"{left}/{right}", *values])
        for probe in row.get("probes", []):
            links.append(f"- {row['family']} {probe['engine']} probe · {probe['gpus']} GPU · "
                         f"{probe['per_gpu']} per GPU · {probe['state']} [JSON]({probe['path']})")
        for setup, cell in row["cells"].items():
            link = f"[JSON]({cell['path']})" if cell.get("path") else ""
            links.append(f"- {row['family']} {row['series']} {setup} · {cell['status']} {link}")
    labels = ["Family", "Series", "B"]
    devices = ["CPU", "1 GPU", "2 GPU B", "2 GPU 2B"]
    if comparison:
        lines += table(folder, "comparison", "Throughput ratios", labels + ["Ratio"] + devices, comparison)
    lines += table(folder, "scaling", "Throughput and speedup",
                   labels + ["Engine"] + devices + ["1/CPU", "Strong/CPU", "Weak/CPU", "Strong/1", "Weak/1"], scaling)
    lines += table(folder, "resources", "Peak memory above idle and median energy per timed window",
                   labels + ["Engine", "Setup", "MiB", "Wh", "Samples/s"], resources)
    (folder / "results.md").write_text("\n".join(lines + ["## Records", "", *links, ""]))
    (folder / "plan.json").write_text(json.dumps(rows, indent=2))


def execute(rows, args):
    import fcntl
    from common import find_binary
    from run import engine_python

    if args.threads > len(os.sched_getaffinity(0)):
        raise SystemExit("Requested thread count exceeds the available logical CPUs")
    if any(os.environ.get(k, "1") != "1" for k in ("OPENNN_WORLD_SIZE", "WORLD_SIZE")):
        raise SystemExit("Start the controller outside a distributed run")
    for row in rows:
        if not Path(row["data"]).exists():
            raise SystemExit(f"Run prepare first. Missing {row['data']}")
        if "opennn" in args.engines:
            name = row["family"] + "_opennn"
            binary = args.bin_dir / name if args.bin_dir else find_binary(name)[0]
            if not os.access(binary, os.X_OK):
                raise SystemExit(f"Missing executable: {binary}")
    if any(r["family"] == "dense" for r in rows) and not (DATA / "higgs/higgs_test.csv").is_file():
        raise SystemExit("Missing higgs_test.csv")
    if "pytorch" in args.engines:
        subprocess.run([engine_python("pytorch"), "-c",
                        "import torch, torchvision, pandas; "
                        "assert torch.version.cuda and torch.distributed.is_nccl_available()"], check=True)

    if "tensorflow" in args.engines:
        subprocess.run([engine_python("tensorflow"), "-B", "-c",
                        "import pandas, tensorflow_engine as engine; engine.start('cuda', 'fp32')"],
                       cwd=HERE / "tools", env=dict(os.environ, OPENNN_BENCH_TF_GPUS="2"), check=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".scaling.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another scaling session is active")
        folder = RESULTS / datetime.now(timezone.utc).strftime("scaling-%Y%m%dT%H%M%SZ")
        folder.mkdir()
        print(f"Session report: {folder / 'results.md'}")
        report(folder, rows, args)
        missing = 0
        for row in rows:
            engines = args.engines
            if row["series"] == "max":
                engines = common_batch(row, args, folder)
                report(folder, rows, args)
            for setup in SETUPS:
                print(row["family"], row["series"], setup, row["batch"])
                if engines:
                    record = launch(row, setup, engines, args, folder)
                    result = summarize(row, setup, engines, args, *record)
                else:
                    result = dict(status="no confirmed batch", engines={})
                if engines != args.engines:
                    failed = ", ".join(e for e in args.engines if e not in engines)
                    result["status"] += f", probe failed for {failed}"
                row["cells"][setup] = result
                missing += sum(not result["engines"].get(e, {}).get("rate") for e in args.engines)
                report(folder, rows, args)
        print(f"{missing} missing rates. Report: {folder / 'results.md'}")
        return int(missing > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("plan", "prepare", "check-idle", "run"), default="plan")
    parser.add_argument("--family", choices=["all", *MODELS], default="all")
    parser.add_argument("--series", choices=("all", "fixed", "max"), default="all")
    parser.add_argument("--engine", choices=["both", "all", *ENGINES], default="both")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--memory-gib", type=int, default=48, help="systemd scope limit, 0 to omit the scope")
    parser.add_argument("--bin-dir", type=Path, help="directory containing the OpenNN benchmark executables")
    parser.add_argument("--subsets", type=Path, default=DATA / "scaling")
    args = parser.parse_args()
    if args.action == "check-idle":
        wait_idle()
        print("Idle check passed. No training started.")
        return 0
    if args.threads < 1 or args.memory_gib < 0:
        parser.error("threads must be positive and memory-gib nonnegative")
    args.engines = {"both": ["opennn", "pytorch"], "all": list(ENGINES)}.get(args.engine, [args.engine])
    for key in ("OPENNN_BENCH_TF_PYTHON", "OPENNN_BENCH_PYTORCH_PYTHON"):
        if os.environ.get(key) and "/" in os.environ[key]:
            os.environ[key] = os.path.abspath(os.environ[key])
    args.subsets = args.subsets.resolve()
    if args.bin_dir:
        args.bin_dir = args.bin_dir.resolve()
    rows = list(matrix(args))
    if args.action == "prepare":
        for family in dict.fromkeys(r["family"] for r in rows):
            name, samples, *_ = MODELS[family]
            prepare(family, DATA, args.subsets / name, samples)
        return 0
    print(f"CPU threads: {args.threads}. Engines: {', '.join(args.engines)}.")
    print("Family       Series    CPU FP32   1 GPU    2 GPU B    2 GPU 2B   GPU precision")
    for row in rows:
        b = row["batch"]
        precision = "FP32" if row["series"] == "fixed" else "BF16 (provisional)"
        print(f"{row['family']:13}{row['series']:8}{b:10}{b:9}{b:11}{2*b:12}   {precision}")
    print(f"{len(rows)*4} configurations, {len(rows)*4*len(args.engines)} measurements plus capacity probes.")
    if args.action == "plan":
        print("Plan only. No training started.")
        return 0
    return execute(rows, args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted. Completed cells are saved.")
