#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""How one engine scales from the CPU to one GPU and to two, for one session.

Usage: scaling_tables.py <label> [results_dir] [--engine opennn]

Reads every run.py artifact whose label is <label>, in the results folder and
its scratch/ folder, keeps the latest per cell, and groups the cells by family,
mode, precision and training data. Each one-GPU batch b is a row, set against
the CPU at b and two GPUs at b (the same global batch: strong scaling) and at
2b (the same batch per GPU: weak scaling).

Speedup is samples per second over the one-GPU figure; efficiency is speedup
over the number of GPUs. Memory is the CPU's workload (peak anonymous RSS minus
the runtime's baseline), device memory over idle summed over the GPUs, and the
host RAM of the whole GPU launch, every process included. Energy is joules per
thousand samples over the timed window: the CPU package counter for a CPU cell,
the boards summed for a GPU cell -- different domains, labelled as such. A cell
that went to scratch/ is marked, with the reason.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from session_tables import ORDER, number, scratch_reasons

def data_name(configuration: dict) -> str:
    """The training data's file name; an image folder's `train` goes by its parent."""
    train = configuration.get("train_data")
    if not train:
        return "standard"
    path = Path(train)
    return path.parent.name if path.name == "train" else path.name

def setup(artifact: dict) -> str:
    c = artifact["configuration"]
    return "cpu" if c["device"] != "cuda" else f"{c.get('gpus') or 1}gpu"

def load(label: str, root: Path, engine: str, session: str | None) -> list[dict]:
    sessions = set()
    signatures = {}
    cells: dict[tuple, dict] = {}
    for folder in (root, root / "scratch"):
        for path in sorted(folder.glob(f"*-{label}-*.json")):
            artifact = json.loads(path.read_text())
            if artifact.get("label") != label or artifact["configuration"]["mode"] != "train":
                continue
            c = artifact["configuration"]
            if engine not in artifact["summary"] or not str(c["batch"]).isdigit():
                continue
            if session and artifact.get("session_id") != session:
                continue
            sessions.add(artifact.get("session_id"))
            if len(sessions) > 1 or None in sessions:
                raise ValueError("Select exactly one recorded session with --session")
            if artifact.get("failed_checks"):
                continue
            group = (c["family"], c["precision"], data_name(c))
            signature = (artifact["git"]["commit"], artifact["datasets"],
                         artifact["shape_gate"]["reported"][engine],
                         {k: c.get(k) for k in ("hidden", "layers", "activation", "past", "lstm_hidden",
                                                "image_size", "d_model", "transformer_layers", "epochs")})
            if signatures.setdefault(group, signature) != signature:
                raise ValueError(f"Incompatible workloads for {group}. Use distinct labels.")
            artifact["_scratch"] = folder.name == "scratch"
            key = (setup(artifact), c["family"], c["precision"], data_name(c), str(c["batch"]))
            if key not in cells or artifact["run_id"] > cells[key]["run_id"]:
                cells[key] = artifact
    return list(cells.values())

def joules_per_thousand(artifact: dict, engine: str) -> float | None:
    """Median over the launches of timed-window energy over the samples it held."""
    values = []
    for launch in artifact["launches"]:
        window = launch.get("timed_window") or {}
        joules = launch["instruments"].get("energy_joules")
        seconds = (window.get("end_unix") or 0) - (window.get("start_unix") or 0)
        if launch["engine"] == engine and launch.get("fits") and joules and seconds > 0 and launch["samples_per_sec"] > 0:
            values.append(1000 * joules / (launch["samples_per_sec"] * seconds))
    values.sort()
    return values[len(values) // 2] if values else None

class Row:
    """One family, precision, data and one-GPU batch, across the four setups."""

    def __init__(self, family: str, precision: str, data: str, batch: int,
                 cells: dict[tuple, dict], engine: str):
        self.name = f"{family} {precision} b{batch} {data}"
        self.engine = engine
        self.setups = {
            "cpu": cells.get(("cpu", family, precision, data, str(batch))),
            "1gpu": cells.get(("1gpu", family, precision, data, str(batch))),
            "strong": cells.get(("2gpu", family, precision, data, str(batch))),
            "weak": cells.get(("2gpu", family, precision, data, str(2 * batch))),
        }

    def summary(self, setup: str) -> dict:
        artifact = self.setups[setup]
        return (artifact or {}).get("summary", {}).get(self.engine, {})

    def label(self) -> str:
        scratch = any(a and a["_scratch"] for a in self.setups.values())
        return self.name + (" †" if scratch else "")

def ratio(top: float | None, bottom: float | None, digits: int = 2, suffix: str = "x") -> str:
    return f"{top / bottom:.{digits}f}{suffix}" if top and bottom else "—"

def figure(value: float | None, digits: int = 0) -> str:
    return number(value, digits) if value else "—"

def throughput_table(rows: list[Row]) -> list[str]:
    lines = ["### Throughput (samples/s, higher is better)", "",
             "| Cell | CPU | 1 GPU | 2 GPU, same batch | 2 GPU, double batch | 1 GPU / CPU "
             "| Strong speedup | Strong efficiency | Weak speedup | Weak efficiency |",
             "|---|" + "---:|" * 9]
    for row in rows:
        rate = {s: row.summary(s).get("median_samples_per_sec") for s in row.setups}
        strong = rate["strong"] / rate["1gpu"] if rate["strong"] and rate["1gpu"] else None
        weak = rate["weak"] / rate["1gpu"] if rate["weak"] and rate["1gpu"] else None
        lines.append(" | ".join([
            f"| {row.label()}", figure(rate["cpu"]), figure(rate["1gpu"]),
            figure(rate["strong"]), figure(rate["weak"]), ratio(rate["1gpu"], rate["cpu"], 1),
            f"{strong:.2f}x" if strong else "—", f"{50 * strong:.0f} %" if strong else "—",
            f"{weak:.2f}x" if weak else "—", f"{50 * weak:.0f} %" if weak else "—"]) + " |")
    return lines + [""]

def memory_table(rows: list[Row]) -> list[str]:
    lines = ["### Memory (MiB, peak; lower is better)", "",
             "| Cell | CPU RAM | 1 GPU device | 2 GPU device, same batch "
             "| 2 GPU device, double batch | 1 GPU host RAM | 2 GPU host RAM, same batch "
             "| 2 GPU host RAM, double batch |",
             "|---|" + "---:|" * 7]
    for row in rows:
        device = {s: row.summary(s).get("peak_mib") for s in row.setups}
        host = {s: row.summary(s).get("host_peak_anonymous_rss_mib") for s in row.setups}
        lines.append(" | ".join([
            f"| {row.label()}", figure(row.summary("cpu").get("workload_mib")),
            figure(device["1gpu"]), figure(device["strong"]), figure(device["weak"]),
            figure(host["1gpu"]), figure(host["strong"]), figure(host["weak"])]) + " |")
    return lines + [""]

def energy_table(rows: list[Row]) -> list[str]:
    lines = ["### Energy (J per 1,000 samples; lower is better)", "",
             "CPU: package (RAPL). GPU: boards, summed over the GPUs in use.", "",
             "| Cell | CPU | 1 GPU | 2 GPU, same batch | 2 GPU, double batch "
             "| CPU / 1 GPU | 2 GPU same batch / 1 GPU |",
             "|---|" + "---:|" * 6]
    for row in rows:
        energy = {s: joules_per_thousand(a, row.engine) if a else None
                  for s, a in row.setups.items()}
        lines.append(" | ".join([
            f"| {row.label()}", figure(energy["cpu"], 2), figure(energy["1gpu"], 2),
            figure(energy["strong"], 2), figure(energy["weak"], 2),
            ratio(energy["cpu"], energy["1gpu"], 1),
            ratio(energy["strong"], energy["1gpu"])]) + " |")
    return lines + [""]

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("root", nargs="?", type=Path, default=Path(os.environ.get(
        "OPENNN_BENCH_RESULTS", Path(__file__).resolve().parents[3] / "opennn-benchmark-results")))
    parser.add_argument("--engine", choices=("opennn", "pytorch", "tensorflow"), default="opennn")
    parser.add_argument("--session")
    args = parser.parse_args()
    label, root, engine = args.label, args.root, args.engine
    try:
        artifacts = load(label, root, engine, args.session)
    except ValueError as error:
        parser.error(str(error))
    if not artifacts:
        print(f"no training artifacts labelled {label!r} in {root}")
        return 1

    cells = {(setup(a), a["configuration"]["family"], a["configuration"]["precision"],
              data_name(a["configuration"]), str(a["configuration"]["batch"])): a
             for a in artifacts}
    # A row per one-GPU batch; a case measured only on the CPU still gets one.
    anchors = sorted({(family, precision, data, int(batch))
                      for (where, family, precision, data, batch) in cells
                      if where in ("1gpu", "cpu") and batch.isdigit()},
                     key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 9, k[2], k[1], k[3]))
    rows = [Row(*anchor, cells, engine) for anchor in anchors]

    lines = [f"## Scaling, session {artifacts[0]['session_id']}, label {label}, engine {engine}", ""]
    lines += throughput_table(rows) + memory_table(rows) + energy_table(rows)
    scratch = sorted({(row.name, where, scratch_reasons(a)) for row in rows
                      for where, a in row.setups.items() if a and a["_scratch"]})
    if scratch:
        lines.append("† In scratch/, not the evidence store:")
        lines += [f"- {name}, {where}: {reasons}" for name, where, reasons in scratch]
    print("\n".join(lines))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
