#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Verify the scaling matrix, DDP partitions and reports without running training."""

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scaling
from families import dense
from run import engine_command
from torch_data_parallel import DataParallel


def synthetic_launch(row, setup, engines, args, folder, probe=False):
    gpus = scaling.SETUPS[setup]
    batch = row["batch"] * (2 if setup == "weak" else 1)
    cfg = dict(engines=",".join(engines), batch=str(batch), family=row["family"],
               mode="train", device="cuda" if gpus else "cpu", gpus=max(1, gpus),
               precision="bf16" if gpus and row["series"] == "max" else "fp32",
               threads=args.threads, epochs=1)
    rate = dict(cpu=100, one=400, strong=700, weak=800)[setup]
    shape = dict(samples=str(row["samples"]), parameters="100")
    runs = [dict(engine=e, batch=batch, fields=dict(shape, tf_replicas=str(max(1, gpus))), fits=True, samples_per_sec=rate)
            for e in engines]
    summary = {e: dict(median_samples_per_sec=rate / {"opennn": 1, "pytorch": 2, "tensorflow": 4}[e])
               for e in engines}
    return dict(configuration=cfg, launches=runs * (1 if probe else 3),
                warmup_launches=[] if probe else runs,
                shape_gate=dict(agrees=True, reported={e: shape for e in engines}),
                quality_gate=dict(agrees=True), datasets={"train": {"sha256": "input"}},
                summary=summary, failed_checks=[], git=dict(dirty=False, commit="revision"),
                machine_quiet=dict(quiet=True), clocks_locked=True), "example.json"


def check_idle_gate():
    cards = [(7, 671), (0, 15)]
    desktop = ("12, /usr/bin/ptyxis, 32\n"
               "23, /usr/libexec/gnome-control-center-global-shortcuts-provider, 11\n")
    assert not scaling.idle_blockers(0.01, cards, desktop)
    assert scaling.idle_blockers(0.03, cards, desktop)
    assert scaling.idle_blockers(0.01, [(10, 671), cards[1]], desktop)
    assert scaling.idle_blockers(0.01, [cards[0], (0, 1500)], desktop)
    assert scaling.idle_blockers(0.01, cards, desktop + "34, /usr/bin/python, 1")
    assert scaling.idle_blockers(0.01, cards, "12, /usr/bin/ptyxis, 65")
    assert scaling.idle_blockers(0.01, cards, "12, /usr/bin/ptyxis, [N/A]")


def main():
    check_idle_gate()
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        args = SimpleNamespace(engines=list(scaling.ENGINES), series="all", family="all",
                               threads=24, memory_gib=48, subsets=folder)
        rows = list(scaling.matrix(args))
        assert len(rows) == 8
        dp = DataParallel("cpu")
        dp.processes = 2
        for row in rows:
            for setup, gpus in scaling.SETUPS.items():
                cmd = scaling.command(row, setup, args.engines, args, "check")
                assert cmd[cmd.index("--engines") + 1] == "opennn,pytorch,tensorflow"
                flag = "--gpus" if gpus else "--threads"
                assert int(cmd[cmd.index(flag) + 1]) == (gpus or args.threads)
                tf = engine_command(row["family"], "tensorflow", max(1, gpus))
                assert len(tf) == 2 and tf[1].endswith(row["family"] + "_tf.py")
                pt = engine_command(row["family"], "pytorch", max(1, gpus))
                assert ("torch.distributed.run" in pt) == (gpus == 2)
                if gpus == 2:
                    batch = int(cmd[cmd.index("--batch") + 1])
                    dp.rank = 0
                    left = dp.part(0, batch)
                    dp.rank = 1
                    right = dp.part(0, batch)
                    assert left.start == 0 and left.stop == right.start == batch // 2 and right.stop == batch
                record = synthetic_launch(row, setup, args.engines, args, folder)
                row["cells"][setup] = scaling.summarize(row, setup, args.engines, args, *record)

        def read(name):
            with (folder / name).open() as stream:
                return list(csv.reader(stream))

        scaling.report(folder, rows, args)
        assert len(read("resources.csv")) == 97
        assert len(read("comparison.csv")) == 25
        assert read("comparison.csv")[2][-5:] == ["opennn/tensorflow"] + ["4.0"] * 4
        assert read("scaling.csv")[1][-5:] == ["4.0", "7.0", "8.0", "1.75", "2.0"]
        assert read("comparison.csv")[1][-4:] == ["2.0"] * 4
        rows[0]["cells"]["cpu"]["engines"]["pytorch"]["signature"] = ["other"]
        scaling.report(folder, rows, args)
        assert read("comparison.csv")[1][-4:] == [""] * 4

        trial = dict(fields=dict(samples=str(rows[0]["samples"]), tf_replicas="1"))
        assert not scaling.matching_work(trial, rows[0], "tensorflow", "strong")

        def limited(row, setup, engines, *pos, **kwargs):
            a, path = synthetic_launch(row, setup, engines, *pos, **kwargs)
            if row["batch"] > (8192 if engines == ["tensorflow"] else 16384):
                a["launches"][0].update(fits=False, failure_kind="oom")
            return a, path

        with patch.object(scaling, "launch", limited):
            assert scaling.common_batch(rows[5], args, folder) == args.engines
            assert rows[5]["largest_pytorch_batch_tested"] == 16384
            assert rows[5]["batch"] == rows[5]["largest_tensorflow_batch_tested"] == 8192
        with patch.object(scaling, "launch", return_value=({}, "")):
            assert scaling.common_batch(rows[5], args, folder) == ["opennn"]

    # Evaluation includes the last example, even with a batch larger than the split.
    x = np.array([[-1], [1], [-1], [1], [1]], dtype="float32")
    y = np.array([[0], [1], [0], [1], [0]], dtype="float32")
    for batch in (2, 524288):
        metrics = dense.evaluate(torch.nn.Identity(), x, y, batch, dict(device="cpu", autocast=False))
        assert metrics["test_accuracy"] == 0.8
    print("Scaling checks passed without training.")


if __name__ == "__main__":
    main()
