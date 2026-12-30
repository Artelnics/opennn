# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Data-parallel training for the PyTorch family drivers, started by torchrun.

One process per GPU, as data-parallel OpenNN runs under
tools/launch_data_parallel.sh. --batch stays the global batch: every process
trains the same contiguous share of each one and DistributedDataParallel
averages the gradients, so all of them keep the same parameters and only rank
0 reports. Started without torchrun, a driver runs alone exactly as before.
"""

from __future__ import annotations

import os
import sys

import torch


class DataParallel:
    def __init__(self, device: str):
        self.processes = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = 0
        if self.processes == 1:
            return
        if device != "cuda":
            raise SystemExit("data-parallel training needs cuda")

        import torch.distributed as dist

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))

        self.rank = dist.get_rank()
        if self.rank != 0:
            sys.stdout = open(os.devnull, "w")
        print(f"nccl_version={'.'.join(str(part) for part in torch.cuda.nccl.version())}")

    def share(self, batch: int) -> int:
        """This process's part of a global batch."""
        if batch % self.processes:
            raise SystemExit(f"batch {batch} does not split evenly over {self.processes} processes")
        return batch // self.processes

    def part(self, start: int, batch: int) -> slice:
        """This process's rows of the global batch that begins at `start`."""
        share = self.share(batch)
        first = start + self.rank * share
        return slice(first, first + share)

    def indices(self, samples: int, batch: int) -> list[int]:
        """This process's samples, in order, over every full global batch."""
        share = self.share(batch)
        return [index for start in range(0, samples - batch + 1, batch)
                for index in range(start + self.rank * share, start + (self.rank + 1) * share)]

    def wrap(self, model: torch.nn.Module) -> torch.nn.Module:
        """The module to train: `model` itself, or DDP around it with several processes."""
        if self.processes == 1:
            return model
        from torch.nn.parallel import DistributedDataParallel
        return DistributedDataParallel(model, device_ids=[torch.cuda.current_device()])

    def close(self) -> None:
        if self.processes > 1:
            torch.distributed.destroy_process_group()
