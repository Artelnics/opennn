# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Shared JAX runtime for the `*_jax.py` family drivers.

The JAX drivers write each family the way the Flax and Optax documentation
does: a Flax module, an Optax optimizer, and a training step and a forward
pass compiled by `jax.jit`, so XLA compiles the whole step on every device.
The step reads its batch from data already on the device, as the PyTorch
drivers do, and gives its parameters and optimizer state back to XLA
(`donate_argnums`) so they are updated in place. Nothing is tuned per workload.

What is set here, and why each is not a performance choice:

- `XLA_PYTHON_CLIENT_PREALLOCATE=false`. By default JAX reserves 75% of the
  card at start-up, so the protocol's whole-device memory reading would report
  that for every cell. Without it the reading shows what the workload uses,
  as TF_FORCE_GPU_ALLOW_GROWTH does for TensorFlow. The kernels are the same.
- `JAX_PLATFORMS=cpu` for `cpu` cells, so JAX behaves as on a CPU-only
  machine instead of placing work on the card.
- `fp32` sets the default matmul precision to `tensorfloat32`, which is what
  the other engines' `fp32` allows: JAX's own default leaves some float32
  products off the TF32 kernels (the dense family's inference ran 11% slower
  with it on an RTX 3060 Laptop). `strict` sets `highest`, which disables TF32
  as the other engines' `strict` does.
- Each batch goes to the device once, already cut, before timing; a step
  then reads a whole array rather than slicing one inside the compiled step,
  which XLA copies -- the counterpart of PyTorch's batch views.
- `bf16` keeps float32 parameters and computes in bfloat16 for training (the
  counterpart of autocast and Keras's `mixed_bfloat16`), and casts the
  parameters to bfloat16 for inference (the counterpart of PT_INFER_CAST=weights).

Call `start()` before anything imports JAX.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from common import report_anonymous_baseline  # noqa: E402 -- tools/ is on the path

SEED = 42

jax = None
jnp = None


def start(device: str, precision: str):
    """Configure the process for `device`/`precision`, import JAX, return (jax, jnp)."""
    global jax, jnp

    if device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cuda")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax as _jax
    import jax.numpy as _jnp

    jax, jnp = _jax, _jnp

    matmul_precision = {"strict": "highest", "fp32": "tensorfloat32"}.get(precision, "default")
    if matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", matmul_precision)

    import flax
    import optax

    device_kind = jax.devices()[0].device_kind.replace(" ", "_")
    print(f"jax_version={jax.__version__} flax_version={flax.__version__}"
          f" optax_version={optax.__version__} jax_device={device_kind}")
    print(f"matmul_precision={matmul_precision}"
          f" preallocate={os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', 'default')}",
          flush=True)
    return jax, jnp


def pieces(array, batch: int, count: int | None = None) -> list:
    """The first `count` whole batches of a host array (all of them by default),
    each copied to the device once, so the device holds no second copy."""
    count = array.shape[0] // batch if count is None else count
    return [jax.device_put(array[i * batch:(i + 1) * batch]) for i in range(count)]


def dtypes(precision: str, mode: str):
    """(compute dtype, parameter dtype) for a cell, and the name printed for it."""
    if precision != "bf16":
        return jnp.float32, jnp.float32, "float32"
    if mode == "infer":
        return jnp.bfloat16, jnp.bfloat16, "bfloat16"
    return jnp.bfloat16, jnp.float32, "mixed_bfloat16"


def cast(tree, dtype):
    """Every floating-point leaf of a parameter tree in `dtype`."""
    return jax.tree.map(lambda leaf: leaf.astype(dtype)
                        if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, tree)


def parameters(tree) -> int:
    return sum(int(leaf.size) for leaf in jax.tree.leaves(tree))


def key():
    return jax.random.PRNGKey(SEED)


def report_blas() -> None:
    print("blas=xla")


def report_baselines() -> None:
    """Total and anonymous resident memory, JAX imported and configured but no
    data loaded and no model built -- the point every engine reports at."""
    print(f"baseline_rss_mib={resident_mib():.1f}")
    report_anonymous_baseline()


def resident_mib() -> float:
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def sync(tree) -> None:
    """Wait for `tree`, and with it for every computation queued before it."""
    jax.block_until_ready(tree)


def timed(warmup: int, epochs: int, run, label: str) -> list[float]:
    """Run `warmup` untimed rounds, then `epochs` timed ones between the
    runner's energy marks. `run` must return only once its work is complete."""
    for _ in range(warmup):
        run()
    print(f"TIMED_START_UNIX={time.time():.3f}", flush=True)
    times = []
    for _ in range(epochs):
        mark = time.perf_counter()
        run()
        times.append(time.perf_counter() - mark)
    print(f"TIMED_END_UNIX={time.time():.3f}", flush=True)
    print(f"{label}={','.join(f'{t:.6g}' for t in times)}")
    return times


def median(times: list[float]) -> float:
    return sorted(times)[len(times) // 2]


def is_oom(error: BaseException) -> bool:
    text = str(error)
    return "RESOURCE_EXHAUSTED" in text or "Out of memory" in text or "out of memory" in text


def batches_of(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]


def report_opened(path: str, role: str | None = None) -> None:
    key_name = f"dataset_{role}" if role else "dataset_opened"
    print(f"{key_name}={Path(path).resolve()}", flush=True)


def oom_exit(error: BaseException) -> int:
    print(f"fits=0\nreason={str(error).splitlines()[0] if str(error) else type(error).__name__}"
          "\nRESULT=OOM", flush=True)
    return 1


def usage(doc: str | None) -> int:
    print(doc, file=sys.stderr)
    return 2
