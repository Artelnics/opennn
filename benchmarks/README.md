# OpenNN benchmarks

These programs compare OpenNN (C++) with PyTorch (Python) and, optionally,
TensorFlow/Keras (Python) on the same models. Each run measures speed, peak
memory and energy, and first checks that every engine did the same work.

## Families

| Family | Model | Data | Measures |
| --- | --- | --- | --- |
| `dense` | 28 → 1024 × 2 → 1 classifier | HIGGS | Training and inference throughput |
| `cnn` | ResNet-50 v1.5 | ImageNet subset, 1,000 classes × 50 images | Training and inference throughput |
| `transformer` | Base encoder-decoder, d512, 6 layers | WMT14 English–German | Training and inference throughput |
| `lstm` | LSTM(15 → 128) → Linear | Beijing PM2.5 | Training and inference throughput |
| `startup` | Small dense, LSTM, CNN and Transformer applications | Constructed inputs | Time to the first prediction (Linux) |
| `deployment` | The same small applications | Constructed inputs | Installed size (Linux) |
| `quality` | Dense, LSTM, ResNet and Transformer | Held-out splits of the datasets above | Prediction quality after training |

## Quick start

Build the OpenNN drivers in Release, outside the checkout. Add
`-DOpenNN_DISABLE_CUDA=ON` for a CPU-only build:

```sh
cmake -S . -B ../opennn-bench-build -DCMAKE_BUILD_TYPE=Release -DOpenNN_BUILD_TESTS=OFF -DOpenNN_BUILD_EXAMPLES=OFF -DOpenNN_BUILD_BENCHMARKS=ON
cmake --build ../opennn-bench-build --config Release --target benchmarks --parallel
```

Install PyTorch for your device (CPU or CUDA) in the Python environment you run
the scripts with. To add TensorFlow, install it in its own environment (its
CUDA wheels conflict with PyTorch's), for example
`pip install "tensorflow[and-cuda]==2.21.0" pandas`, and point the runner at it
with `OPENNN_BENCH_TF_PYTHON`. ONNX Runtime, an inference-only engine that runs the
network OpenNN exports, goes in a third environment
(`pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0" pandas`) named by
`OPENNN_BENCH_ORT_PYTHON`; so far only the dense family's infer cells have a driver.
Then set the data folder and the driver to compare:

```sh
export OPENNN_BENCH_DATA="$HOME/opennn-benchmark-data"
export OPENNN_BIN="$PWD/../opennn-bench-build/bin/dense_opennn"
```

```powershell
$env:OPENNN_BENCH_DATA = Join-Path $env:USERPROFILE 'opennn-benchmark-data'
$env:OPENNN_BIN = (Resolve-Path '../opennn-bench-build/bin/Release/dense_opennn.exe').Path
```

Download the family's data once, then run it:

```sh
python benchmarks/prepare.py dense
python benchmarks/run.py --family dense --mode train --device cpu --precision fp32 --batch 8192
```

The run prints throughput, peak memory and energy for each engine and writes a
JSON file with every launch. Change `OPENNN_BIN` when you switch family.

### Additional data sources

For ImageNet, `prepare.py cnn` reads local Hugging Face validation shards if
available, or the ImageNet validation archive and devkit otherwise. It checks
the crops against the committed manifest. The Parquet route requires PyArrow,
Pillow and access to the gated dataset. After accepting its terms and signing
in with `hf auth login`, download the validation split:

```sh
hf download ILSVRC/imagenet-1k --repo-type dataset \
  --include "data/validation-*" --local-dir "$OPENNN_BENCH_DATA/imagenet-1k"
```

For `cnn-full` download the training shards with `--include "data/train-*"`.
The larger sets `cnn-full`, `transformer-full` (WMT14 English-German) and
`lstm-electricity` (UCI ElectricityLoadDiagrams20112014) are opt-in. Use
`run.py --train-data` to point a cell at a prepared set.

## CPU, one GPU and two GPUs

[scaling.py](scaling.py) plans four models, two batch series and four device
configurations. Its default action prints the plan without starting training.
The wrapper uses `PYTHON` (default `python3`) and tries to inhibit sleep during
a run. Use Linux with two NVIDIA GPUs, a Release benchmark build with
`-DOpenNN_ENABLE_NCCL=ON`, and an environment with NumPy, pandas, CUDA PyTorch
and torchvision. The runner honors `OPENNN_BENCH_DATA` and `OPENNN_BENCH_RESULTS`.

```sh
benchmarks/tools/launch_scaling.sh plan --engine all
python -B benchmarks/tools/check_scaling.py
```

The check uses synthetic results and no training. To test the live idle gate
without starting training, use `benchmarks/tools/launch_scaling.sh check-idle`.
It requires three consecutive readings below 3% CPU, 10% GPU and 1500 MiB per
GPU. NVIDIA can list Ptyxis and GNOME's global shortcuts provider as compute
clients. These two desktop clients may each use up to 64 MiB provided the
aggregate limits still pass. Other compute clients block the run. During a
session, `session.log` records each idle reading and any blockers.

Prepare the inputs outside
the checkout once, then start the session manually on an idle machine:

```sh
python benchmarks/prepare.py dense lstm-electricity cnn transformer
benchmarks/tools/launch_scaling.sh prepare
benchmarks/tools/launch_scaling.sh run --bin-dir ../opennn-bench-build/bin
```

Use `--subsets DIR` for an existing subset directory, or give the same directory
to both prepare and run. Select a subset of the matrix with `--family dense`,
`--series fixed|max` or `--engine opennn|pytorch|tensorflow`. The default
`--engine both` selects OpenNN and PyTorch. For all three engines, set the
absolute path to the separate TensorFlow interpreter described above:

```sh
OPENNN_BENCH_TF_PYTHON="$HOME/bench-tf/bin/python" \
  benchmarks/tools/launch_scaling.sh run --engine all --bin-dir ../opennn-bench-build/bin
```

This plans 96 measurements across 32 configurations. Defaults are
24 CPU threads and a 48 GiB systemd user scope with no swap per cell. Adjust
`--threads` and `--memory-gib` for the host. A zero memory limit omits the scope.

| Family | Input per epoch | Fixed B | Initial max B |
|---|---:|---:|---:|
| Dense 4 × 4096 | 524,288 HIGGS rows | 16,384 | 262,144 |
| LSTM 512, window 24 | 131,072 Electricity windows | 4,096 | 16,384 |
| ResNet-50 | 1,024 ImageNet images across 1,000 classes | 128 | 256 |
| Transformer 512, 6 layers | 4,096 WMT14 pairs | 64 | 256 |

CPU and one GPU each use B. Two GPUs use B globally for strong scaling and
2B for weak scaling. Fixed uses FP32 throughout. Max uses BF16 on GPU and
FP32 on CPU, so CPU speedups in that series also reflect precision. The
initial BF16 values are OpenNN candidates, not certified memory limits.
PyTorch and TensorFlow each probe one and two GPUs at the same local batch, doubling up to the
data limit or halving on a confirmed allocation failure. Other errors stop the
search. A joint run uses the smallest limit among participating engines
(the OpenNN candidate and each other engine's largest successful probe).
A failed search without a confirmed batch excludes that engine for that
model's max series. The report lists each probe and all pairwise ratios.
Probe rates never contribute to speedups.

The session alternates engines over three rounds after a separate warm-up.
Read `results.md`, `comparison.csv`, `scaling.csv` and `resources.csv` in the
session directory. The report links raw JSON files, including diagnostic
cells. Check the [protocol](PROTOCOL.md) before citing results. Short runs,
unlocked clocks and a dirty tree can make results diagnostic. For other
single-session labels, use `python benchmarks/tools/scaling_tables.py LABEL
--engine pytorch --session SESSION`. The separate `tools/dense_control.sh`
prints the HIGGS regression controls by default and accepts `run` to execute
them with the Dense binary selected as in the quick start.

## Main options

| Option | Values |
| --- | --- |
| `--family` | `dense`, `cnn`, `transformer`, `lstm` |
| `--mode` | `train` or `infer` |
| `--device` | `cpu` or `cuda` |
| `--precision` | `fp32`, `bf16` or `strict` |
| `--batch` | `8192` for one size, `1024,8192,65536` for a curve, `1024:OOM` to double until memory runs out |
| `--engines` | `opennn,pytorch` (default), `opennn,pytorch,tensorflow`, or add `onnxruntime` to dense infer cells |
| `--epochs`, `--repeats` | timed epochs (train) or passes (infer) per launch; raise them until the timed window lasts seconds |
| `--train-data` | a training file in place of the family default, read by every engine (e.g. the full `higgs/higgs_train.csv` for GPU dense) |
| `--gpus` | `2` trains data parallel on the first two GPUs with `--batch` as the global batch: train mode, OpenNN built with `OpenNN_ENABLE_NCCL=ON`, PyTorch under torchrun and TensorFlow under MirroredStrategy ([§14](PROTOCOL.md#14-data-parallel-training-on-several-gpus)) |

Run `python benchmarks/run.py --help` for the rest. `startup`, `deployment` and
`quality` have their own procedures in [PROTOCOL.md](PROTOCOL.md).

## Checks before a result counts

- **Same work:** both engines must report the same samples, shapes and parameter
  count.
- **Same quality:** where the family reports accuracy (dense training), it must
  be comparable.
- **Quiet machine:** CPU activity is sampled before, during and after each run.

A run that fails a check, runs on a busy machine, has uncommitted changes, or
uses the GPU with unlocked clocks is written to `scratch/` as a diagnostic.

For GPU results, lock the clocks first. On Linux use
`sudo benchmarks/tools/gpu_clocks.sh lock <MHz>`. On Windows lock them with
`nvidia-smi` and set `OPENNN_BENCH_CLOCKS_LOCKED=1`.

## Results

Results go to `../opennn-benchmark-results/`, or to the folder set in
`OPENNN_BENCH_RESULTS`. Keep your own reports in `benchmarks/reports/`, which
Git ignores. Results and reports are never committed.

To compare two runs from the same machine, for example before and after a code
change:

```sh
python benchmarks/compare.py baseline.json candidate.json
```

It accepts up to 5% variation in throughput and memory and fails if the largest
batch that fits gets smaller.

## Files

| Path | Contents |
| --- | --- |
| `run.py` | Runs a family on both engines |
| `prepare.py` | Downloads and prepares the datasets |
| `compare.py` | Compares two result files |
| `families/` | The OpenNN (`.cpp`), PyTorch (`.py`) and TensorFlow (`_tf.py`) version of each family, and ONNX Runtime (`_ort.py`) for dense inference |
| `tools/` | Shared helpers: monitoring, startup, deployment and quality runners |
| `manifests/` | The pinned ImageNet subset and Python package versions |
| [`PROTOCOL.md`](PROTOCOL.md) | The complete measurement rules |
