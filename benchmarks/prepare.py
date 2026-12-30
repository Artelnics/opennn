#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Prepare datasets, one subcommand per family. Usage: python
benchmarks/prepare.py dense|cnn|transformer|lstm. Generated assets live below
OPENNN_BENCH_DATA; the committed manifest pins the ImageNet subset.

Three larger datasets, for cells that need more work per step or per epoch, such
as data-parallel training on several GPUs, are prepared only when named:
cnn-full (the whole ImageNet-1k training split), transformer-full (the whole
WMT14 English-German training set) and lstm-electricity (UCI
ElectricityLoadDiagrams20112014). run.py reads them through --train-data.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import math
import os
import random
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_DATA = Path(os.environ.get("OPENNN_BENCH_DATA",
                                 str(Path.home() / "opennn-benchmark-data")))

def fetch(url: str, target: Path) -> Path:
    """Download unless already present. Partial files are re-fetched, not kept."""
    if target.exists() and target.stat().st_size > 0:
        print(f"  have {target.name}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    partial = target.with_suffix(target.suffix + ".part")

    with urllib.request.urlopen(urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as response:
        with open(partial, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)

    partial.rename(target)
    return target


# --------------------------------------------------------------------------
# dense -- UCI HIGGS
# --------------------------------------------------------------------------

HIGGS_URL = "https://archive.ics.uci.edu/static/public/280/higgs.zip"
HIGGS_FEATURES = 28
HIGGS_SUBSET_ROWS = 250_000

def write_higgs_subset(train_csv: Path, subset_csv: Path) -> None:
    """The first training rows, run.py's default training file for dense."""
    print(f"  writing {subset_csv.name}")
    with open(train_csv, "rb") as source, open(subset_csv, "wb") as subset:
        subset.writelines(itertools.islice(source, HIGGS_SUBSET_ROWS))

def prepare_dense(root: Path, args) -> None:
    """HIGGS, normalised by training statistics, label moved last.

    The raw file is label-first; OpenNN's tabular loader treats the last column
    as the target, so the benchmark CSVs are written feature-first. Both
    engines then read the identical file and neither pays a transformation the
    other does not.

    Normalisation uses training statistics only -- computing them over the
    whole file would leak the test split into the scaling, and every engine
    then reports a slightly optimistic loss for the same reason.
    """
    out = root / "higgs"
    out.mkdir(parents=True, exist_ok=True)
    train_csv, test_csv = out / "higgs_train.csv", out / "higgs_test.csv"
    subset_csv = out / "higgs_train_250k.csv"

    if train_csv.exists() and test_csv.exists() and not args.force:
        print(f"  have {train_csv.name} and {test_csv.name}")
        if not subset_csv.exists():
            write_higgs_subset(train_csv, subset_csv)
        return

    archive = fetch(HIGGS_URL, out / "raw" / "higgs.zip")
    raw = out / "raw" / "HIGGS.csv.gz"
    if not raw.exists():
        with zipfile.ZipFile(archive) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith((".csv.gz", ".csv")))
            print(f"  extracting {name}")
            raw.write_bytes(zf.read(name))

    def rows():
        opener = gzip.open if raw.suffix == ".gz" else open
        with opener(raw, "rt") as handle:
            for line in handle:
                parts = line.rstrip("\n").split(",")
                if len(parts) >= HIGGS_FEATURES + 1:
                    yield parts

    print(f"  computing training statistics over {args.train_rows:,} rows")
    sums = [0.0] * HIGGS_FEATURES
    squares = [0.0] * HIGGS_FEATURES
    count = 0
    for row in rows():
        if count >= args.train_rows:
            break
        for i in range(HIGGS_FEATURES):
            value = float(row[i + 1])
            sums[i] += value
            squares[i] += value * value
        count += 1

    means = [total / count for total in sums]
    stds = [max(math.sqrt(max(sq / count - m * m, 0.0)), 1.0e-12)
            for m, sq in zip(means, squares)]
    stds = [s if s > 1.0e-12 else 1.0 for s in stds]

    print(f"  writing {train_csv.name} and {test_csv.name}")
    with open(train_csv, "w", newline="") as ftrain, open(test_csv, "w", newline="") as ftest:
        train_writer, test_writer = csv.writer(ftrain), csv.writer(ftest)
        for index, row in enumerate(rows()):
            scaled = [f"{(float(row[i + 1]) - means[i]) / stds[i]:.6g}"
                      for i in range(HIGGS_FEATURES)]
            scaled.append(row[0])
            (train_writer if index < args.train_rows else test_writer).writerow(scaled)

    write_higgs_subset(train_csv, subset_csv)

# --------------------------------------------------------------------------
# cnn -- ImageNet subset
# --------------------------------------------------------------------------

VAL_URL = "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar"
DEVKIT_URL = "https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz"
MANIFEST = HERE / "manifests" / "imagenet_subset.manifest"

# The same images as Hugging Face's ILSVRC/imagenet-1k parquet files, which need
# an account that accepted its terms (`hf auth login`), downloaded with
#   hf download ILSVRC/imagenet-1k --repo-type dataset \
#       --include "data/validation-*" "data/train-*" --local-dir <data root>/imagenet-1k
# The test split has no labels and is not needed.
HF_IMAGENET = "imagenet-1k"

def prepare_cnn(root: Path, args) -> None:
    """ResNet-50 keeps its true 2048x1000 head, so the subset keeps all 1000
    classes and varies only the images per class -- a 10-class subset would be
    a different network.

    Source is the ILSVRC2012 *validation* split: 50,000 images over all 1000
    synsets, 50 each. It is read from the Hugging Face parquet files when they
    are under <data root>/imagenet-1k, whose names carry each image's original
    file name and WNID; otherwise from image-net.org's archive and devkit, which
    numbers validation images in its own ILSVRC2012_ID order and maps those to
    WNIDs in meta.mat. Both give the same subset.

    A subset cannot carry an accuracy claim -- at 50 images per class
    ResNet-50 will not reach a meaningful top-1 -- so the CNN cells carry no
    accuracy gate: run.py's quality gate only sees a `test_accuracy` field,
    which today only the dense training drivers print, and the CNN family is
    held to the shape gate (parameter count, samples per epoch) alone. The
    drivers' `quality` mode exists for longer runs that can compare loss.
    """
    out = root / "imagenet_subset"
    train = out / "train"
    if train.exists() and len(list(train.glob("*/*.JPEG"))) == 1000 * min(args.per_class, 50) and not args.force:
        print(f"  have {len(list(train.glob('*/*.JPEG'))):,} images in {train}")
        return

    parquet = sorted((root / HF_IMAGENET / "data").glob("validation-*.parquet"))
    if parquet:
        print(f"  reading {len(parquet)} Hugging Face validation files")
        labels = parquet_labels(parquet)
    else:
        val_tar = fetch(VAL_URL, out / "raw" / "ILSVRC2012_img_val.tar")
        devkit = fetch(DEVKIT_URL, out / "raw" / "ILSVRC2012_devkit_t12.tar.gz")
        labels = devkit_labels(devkit)
    print(f"  {len(labels):,} validation labels over {len(set(labels.values()))} synsets")

    if len(labels) != 50_000 or len(set(labels.values())) != 1000:
        raise SystemExit("Expected the complete ImageNet validation split")
    chosen = choose_subset(labels, args.per_class, args.seed)
    if any(p.name not in chosen or chosen[p.name] != p.parent.name for p in train.glob("*/*.JPEG")):
        raise SystemExit("The existing subset contains other images. Use a fresh --data-root.")
    for wnid in set(chosen.values()):
        (train / wnid).mkdir(parents=True, exist_ok=True)

    if parquet:
        rows = resize_parquet(parquet, train, args.size, chosen, len(chosen))
    else:
        rows = resize_tar(val_tar, train, args.size, chosen)

    if len(rows) != len(chosen):
        raise SystemExit("Incomplete ImageNet subset")
    print(f"  wrote {len(rows):,} images")
    compare_manifest(rows)


def compare_manifest(rows: list[tuple]) -> None:
    """Report how the crops match the committed manifest, which stays as it is.

    Hugging Face stores a few images re-encoded -- a CMYK original as RGB, for
    one -- so their crops, and only theirs, may differ by a few bytes.
    """
    pinned = {fields[1]: (fields[0], fields[2]) for line in MANIFEST.read_text().splitlines()
              if line and not line.startswith("#") for fields in [line.split("\t")]}
    made = {name: (wnid, digest) for wnid, name, digest in rows}
    differ = sorted(name for name in made.keys() & pinned.keys() if made[name] != pinned[name])
    missing, extra = sorted(pinned.keys() - made.keys()), sorted(made.keys() - pinned.keys())
    same = len(made.keys() & pinned.keys()) - len(differ)
    print(f"  {same:,} of {len(pinned):,} crops match {MANIFEST.name}"
          + (f"; differ: {', '.join(differ[:10])}" if differ else "")
          + (f"; missing: {len(missing):,}" if missing else "")
          + (f"; not in it: {len(extra):,}" if extra else ""))

def prepare_cnn_full(root: Path, args) -> None:
    """The whole ILSVRC2012 training split, 1,281,167 images over the 1000
    synsets, cropped as the subset is, from the Hugging Face parquet files.
    Written to <data root>/imagenet-1k/train; run.py reads it through
    --train-data. No manifest: the folder is the record."""
    out = root / HF_IMAGENET / "train"
    if out.exists() and len(list(out.glob("*/*.JPEG"))) >= 1_281_167 and not args.force:
        print(f"  have {len(list(out.glob('*/*.JPEG'))):,} images in {out}")
        return

    parquet = sorted((root / HF_IMAGENET / "data").glob("train-*.parquet"))
    if len(parquet) != 294:
        raise SystemExit(f"found {len(parquet)} of the 294 training files under "
                         f"{root / HF_IMAGENET / 'data'}; download them as the comment "
                         f"above HF_IMAGENET says")

    labels = parquet_labels(parquet)
    print(f"  {len(labels):,} training images over {len(set(labels.values()))} synsets")
    if len(labels) != 1_281_167 or len(set(labels.values())) != 1000:
        raise SystemExit("Expected the complete ImageNet training split")
    for wnid in set(labels.values()):
        (out / wnid).mkdir(parents=True, exist_ok=True)

    rows = resize_parquet(parquet, out, args.size, None, len(labels))
    print(f"  wrote {len(rows):,} images to {out}")

def devkit_labels(devkit: Path) -> dict[str, str]:
    """The WNID of each validation image, from image-net.org's devkit."""
    from scipy.io import loadmat

    with tarfile.open(devkit) as tar:
        meta = tar.extractfile("ILSVRC2012_devkit_t12/data/meta.mat")
        truth = tar.extractfile(
            "ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt")
        if meta is None or truth is None:
            raise SystemExit(f"{devkit} is not a usable ILSVRC2012 devkit")
        synsets = loadmat(io.BytesIO(meta.read()), squeeze_me=True, struct_as_record=False)
        ids = [int(line) for line in truth.read().split()]

    wnid_of = {int(s.ILSVRC2012_ID): str(s.WNID)
               for s in synsets["synsets"] if int(s.ILSVRC2012_ID) <= 1000}
    return {f"ILSVRC2012_val_{index:08d}.JPEG": wnid_of[i] for index, i in enumerate(ids, start=1)}

def hf_name(path: str) -> tuple[str, str]:
    """`ILSVRC2012_val_00000293_n01440764.JPEG` -> (`ILSVRC2012_val_00000293.JPEG`, `n01440764`)."""
    stem, wnid = Path(path).stem.rsplit("_", 1)
    if len(wnid) != 9 or not wnid.startswith("n") or not wnid[1:].isdigit():
        raise ValueError(f"Unexpected ImageNet class in {path}")
    return f"{stem}.JPEG", wnid

def parquet_labels(files: list[Path]) -> dict[str, str]:
    """The WNID of each image, from the names alone; every label number must
    stand for one WNID, or the files are not what they claim."""
    import pyarrow.parquet as pq

    labels: dict[str, str] = {}
    wnid_of_label: dict[int, str] = {}
    for file in files:
        for row in pq.read_table(file, columns=["image.path", "label"]).to_pylist():
            name, wnid = hf_name(row["path"])
            if wnid_of_label.setdefault(row["label"], wnid) != wnid:
                raise SystemExit(f"{file.name}: label {row['label']} names two synsets")
            labels[name] = wnid
    return labels

def choose_subset(labels: dict[str, str], per_class: int, seed: int) -> dict[str, str]:
    """The chosen file names and their WNIDs.

    Deterministic: sorted synsets, sorted members, seeded pick. Same
    arguments give the same subset on any machine, which is what lets the
    manifest mean anything.
    """
    members: dict[str, list[str]] = {}
    for name, wnid in labels.items():
        members.setdefault(wnid, []).append(name)

    chosen: dict[str, str] = {}
    for wnid in sorted(members):
        names = sorted(members[wnid])
        rng = random.Random(f"{seed}:{wnid}")
        keep = names if per_class >= len(names) else rng.sample(names, per_class)
        for name in sorted(keep):
            chosen[name] = wnid
    return chosen

def square(data: bytes, size: int) -> bytes:
    """Resize shortest side then centre crop -- the conventional eval crop."""
    from PIL import Image

    image = Image.open(io.BytesIO(data)).convert("RGB")
    scale = (size * 256 / 224) / min(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)),
                         Image.BILINEAR)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    buffer = io.BytesIO()
    image.crop((left, top, left + size, top + size)).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()

def resize_tar(val_tar: Path, train: Path, size: int, chosen: dict[str, str]) -> list[tuple]:
    """Crop the chosen images of image-net.org's validation archive into train/.

    One pass: the archive is 6.3 GB and streams in name order, so seeking per
    image would cost far more than reading straight through.
    """
    rows = []
    with tarfile.open(val_tar) as tar:
        for member in tar:
            name = Path(member.name).name
            wnid = chosen.get(name)
            source = tar.extractfile(member) if wnid else None
            if source is None:
                continue
            data = square(source.read(), size)
            (train / wnid / name).write_bytes(data)
            rows.append((wnid, name, hashlib.sha256(data).hexdigest()))
            if len(rows) % 5000 == 0:
                print(f"    {len(rows):,}/{len(chosen):,}")
    return rows

def resize_row_group(task: tuple) -> list[tuple]:
    """Crop the wanted images (None: all) of one parquet row group into `out`; a worker's job."""
    import pyarrow.parquet as pq

    file, group, out, size, wanted = task
    rows = []
    for row in pq.ParquetFile(file).read_row_group(group, columns=["image"]).column("image").to_pylist():
        name, wnid = hf_name(row["path"])
        if wanted is not None and name not in wanted:
            continue
        data = square(row["bytes"], size)
        (out / wnid / name).write_bytes(data)
        rows.append((wnid, name, hashlib.sha256(data).hexdigest()))
    return rows

def resize_parquet(files: list[Path], out: Path, size: int, wanted: dict[str, str] | None,
                   total: int) -> list[tuple]:
    """Crop the wanted images (None: all) of the parquet files into out/<wnid>/, one
    row group per task over most of the cores; each task holds about a hundred images."""
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor

    tasks = [(file, group, out, size, wanted)
             for file in files for group in range(pq.ParquetFile(file).num_row_groups)]
    workers = max(1, (os.cpu_count() or 2) - 4)
    rows: list[tuple] = []
    with ProcessPoolExecutor(workers) as pool:
        for done, part in enumerate(pool.map(resize_row_group, tasks), start=1):
            rows.extend(part)
            if done % max(1, len(tasks) // 20) == 0:
                print(f"    {len(rows):,}/{total:,}", flush=True)
    return rows

NC_URL = "https://www.statmt.org/wmt14/training-parallel-nc-v9.tgz"
# The rest of the WMT14 English-German training set, with News Commentary v9.
EUROPARL_URL = "https://www.statmt.org/wmt13/training-parallel-europarl-v7.tgz"
COMMONCRAWL_URL = "https://www.statmt.org/wmt13/training-parallel-commoncrawl.tgz"

def opennn_tokens(text: str) -> list[str]:
    """Exactly what OpenNN's WordLevelTokenizer sees, reproduced here.

    `opennn::tokenize_views` ASCII-lowercases, then emits runs of `isalnum` as
    one token and every `ispunct` character as its own, skipping everything
    else. In the C locale "everything else" includes every non-ASCII byte, so
    German text loses its umlauts and the surrounding word splits -- `aeussert`
    written with the umlaut yields two tokens, not one.

    Reproducing the rule rather than approximating it is the point. Writing the
    corpus already split this way makes OpenNN's own tokeniser idempotent over
    it and lets a whitespace split give PyTorch the identical tokens, so the
    two engines process the same sequence length and the same vocabulary. When
    they did not, OpenNN was doing 158 positions per sequence against PyTorch's
    128 -- 23% more arithmetic, invisible in a throughput number.
    """
    raw = text.encode("utf-8")
    tokens: list[str] = []
    index = 0

    while index < len(raw):
        byte = raw[index]
        character = chr(byte)

        if character.isascii() and character.isalnum():
            start = index
            while index < len(raw):
                nxt = chr(raw[index])
                if not (nxt.isascii() and nxt.isalnum()):
                    break
                index += 1
            tokens.append(raw[start:index].decode("ascii").lower())
        elif character.isascii() and 33 <= byte <= 126 and not character.isalnum():
            tokens.append(character)
            index += 1
        else:
            index += 1

    return tokens

def prepare_transformer(root: Path, args) -> None:
    """`source <TAB> target` pairs, bounded on both axes.

    Capacity depends on the corpus only through the derived vocabulary and the
    sequence lengths, so both are capped: `--max-tokens` bounds the padded
    length every engine builds, and `--max-pairs` keeps the per-trial corpus
    load small, since every fresh-process trial re-reads it.
    """
    out = root / "wmt14"
    pairs = out / "wmt14_pairs.txt"
    if pairs.exists() and not args.force:
        print(f"  have {pairs.name}")
        return

    archive = fetch(NC_URL, out / "raw" / "training-parallel-nc-v9.tgz")
    english, german = read_de_en(archive, "news-commentary-v9.de-en")

    out.mkdir(parents=True, exist_ok=True)
    partial = pairs.with_suffix(".part")
    with open(partial, "w", encoding="utf-8") as handle:
        kept = write_pairs(handle, english, german, args.max_tokens, args.max_pairs)
    partial.replace(pairs)

    print(f"  wrote {kept:,} pairs to {pairs}")

def prepare_transformer_full(root: Path, args) -> None:
    """The whole WMT14 English-German training set: Europarl v7, Common Crawl
    and News Commentary v9, about 4.5 million pairs, framed as the default
    corpus is. `--max-pairs` is ignored; take a prefix of the file for a
    shorter epoch."""
    out = root / "wmt14"
    pairs = out / "wmt14_full_pairs.txt"
    if pairs.exists() and not args.force:
        print(f"  have {pairs.name}")
        return

    sources = [(EUROPARL_URL, "training-parallel-europarl-v7.tgz", "europarl-v7.de-en"),
               (COMMONCRAWL_URL, "training-parallel-commoncrawl.tgz", "commoncrawl.de-en"),
               (NC_URL, "training-parallel-nc-v9.tgz", "news-commentary-v9.de-en")]
    archives = [(fetch(url, out / "raw" / name), stem) for url, name, stem in sources]

    out.mkdir(parents=True, exist_ok=True)
    partial = pairs.with_suffix(".part")
    kept = 0
    with open(partial, "w", encoding="utf-8") as handle:
        for archive, stem in archives:
            english, german = read_de_en(archive, stem)
            written = write_pairs(handle, english, german, args.max_tokens, 0)
            print(f"  {stem}: {written:,} pairs")
            kept += written
    partial.rename(pairs)

    print(f"  wrote {kept:,} pairs to {pairs}")

def read_de_en(archive: Path, stem: str) -> tuple[str, str]:
    """The English and German sides of one parallel corpus in a WMT archive."""
    english = german = None
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if member.name.endswith(f"{stem}.en"):
                english = tar.extractfile(member).read().decode("utf-8", "replace")
            elif member.name.endswith(f"{stem}.de"):
                german = tar.extractfile(member).read().decode("utf-8", "replace")

    if english is None or german is None:
        raise SystemExit(f"{archive} did not contain the {stem} pair files")
    return english, german

def write_pairs(handle, english: str, german: str, max_tokens: int, max_pairs: int) -> int:
    """Write the usable pairs as `source <TAB> target` lines; return how many."""
    kept = 0
    # splitlines() would also break on VT, FF, NEL and U+2028, which occur
    # inside natural prose and would silently misalign the two sides
    # against each other from that point on. Only newlines separate records.
    for en_line, de_line in zip(english.removesuffix("\n").split("\n"),
                                german.removesuffix("\n").split("\n"), strict=True):
        en, de = en_line.strip(), de_line.strip()
        if not en or not de or "\t" in en or "\t" in de:
            continue

        # TextDataset reads this file with CSV quote semantics, so an
        # unterminated double quote swallows the tab and the record then
        # "does not contain exactly two fields". Natural prose has
        # unbalanced quotes routinely -- a sentence opening with one and
        # closing with a typographic one, for instance -- so those pairs
        # are dropped rather than rewritten, preserving the source text
        # of every surviving pair.
        if en.count('"') % 2 or de.count('"') % 2:
            continue
        # Pre-tokenised with OpenNN's own rule, so both engines agree on
        # the token stream, and truncated after tokenising so the cap
        # bounds what the model actually sees.
        en_tokens = opennn_tokens(en)[:max_tokens]
        de_tokens = opennn_tokens(de)[:max_tokens]
        if not en_tokens or not de_tokens:
            continue

        # The cap can cut a closing quote off, and a field left with an open
        # one runs on into the next lines; check what is written, too.
        source, target = ' '.join(en_tokens), ' '.join(de_tokens)
        if source.count('"') % 2 or target.count('"') % 2:
            continue

        handle.write(f"{source}\t{target}\n")
        kept += 1
        if max_pairs and kept >= max_pairs:
            break

    return kept

# --------------------------------------------------------------------------
# lstm -- Beijing PM2.5
# --------------------------------------------------------------------------

PM25_URL = "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip"

PM25_COLUMNS = ("year", "month", "day", "hour", "DEWP", "TEMP", "PRES",
                "Iws", "Is", "Ir", "cbwd_NE", "cbwd_NW", "cbwd_SE", "cbwd_cv", "pm2_5")

def prepare_lstm(root: Path, args) -> None:
    """Hourly Beijing PM2.5, one-hot wind direction, target last.

    The raw series has gaps in pm2.5, which are linearly interpolated rather
    than dropped: dropping them would silently change the sampling interval
    the recurrent model sees, which is the one thing a forecasting benchmark
    must keep constant.
    """
    out = root / "beijing_pm25"
    prepared = out / "beijing_pm25_forecasting.csv"
    if prepared.exists() and not args.force:
        print(f"  have {prepared.name}")
        return

    archive = fetch(PM25_URL, out / "raw" / "beijing_pm25_uci.zip")
    with zipfile.ZipFile(archive) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        raw_rows = list(csv.DictReader(io.StringIO(zf.read(name).decode("utf-8", "replace"))))

    directions = ("NE", "NW", "SE", "cv")
    values = [None if row["pm2.5"] in ("NA", "") else float(row["pm2.5"]) for row in raw_rows]

    # Linear interpolation across gaps, holding the endpoints flat.
    known = [i for i, v in enumerate(values) if v is not None]
    if not known:
        raise SystemExit("no pm2.5 readings in the raw file")
    for i, value in enumerate(values):
        if value is not None:
            continue
        before = max((k for k in known if k < i), default=None)
        after = min((k for k in known if k > i), default=None)
        if before is None:
            values[i] = values[after]
        elif after is None:
            values[i] = values[before]
        else:
            span = after - before
            values[i] = values[before] + (values[after] - values[before]) * (i - before) / span

    out.mkdir(parents=True, exist_ok=True)
    with open(prepared, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PM25_COLUMNS)
        for row, pm25 in zip(raw_rows, values):
            one_hot = [1 if row["cbwd"] == d else 0 for d in directions]
            writer.writerow([row["year"], row["month"], row["day"], row["hour"],
                             row["DEWP"], row["TEMP"], row["PRES"],
                             row["Iws"], row["Is"], row["Ir"], *one_hot,
                             f"{pm25:g}"])

    print(f"  wrote {len(raw_rows):,} hourly rows to {prepared}")

ELECTRICITY_URL = ("https://archive.ics.uci.edu/static/public/321/"
                   "electricityloaddiagrams20112014.zip")

def prepare_lstm_electricity(root: Path, args) -> None:
    """UCI ElectricityLoadDiagrams20112014: the load of 370 clients every 15
    minutes over 2011-2014, 140,256 rows, the last client's load the target.

    Readings stay at their native 15 minutes, with no gaps to fill. A client
    whose load never changes is dropped, as OpenNN's loader would drop the
    constant column, so both engines see the same inputs.
    """
    out = root / "electricity"
    prepared = out / "electricity_forecasting.csv"
    if prepared.exists() and not args.force:
        print(f"  have {prepared.name}")
        return

    archive = fetch(ELECTRICITY_URL, out / "raw" / "electricityloaddiagrams20112014.zip")
    with zipfile.ZipFile(archive) as zf:
        name = next(n for n in zf.namelist() if Path(n).name == "LD2011_2014.txt")
        text = zf.read(name).decode("utf-8", "replace")

    # Semicolon separated, decimal commas, the timestamp first.
    rows = [line.split(";") for line in text.split("\n") if line.strip()]
    header = [field.strip('"') for field in rows[0][1:]]
    readings = [[field.replace(",", ".") for field in row[1:]] for row in rows[1:]]
    if any(len(row) != len(header) for row in readings):
        raise SystemExit(f"{name}: rows of different widths")

    varying = [column for column in range(len(header))
               if len({float(row[column]) for row in readings}) > 1]

    out.mkdir(parents=True, exist_ok=True)
    with open(prepared, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([header[column] for column in varying])
        for row in readings:
            writer.writerow([row[column] for column in varying])

    print(f"  wrote {len(readings):,} rows of {len(varying)} clients "
          f"({len(header) - len(varying)} constant dropped) to {prepared}")


FAMILIES = {
    "dense": prepare_dense,
    "cnn": prepare_cnn,
    "transformer": prepare_transformer,
    "lstm": prepare_lstm,
}

# Larger datasets, prepared only when named: "all" stays the four above.
LARGE = {
    "cnn-full": prepare_cnn_full,
    "transformer-full": prepare_transformer_full,
    "lstm-electricity": prepare_lstm_electricity,
}

def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("quality", "applications"):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
        if sys.argv[1] == "quality":
            from quality_data import main as prepare_specialized
        else:
            from prepare_applications import main as prepare_specialized
        return prepare_specialized(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="Additional entry points: prepare.py quality --help; prepare.py applications --help")
    parser.add_argument("family", nargs="+", choices=sorted(FAMILIES) + sorted(LARGE) + ["all"])
    parser.add_argument("--data-root", type=Path, default=BENCH_DATA)
    parser.add_argument("--force", action="store_true", help="rebuild even if present")
    parser.add_argument("--train-rows", type=int, default=10_500_000, help="dense")
    parser.add_argument("--per-class", type=int, default=50, help="cnn")
    parser.add_argument("--size", type=int, default=224, help="cnn")
    parser.add_argument("--seed", type=int, default=42, help="cnn")
    parser.add_argument("--max-pairs", type=int, default=200_000, help="transformer")
    parser.add_argument("--max-tokens", type=int, default=128, help="transformer")
    args = parser.parse_args()

    wanted = sorted(FAMILIES) if "all" in args.family else args.family
    for family in wanted:
        print(f"{family}:")
        {**FAMILIES, **LARGE}[family](args.data_root, args)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
