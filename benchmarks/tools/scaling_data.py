# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Build deterministic subsets for scaling, leaving the full datasets untouched."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile


def prefix(source: Path, destination: Path, rows: int) -> None:
    with source.open("rb") as stream, NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            for _ in range(rows):
                line = stream.readline()
                if not line:
                    raise ValueError(f"{source} has fewer than {rows} rows")
                out.write(line)
            out.close()
            if destination.exists():
                with destination.open("rb") as old, temporary.open("rb") as new:
                    if hashlib.file_digest(old, "sha256").digest() != hashlib.file_digest(new, "sha256").digest():
                        raise ValueError(f"Existing subset differs: {destination}. Use a fresh directory.")
            else:
                temporary.rename(destination)
        finally:
            temporary.unlink(missing_ok=True)


def images(source: Path, destination: Path) -> None:
    classes = sorted(p for p in source.glob("n*") if p.is_dir())
    if len(classes) != 1000:
        raise ValueError(f"Expected 1000 classes in {source}")
    for i, folder in enumerate(classes):
        target = destination / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for picture in sorted(folder.glob("*.JPEG"))[:2 if i < 24 else 1]:
            link = target / picture.name
            if not link.exists():
                link.symlink_to(picture.resolve(strict=True))
            if not link.samefile(picture):
                raise ValueError(f"Unexpected image: {link}")
    if len(list(destination.glob("*/*.JPEG"))) != 1024:
        raise ValueError(f"Expected 1024 images in {destination}")


def prepare(family: str, root: Path, destination: Path, samples: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if family == "cnn":
        images(root / "imagenet_subset/train", destination)
    elif family == "dense":
        prefix(root / "higgs/higgs_train.csv", destination, samples)
    elif family == "lstm":
        # CSV header and the 24 time steps preceding the first target.
        prefix(root / "electricity/electricity_forecasting.csv", destination, samples + 25)
    elif family == "transformer":
        prefix(root / "wmt14/wmt14_pairs.txt", destination, samples)
