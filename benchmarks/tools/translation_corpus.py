# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

"""Encode prepared WMT pairs with the same two vocabularies and framing as TextDataset."""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TranslationCorpus:
    source: np.ndarray
    decoder: np.ndarray
    target: np.ndarray
    source_vocabulary: int
    target_vocabulary: int


def encode_column(documents):
    counts = Counter(token for document in documents for token in document)
    words = sorted(counts, key=lambda token: (-counts[token], token))[:20_000 - 4]
    vocabulary = {word: i + 4 for i, word in enumerate(words)}
    tokens = np.zeros((len(documents), max(map(len, documents)) + 2), dtype=np.int32)
    for i, document in enumerate(documents):
        ids = [2, *(vocabulary.get(word, 1) for word in document), 3]
        tokens[i, :len(ids)] = ids
    return tokens, len(vocabulary) + 4


def load_corpus(path):
    print(f"dataset_opened={Path(path).resolve()}", flush=True)
    with open(path, encoding="utf-8", newline="") as stream:
        pairs = [(source.split(), target.split()) for source, target in csv.reader(stream, delimiter="\t")]
    sources, targets = zip(*pairs)
    source, source_vocab = encode_column(sources)
    framed_target, target_vocab = encode_column(targets)
    print(f"samples={len(source)} sequence={source.shape[1]} decoder_sequence={framed_target.shape[1] - 1}"
          f" input_vocab={source_vocab} target_vocab={target_vocab}", flush=True)
    return TranslationCorpus(source, framed_target[:, :-1], framed_target[:, 1:], source_vocab, target_vocab)
