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


def pairs_of(path):
    """The (source, target) token lists of each line of a prepared corpus."""
    with open(path, encoding="utf-8", newline="") as stream:
        for source, target in csv.reader(stream, delimiter="\t"):
            yield source.split(), target.split()


def vocabulary_of(counts):
    """TextDataset's vocabulary: the most frequent tokens, ties by token, after the 4 specials."""
    words = sorted(counts, key=lambda token: (-counts[token], token))[:20_000 - 4]
    return {word: i + 4 for i, word in enumerate(words)}


def encode(tokens, row, document, vocabulary):
    ids = [2, *(vocabulary.get(word, 1) for word in document), 3]
    tokens[row, :len(ids)] = ids


def load_corpus(path):
    """Two passes over the file -- count, then encode -- so a corpus of millions of
    pairs never holds every token as a Python string."""
    print(f"dataset_opened={Path(path).resolve()}", flush=True)
    source_counts, target_counts = Counter(), Counter()
    samples = source_length = target_length = 0
    for source, target in pairs_of(path):
        source_counts.update(source)
        target_counts.update(target)
        source_length = max(source_length, len(source))
        target_length = max(target_length, len(target))
        samples += 1

    source_vocabulary, target_vocabulary = vocabulary_of(source_counts), vocabulary_of(target_counts)
    del source_counts, target_counts
    source = np.zeros((samples, source_length + 2), dtype=np.int32)
    framed_target = np.zeros((samples, target_length + 2), dtype=np.int32)
    for row, (source_document, target_document) in enumerate(pairs_of(path)):
        encode(source, row, source_document, source_vocabulary)
        encode(framed_target, row, target_document, target_vocabulary)

    source_vocab, target_vocab = len(source_vocabulary) + 4, len(target_vocabulary) + 4
    print(f"samples={len(source)} sequence={source.shape[1]} decoder_sequence={framed_target.shape[1] - 1}"
          f" input_vocab={source_vocab} target_vocab={target_vocab}", flush=True)
    return TranslationCorpus(source, framed_target[:, :-1], framed_target[:, 1:], source_vocab, target_vocab)
