"""Vocabulary and TF-IDF, implemented over plain dicts.

No numpy: a few thousand short messages do not need it, and keeping the maths
visible is the point of this project.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .tokenize import ngrams, tokenize


def featurize(text: str, use_bigrams: bool = True) -> list[str]:
    tokens = tokenize(text)
    features = list(tokens)
    if use_bigrams:
        features.extend(ngrams(tokens, 2))
    return features


@dataclass
class Vocabulary:
    index: dict[str, int] = field(default_factory=dict)
    document_frequency: Counter = field(default_factory=Counter)
    documents: int = 0

    def build(self, documents: Sequence[str], min_df: int = 2, use_bigrams: bool = True) -> "Vocabulary":
        self.index.clear()
        self.document_frequency.clear()
        self.documents = len(documents)
        for text in documents:
            for feature in set(featurize(text, use_bigrams)):
                self.document_frequency[feature] += 1
        kept = [f for f, n in self.document_frequency.items() if n >= min_df]
        kept.sort(key=lambda f: (-self.document_frequency[f], f))
        self.index = {feature: i for i, feature in enumerate(kept)}
        return self

    def transform(self, text: str, use_bigrams: bool = True) -> dict[int, float]:
        """Sublinear TF-IDF over the kept vocabulary, L2-normalised."""
        counts = Counter(f for f in featurize(text, use_bigrams) if f in self.index)
        if not counts:
            return {}
        total = sum(counts.values())
        vector: dict[int, float] = {}
        for feature, count in counts.items():
            tf = 1.0 + math.log(count / total + 1.0)
            df = self.document_frequency.get(feature, 0) or 1
            idf = math.log((1 + self.documents) / (1 + df)) + 1.0
            vector[self.index[feature]] = tf * idf
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {i: v / norm for i, v in vector.items()}

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "document_frequency": dict(self.document_frequency),
            "documents": self.documents,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        vocab = cls()
        vocab.index = {k: int(v) for k, v in data["index"].items()}
        vocab.document_frequency = Counter({k: int(v) for k, v in data["document_frequency"].items()})
        vocab.documents = int(data["documents"])
        return vocab
