"""Metrics and cross-validation, computed by hand."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .features import Vocabulary
from .model import LogisticRegression, NaiveBayes, Pipeline


@dataclass
class Metrics:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @property
    def accuracy(self) -> float:
        total = self.true_positive + self.false_positive + self.true_negative + self.false_negative
        return (self.true_positive + self.true_negative) / total if total else 0.0

    @property
    def precision(self) -> float:
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "true_negative": self.true_negative,
            "false_negative": self.false_negative,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def confusion(predictions: Sequence[int], labels: Sequence[int], positive: int = 1) -> Metrics:
    tp = fp = tn = fn = 0
    for predicted, actual in zip(predictions, labels):
        if predicted == positive and actual == positive:
            tp += 1
        elif predicted == positive and actual != positive:
            fp += 1
        elif predicted != positive and actual == positive:
            fn += 1
        else:
            tn += 1
    return Metrics(tp, fp, tn, fn)


def stratified_folds(labels: Sequence[int], k: int, seed: int = 1) -> list[list[int]]:
    """Split indices into k folds that keep the class balance of the whole set."""
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)

    folds: list[list[int]] = [[] for _ in range(k)]
    for label, indices in by_label.items():
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % k].append(index)
    for fold in folds:
        fold.sort()
    return folds


def cross_validate(texts: Sequence[str], labels: Sequence[int], model_factory, k: int = 5,
                   seed: int = 1, min_df: int = 2, use_bigrams: bool = True) -> Metrics:
    """Train on k-1 folds, predict the held-out fold, and pool the predictions."""
    folds = stratified_folds(labels, k, seed)
    predictions: list[int] = []
    truth: list[int] = []

    for fold_index in range(k):
        test_indices = set(folds[fold_index])
        train_texts = [t for i, t in enumerate(texts) if i not in test_indices]
        train_labels = [l for i, l in enumerate(labels) if i not in test_indices]
        test_texts = [t for i, t in enumerate(texts) if i in test_indices]
        test_labels = [l for i, l in enumerate(labels) if i in test_indices]

        vocabulary = Vocabulary().build(train_texts, min_df=min_df, use_bigrams=use_bigrams)
        train_vectors = [vocabulary.transform(t, use_bigrams) for t in train_texts]
        model = model_factory()
        model.fit(train_vectors, train_labels, len(vocabulary.index))
        pipeline = Pipeline(vocabulary=vocabulary, model=model, use_bigrams=use_bigrams)

        predictions.extend(pipeline.predict(t) for t in test_texts)
        truth.extend(test_labels)

    return confusion(predictions, truth)


def train_pipeline(texts: Sequence[str], labels: Sequence[int], model_factory,
                   min_df: int = 2, use_bigrams: bool = True) -> Pipeline:
    vocabulary = Vocabulary().build(texts, min_df=min_df, use_bigrams=use_bigrams)
    vectors = [vocabulary.transform(t, use_bigrams) for t in texts]
    model = model_factory()
    model.fit(vectors, labels, len(vocabulary.index))
    return Pipeline(vocabulary=vocabulary, model=model, use_bigrams=use_bigrams)


def load_dataset(path: str) -> tuple[list[str], list[int]]:
    """Reads a tab-separated file of `label<TAB>text`, the shape of the SMS corpus."""
    texts: list[str] = []
    labels: list[int] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            label, text = line.split("\t", 1)
            label = label.strip().lower()
            if label not in {"ham", "spam"}:
                continue
            texts.append(text)
            labels.append(1 if label == "spam" else 0)
    return texts, labels
