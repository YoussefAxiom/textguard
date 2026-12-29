"""Two classifiers, both written out in full: multinomial Naive Bayes and
logistic regression trained with SGD. No ML libraries, so the arithmetic is
readable and testable."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Sequence

from .features import Vocabulary


class NaiveBayes:
    """Multinomial NB over TF-IDF vectors with Laplace smoothing."""

    name = "naive-bayes"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.log_prior: dict[int, float] = {}
        self.log_likelihood: dict[int, dict[int, float]] = {}
        self.labels: list[int] = []

    def fit(self, vectors: Sequence[dict[int, float]], labels: Sequence[int], n_features: int) -> "NaiveBayes":
        self.labels = sorted(set(labels))
        totals = {label: 0.0 for label in self.labels}
        sums: dict[int, dict[int, float]] = {label: {} for label in self.labels}
        counts = {label: 0 for label in self.labels}

        for vector, label in zip(vectors, labels):
            counts[label] += 1
            for index, value in vector.items():
                sums[label][index] = sums[label].get(index, 0.0) + value
                totals[label] += value

        n = len(labels)
        for label in self.labels:
            self.log_prior[label] = math.log(counts[label] / n)
            denominator = totals[label] + self.alpha * n_features
            self.log_likelihood[label] = {
                index: math.log((sums[label].get(index, 0.0) + self.alpha) / denominator)
                for index in range(n_features)
            }
        return self

    def decision(self, vector: dict[int, float]) -> float:
        """Log-odds of the positive class (the last label)."""
        negative, positive = self.labels[0], self.labels[-1]
        score_positive = self.log_prior[positive]
        score_negative = self.log_prior[negative]
        for index, value in vector.items():
            score_positive += value * self.log_likelihood[positive].get(index, -20.0)
            score_negative += value * self.log_likelihood[negative].get(index, -20.0)
        return score_positive - score_negative

    def predict(self, vector: dict[int, float]) -> int:
        return self.labels[-1] if self.decision(vector) > 0 else self.labels[0]

    def save(self) -> dict:
        return {
            "kind": self.name,
            "alpha": self.alpha,
            "labels": self.labels,
            "log_prior": {str(k): v for k, v in self.log_prior.items()},
            "log_likelihood": {str(k): v for k, v in self.log_likelihood.items()},
        }

    @classmethod
    def load(cls, data: dict) -> "NaiveBayes":
        model = cls(alpha=float(data.get("alpha", 1.0)))
        model.labels = [int(x) for x in data["labels"]]
        model.log_prior = {int(k): float(v) for k, v in data["log_prior"].items()}
        model.log_likelihood = {
            int(k): {int(i): float(w) for i, w in weights.items()}
            for k, weights in data["log_likelihood"].items()
        }
        return model


class LogisticRegression:
    """Binary logistic regression trained with SGD and L2 regularisation."""

    name = "logistic-regression"

    def __init__(self, learning_rate: float = 0.1, epochs: int = 12, l2: float = 1e-4,
                 seed: int = 1) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: dict[int, float] = {}
        self.bias = 0.0
        self.labels: list[int] = [0, 1]

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def fit(self, vectors: Sequence[dict[int, float]], labels: Sequence[int],
            n_features: int) -> "LogisticRegression":
        self.labels = sorted(set(labels))
        positive = self.labels[-1]
        y = [1 if label == positive else 0 for label in labels]
        self.weights = {}
        self.bias = 0.0
        rng = random.Random(self.seed)
        order = list(range(len(vectors)))

        for epoch in range(self.epochs):
            rng.shuffle(order)
            rate = self.learning_rate / (1.0 + epoch)
            for i in order:
                vector = vectors[i]
                z = self.bias + sum(self.weights.get(j, 0.0) * v for j, v in vector.items())
                error = self._sigmoid(z) - y[i]
                self.bias -= rate * error
                for index, value in vector.items():
                    gradient = error * value + self.l2 * self.weights.get(index, 0.0)
                    self.weights[index] = self.weights.get(index, 0.0) - rate * gradient
        return self

    def decision(self, vector: dict[int, float]) -> float:
        z = self.bias + sum(self.weights.get(j, 0.0) * v for j, v in vector.items())
        return z

    def predict(self, vector: dict[int, float]) -> int:
        return self.labels[-1] if self._sigmoid(self.decision(vector)) >= 0.5 else self.labels[0]

    def save(self) -> dict:
        return {
            "kind": self.name,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "seed": self.seed,
            "bias": self.bias,
            "weights": {str(k): v for k, v in self.weights.items()},
            "labels": self.labels,
        }

    @classmethod
    def load(cls, data: dict) -> "LogisticRegression":
        model = cls(
            learning_rate=float(data.get("learning_rate", 0.1)),
            epochs=int(data.get("epochs", 12)),
            l2=float(data.get("l2", 1e-4)),
            seed=int(data.get("seed", 1)),
        )
        model.bias = float(data.get("bias", 0.0))
        model.weights = {int(k): float(v) for k, v in data["weights"].items()}
        model.labels = [int(x) for x in data["labels"]]
        return model


@dataclass
class Pipeline:
    """Vocabulary + classifier, saved together as one JSON file."""

    vocabulary: Vocabulary = field(default_factory=Vocabulary)
    model: object | None = None
    use_bigrams: bool = True

    def predict(self, text: str) -> int:
        vector = self.vocabulary.transform(text, self.use_bigrams)
        return self.model.predict(vector)  # type: ignore[union-attr]

    def decision(self, text: str) -> float:
        vector = self.vocabulary.transform(text, self.use_bigrams)
        return self.model.decision(vector)  # type: ignore[union-attr]

    def save(self, path: str) -> None:
        payload = {
            "version": 1,
            "use_bigrams": self.use_bigrams,
            "vocabulary": self.vocabulary.as_dict(),
            "model": self.model.save(),  # type: ignore[union-attr]
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    @classmethod
    def load(cls, path: str) -> "Pipeline":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        model_data = payload["model"]
        model = NaiveBayes.load(model_data) if model_data["kind"] == "naive-bayes" else LogisticRegression.load(model_data)
        return cls(
            vocabulary=Vocabulary.from_dict(payload["vocabulary"]),
            model=model,
            use_bigrams=bool(payload.get("use_bigrams", True)),
        )
