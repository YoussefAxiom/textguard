"""Tests: tokenisation, features, both models, metrics and the CLI.

No network and no big data: a tiny fixture is enough to check the maths.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from textguard.cli import main as cli_main
from textguard.evaluate import (
    Metrics,
    confusion,
    cross_validate,
    load_dataset,
    stratified_folds,
    train_pipeline,
)
from textguard.features import Vocabulary, featurize
from textguard.model import LogisticRegression, NaiveBayes, Pipeline
from textguard.tokenize import ngrams, tokenize

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "small.tsv")


class TokenizeTests(unittest.TestCase):
    def test_placeholders_replace_numbers_and_urls(self):
        tokens = tokenize("Win $500 now, visit www.example.com or call 08001234567")
        self.assertIn("__money__", tokens)
        self.assertIn("__url__", tokens)
        self.assertIn("__longnumber__", tokens)

    def test_stopwords_are_dropped(self):
        self.assertNotIn("the", tokenize("the prize is for you"))

    def test_bigrams_join_with_underscore(self):
        self.assertEqual(ngrams(["a", "b", "c"], 2), ["a_b", "b_c"])

    def test_tfidf_values_match_the_formula_in_the_readme(self):
        # 1 + log(count/total + 1) times log((1 + N)/(1 + df)) + 1, L2-normalised.
        # Pinned on a three-document corpus so the README and the code stay equal.
        vocab = Vocabulary().build(["free entry", "free money"], min_df=1, use_bigrams=True)
        vector = vocab.transform("free free entry", use_bigrams=True)
        by_feature = {feature: vector[index] for feature, index in vocab.index.items() if index in vector}

        self.assertAlmostEqual(1.0, sum(v * v for v in vector.values()), places=9)
        self.assertAlmostEqual(0.500491, by_feature["free"], places=6)
        self.assertAlmostEqual(0.612172, by_feature["entry"], places=6)
        self.assertAlmostEqual(0.612172, by_feature["free_entry"], places=6)

    def test_featurize_includes_words_and_bigrams(self):
        features = featurize("free entry", use_bigrams=True)
        self.assertIn("free", features)
        self.assertIn("free_entry", features)


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            "free prize claim now",
            "free entry win prize",
            "meeting at noon tomorrow",
            "lunch tomorrow with team",
        ]
        self.vocab = Vocabulary().build(self.docs, min_df=2, use_bigrams=False)

    def test_min_df_filters_rare_terms(self):
        self.assertIn("free", self.vocab.index)
        self.assertNotIn("lunch", self.vocab.index)  # appears once

    def test_transform_is_normalised(self):
        vector = self.vocab.transform("free prize", use_bigrams=False)
        norm = sum(v * v for v in vector.values()) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_unknown_text_gives_empty_vector(self):
        self.assertEqual(self.vocab.transform("zzz qqq", use_bigrams=False), {})

    def test_round_trip(self):
        restored = Vocabulary.from_dict(self.vocab.as_dict())
        self.assertEqual(restored.index, self.vocab.index)
        self.assertEqual(restored.documents, self.vocab.documents)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.texts = [
            "free prize claim now",
            "free entry win prize",
            "claim your free money",
            "meeting at noon tomorrow",
            "lunch tomorrow with team",
            "see you at the office",
        ]
        self.labels = [1, 1, 1, 0, 0, 0]

    def test_naive_bayes_separates_a_toy_corpus(self):
        pipeline = train_pipeline(self.texts, self.labels, NaiveBayes, min_df=1, use_bigrams=False)
        self.assertEqual(pipeline.predict("claim your free prize"), 1)
        self.assertEqual(pipeline.predict("meeting tomorrow at the office"), 0)

    def test_logistic_regression_separates_a_toy_corpus(self):
        pipeline = train_pipeline(self.texts, self.labels, LogisticRegression, min_df=1, use_bigrams=False)
        self.assertEqual(pipeline.predict("free money prize"), 1)
        self.assertEqual(pipeline.predict("team lunch office"), 0)

    def test_naive_bayes_save_load_round_trip(self):
        pipeline = train_pipeline(self.texts, self.labels, NaiveBayes, min_df=1, use_bigrams=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.json")
            pipeline.save(path)
            restored = Pipeline.load(path)
        self.assertEqual(restored.predict("free prize"), pipeline.predict("free prize"))

    def test_logistic_regression_save_load_round_trip(self):
        pipeline = train_pipeline(self.texts, self.labels, LogisticRegression, min_df=1, use_bigrams=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.json")
            pipeline.save(path)
            restored = Pipeline.load(path)
        self.assertEqual(restored.predict("office meeting"), pipeline.predict("office meeting"))

    def test_decision_is_a_log_odds(self):
        pipeline = train_pipeline(self.texts, self.labels, NaiveBayes, min_df=1, use_bigrams=False)
        self.assertGreater(pipeline.decision("free prize"), 0)
        self.assertLess(pipeline.decision("office meeting"), 0)


class MetricsTests(unittest.TestCase):
    def test_counts_and_scores(self):
        metrics = confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
        self.assertEqual((metrics.true_positive, metrics.false_positive), (2, 1))
        self.assertEqual((metrics.true_negative, metrics.false_negative), (1, 1))
        self.assertAlmostEqual(metrics.precision, 2 / 3, places=6)
        self.assertAlmostEqual(metrics.recall, 2 / 3, places=6)
        self.assertAlmostEqual(metrics.accuracy, 3 / 5, places=6)

    def test_zero_division_is_safe(self):
        metrics = Metrics(0, 0, 0, 0)
        self.assertEqual((metrics.precision, metrics.recall, metrics.f1, metrics.accuracy), (0, 0, 0, 0))

    def test_stratified_folds_keep_the_balance(self):
        labels = [1] * 10 + [0] * 40
        folds = stratified_folds(labels, 5, seed=3)
        self.assertEqual(len(folds), 5)
        positives = [sum(1 for i in fold if labels[i] == 1) for fold in folds]
        self.assertEqual(positives, [2, 2, 2, 2, 2])
        seen = sorted(i for fold in folds for i in fold)
        self.assertEqual(seen, list(range(50)))  # every index exactly once

    def test_cross_validation_runs_end_to_end(self):
        texts = ["free prize"] * 6 + ["office meeting"] * 6
        labels = [1] * 6 + [0] * 6
        metrics = cross_validate(texts, labels, NaiveBayes, k=3, min_df=1, use_bigrams=False)
        self.assertEqual(metrics.true_positive + metrics.false_negative, 6)
        self.assertGreaterEqual(metrics.accuracy, 0.9)


class DatasetTests(unittest.TestCase):
    def test_fixture_parses_into_texts_and_labels(self):
        texts, labels = load_dataset(FIXTURE)
        self.assertEqual(len(texts), len(labels))
        self.assertEqual(set(labels), {0, 1})


class CliTests(unittest.TestCase):
    def test_train_then_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "model.json")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli_main(["train", "--data", FIXTURE, "--out", model_path,
                                 "--min-df", "1", "--no-bigrams"])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(model_path))

            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli_main(["predict", "--model", model_path, "--text", "free prize win"])
            self.assertEqual(code, 0)
            payload = json.loads(buffer.getvalue().strip().splitlines()[-1])
            self.assertIn(payload["label"], {"spam", "ham"})
            self.assertIn("score", payload)

    def test_evaluate_prints_metrics(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli_main(["evaluate", "--data", FIXTURE, "--folds", "3", "--min-df", "1"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertIn("f1", payload)
        self.assertIn("accuracy", payload)

    def test_predict_without_input_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "model.json")
            with redirect_stdout(io.StringIO()):
                cli_main(["train", "--data", FIXTURE, "--out", model_path, "--min-df", "1"])
            code = cli_main(["predict", "--model", model_path])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
