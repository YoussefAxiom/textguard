"""textguard train|evaluate|predict."""

from __future__ import annotations

import argparse
import json
import sys

from .evaluate import cross_validate, load_dataset, train_pipeline
from .model import LogisticRegression, NaiveBayes, Pipeline


def model_factory(name: str):
    return NaiveBayes if name == "naive-bayes" else LogisticRegression


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="textguard", description="Spam classifier from scratch.")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("train", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data", required=True, help="tab-separated label<TAB>text file")
        cmd.add_argument("--model", choices=["naive-bayes", "logistic-regression"], default="naive-bayes")
        cmd.add_argument("--folds", type=int, default=5)
        cmd.add_argument("--min-df", type=int, default=2)
        cmd.add_argument("--no-bigrams", action="store_true")
        if name == "train":
            cmd.add_argument("--out", required=True, help="where to write the model JSON")

    predict = sub.add_parser("predict")
    predict.add_argument("--model", required=True, help="model JSON written by train")
    predict.add_argument("--text", help="a message to classify")
    predict.add_argument("--file", help="a file with one message per line")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "evaluate":
        texts, labels = load_dataset(args.data)
        metrics = cross_validate(
            texts, labels, lambda: model_factory(args.model)(),
            k=args.folds, min_df=args.min_df, use_bigrams=not args.no_bigrams,
        )
        print(json.dumps({"model": args.model, "folds": args.folds, **metrics.as_dict()}, indent=2))
        return 0

    if args.command == "train":
        texts, labels = load_dataset(args.data)
        pipeline = train_pipeline(
            texts, labels, lambda: model_factory(args.model)(),
            min_df=args.min_df, use_bigrams=not args.no_bigrams,
        )
        pipeline.save(args.out)
        print(f"trained {args.model} on {len(texts)} messages, "
              f"{len(pipeline.vocabulary.index)} features -> {args.out}")
        return 0

    pipeline = Pipeline.load(args.model)
    messages: list[str] = []
    if args.text:
        messages.append(args.text)
    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            messages.extend(line.strip() for line in handle if line.strip())
    if not messages:
        print("error: pass --text or --file", file=sys.stderr)
        return 2

    for message in messages:
        label = pipeline.predict(message)
        score = pipeline.decision(message)
        print(json.dumps({"label": "spam" if label == 1 else "ham",
                          "score": round(score, 3),
                          "text": message[:120]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
