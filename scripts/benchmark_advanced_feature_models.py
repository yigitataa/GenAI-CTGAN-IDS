#!/usr/bin/env python3
"""
Benchmark models using advanced engineered features generated from raw train/test CSVs.

This is the companion script for advanced_feature_analysis.py. It does not require
train_features.csv/test_features.csv, because advanced selected features may not exist
inside those older feature files.

Usage after running advanced_feature_analysis.py:
    python3 benchmark_advanced_feature_models.py train.csv test.csv \
      --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
      --full-data \
      --metrics-out advanced_full_metrics.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from advanced_feature_analysis import sniff_sep, transform_chunk
from benchmark_multiclass_models import build_models, evaluate_model, format_int


def load_selected_features(path: Path | None) -> list[str] | None:
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["selected_features"]


def read_raw_feature_data(
    csv_path: Path,
    target: str,
    selected_features: list[str] | None,
    max_per_class: int,
    chunksize: int,
    encoding: str,
    sep: str,
    seed: int,
) -> pd.DataFrame:
    if max_per_class <= 0:
        return read_full_raw_feature_data(csv_path, target, selected_features, chunksize, encoding, sep)
    return sample_raw_feature_data(csv_path, target, selected_features, max_per_class, chunksize, encoding, sep, seed)


def filter_selected(df: pd.DataFrame, target: str, selected_features: list[str] | None) -> pd.DataFrame:
    if selected_features:
        missing = [feature for feature in selected_features if feature not in df.columns]
        if missing:
            raise ValueError(f"Selected features not produced by advanced transform: {missing}")
        return df[selected_features + [target]].copy()
    return df


def read_full_raw_feature_data(
    csv_path: Path,
    target: str,
    selected_features: list[str] | None,
    chunksize: int,
    encoding: str,
    sep: str,
) -> pd.DataFrame:
    chunks = []
    total = 0
    reader = pd.read_csv(csv_path, chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        transformed = transform_chunk(chunk, target)
        transformed = filter_selected(transformed, target, selected_features)
        chunks.append(transformed)
        total += int(transformed.shape[0])
        if chunk_no % 10 == 0:
            print(f"{csv_path.name}: loaded chunks={chunk_no}, rows={format_int(total)}")
    df = pd.concat(chunks, ignore_index=True)
    print(f"{csv_path.name}: full rows={format_int(df.shape[0])}")
    return df


def sample_raw_feature_data(
    csv_path: Path,
    target: str,
    selected_features: list[str] | None,
    max_per_class: int,
    chunksize: int,
    encoding: str,
    sep: str,
    seed: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    reader = pd.read_csv(csv_path, chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)

    for chunk_no, chunk in enumerate(reader, start=1):
        transformed = transform_chunk(chunk, target)
        transformed = filter_selected(transformed, target, selected_features)
        for row in transformed.to_dict("records"):
            label = str(row[target])
            seen[label] += 1
            if len(samples[label]) < max_per_class:
                samples[label].append(row)
                continue
            replace_at = rng.randrange(seen[label])
            if replace_at < max_per_class:
                samples[label][replace_at] = row
        if chunk_no % 10 == 0:
            kept = sum(len(rows) for rows in samples.values())
            print(f"{csv_path.name}: sampled chunks={chunk_no}, kept={format_int(kept)}")

    rows = []
    for label in sorted(samples):
        print(f"{csv_path.name}: label={label}, seen={format_int(seen[label])}, kept={format_int(len(samples[label]))}")
        rows.extend(samples[label])
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def split_x_y(df: pd.DataFrame, target: str, label_encoder: LabelEncoder | None = None):
    y_text = df[target].astype(str)
    x = df.drop(columns=[target]).copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")

    if label_encoder is None:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_text)
    else:
        y = label_encoder.transform(y_text)
    return x, y, label_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark models using advanced engineered features from raw CSVs.")
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("--target", default="Label")
    parser.add_argument("--selected-features-json", type=Path, default=Path("advanced_feature_analysis/advanced_selected_features.json"))
    parser.add_argument("--all-features", action="store_true")
    parser.add_argument("--max-train-per-class", type=int, default=50_000)
    parser.add_argument("--max-test-per-class", type=int, default=10_000)
    parser.add_argument("--full-train", action="store_true")
    parser.add_argument("--full-test", action="store_true")
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-out", type=Path, default=Path("advanced_multiclass_metrics.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("advanced_models"))
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--include-linear", action="store_true")
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model names to run. Example: random_forest,extra_trees,hist_gradient_boosting",
    )
    args = parser.parse_args()

    train_path = args.train_csv.expanduser().resolve()
    test_path = args.test_csv.expanduser().resolve()
    metrics_path = args.metrics_out.expanduser().resolve()
    models_dir = args.models_dir.expanduser().resolve()
    sep = sniff_sep(train_path, args.encoding)

    selected_features = None if args.all_features else load_selected_features(args.selected_features_json.expanduser().resolve())
    if selected_features:
        print(f"Using advanced selected features: {args.selected_features_json}")
        print(f"Feature count: {format_int(len(selected_features))}")
    else:
        print("Using all engineered features.")

    max_train = 0 if args.full_data or args.full_train else args.max_train_per_class
    max_test = 0 if args.full_data or args.full_test else args.max_test_per_class

    print("Reading train data...")
    train_df = read_raw_feature_data(train_path, args.target, selected_features, max_train, args.chunksize, args.encoding, sep, args.seed)
    print("\nReading test data...")
    test_df = read_raw_feature_data(test_path, args.target, selected_features, max_test, args.chunksize, args.encoding, sep, args.seed + 1)

    print("\nPreparing matrices...")
    x_train, y_train, label_encoder = split_x_y(train_df, args.target)
    x_test, y_test, _ = split_x_y(test_df, args.target, label_encoder)
    labels = label_encoder.classes_.tolist()

    print(f"Train rows: {format_int(x_train.shape[0])}")
    print(f"Test rows:  {format_int(x_test.shape[0])}")
    print(f"Features:   {format_int(x_train.shape[1])}")
    print(f"Classes:    {labels}")

    results = {
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "feature_count": int(x_train.shape[1]),
        "selected_features_json": str(args.selected_features_json) if selected_features else None,
        "features": x_train.columns.tolist(),
        "labels": labels,
        "models": {},
    }

    if args.save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    models = build_models(args.seed, include_linear=args.include_linear)
    if args.models:
        wanted = [name.strip() for name in args.models.split(",") if name.strip()]
        missing = [name for name in wanted if name not in models]
        if missing:
            raise ValueError(f"Requested models are not available: {missing}. Available: {sorted(models)}")
        models = {name: models[name] for name in wanted}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        started = time.time()
        model.fit(x_train, y_train)
        elapsed = time.time() - started
        metrics = evaluate_model(model, x_test, y_test, labels)
        metrics["train_seconds"] = elapsed
        results["models"][name] = metrics
        print(
            f"{name}: macro_f1={metrics['macro_f1']:.4f}, "
            f"balanced_acc={metrics['balanced_accuracy']:.4f}, "
            f"weighted_f1={metrics['weighted_f1']:.4f}, seconds={elapsed:.1f}"
        )
        if args.save_models:
            with (models_dir / f"{name}.pkl").open("wb") as f:
                pickle.dump({"model": model, "label_encoder": label_encoder, "features": x_train.columns.tolist()}, f)

    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nMetrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
