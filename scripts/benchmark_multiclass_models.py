#!/usr/bin/env python3
"""
Benchmark 5 multiclass models on stratified samples from large feature CSV files.

This script avoids creating another huge feature file. It reads train/test CSVs in
chunks, keeps a capped stratified sample in memory, trains 5 models, and writes
metrics to JSON.

Usage:
    python3 benchmark_multiclass_models.py train_features.csv test_features.csv --target Label

Useful knobs:
    --max-train-per-class 50000
    --max-test-per-class 10000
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def read_feature_data(
    csv_path: Path,
    target: str,
    selected_features: list[str] | None,
    max_per_class: int,
    chunksize: int,
    seed: int,
) -> pd.DataFrame:
    if max_per_class <= 0:
        return read_full_feature_data(csv_path, target, selected_features, chunksize)
    return stratified_reservoir_sample(csv_path, target, selected_features, max_per_class, chunksize, seed)


def read_full_feature_data(
    csv_path: Path,
    target: str,
    selected_features: list[str] | None,
    chunksize: int,
) -> pd.DataFrame:
    usecols = selected_features + [target] if selected_features else None
    chunks = []
    total_rows = 0

    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        if target not in chunk.columns:
            raise ValueError(f"Target column not found: {target}")
        chunk[target] = chunk[target].astype("string").fillna("<NA>")
        chunks.append(chunk)
        total_rows += int(chunk.shape[0])

        if chunk_no % 10 == 0:
            print(f"{csv_path.name}: loaded chunks={chunk_no}, rows={format_int(total_rows)}")

    df = pd.concat(chunks, ignore_index=True)
    print(f"{csv_path.name}: full load rows={format_int(df.shape[0])}")
    return df


def stratified_reservoir_sample(
    csv_path: Path,
    target: str,
    selected_features: list[str] | None,
    max_per_class: int,
    chunksize: int,
    seed: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    usecols = selected_features + [target] if selected_features else None

    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        if target not in chunk.columns:
            raise ValueError(f"Target column not found: {target}")

        chunk[target] = chunk[target].astype("string").fillna("<NA>")

        for row in chunk.to_dict("records"):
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
            print(f"{csv_path.name}: processed chunks={chunk_no}, kept rows={format_int(kept)}")

    rows = []
    for label in sorted(samples):
        print(f"{csv_path.name}: label={label}, seen={format_int(seen[label])}, kept={format_int(len(samples[label]))}")
        rows.extend(samples[label])

    rng.shuffle(rows)
    return pd.DataFrame(rows)


def split_x_y(
    df: pd.DataFrame,
    target: str,
    label_encoder: LabelEncoder | None = None,
    selected_features: list[str] | None = None,
):
    y_text = df[target].astype(str)

    if selected_features:
        missing = [feature for feature in selected_features if feature not in df.columns]
        if missing:
            raise ValueError(f"Selected features not found in data: {missing}")
        x = df[selected_features].copy()
    else:
        x = df.drop(columns=[target]).copy()

    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")

    if label_encoder is None:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_text)
    else:
        y = label_encoder.transform(y_text)

    return x, y, label_encoder


def optional_model_imports() -> dict:
    optional = {}

    try:
        from lightgbm import LGBMClassifier

        optional["lightgbm"] = LGBMClassifier
    except Exception:
        optional["lightgbm"] = None

    try:
        from xgboost import XGBClassifier

        optional["xgboost"] = XGBClassifier
    except Exception:
        optional["xgboost"] = None

    try:
        from catboost import CatBoostClassifier

        optional["catboost"] = CatBoostClassifier
    except Exception:
        optional["catboost"] = None

    return optional


def build_models(seed: int, include_linear: bool = False) -> dict:
    models = {}

    if include_linear:
        models["sgd_log_loss"] = make_pipeline(
            StandardScaler(with_mean=False),
            SGDClassifier(
                loss="log_loss",
                class_weight="balanced",
                max_iter=2000,
                tol=1e-3,
                random_state=seed,
                n_jobs=-1,
            ),
        )

    models.update(
        {
            "random_forest": RandomForestClassifier(
                n_estimators=220,
                class_weight="balanced_subsample",
                max_depth=None,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=seed,
            ),
            "extra_trees": ExtraTreesClassifier(
                n_estimators=300,
                class_weight="balanced",
                max_depth=None,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=seed,
            ),
            "hist_gradient_boosting": HistGradientBoostingClassifier(
                learning_rate=0.06,
                max_iter=260,
                l2_regularization=0.05,
                random_state=seed,
            ),
        }
    )

    optional = optional_model_imports()

    if optional["lightgbm"] is not None:
        models["lightgbm"] = optional["lightgbm"](
            objective="multiclass",
            n_estimators=450,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        print("LightGBM is not installed; skipping lightgbm.")

    if optional["xgboost"] is not None:
        models["xgboost"] = optional["xgboost"](
            objective="multi:softprob",
            eval_metric="mlogloss",
            n_estimators=450,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
    elif optional["catboost"] is not None:
        models["catboost"] = optional["catboost"](
            loss_function="MultiClass",
            iterations=450,
            learning_rate=0.05,
            depth=8,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        print("XGBoost/CatBoost is not installed; using the available sklearn model set.")

    return models


def evaluate_model(model, x_test, y_test, labels: list[str]) -> dict:
    pred = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0),
        "classification_report": classification_report(
            y_test,
            pred,
            target_names=labels,
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 5 multiclass models without full-data training.")
    parser.add_argument("train_features", type=Path)
    parser.add_argument("test_features", type=Path)
    parser.add_argument("--target", default="Label")
    parser.add_argument("--max-train-per-class", type=int, default=50_000)
    parser.add_argument("--max-test-per-class", type=int, default=10_000)
    parser.add_argument("--full-train", action="store_true", help="Use all train rows. Equivalent to --max-train-per-class 0.")
    parser.add_argument("--full-test", action="store_true", help="Use all test rows. Equivalent to --max-test-per-class 0.")
    parser.add_argument("--full-data", action="store_true", help="Use all train and all test rows.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-out", type=Path, default=Path("multiclass_benchmark_metrics.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("benchmark_models"))
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--selected-features-json", type=Path, default=Path("selected_features.json"))
    parser.add_argument("--all-features", action="store_true", help="Ignore selected_features.json and use all features.")
    parser.add_argument("--include-linear", action="store_true", help="Also run SGD linear baseline.")
    args = parser.parse_args()

    train_path = args.train_features.expanduser().resolve()
    test_path = args.test_features.expanduser().resolve()
    metrics_path = args.metrics_out.expanduser().resolve()
    models_dir = args.models_dir.expanduser().resolve()
    selected_features = None

    if not args.all_features and args.selected_features_json:
        selected_path = args.selected_features_json.expanduser().resolve()
        if selected_path.exists():
            payload = json.loads(selected_path.read_text(encoding="utf-8"))
            selected_features = payload["selected_features"]
            print(f"Using selected feature set from {selected_path}")
            print(f"Selected features: {format_int(len(selected_features))}")
        else:
            print(f"Selected feature file not found: {selected_path}; using all features.")

    max_train_per_class = 0 if args.full_data or args.full_train else args.max_train_per_class
    max_test_per_class = 0 if args.full_data or args.full_test else args.max_test_per_class

    print("Reading train data...")
    train_df = read_feature_data(
        train_path,
        args.target,
        selected_features,
        max_train_per_class,
        args.chunksize,
        args.seed,
    )

    print("\nReading test data...")
    test_df = read_feature_data(
        test_path,
        args.target,
        selected_features,
        max_test_per_class,
        args.chunksize,
        args.seed + 1,
    )

    print("\nPreparing matrices...")
    x_train, y_train, label_encoder = split_x_y(train_df, args.target, selected_features=selected_features)
    x_test, y_test, _ = split_x_y(test_df, args.target, label_encoder, selected_features=selected_features)
    labels = label_encoder.classes_.tolist()

    print(f"Train sample rows: {format_int(x_train.shape[0])}")
    print(f"Test sample rows:  {format_int(x_test.shape[0])}")
    print(f"Features:          {format_int(x_train.shape[1])}")
    print(f"Classes:           {labels}")

    results = {
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "max_train_per_class": int(max_train_per_class),
        "max_test_per_class": int(max_test_per_class),
        "feature_count": int(x_train.shape[1]),
        "selected_features_json": str(args.selected_features_json) if selected_features else None,
        "features": x_train.columns.tolist(),
        "labels": labels,
        "models": {},
    }

    if args.save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    for name, model in build_models(args.seed, include_linear=args.include_linear).items():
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
            f"weighted_f1={metrics['weighted_f1']:.4f}, "
            f"seconds={elapsed:.1f}"
        )

        if args.save_models:
            with (models_dir / f"{name}.pkl").open("wb") as f:
                pickle.dump({"model": model, "label_encoder": label_encoder, "features": x_train.columns.tolist()}, f)

    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nMetrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
