#!/usr/bin/env python3
"""
Compare baseline real training vs CTGAN-augmented training on validation data.

Validation-only script. Do not use final_test.csv here.

Example:
  python3 benchmark_baseline_vs_ctgan.py train.csv val.csv \
    --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
    --synthetic-levels conservative,medium \
    --models random_forest,extra_trees,hist_gradient_boosting
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from advanced_feature_analysis import sniff_sep, transform_chunk
from benchmark_multiclass_models import build_models, evaluate_model, format_int


def load_selected_features(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))["selected_features"]


def read_real_engineered(csv_path: Path, target: str, selected_features: list[str], chunksize: int, encoding: str) -> pd.DataFrame:
    sep = sniff_sep(csv_path, encoding)
    chunks = []
    total = 0
    reader = pd.read_csv(csv_path, chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        transformed = transform_chunk(chunk, target)
        missing = [feature for feature in selected_features if feature not in transformed.columns]
        if missing:
            raise ValueError(f"Selected features missing from transformed raw data: {missing}")
        transformed = transformed[selected_features + [target]].copy()
        chunks.append(transformed)
        total += int(transformed.shape[0])
        if chunk_no % 10 == 0:
            print(f"{csv_path.name}: transformed chunks={chunk_no}, rows={format_int(total)}")
    df = pd.concat(chunks, ignore_index=True)
    print(f"{csv_path.name}: engineered rows={format_int(df.shape[0])}")
    return df


def split_x_y(df: pd.DataFrame, target: str, label_encoder: LabelEncoder | None = None):
    y_text = df[target].astype(str)
    x = df.drop(columns=[target]).replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    if label_encoder is None:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_text)
    else:
        y = label_encoder.transform(y_text)
    return x, y, label_encoder


def train_eval(models: dict, train_df: pd.DataFrame, val_df: pd.DataFrame, target: str, seed: int) -> dict:
    x_train, y_train, label_encoder = split_x_y(train_df, target)
    x_val, y_val, _ = split_x_y(val_df, target, label_encoder)
    labels = label_encoder.classes_.tolist()
    output = {
        "train_rows": int(x_train.shape[0]),
        "val_rows": int(x_val.shape[0]),
        "feature_count": int(x_train.shape[1]),
        "features": x_train.columns.tolist(),
        "labels": labels,
        "models": {},
    }
    for name, model in models.items():
        print(f"\nTraining {name}...")
        started = time.time()
        model.fit(x_train, y_train)
        elapsed = time.time() - started
        metrics = evaluate_model(model, x_val, y_val, labels)
        metrics["train_seconds"] = elapsed
        output["models"][name] = metrics
        print(
            f"{name}: macro_f1={metrics['macro_f1']:.4f}, "
            f"balanced_acc={metrics['balanced_accuracy']:.4f}, "
            f"weighted_f1={metrics['weighted_f1']:.4f}, seconds={elapsed:.1f}"
        )
    return output


def summarize(results: dict) -> pd.DataFrame:
    rows = []
    for scenario, payload in results["scenarios"].items():
        for model, metrics in payload["models"].items():
            rows.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "train_rows": payload["train_rows"],
                    "val_rows": payload["val_rows"],
                    "feature_count": payload["feature_count"],
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "train_seconds": metrics.get("train_seconds"),
                }
            )
    return pd.DataFrame(rows).sort_values(["macro_f1", "balanced_accuracy"], ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline vs CTGAN validation comparison.")
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("val_csv", type=Path)
    parser.add_argument("--target", default="Label")
    parser.add_argument("--selected-features-json", type=Path, default=Path("advanced_feature_analysis/advanced_selected_features.json"))
    parser.add_argument("--ctgan-dir", type=Path, default=Path("ctgan_outputs"))
    parser.add_argument("--synthetic-levels", default="conservative,medium,aggressive")
    parser.add_argument("--models", default="random_forest,extra_trees,hist_gradient_boosting")
    parser.add_argument("--include-linear", action="store_true")
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-out", type=Path, default=Path("metrics/baseline_vs_ctgan_validation_metrics.json"))
    parser.add_argument("--summary-out", type=Path, default=Path("metrics/baseline_vs_ctgan_validation_summary.csv"))
    args = parser.parse_args()

    selected_features = load_selected_features(args.selected_features_json.expanduser().resolve())
    print("Reading real train and validation features...")
    train_real = read_real_engineered(args.train_csv.expanduser().resolve(), args.target, selected_features, args.chunksize, args.encoding)
    val_real = read_real_engineered(args.val_csv.expanduser().resolve(), args.target, selected_features, args.chunksize, args.encoding)

    all_models = build_models(args.seed, include_linear=args.include_linear)
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    missing = [m for m in wanted if m not in all_models]
    if missing:
        raise ValueError(f"Requested models are unavailable: {missing}. Available: {sorted(all_models)}")
    models = {name: all_models[name] for name in wanted}

    results = {
        "selected_features_json": str(args.selected_features_json),
        "ctgan_dir": str(args.ctgan_dir),
        "target": args.target,
        "scenarios": {},
    }

    print("\n=== Baseline: real train only ===")
    results["scenarios"]["baseline_real"] = train_eval(models, train_real, val_real, args.target, args.seed)

    ctgan_dir = args.ctgan_dir.expanduser().resolve()
    for level in [x.strip() for x in args.synthetic_levels.split(",") if x.strip()]:
        synth_path = ctgan_dir / level / f"synthetic_{level}.csv"
        if not synth_path.exists():
            print(f"Skipping {level}: synthetic file not found: {synth_path}")
            continue
        print(f"\n=== CTGAN {level}: real train + synthetic ===")
        synth = pd.read_csv(synth_path, low_memory=False)
        missing_cols = [c for c in selected_features + [args.target] if c not in synth.columns]
        if missing_cols:
            raise ValueError(f"Synthetic file missing columns: {missing_cols}")
        synth = synth[selected_features + [args.target]].copy()
        augmented = pd.concat([train_real, synth], ignore_index=True)
        scenario_name = f"ctgan_{level}"
        results["scenarios"][scenario_name] = train_eval(models, augmented, val_real, args.target, args.seed)
        results["scenarios"][scenario_name]["synthetic_rows"] = int(synth.shape[0])

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = summarize(results)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_out, index=False)
    print(f"\nMetrics written to: {args.metrics_out}")
    print(f"Summary written to: {args.summary_out}")


if __name__ == "__main__":
    main()
