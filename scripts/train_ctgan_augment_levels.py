#!/usr/bin/env python3
"""
Train class-wise CTGAN models and generate synthetic engineered feature rows.

Important experiment rule:
  - Fit CTGAN only on train.csv.
  - Do not use val.csv or final_test.csv for synthetic generation.
  - Outputs are engineered-feature CSVs, not raw network-flow rows.

Requires:
  pip install ctgan torch

Example:
  python3 train_ctgan_augment_levels.py train.csv \
    --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
    --levels conservative,medium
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
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from advanced_feature_analysis import sniff_sep, transform_chunk
from benchmark_multiclass_models import format_int


BINARY_HINTS = (" Is ", " Is", "is_", "_is_")


def require_ctgan():
    try:
        from ctgan import CTGAN
    except Exception as exc:
        raise RuntimeError(
            "The 'ctgan' package is not installed. Install it before running this script, for example: "
            "python3 -m pip install ctgan torch"
        ) from exc
    return CTGAN


def load_selected_features(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["selected_features"]


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["levels"]


def collect_training_rows(
    train_csv: Path,
    target: str,
    selected_features: list[str],
    target_labels: set[str],
    max_real_per_class: int,
    chunksize: int,
    encoding: str,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, int], dict[str, dict[str, dict[str, float]]]]:
    sep = sniff_sep(train_csv, encoding)
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    stats: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)

    reader = pd.read_csv(train_csv, chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        transformed = transform_chunk(chunk, target)
        missing = [feature for feature in selected_features if feature not in transformed.columns]
        if missing:
            raise ValueError(f"Selected features were not produced by transform_chunk: {missing}")
        transformed = transformed[selected_features + [target]].copy()

        for label, group in transformed.groupby(target):
            label = str(label)
            if label not in target_labels:
                continue
            seen[label] += int(group.shape[0])

            # Running min/max for clipping synthetic samples back to the real class envelope.
            for feature in selected_features:
                current = stats[label].setdefault(feature, {"min": np.inf, "max": -np.inf})
                values = group[feature].to_numpy(dtype=np.float64)
                current["min"] = min(current["min"], float(np.nanmin(values)))
                current["max"] = max(current["max"], float(np.nanmax(values)))

            for row in group.to_dict("records"):
                if len(samples[label]) < max_real_per_class:
                    samples[label].append(row)
                    continue
                replace_at = rng.randrange(seen[label])
                if replace_at < max_real_per_class:
                    samples[label][replace_at] = row

        if chunk_no % 10 == 0:
            kept = sum(len(rows) for rows in samples.values())
            print(f"collect chunks={chunk_no}, kept={format_int(kept)}")

    frames = {}
    print("\nCTGAN real training rows per class:")
    for label in sorted(target_labels):
        rows = samples.get(label, [])
        if not rows:
            continue
        frames[label] = pd.DataFrame(rows)[selected_features + [target]]
        print(f"  {label}: seen={format_int(seen[label])}, fit_rows={format_int(len(rows))}")
    return frames, dict(seen), stats


def is_binary_feature(name: str, real_values: pd.Series) -> bool:
    if any(hint in name for hint in BINARY_HINTS):
        return True
    unique = set(pd.Series(real_values).dropna().unique().tolist())
    return bool(unique) and unique.issubset({0, 1, 0.0, 1.0})


def postprocess_synthetic(syn: pd.DataFrame, real: pd.DataFrame, selected_features: list[str], bounds: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = syn[selected_features].copy()
    for feature in selected_features:
        out[feature] = pd.to_numeric(out[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        fill_value = float(real[feature].median()) if feature in real else 0.0
        out[feature] = out[feature].fillna(fill_value)
        if feature in bounds:
            out[feature] = out[feature].clip(bounds[feature]["min"], bounds[feature]["max"])
        if is_binary_feature(feature, real[feature]):
            out[feature] = (out[feature] >= 0.5).astype(int)
        elif "Port" in feature and "Is" not in feature:
            out[feature] = out[feature].round().clip(lower=0, upper=65535)
    return out


def nearest_neighbor_quality(real_x: pd.DataFrame, synth_x: pd.DataFrame, max_points: int, seed: int) -> dict[str, float]:
    if synth_x.empty or real_x.empty:
        return {"nn_mean": np.nan, "nn_p01": np.nan, "near_duplicate_rate": np.nan}
    rng = np.random.default_rng(seed)
    real_sample = real_x.sample(min(len(real_x), max_points), random_state=seed)
    synth_sample = synth_x.sample(min(len(synth_x), max_points), random_state=seed + 1)
    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(real_sample)
    synth_scaled = scaler.transform(synth_sample)
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(real_scaled)
    dist, _ = nn.kneighbors(synth_scaled)
    dist = dist[:, 0]
    return {
        "nn_mean": float(np.mean(dist)),
        "nn_p01": float(np.quantile(dist, 0.01)),
        "nn_p05": float(np.quantile(dist, 0.05)),
        "near_duplicate_rate_1e_6": float(np.mean(dist < 1e-6)),
        "near_duplicate_rate_1e_3": float(np.mean(dist < 1e-3)),
    }


def distribution_quality(real_x: pd.DataFrame, synth_x: pd.DataFrame, selected_features: list[str]) -> list[dict]:
    rows = []
    for feature in selected_features:
        r = real_x[feature].astype(float)
        s = synth_x[feature].astype(float)
        real_std = float(r.std(ddof=0))
        synth_std = float(s.std(ddof=0))
        rows.append(
            {
                "feature": feature,
                "real_mean": float(r.mean()),
                "synthetic_mean": float(s.mean()),
                "abs_mean_diff": abs(float(r.mean()) - float(s.mean())),
                "real_std": real_std,
                "synthetic_std": synth_std,
                "std_ratio": synth_std / real_std if real_std > 0 else np.nan,
                "real_q05": float(r.quantile(0.05)),
                "synthetic_q05": float(s.quantile(0.05)),
                "real_q50": float(r.quantile(0.50)),
                "synthetic_q50": float(s.quantile(0.50)),
                "real_q95": float(r.quantile(0.95)),
                "synthetic_q95": float(s.quantile(0.95)),
            }
        )
    return rows


def train_and_sample_level(
    CTGAN,
    level_name: str,
    targets: dict[str, int],
    real_frames: dict[str, pd.DataFrame],
    seen_counts: dict[str, int],
    bounds: dict[str, dict[str, dict[str, float]]],
    selected_features: list[str],
    target: str,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    pac: int,
    seed: int,
    sample_batch_size: int,
    nn_points: int,
    save_models: bool,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    level_dir = out_dir / level_name
    level_dir.mkdir(parents=True, exist_ok=True)
    synthetic_parts = []
    summary_rows = []
    quality_rows = []

    for i, (label, target_count) in enumerate(targets.items()):
        current_count = seen_counts.get(label, 0)
        needed = max(0, int(target_count) - int(current_count))
        summary = {
            "level": level_name,
            "class": label,
            "real_train_count": current_count,
            "target_count": target_count,
            "synthetic_needed": needed,
            "fit_rows": int(real_frames.get(label, pd.DataFrame()).shape[0]),
        }
        if needed <= 0:
            summary["status"] = "skipped_target_not_above_real_count"
            summary_rows.append(summary)
            continue
        if label not in real_frames or real_frames[label].shape[0] < 20:
            summary["status"] = "skipped_too_few_real_rows"
            summary_rows.append(summary)
            continue

        print(f"\n[{level_name}] Training CTGAN for {label}: real={format_int(current_count)}, synth={format_int(needed)}")
        real = real_frames[label].copy()
        real_x = real[selected_features].copy()

        started = time.time()
        model = CTGAN(epochs=epochs, batch_size=batch_size, pac=pac, verbose=True, cuda=False)
        model.fit(real_x, discrete_columns=[])
        elapsed = time.time() - started

        chunks = []
        remaining = needed
        while remaining > 0:
            take = min(sample_batch_size, remaining)
            sampled = model.sample(take)
            chunks.append(sampled)
            remaining -= take
        synth_x = pd.concat(chunks, ignore_index=True)
        synth_x = postprocess_synthetic(synth_x, real_x, selected_features, bounds[label])
        synth_x[target] = label
        synthetic_parts.append(synth_x)

        class_path = level_dir / f"synthetic_{label}.csv"
        synth_x.to_csv(class_path, index=False)
        if save_models:
            with (level_dir / f"ctgan_{label}.pkl").open("wb") as f:
                pickle.dump(model, f)

        nn_metrics = nearest_neighbor_quality(real_x, synth_x[selected_features], nn_points, seed + i)
        summary.update({"status": "ok", "train_seconds": elapsed, "class_synthetic_csv": str(class_path), **nn_metrics})
        summary_rows.append(summary)

        for row in distribution_quality(real_x, synth_x[selected_features], selected_features):
            quality_rows.append({"level": level_name, "class": label, **row})

    if synthetic_parts:
        synthetic = pd.concat(synthetic_parts, ignore_index=True)
    else:
        synthetic = pd.DataFrame(columns=selected_features + [target])
    synthetic.to_csv(level_dir / f"synthetic_{level_name}.csv", index=False)
    return synthetic, summary_rows, quality_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CTGAN augmentation levels on train.csv only.")
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("--target", default="Label")
    parser.add_argument("--selected-features-json", type=Path, default=Path("advanced_feature_analysis/advanced_selected_features.json"))
    parser.add_argument("--config", type=Path, default=Path("ctgan_augmentation_config.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ctgan_outputs"))
    parser.add_argument("--levels", default="conservative,medium,aggressive")
    parser.add_argument("--max-real-per-class", type=int, default=50000)
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--pac", type=int, default=10)
    parser.add_argument("--sample-batch-size", type=int, default=20000)
    parser.add_argument("--nn-points", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-models", action="store_true")
    args = parser.parse_args()

    CTGAN = require_ctgan()
    train_csv = args.train_csv.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_features = load_selected_features(args.selected_features_json.expanduser().resolve())
    config = load_config(args.config.expanduser().resolve())
    level_names = [level.strip() for level in args.levels.split(",") if level.strip()]
    for level in level_names:
        if level not in config:
            raise ValueError(f"Unknown level: {level}. Available levels: {sorted(config)}")

    target_labels = set()
    for level in level_names:
        target_labels.update(config[level].keys())

    print("Collecting real class data from train.csv only...")
    real_frames, seen_counts, bounds = collect_training_rows(
        train_csv,
        args.target,
        selected_features,
        target_labels,
        args.max_real_per_class,
        args.chunksize,
        args.encoding,
        args.seed,
    )

    all_summary = []
    all_quality = []
    manifest = {
        "train_csv": str(train_csv),
        "selected_features_json": str(args.selected_features_json),
        "selected_features": selected_features,
        "levels": level_names,
        "config": {level: config[level] for level in level_names},
        "ctgan_params": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "pac": args.pac,
            "max_real_per_class": args.max_real_per_class,
        },
    }

    for level in level_names:
        _, summary_rows, quality_rows = train_and_sample_level(
            CTGAN,
            level,
            config[level],
            real_frames,
            seen_counts,
            bounds,
            selected_features,
            args.target,
            out_dir,
            args.epochs,
            args.batch_size,
            args.pac,
            args.seed,
            args.sample_batch_size,
            args.nn_points,
            args.save_models,
        )
        all_summary.extend(summary_rows)
        all_quality.extend(quality_rows)

    pd.DataFrame(all_summary).to_csv(out_dir / "ctgan_augmentation_summary.csv", index=False)
    pd.DataFrame(all_quality).to_csv(out_dir / "ctgan_distribution_quality.csv", index=False)
    (out_dir / "ctgan_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone. Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
