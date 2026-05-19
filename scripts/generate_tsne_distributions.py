#!/usr/bin/env python3
"""
Generate t-SNE class distribution plots for real and CTGAN-augmented datasets.

This creates plots similar to common literature-style 2D sample-space views:
  - real train attack distribution
  - synthetic-only distribution per CTGAN level
  - real + synthetic augmented distribution per CTGAN level
  - real vs synthetic overlay per CTGAN level

No validation or final test data is used.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler, StandardScaler

from advanced_feature_analysis import sniff_sep, transform_chunk
from benchmark_multiclass_models import format_int

plt.style.use("default")

CLASS_COLORS = {
    "Reconnaissance": "#1f77b4",
    "Generic": "#ff7f0e",
    "Exploits": "#2ca02c",
    "Shellcode": "#d62728",
    "DoS": "#9467bd",
    "Fuzzers": "#8c564b",
    "Analysis": "#e377c2",
    "Backdoor": "#7f7f7f",
    "Backdoors": "#7f7f7f",
    "Worms": "#bcbd22",
    "Benign": "#17becf",
}

ATTACK_ORDER = [
    "Reconnaissance",
    "Generic",
    "Exploits",
    "Shellcode",
    "DoS",
    "Fuzzers",
    "Analysis",
    "Backdoor",
    "Worms",
]


def load_selected_features(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))["selected_features"]


def sample_real_train(
    train_csv: Path,
    target: str,
    features: list[str],
    labels: set[str],
    max_per_class: int,
    chunksize: int,
    encoding: str,
    seed: int,
) -> pd.DataFrame:
    sep = sniff_sep(train_csv, encoding)
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)

    reader = pd.read_csv(train_csv, chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        transformed = transform_chunk(chunk, target)
        transformed = transformed[features + [target]].copy()
        transformed[target] = transformed[target].astype(str)
        transformed = transformed[transformed[target].isin(labels)]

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
            kept = sum(len(v) for v in samples.values())
            print(f"real sample chunks={chunk_no}, kept={format_int(kept)}")

    rows = []
    for label in sorted(samples):
        print(f"real {label}: seen={format_int(seen[label])}, kept={format_int(len(samples[label]))}")
        rows.extend(samples[label])
    return pd.DataFrame(rows)


def sample_by_class(df: pd.DataFrame, target: str, max_per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for i, (label, group) in enumerate(df.groupby(target)):
        take = min(len(group), max_per_class)
        parts.append(group.sample(take, random_state=seed + i) if len(group) > take else group)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=df.columns)


def clean_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    x = df[features].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float64")
    # Robust clipping prevents a few huge rate values from dominating t-SNE distances.
    lower = x.quantile(0.005)
    upper = x.quantile(0.995)
    x = x.clip(lower=lower, upper=upper, axis=1)
    x = RobustScaler().fit_transform(x)
    x = StandardScaler().fit_transform(x)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def compute_tsne(df: pd.DataFrame, features: list[str], seed: int, perplexity: float, learning_rate: str | float, iterations: int) -> pd.DataFrame:
    x = clean_matrix(df, features)
    n = x.shape[0]
    actual_perplexity = min(perplexity, max(5, (n - 1) / 3))
    tsne = TSNE(
        n_components=2,
        perplexity=actual_perplexity,
        learning_rate=learning_rate,
        init="pca",
        max_iter=iterations,
        random_state=seed,
        metric="euclidean",
        verbose=1,
    )
    emb = tsne.fit_transform(x)
    out = df.copy()
    out["TSNE-1"] = emb[:, 0]
    out["TSNE-2"] = emb[:, 1]
    return out


def plot_class_distribution(emb: pd.DataFrame, target: str, title: str, path: Path, include_benign: bool) -> None:
    fig, ax = plt.subplots(figsize=(14, 10))
    labels = ATTACK_ORDER.copy()
    if include_benign and "Benign" in set(emb[target].astype(str)):
        labels = ["Benign"] + labels
    labels += sorted(set(emb[target].astype(str)) - set(labels))

    for label in labels:
        group = emb[emb[target].astype(str) == label]
        if group.empty:
            continue
        ax.scatter(
            group["TSNE-1"],
            group["TSNE-2"],
            s=16,
            alpha=0.78,
            c=CLASS_COLORS.get(label, None),
            label=label,
            edgecolors="white",
            linewidths=0.25,
        )
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(False)
    ax.legend(title="attack_cat", loc="lower left", frameon=True, fontsize=11, title_fontsize=12)
    fig.savefig(path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"wrote {path}")


def plot_source_overlay(emb: pd.DataFrame, target: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 10))
    styles = {"real": ("#1f77b4", "o", 0.45), "synthetic": ("#ff7f0e", "x", 0.55)}
    for source, (color, marker, alpha) in styles.items():
        group = emb[emb["source"] == source]
        if group.empty:
            continue
        ax.scatter(group["TSNE-1"], group["TSNE-2"], s=14, alpha=alpha, c=color, marker=marker, label=source, linewidths=0.35)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(False)
    ax.legend(title="source", loc="lower left", frameon=True, fontsize=11, title_fontsize=12)
    fig.savefig(path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate t-SNE distribution plots for each CTGAN generation level.")
    parser.add_argument("--train-csv", type=Path, default=Path("train.csv"))
    parser.add_argument("--selected-features-json", type=Path, default=Path("advanced_feature_analysis/advanced_selected_features.json"))
    parser.add_argument("--ctgan-dir", type=Path, default=Path("ctgan_outputs"))
    parser.add_argument("--levels", default="conservative,medium,aggressive")
    parser.add_argument("--target", default="Label")
    parser.add_argument("--out-dir", type=Path, default=Path("visualizations/tsne_distributions"))
    parser.add_argument("--max-real-per-class", type=int, default=1200)
    parser.add_argument("--max-synthetic-per-class", type=int, default=1200)
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=40.0)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--include-benign", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    features = load_selected_features(args.selected_features_json.expanduser().resolve())
    levels = [level.strip() for level in args.levels.split(",") if level.strip()]

    synthetic_by_level = {}
    needed_labels = set()
    for level in levels:
        path = args.ctgan_dir.expanduser().resolve() / level / f"synthetic_{level}.csv"
        if not path.exists():
            print(f"Skipping missing level: {path}")
            continue
        synth = pd.read_csv(path, low_memory=False)
        synth[args.target] = synth[args.target].astype(str)
        if not args.include_benign:
            synth = synth[synth[args.target] != "Benign"]
        synth = synth[features + [args.target]].copy()
        synth = sample_by_class(synth, args.target, args.max_synthetic_per_class, args.seed)
        synth["source"] = "synthetic"
        synthetic_by_level[level] = synth
        needed_labels.update(synth[args.target].astype(str).unique())

    if not synthetic_by_level:
        raise FileNotFoundError("No synthetic level files were found.")
    if args.include_benign:
        needed_labels.add("Benign")

    print("Sampling real train data for matching classes...")
    real = sample_real_train(
        args.train_csv.expanduser().resolve(),
        args.target,
        features,
        needed_labels,
        args.max_real_per_class,
        args.chunksize,
        args.encoding,
        args.seed,
    )
    real[args.target] = real[args.target].astype(str)
    real["source"] = "real"
    real.to_csv(out_dir / "real_sample_for_tsne.csv", index=False)

    # Baseline real-only attack distribution.
    real_emb = compute_tsne(real, features, args.seed, args.perplexity, "auto", args.iterations)
    real_emb.to_csv(out_dir / "tsne_real_train_points.csv", index=False)
    plot_class_distribution(
        real_emb,
        args.target,
        "Real Train Sample Space Distribution",
        out_dir / "tsne_real_train_distribution.png",
        args.include_benign,
    )

    for level, synth in synthetic_by_level.items():
        print(f"\nComputing t-SNE for level: {level}")
        synth_only_emb = compute_tsne(synth, features, args.seed + 10, args.perplexity, "auto", args.iterations)
        synth_only_emb.to_csv(out_dir / f"tsne_synthetic_only_{level}_points.csv", index=False)
        plot_class_distribution(
            synth_only_emb,
            args.target,
            f"CTGAN Synthetic-Only Sample Space Distribution: {level}",
            out_dir / f"tsne_synthetic_only_{level}.png",
            args.include_benign,
        )

        combined = pd.concat([real, synth], ignore_index=True)
        combined_emb = compute_tsne(combined, features, args.seed + 20, args.perplexity, "auto", args.iterations)
        combined_emb.to_csv(out_dir / f"tsne_real_plus_synthetic_{level}_points.csv", index=False)
        plot_class_distribution(
            combined_emb,
            args.target,
            f"Real + CTGAN Augmented Sample Space Distribution: {level}",
            out_dir / f"tsne_real_plus_synthetic_{level}.png",
            args.include_benign,
        )
        plot_source_overlay(
            combined_emb,
            args.target,
            f"Real vs Synthetic t-SNE Overlay: {level}",
            out_dir / f"tsne_real_vs_synthetic_overlay_{level}.png",
        )

    print(f"\nAll t-SNE distribution plots written under: {out_dir}")


if __name__ == "__main__":
    main()
