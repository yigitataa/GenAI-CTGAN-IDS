#!/usr/bin/env python3
"""
Generate visual diagnostics for CTGAN augmentation levels.

Visuals per level:
  - class count before/after augmentation
  - real vs synthetic PCA projection
  - real vs synthetic correlation difference heatmap
  - feature mean/std deviation heatmap
  - class-wise feature boxplots for selected top features
  - nearest-neighbor memorization risk plot

No final_test.csv is used here.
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
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from advanced_feature_analysis import sniff_sep, transform_chunk
from benchmark_multiclass_models import format_int

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "ggplot")


def savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=180)
    plt.close()
    print(f"wrote {path}")


def load_selected_features(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))["selected_features"]


def sample_real_train(
    train_csv: Path,
    target: str,
    selected_features: list[str],
    needed_labels: set[str],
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
        transformed = transformed[selected_features + [target]].copy()
        for row in transformed.to_dict("records"):
            label = str(row[target])
            if label not in needed_labels:
                continue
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
        print(f"real sample {label}: seen={format_int(seen[label])}, kept={format_int(len(samples[label]))}")
        rows.extend(samples[label])
    return pd.DataFrame(rows)


def plot_counts(real_counts: pd.Series, synth_counts: pd.Series, level: str, out_dir: Path) -> None:
    labels = sorted(set(real_counts.index).union(set(synth_counts.index)))
    real = np.array([real_counts.get(label, 0) for label in labels])
    synth = np.array([synth_counts.get(label, 0) for label in labels])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, real, label="Real train", color="#4C78A8")
    ax.bar(x, synth, bottom=real, label="Synthetic added", color="#F58518")
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_title(f"Class Counts Before/After CTGAN Augmentation: {level}")
    ax.set_ylabel("Rows (log scale)")
    ax.legend()
    savefig(out_dir / f"01_class_counts_{level}.png")


def plot_pca(real_df: pd.DataFrame, synth_df: pd.DataFrame, target: str, features: list[str], level: str, out_dir: Path, max_points: int, seed: int) -> None:
    real = real_df.copy(); real["source"] = "real"
    synth = synth_df.copy(); synth["source"] = "synthetic"
    combined = pd.concat([real, synth], ignore_index=True)
    if len(combined) > max_points:
        combined = combined.groupby([target, "source"], group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(50, max_points // max(1, combined.groupby([target, "source"]).ngroups))), random_state=seed)
        ).reset_index(drop=True)
    x = combined[features].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    xy = PCA(n_components=2, random_state=seed).fit_transform(StandardScaler().fit_transform(x))
    combined["PC1"] = xy[:, 0]; combined["PC2"] = xy[:, 1]
    combined[[target, "source", "PC1", "PC2"]].to_csv(out_dir / f"02_pca_points_{level}.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    markers = {"real": "o", "synthetic": "x"}
    for (label, source), group in combined.groupby([target, "source"]):
        ax.scatter(group["PC1"], group["PC2"], s=12, alpha=0.55, marker=markers[source], label=f"{label} {source}")
    ax.set_title(f"Real vs Synthetic PCA Projection: {level}")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    savefig(out_dir / f"02_pca_real_vs_synthetic_{level}.png")


def plot_correlation_difference(real_df: pd.DataFrame, synth_df: pd.DataFrame, features: list[str], level: str, out_dir: Path) -> None:
    real_corr = real_df[features].corr(method="spearman").fillna(0)
    synth_corr = synth_df[features].corr(method="spearman").fillna(0)
    diff = synth_corr - real_corr
    diff.to_csv(out_dir / f"03_correlation_difference_{level}.csv")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(diff.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_title(f"Synthetic - Real Spearman Correlation Difference: {level}")
    ax.set_xticks(range(len(features)), features, rotation=90, fontsize=7)
    ax.set_yticks(range(len(features)), features, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    savefig(out_dir / f"03_correlation_difference_{level}.png")


def plot_mean_std_deviation(real_df: pd.DataFrame, synth_df: pd.DataFrame, features: list[str], level: str, out_dir: Path) -> None:
    rows = []
    for cls in sorted(set(synth_df["Label"].astype(str))):
        r = real_df[real_df["Label"].astype(str) == cls]
        s = synth_df[synth_df["Label"].astype(str) == cls]
        if r.empty or s.empty:
            continue
        for feature in features:
            r_mean = float(r[feature].mean()); s_mean = float(s[feature].mean())
            r_std = float(r[feature].std(ddof=0)); s_std = float(s[feature].std(ddof=0))
            rows.append({
                "class": cls,
                "feature": feature,
                "mean_abs_z_diff": abs(s_mean - r_mean) / (r_std if r_std > 0 else 1.0),
                "std_ratio": s_std / r_std if r_std > 0 else np.nan,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"04_mean_std_deviation_{level}.csv", index=False)
    pivot = df.pivot_table(index="class", columns="feature", values="mean_abs_z_diff", aggfunc="mean").fillna(0)
    fig, ax = plt.subplots(figsize=(max(12, len(features) * 0.36), 6))
    im = ax.imshow(pivot.values, cmap="magma", aspect="auto")
    ax.set_title(f"Real vs Synthetic Mean Difference |z|: {level}")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    savefig(out_dir / f"04_mean_zdiff_heatmap_{level}.png")


def plot_boxplots(real_df: pd.DataFrame, synth_df: pd.DataFrame, target: str, features: list[str], level: str, out_dir: Path, max_features: int) -> None:
    chosen = features[:max_features]
    ncols = 3
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, max(4, nrows * 3.7)))
    axes = np.array(axes).reshape(-1)
    plot_df = pd.concat([real_df.assign(source="real"), synth_df.assign(source="synthetic")], ignore_index=True)
    classes = sorted(synth_df[target].astype(str).unique())
    labels = []
    positions = []
    for idx, cls in enumerate(classes):
        labels.extend([f"{cls}\nreal", f"{cls}\nsynth"])
        positions.extend([idx * 3 + 1, idx * 3 + 2])
    for ax, feature in zip(axes, chosen):
        data = []
        for cls in classes:
            data.append(plot_df[(plot_df[target].astype(str) == cls) & (plot_df["source"] == "real")][feature])
            data.append(plot_df[(plot_df[target].astype(str) == cls) & (plot_df["source"] == "synthetic")][feature])
        ax.boxplot(data, positions=positions, showfliers=False, patch_artist=True)
        ax.set_title(feature)
        ax.set_xticks(positions, labels, rotation=45, ha="right", fontsize=7)
    for ax in axes[len(chosen):]:
        ax.axis("off")
    fig.suptitle(f"Real vs Synthetic Feature Distributions: {level}", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / f"05_feature_boxplots_{level}.png", bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"wrote {out_dir / f'05_feature_boxplots_{level}.png'}")


def plot_nearest_neighbor(summary_path: Path, level: str, out_dir: Path) -> None:
    if not summary_path.exists():
        return
    df = pd.read_csv(summary_path)
    df = df[(df["level"] == level) & (df["status"] == "ok")].copy()
    if df.empty or "near_duplicate_rate_1e_3" not in df.columns:
        return
    df.to_csv(out_dir / f"06_nearest_neighbor_summary_{level}.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(df["class"], df["near_duplicate_rate_1e_3"], color="#E45756")
    ax.set_title(f"Near-Duplicate Risk: Synthetic to Nearest Real Row: {level}")
    ax.set_ylabel("Rate with scaled NN distance < 1e-3")
    ax.set_xticklabels(df["class"], rotation=45, ha="right")
    savefig(out_dir / f"06_nearest_duplicate_rate_{level}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CTGAN quality visualizations.")
    parser.add_argument("--train-csv", type=Path, default=Path("train.csv"))
    parser.add_argument("--selected-features-json", type=Path, default=Path("advanced_feature_analysis/advanced_selected_features.json"))
    parser.add_argument("--ctgan-dir", type=Path, default=Path("ctgan_outputs"))
    parser.add_argument("--levels", default="conservative,medium,aggressive")
    parser.add_argument("--target", default="Label")
    parser.add_argument("--out-dir", type=Path, default=Path("visualizations/ctgan_quality"))
    parser.add_argument("--sample-per-class", type=int, default=5000)
    parser.add_argument("--chunksize", type=int, default=100000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--pca-points", type=int, default=30000)
    parser.add_argument("--boxplot-features", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    selected_features = load_selected_features(args.selected_features_json.expanduser().resolve())
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    ctgan_dir = args.ctgan_dir.expanduser().resolve()

    synth_frames = {}
    needed_labels = set()
    for level in levels:
        path = ctgan_dir / level / f"synthetic_{level}.csv"
        if path.exists():
            df = pd.read_csv(path, low_memory=False)
            synth_frames[level] = df[selected_features + [args.target]].copy()
            needed_labels.update(synth_frames[level][args.target].astype(str).unique())
        else:
            print(f"Skipping missing synthetic level: {path}")

    if not synth_frames:
        raise FileNotFoundError("No synthetic level files found. Run train_ctgan_augment_levels.py first.")

    print("Sampling real train rows for CTGAN quality plots...")
    real = sample_real_train(args.train_csv.expanduser().resolve(), args.target, selected_features, needed_labels, args.sample_per_class, args.chunksize, args.encoding, args.seed)
    real_counts = real[args.target].astype(str).value_counts()
    real.to_csv(out_dir / "real_sample_for_ctgan_quality.csv", index=False)

    summary_path = ctgan_dir / "ctgan_augmentation_summary.csv"
    for level, synth in synth_frames.items():
        level_dir = out_dir / level; level_dir.mkdir(parents=True, exist_ok=True)
        synth_counts = synth[args.target].astype(str).value_counts()
        plot_counts(real_counts, synth_counts, level, level_dir)
        plot_pca(real, synth, args.target, selected_features, level, level_dir, args.pca_points, args.seed)
        plot_correlation_difference(real, synth, selected_features, level, level_dir)
        plot_mean_std_deviation(real, synth, selected_features, level, level_dir)
        plot_boxplots(real, synth, args.target, selected_features, level, level_dir, args.boxplot_features)
        plot_nearest_neighbor(summary_path, level, level_dir)

    print(f"\nCTGAN visualizations written under: {out_dir}")


if __name__ == "__main__":
    main()
