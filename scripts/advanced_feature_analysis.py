#!/usr/bin/env python3
"""
Advanced feature analysis for CIC/UNSW multiclass intrusion detection.

This script replaces the first-pass feature selection with a more controlled pipeline:
  1. Build advanced engineered features from raw train.csv chunks.
  2. Create a stratified sample without writing a huge feature file.
  3. Detect highly correlated/redundant feature groups.
  4. Compute global multiclass feature scores.
  5. Compute one-vs-rest feature importance for every class.
  6. Compute pairwise feature importance for difficult class pairs.
  7. Run feature-group ablation on a validation split.
  8. Produce advanced_selected_features.json for the next training run.

Recommended usage:
    python3 advanced_feature_analysis.py train.csv --target Label

For a faster first pass:
    python3 advanced_feature_analysis.py train.csv --target Label --max-per-class 10000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


DROP_COLUMNS = {"Flow ID", "Src IP", "Dst IP", "Timestamp"}
CONSTANT_COLUMNS = {
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "URG Flag Count",
    "CWR Flag Count",
    "ECE Flag Count",
    "Fwd Bytes/Bulk Avg",
    "Fwd Packet/Bulk Avg",
    "Fwd Bulk Rate Avg",
}
DEFAULT_DIFFICULT_PAIRS = [
    ("Benign", "Fuzzers"),
    ("Exploits", "Reconnaissance"),
    ("DoS", "Exploits"),
    ("Analysis", "Benign"),
    ("Analysis", "Exploits"),
    ("Worms", "Exploits"),
    ("Backdoor", "Shellcode"),
    ("Generic", "Exploits"),
]
SERVICE_PORTS = {20, 21, 22, 23, 25, 53, 80, 110, 123, 143, 443, 445, 993, 995, 3306, 3389, 5432, 8080}


def sniff_sep(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace", newline="") as f:
        sample = f.read(1024 * 1024)
    try:
        return csv.Sniffer().sniff(sample).delimiter
    except csv.Error:
        return ","


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def safe_divide(a, b):
    b = pd.Series(b).replace(0, np.nan)
    return (pd.Series(a) / b).replace([np.inf, -np.inf], np.nan).fillna(0)


def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()

    def has(*cols: str) -> bool:
        return all(col in x.columns for col in cols)

    if has("Total Fwd Packet", "Total Bwd packets"):
        total_packets = x["Total Fwd Packet"] + x["Total Bwd packets"]
        x["Total Packets"] = total_packets
        x["Fwd Packet Ratio"] = safe_divide(x["Total Fwd Packet"], total_packets)
        x["Bwd Packet Ratio"] = safe_divide(x["Total Bwd packets"], total_packets)
        x["Packet Count Imbalance"] = safe_divide(x["Total Fwd Packet"] - x["Total Bwd packets"], total_packets)

    if has("Total Length of Fwd Packet", "Total Length of Bwd Packet"):
        total_bytes = x["Total Length of Fwd Packet"] + x["Total Length of Bwd Packet"]
        x["Total Bytes"] = total_bytes
        x["Fwd Byte Ratio"] = safe_divide(x["Total Length of Fwd Packet"], total_bytes)
        x["Bwd Byte Ratio"] = safe_divide(x["Total Length of Bwd Packet"], total_bytes)
        x["Byte Count Imbalance"] = safe_divide(x["Total Length of Fwd Packet"] - x["Total Length of Bwd Packet"], total_bytes)

    if has("Total Bytes", "Total Packets"):
        x["Bytes Per Packet"] = safe_divide(x["Total Bytes"], x["Total Packets"])

    if has("Flow Duration", "Total Packets"):
        x["Packets Per Duration"] = safe_divide(x["Total Packets"], x["Flow Duration"])

    if has("Flow Duration", "Total Bytes"):
        x["Bytes Per Duration"] = safe_divide(x["Total Bytes"], x["Flow Duration"])

    if has("Fwd Header Length", "Bwd Header Length"):
        header_total = x["Fwd Header Length"] + x["Bwd Header Length"]
        x["Header Length Imbalance"] = safe_divide(x["Fwd Header Length"] - x["Bwd Header Length"], header_total)

    if has("Packet Length Max", "Packet Length Min"):
        x["Packet Length Range"] = x["Packet Length Max"] - x["Packet Length Min"]

    if has("Fwd Packet Length Max", "Bwd Packet Length Max"):
        x["Fwd Bwd Max Packet Length Ratio"] = safe_divide(x["Fwd Packet Length Max"], x["Bwd Packet Length Max"])

    if has("Fwd Packet Length Mean", "Bwd Packet Length Mean"):
        x["Fwd Bwd Mean Packet Length Ratio"] = safe_divide(x["Fwd Packet Length Mean"], x["Bwd Packet Length Mean"])
        x["Mean Packet Length Imbalance"] = safe_divide(
            x["Fwd Packet Length Mean"] - x["Bwd Packet Length Mean"],
            x["Fwd Packet Length Mean"] + x["Bwd Packet Length Mean"],
        )

    for prefix in ["Flow IAT", "Fwd IAT", "Bwd IAT"]:
        mean_col = f"{prefix} Mean"
        std_col = f"{prefix} Std"
        if has(mean_col, std_col):
            x[f"{prefix} CV"] = safe_divide(x[std_col], x[mean_col])

    if has("Active Mean", "Idle Mean"):
        x["Active Idle Ratio"] = safe_divide(x["Active Mean"], x["Idle Mean"])
        x["Idle Active Ratio"] = safe_divide(x["Idle Mean"], x["Active Mean"])
        x["Active Idle Imbalance"] = safe_divide(x["Active Mean"] - x["Idle Mean"], x["Active Mean"] + x["Idle Mean"])

    if has("SYN Flag Count", "ACK Flag Count"):
        x["SYN ACK Ratio"] = safe_divide(x["SYN Flag Count"], x["ACK Flag Count"])

    if has("FIN Flag Count", "RST Flag Count"):
        x["FIN RST Sum"] = x["FIN Flag Count"] + x["RST Flag Count"]
        x["FIN RST Ratio"] = safe_divide(x["FIN Flag Count"], x["RST Flag Count"])

    if has("Total Packets"):
        for flag in ["SYN Flag Count", "ACK Flag Count", "PSH Flag Count", "FIN Flag Count", "RST Flag Count"]:
            if flag in x.columns:
                x[f"{flag} Per Packet"] = safe_divide(x[flag], x["Total Packets"])

    if has("Fwd Packets/s", "Bwd Packets/s"):
        x["Fwd Bwd Packet Rate Ratio"] = safe_divide(x["Fwd Packets/s"], x["Bwd Packets/s"])
        x["Packet Rate Imbalance"] = safe_divide(x["Fwd Packets/s"] - x["Bwd Packets/s"], x["Fwd Packets/s"] + x["Bwd Packets/s"])

    if has("Src Port"):
        x["Src Port Is Well Known"] = (x["Src Port"] <= 1023).astype(int)
        x["Src Port Is Ephemeral"] = (x["Src Port"] >= 49152).astype(int)
        x["Src Port Is Service"] = x["Src Port"].isin(SERVICE_PORTS).astype(int)

    if has("Dst Port"):
        x["Dst Port Is Well Known"] = (x["Dst Port"] <= 1023).astype(int)
        x["Dst Port Is Ephemeral"] = (x["Dst Port"] >= 49152).astype(int)
        x["Dst Port Is Service"] = x["Dst Port"].isin(SERVICE_PORTS).astype(int)
        x["Dst Port Is DNS"] = (x["Dst Port"] == 53).astype(int)
        x["Dst Port Is HTTP(S)"] = x["Dst Port"].isin({80, 443, 8080}).astype(int)
        x["Dst Port Is Remote Access"] = x["Dst Port"].isin({22, 23, 3389}).astype(int)

    return x


def transform_chunk(chunk: pd.DataFrame, target: str) -> pd.DataFrame:
    y = chunk[target].astype("string").fillna("<NA>")
    x = chunk.drop(columns=[col for col in DROP_COLUMNS if col in chunk.columns], errors="ignore")
    x = x.drop(columns=[col for col in CONSTANT_COLUMNS if col in x.columns], errors="ignore")
    x = x.drop(columns=[target], errors="ignore")

    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    x = add_advanced_features(x)

    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    x[target] = y
    return x


def stratified_sample_raw(path: Path, target: str, max_per_class: int, chunksize: int, encoding: str, sep: str, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    samples: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)

    reader = pd.read_csv(path, chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        transformed = transform_chunk(chunk, target)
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
            print(f"sample pass chunks={chunk_no}, kept={format_int(kept)}")

    rows = []
    print("\nSample summary:")
    for label in sorted(samples):
        print(f"  {label}: seen={format_int(seen[label])}, kept={format_int(len(samples[label]))}")
        rows.extend(samples[label])
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def split_x_y(df: pd.DataFrame, target: str):
    y_text = df[target].astype(str)
    x = df.drop(columns=[target]).copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    le = LabelEncoder()
    y = le.fit_transform(y_text)
    return x, y, le


def correlation_groups(x: pd.DataFrame, threshold: float) -> pd.DataFrame:
    corr = x.corr(method="spearman").abs()
    visited = set()
    rows = []
    group_id = 0
    for col in corr.columns:
        if col in visited:
            continue
        linked = corr.index[(corr[col] >= threshold) & (corr.index != col)].tolist()
        group = sorted(set([col] + linked))
        if len(group) > 1:
            group_id += 1
            for feature in group:
                visited.add(feature)
                rows.append({"group_id": group_id, "feature": feature, "group_size": len(group)})
    return pd.DataFrame(rows)


def global_scores(x: pd.DataFrame, y: np.ndarray, seed: int, estimators: int) -> pd.DataFrame:
    print("Computing global ANOVA / mutual information / ExtraTrees scores...")
    f_scores, f_p = f_classif(x, y)
    mi = mutual_info_classif(x, y, random_state=seed, discrete_features=False)
    tree = ExtraTreesClassifier(
        n_estimators=estimators,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
    )
    tree.fit(x, y)
    df = pd.DataFrame(
        {
            "feature": x.columns,
            "anova_f": np.nan_to_num(f_scores),
            "anova_pvalue": np.nan_to_num(f_p, nan=1.0),
            "mutual_info": np.nan_to_num(mi),
            "extra_trees_importance": np.nan_to_num(tree.feature_importances_),
        }
    )
    scaled = MinMaxScaler().fit_transform(df[["anova_f", "mutual_info", "extra_trees_importance"]])
    df["global_combined_score"] = scaled.mean(axis=1)
    return df.sort_values("global_combined_score", ascending=False)


def balanced_binary_subset(x: pd.DataFrame, y_text: pd.Series, positive_label: str, seed: int, max_negative: int):
    pos_idx = y_text[y_text == positive_label].index.to_numpy()
    neg_idx = y_text[y_text != positive_label].index.to_numpy()
    rng = np.random.default_rng(seed)
    neg_take = min(len(neg_idx), max(max_negative, len(pos_idx) * 4))
    if len(neg_idx) > neg_take:
        neg_idx = rng.choice(neg_idx, size=neg_take, replace=False)
    idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(idx)
    return x.loc[idx], (y_text.loc[idx] == positive_label).astype(int).to_numpy()


def one_vs_rest_importance(x: pd.DataFrame, y_text: pd.Series, labels: list[str], seed: int, estimators: int, max_negative: int, repeats: int) -> pd.DataFrame:
    rows = []
    for i, label in enumerate(labels):
        print(f"One-vs-rest importance: {label}")
        bx, by = balanced_binary_subset(x, y_text, label, seed + i, max_negative)
        if by.sum() < 5 or len(np.unique(by)) < 2:
            continue
        x_train, x_val, y_train, y_val = train_test_split(bx, by, test_size=0.3, stratify=by, random_state=seed)
        model = ExtraTreesClassifier(n_estimators=estimators, class_weight="balanced", min_samples_leaf=2, n_jobs=-1, random_state=seed + i)
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        base_f1 = f1_score(y_val, pred, zero_division=0)
        try:
            proba = model.predict_proba(x_val)[:, 1]
            auc = roc_auc_score(y_val, proba)
        except Exception:
            auc = np.nan
        perm = permutation_importance(model, x_val, y_val, scoring="f1", n_repeats=repeats, random_state=seed + i, n_jobs=1)
        for feature, tree_score, perm_mean, perm_std in zip(x.columns, model.feature_importances_, perm.importances_mean, perm.importances_std):
            rows.append(
                {
                    "class": label,
                    "feature": feature,
                    "tree_importance": tree_score,
                    "permutation_importance": perm_mean,
                    "permutation_std": perm_std,
                    "binary_f1": base_f1,
                    "binary_auc": auc,
                    "positive_support": int(by.sum()),
                    "negative_support": int((by == 0).sum()),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["tree_norm"] = df.groupby("class")["tree_importance"].transform(lambda s: s / s.max() if s.max() > 0 else 0)
    df["perm_positive"] = df["permutation_importance"].clip(lower=0)
    df["perm_norm"] = df.groupby("class")["perm_positive"].transform(lambda s: s / s.max() if s.max() > 0 else 0)
    df["combined_ovr_score"] = (df["tree_norm"] + df["perm_norm"]) / 2
    return df.sort_values(["class", "combined_ovr_score"], ascending=[True, False])


def pairwise_importance(x: pd.DataFrame, y_text: pd.Series, pairs: list[tuple[str, str]], seed: int, estimators: int, repeats: int) -> pd.DataFrame:
    rows = []
    present = set(y_text.unique())
    for pair_no, (a, b) in enumerate(pairs):
        if a not in present or b not in present:
            continue
        print(f"Pairwise importance: {a} vs {b}")
        mask = y_text.isin([a, b])
        px = x.loc[mask]
        py = (y_text.loc[mask] == a).astype(int).to_numpy()
        if min(py.sum(), (py == 0).sum()) < 5:
            continue
        x_train, x_val, y_train, y_val = train_test_split(px, py, test_size=0.3, stratify=py, random_state=seed + pair_no)
        model = ExtraTreesClassifier(n_estimators=estimators, class_weight="balanced", min_samples_leaf=2, n_jobs=-1, random_state=seed + pair_no)
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        base_f1 = f1_score(y_val, pred, zero_division=0)
        try:
            auc = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        except Exception:
            auc = np.nan
        perm = permutation_importance(model, x_val, y_val, scoring="f1", n_repeats=repeats, random_state=seed + pair_no, n_jobs=1)
        for feature, tree_score, perm_mean, perm_std in zip(x.columns, model.feature_importances_, perm.importances_mean, perm.importances_std):
            rows.append(
                {
                    "class_a": a,
                    "class_b": b,
                    "pair": f"{a} vs {b}",
                    "feature": feature,
                    "tree_importance": tree_score,
                    "permutation_importance": perm_mean,
                    "permutation_std": perm_std,
                    "pairwise_f1": base_f1,
                    "pairwise_auc": auc,
                    "support_a": int(py.sum()),
                    "support_b": int((py == 0).sum()),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["tree_norm"] = df.groupby("pair")["tree_importance"].transform(lambda s: s / s.max() if s.max() > 0 else 0)
    df["perm_positive"] = df["permutation_importance"].clip(lower=0)
    df["perm_norm"] = df.groupby("pair")["perm_positive"].transform(lambda s: s / s.max() if s.max() > 0 else 0)
    df["combined_pairwise_score"] = (df["tree_norm"] + df["perm_norm"]) / 2
    return df.sort_values(["pair", "combined_pairwise_score"], ascending=[True, False])


def feature_groups(features: list[str]) -> dict[str, list[str]]:
    groups = {
        "port_protocol": [],
        "packet_count": [],
        "byte_length": [],
        "ratio_imbalance": [],
        "timing_iat": [],
        "active_idle": [],
        "flags": [],
        "rate": [],
        "window_header": [],
        "bulk_subflow": [],
    }
    for f in features:
        fl = f.lower()
        if "port" in fl or "protocol" in fl:
            groups["port_protocol"].append(f)
        if "packet" in fl and "length" not in fl:
            groups["packet_count"].append(f)
        if "byte" in fl or "length" in fl or "segment size" in fl or "average packet size" in fl:
            groups["byte_length"].append(f)
        if "ratio" in fl or "imbalance" in fl or "per packet" in fl:
            groups["ratio_imbalance"].append(f)
        if "iat" in fl or "duration" in fl:
            groups["timing_iat"].append(f)
        if "active" in fl or "idle" in fl:
            groups["active_idle"].append(f)
        if "flag" in fl or "syn" in fl or "ack" in fl or "fin" in fl or "rst" in fl or "psh" in fl:
            groups["flags"].append(f)
        if "/s" in f or "rate" in fl or "per duration" in fl:
            groups["rate"].append(f)
        if "win" in fl or "header" in fl:
            groups["window_header"].append(f)
        if "bulk" in fl or "subflow" in fl:
            groups["bulk_subflow"].append(f)
    return {k: sorted(set(v)) for k, v in groups.items() if v}


def ablation_study(x: pd.DataFrame, y: np.ndarray, seed: int, estimators: int) -> pd.DataFrame:
    groups = feature_groups(x.columns.tolist())
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)

    def score(cols: list[str]) -> tuple[float, float]:
        model = RandomForestClassifier(n_estimators=estimators, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=seed)
        model.fit(x_train[cols], y_train)
        pred = model.predict(x_val[cols])
        return f1_score(y_val, pred, average="macro", zero_division=0), balanced_accuracy_score(y_val, pred)

    all_cols = x.columns.tolist()
    base_macro, base_bal = score(all_cols)
    rows = [{"removed_group": "none_baseline", "removed_feature_count": 0, "macro_f1": base_macro, "balanced_accuracy": base_bal, "macro_f1_delta": 0.0, "balanced_accuracy_delta": 0.0}]
    for group, cols in groups.items():
        keep = [c for c in all_cols if c not in cols]
        if not keep:
            continue
        macro, bal = score(keep)
        rows.append(
            {
                "removed_group": group,
                "removed_feature_count": len(cols),
                "macro_f1": macro,
                "balanced_accuracy": bal,
                "macro_f1_delta": macro - base_macro,
                "balanced_accuracy_delta": bal - base_bal,
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1_delta")


def choose_features(global_df: pd.DataFrame, ovr_df: pd.DataFrame, pair_df: pd.DataFrame, corr_df: pd.DataFrame, top_global: int, top_per_class: int, top_per_pair: int) -> list[str]:
    selected = set(global_df.head(top_global)["feature"].tolist())
    if not ovr_df.empty:
        selected.update(ovr_df.groupby("class").head(top_per_class)["feature"].tolist())
    if not pair_df.empty:
        selected.update(pair_df.groupby("pair").head(top_per_pair)["feature"].tolist())

    # If a selected feature is in a correlation group, keep the highest global-score member in that group.
    global_rank = global_df.set_index("feature")["global_combined_score"].to_dict()
    if not corr_df.empty:
        for _, group in corr_df.groupby("group_id"):
            members = group["feature"].tolist()
            chosen_members = [m for m in members if m in selected]
            if len(chosen_members) > 1:
                keep = max(chosen_members, key=lambda f: global_rank.get(f, 0.0))
                for m in chosen_members:
                    if m != keep:
                        selected.discard(m)

    order = global_df[global_df["feature"].isin(selected)]["feature"].tolist()
    leftovers = sorted(selected - set(order))
    return order + leftovers


def write_report(path: Path, global_df: pd.DataFrame, ovr_df: pd.DataFrame, pair_df: pd.DataFrame, ablation_df: pd.DataFrame, selected: list[str]) -> None:
    lines = ["# Advanced Feature Analysis Report", ""]
    lines += ["## Global Top Features", ""]
    for _, row in global_df.head(20).iterrows():
        lines.append(f"- `{row['feature']}`: combined={row['global_combined_score']:.4f}, mi={row['mutual_info']:.4f}, tree={row['extra_trees_importance']:.4f}")
    lines += ["", "## One-vs-Rest Top Features", ""]
    if not ovr_df.empty:
        for cls, group in ovr_df.groupby("class"):
            lines.append(f"### {cls}")
            for _, row in group.head(8).iterrows():
                lines.append(f"- `{row['feature']}`: combined={row['combined_ovr_score']:.4f}, perm={row['permutation_importance']:.4f}, f1={row['binary_f1']:.4f}, auc={row['binary_auc']:.4f}")
            lines.append("")
    lines += ["", "## Pairwise Top Features", ""]
    if not pair_df.empty:
        for pair, group in pair_df.groupby("pair"):
            lines.append(f"### {pair}")
            for _, row in group.head(8).iterrows():
                lines.append(f"- `{row['feature']}`: combined={row['combined_pairwise_score']:.4f}, perm={row['permutation_importance']:.4f}, f1={row['pairwise_f1']:.4f}, auc={row['pairwise_auc']:.4f}")
            lines.append("")
    lines += ["", "## Group Ablation", ""]
    for _, row in ablation_df.iterrows():
        lines.append(f"- `{row['removed_group']}` removed: macro_f1={row['macro_f1']:.4f}, delta={row['macro_f1_delta']:.4f}, balanced_acc={row['balanced_accuracy']:.4f}")
    lines += ["", "## Advanced Selected Features", "", f"Selected feature count: {len(selected)}", ""]
    lines += [f"- `{feature}`" for feature in selected]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced feature analysis and selection.")
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("--target", default="Label")
    parser.add_argument("--out-dir", type=Path, default=Path("advanced_feature_analysis"))
    parser.add_argument("--max-per-class", type=int, default=25_000)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--tree-estimators", type=int, default=160)
    parser.add_argument("--importance-estimators", type=int, default=120)
    parser.add_argument("--ablation-estimators", type=int, default=120)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--max-negative-ovr", type=int, default=50_000)
    parser.add_argument("--top-global", type=int, default=35)
    parser.add_argument("--top-per-class", type=int, default=10)
    parser.add_argument("--top-per-pair", type=int, default=10)
    args = parser.parse_args()

    train_path = args.train_csv.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sep = sniff_sep(train_path, args.encoding)

    print("Sampling and engineering features from raw train CSV...")
    df = stratified_sample_raw(train_path, args.target, args.max_per_class, args.chunksize, args.encoding, sep, args.seed)
    try:
        df.to_parquet(out_dir / "advanced_feature_sample.parquet", index=False)
    except Exception as exc:
        print(f"Parquet sample write skipped ({exc}); writing CSV sample instead.")
        df.to_csv(out_dir / "advanced_feature_sample.csv", index=False)
    print(f"Sample rows: {format_int(df.shape[0])}")
    print(f"Columns including target: {format_int(df.shape[1])}")

    x, y, le = split_x_y(df, args.target)
    labels = le.classes_.tolist()
    y_text = df[args.target].astype(str)

    corr_df = correlation_groups(x, args.corr_threshold)
    corr_df.to_csv(out_dir / "correlation_groups.csv", index=False)

    global_df = global_scores(x, y, args.seed, args.tree_estimators)
    global_df.to_csv(out_dir / "global_feature_scores.csv", index=False)

    ovr_df = one_vs_rest_importance(x, y_text, labels, args.seed, args.importance_estimators, args.max_negative_ovr, args.permutation_repeats)
    ovr_df.to_csv(out_dir / "one_vs_rest_importance.csv", index=False)

    pair_df = pairwise_importance(x, y_text, DEFAULT_DIFFICULT_PAIRS, args.seed, args.importance_estimators, args.permutation_repeats)
    pair_df.to_csv(out_dir / "pairwise_class_importance.csv", index=False)

    ablation_df = ablation_study(x, y, args.seed, args.ablation_estimators)
    ablation_df.to_csv(out_dir / "feature_group_ablation.csv", index=False)

    selected = choose_features(global_df, ovr_df, pair_df, corr_df, args.top_global, args.top_per_class, args.top_per_pair)
    selected_payload = {
        "selected_feature_count": len(selected),
        "selected_features": selected,
        "source_train_csv": str(train_path),
        "analysis_sample_rows": int(df.shape[0]),
        "labels": labels,
        "selection_strategy": {
            "top_global": args.top_global,
            "top_per_class": args.top_per_class,
            "top_per_pair": args.top_per_pair,
            "correlation_threshold": args.corr_threshold,
            "difficulty_pairs": [list(p) for p in DEFAULT_DIFFICULT_PAIRS],
        },
    }
    (out_dir / "advanced_selected_features.json").write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")
    write_report(out_dir / "advanced_feature_analysis_report.md", global_df, ovr_df, pair_df, ablation_df, selected)

    print("\nDone.")
    print(f"Outputs: {out_dir}")
    print(f"Advanced selected features: {out_dir / 'advanced_selected_features.json'}")
    print(f"Report: {out_dir / 'advanced_feature_analysis_report.md'}")


if __name__ == "__main__":
    main()
