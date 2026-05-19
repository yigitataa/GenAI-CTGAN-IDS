#!/usr/bin/env python3
"""
Create clean stratified train/validation/final-test splits for a large CSV.

This is the V2 split script. Use final_test.csv only once, after all feature
engineering, model selection, and hyperparameter decisions are frozen.

Default split:
    train=70%, val=15%, final_test=15%

Usage:
    python3 split_train_val_test.py CICFlowMeter.csv --target Label
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import pandas as pd


def sniff_sep(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace", newline="") as f:
        sample = f.read(1024 * 1024)
    try:
        return csv.Sniffer().sniff(sample).delimiter
    except csv.Error:
        return ","


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def count_labels(path: Path, target: str, chunksize: int, encoding: str, sep: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    reader = pd.read_csv(path, usecols=[target], chunksize=chunksize, encoding=encoding, sep=sep, low_memory=False)
    for chunk_no, chunk in enumerate(reader, start=1):
        counts.update(chunk[target].astype("string").fillna("<NA>").tolist())
        if chunk_no % 10 == 0:
            print(f"count pass chunks={chunk_no}")
    return counts


def prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")
        path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified train/validation/final-test split for large CSV files.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--target", default="Label")
    parser.add_argument("--train-out", type=Path, default=Path("train.csv"))
    parser.add_argument("--val-out", type=Path, default=Path("val.csv"))
    parser.add_argument("--test-out", type=Path, default=Path("final_test.csv"))
    parser.add_argument("--train-size", type=float, default=0.70)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    total_ratio = args.train_size + args.val_size + args.test_size
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError("train/val/test ratios must sum to 1.0")

    input_path = args.csv_path.expanduser().resolve()
    train_path = args.train_out.expanduser().resolve()
    val_path = args.val_out.expanduser().resolve()
    test_path = args.test_out.expanduser().resolve()

    for output in [train_path, val_path, test_path]:
        prepare_output(output, args.overwrite)

    sep = sniff_sep(input_path, args.encoding)
    print(f"Input: {input_path}")
    print(f"Separator: {repr(sep)}")
    print("Counting labels...")
    label_counts = count_labels(input_path, args.target, args.chunksize, args.encoding, sep)

    val_quota = {label: round(count * args.val_size) for label, count in label_counts.items()}
    test_quota = {label: round(count * args.test_size) for label, count in label_counts.items()}
    remaining = dict(label_counts)
    remaining_val = dict(val_quota)
    remaining_test = dict(test_quota)

    print("\nSplit quotas:")
    for label, count in label_counts.most_common():
        train_count = count - val_quota[label] - test_quota[label]
        print(
            f"{label}: total={format_int(count)}, "
            f"train={format_int(train_count)}, val={format_int(val_quota[label])}, test={format_int(test_quota[label])}"
        )

    rng = random.Random(args.seed)
    wrote_header = False
    train_rows = val_rows = test_rows = 0

    reader = pd.read_csv(input_path, chunksize=args.chunksize, encoding=args.encoding, sep=sep, low_memory=False)
    print("\nWriting split files...")
    for chunk_no, chunk in enumerate(reader, start=1):
        val_indices = []
        test_indices = []

        labels = chunk[args.target].astype("string").fillna("<NA>")
        for row_index, label_value in labels.items():
            label = str(label_value)
            if remaining[label] <= 0:
                continue

            p_val = remaining_val[label] / remaining[label]
            draw = rng.random()
            if draw < p_val:
                val_indices.append(row_index)
                remaining_val[label] -= 1
                remaining[label] -= 1
                continue

            p_test = remaining_test[label] / max(remaining[label] - remaining_val[label], 1)
            if rng.random() < p_test:
                test_indices.append(row_index)
                remaining_test[label] -= 1

            remaining[label] -= 1

        val_part = chunk.loc[val_indices]
        test_part = chunk.loc[test_indices]
        train_part = chunk.drop(index=val_indices + test_indices)

        train_part.to_csv(train_path, mode="a", index=False, header=not wrote_header)
        val_part.to_csv(val_path, mode="a", index=False, header=not wrote_header)
        test_part.to_csv(test_path, mode="a", index=False, header=not wrote_header)
        wrote_header = True

        train_rows += int(train_part.shape[0])
        val_rows += int(val_part.shape[0])
        test_rows += int(test_part.shape[0])

        if chunk_no % 10 == 0:
            print(
                f"write pass chunks={chunk_no}, train={format_int(train_rows)}, "
                f"val={format_int(val_rows)}, test={format_int(test_rows)}"
            )

    metadata = {
        "source": str(input_path),
        "target": args.target,
        "seed": args.seed,
        "ratios": {"train": args.train_size, "val": args.val_size, "final_test": args.test_size},
        "rows": {"train": train_rows, "val": val_rows, "final_test": test_rows},
        "label_counts": dict(label_counts),
        "val_quota": val_quota,
        "test_quota": test_quota,
    }
    Path("split_metadata.json").write_text(__import__("json").dumps(metadata, indent=2), encoding="utf-8")

    print("\nDone.")
    print(f"Train:      {train_path} rows={format_int(train_rows)}")
    print(f"Validation: {val_path} rows={format_int(val_rows)}")
    print(f"Final test: {test_path} rows={format_int(test_rows)}")
    print("Remember: do not use final_test.csv until the very end.")


if __name__ == "__main__":
    main()
