#!/usr/bin/env python3
"""
Large CSV profiler for CIC/UNSW-style datasets.

Usage:
    python csv_profile_large.py /path/to/dataset.csv
    python csv_profile_large.py /path/to/dataset.csv --target Label
    python csv_profile_large.py /path/to/dataset.csv --sample-out sample_100k.csv

This script reads the CSV in chunks, so it does not load the whole file into RAM.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def sniff_dialect(path: Path, encoding: str) -> csv.Dialect:
    with path.open("r", encoding=encoding, errors="replace", newline="") as f:
        sample = f.read(1024 * 1024)
    try:
        return csv.Sniffer().sniff(sample)
    except csv.Error:
        return csv.excel


def detect_target(columns: list[str], explicit_target: str | None) -> str | None:
    if explicit_target:
        return explicit_target

    candidates = [
        "label",
        "Label",
        "attack_cat",
        "Attack",
        "class",
        "Class",
        "target",
        "Target",
    ]
    for name in candidates:
        if name in columns:
            return name
    return None


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def update_numeric_stats(stats: dict, column: str, series: pd.Series) -> None:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return

    item = stats.setdefault(
        column,
        {
            "count": 0,
            "sum": 0.0,
            "sum_sq": 0.0,
            "min": math.inf,
            "max": -math.inf,
        },
    )
    values = valid.astype("float64")
    item["count"] += int(values.shape[0])
    item["sum"] += float(values.sum())
    item["sum_sq"] += float((values * values).sum())
    item["min"] = min(item["min"], float(values.min()))
    item["max"] = max(item["max"], float(values.max()))


def write_sample(input_path: Path, output_path: Path, n_rows: int, encoding: str, sep: str) -> None:
    sample = pd.read_csv(input_path, nrows=n_rows, encoding=encoding, sep=sep, low_memory=False)
    sample.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile a very large CSV without loading it fully.")
    parser.add_argument("csv_path", type=Path, help="CSV file path")
    parser.add_argument("--target", default=None, help="Target/label column name. Example: Label")
    parser.add_argument("--chunksize", type=int, default=100_000, help="Rows per chunk")
    parser.add_argument("--encoding", default="utf-8", help="CSV encoding")
    parser.add_argument("--top-n", type=int, default=20, help="Top value counts to keep per object column")
    parser.add_argument("--sample-out", type=Path, default=None, help="Optional output path for first N sampled rows")
    parser.add_argument("--sample-rows", type=int, default=100_000, help="Rows to export when --sample-out is used")
    args = parser.parse_args()

    path = args.csv_path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    dialect = sniff_dialect(path, args.encoding)
    sep = dialect.delimiter

    print(f"\nDosya: {path}")
    print(f"Boyut: {path.stat().st_size / (1024 ** 3):.2f} GB")
    print(f"Algilanan ayirici: {repr(sep)}")
    print(f"Chunk boyutu: {format_int(args.chunksize)} satir\n")

    reader = pd.read_csv(
        path,
        chunksize=args.chunksize,
        encoding=args.encoding,
        sep=sep,
        low_memory=False,
    )

    total_rows = 0
    columns: list[str] | None = None
    target_col: str | None = None
    missing_counts: Counter[str] = Counter()
    dtype_counts: dict[str, Counter[str]] = defaultdict(Counter)
    target_counts: Counter[str] = Counter()
    object_value_counts: dict[str, Counter[str]] = defaultdict(Counter)
    numeric_stats: dict[str, dict] = {}

    for chunk_no, chunk in enumerate(reader, start=1):
        if columns is None:
            columns = list(chunk.columns)
            target_col = detect_target(columns, args.target)
            print(f"Kolon sayisi: {len(columns)}")
            print("Kolonlar:")
            for col in columns:
                print(f"  - {col}")
            print()
            if target_col:
                print(f"Hedef/label kolonu: {target_col}\n")
            else:
                print("Hedef/label kolonu otomatik bulunamadi. Gerekirse --target ile ver.\n")

        total_rows += int(chunk.shape[0])

        for col in chunk.columns:
            missing_counts[col] += int(chunk[col].isna().sum())
            dtype_counts[col][str(chunk[col].dtype)] += int(chunk.shape[0])

        if target_col and target_col in chunk.columns:
            target_counts.update(chunk[target_col].astype("string").fillna("<NA>").tolist())

        for col in chunk.columns:
            if col == target_col:
                continue
            if pd.api.types.is_numeric_dtype(chunk[col]):
                update_numeric_stats(numeric_stats, col, chunk[col])
            else:
                values = chunk[col].astype("string").fillna("<NA>")
                object_value_counts[col].update(values.value_counts().head(args.top_n).to_dict())

        if chunk_no % 10 == 0:
            print(f"Islenen satir: {format_int(total_rows)}")

    if columns is None:
        print("CSV bos gorunuyor.")
        return

    print("\n=== GENEL OZET ===")
    print(f"Toplam satir: {format_int(total_rows)}")
    print(f"Toplam kolon: {len(columns)}")

    print("\n=== KOLON TIPLERI VE EKSIK DEGERLER ===")
    for col in columns:
        dtype_summary = ", ".join(f"{dtype}: {format_int(count)}" for dtype, count in dtype_counts[col].most_common())
        miss = missing_counts[col]
        miss_pct = (miss / total_rows * 100) if total_rows else 0
        print(f"{col}: dtype=({dtype_summary}), missing={format_int(miss)} ({miss_pct:.2f}%)")

    if target_col:
        print("\n=== HEDEF/LABEL DAGILIMI ===")
        for label, count in target_counts.most_common():
            pct = count / total_rows * 100 if total_rows else 0
            print(f"{label}: {format_int(count)} ({pct:.2f}%)")

        print("\n=== TRAIN/TEST ONERISI ===")
        print("Sinif dagilimini korumak icin stratified split kullan.")
        print("Baslangic icin: train=%80, test=%20; veri cok buyukse once train=%10-30 ile deneme egitimi yap.")
        min_class = min(target_counts.values()) if target_counts else 0
        if min_class < 2:
            print("Uyari: En kucuk sinifta 2'den az ornek var; stratified split sorun cikarabilir.")
        elif min_class < 10:
            print("Uyari: Bazi siniflar cok az ornekli; test_size oranini sinif sayilarina gore dikkatli sec.")

    print("\n=== SAYISAL KOLON OZETLERI ===")
    for col, item in numeric_stats.items():
        count = item["count"]
        mean = item["sum"] / count if count else float("nan")
        variance = (item["sum_sq"] / count - mean * mean) if count else float("nan")
        std = math.sqrt(max(variance, 0.0)) if count else float("nan")
        print(
            f"{col}: count={format_int(count)}, min={item['min']:.6g}, "
            f"max={item['max']:.6g}, mean={mean:.6g}, std={std:.6g}"
        )

    if object_value_counts:
        print("\n=== KATEGORIK/TEXT KOLONLAR ICIN TOP DEGERLER ===")
        for col, counter in object_value_counts.items():
            print(f"\n{col}:")
            for value, count in counter.most_common(args.top_n):
                print(f"  {value}: {format_int(count)}")

    if args.sample_out:
        output_path = args.sample_out.expanduser().resolve()
        write_sample(path, output_path, args.sample_rows, args.encoding, sep)
        print(f"\nIlk {format_int(args.sample_rows)} satir ornek olarak yazildi: {output_path}")


if __name__ == "__main__":
    main()
