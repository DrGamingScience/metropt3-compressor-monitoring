"""
scripts/build_features.py

Reproducible CLI pipeline to build the shared per-minute 35-feature table
(`features.csv`), reference timeline (`timeline.csv`), and filtered reference
training set (`train_reference_features.csv`) for MetroPT-3 (Issues #3 & #22).

Supports both the legacy single split (`--protocol legacy`) and the upgraded
2-Fold Expanding-Window protocol (`--protocol fold1`, `--protocol fold2`,
`--protocol fold2_aug_stability`, or `--protocol all-folds`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audit import FOLD_SPLIT_BOUNDARIES, load_raw_metropt
from src.features import (
    FEATURE_COLUMNS,
    FeatureConfig,
    build_feature_table,
    get_reference_train_mask,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_single_protocol(
    raw_df: pd.DataFrame,
    config: FeatureConfig,
    output_dir: Path,
) -> dict:
    """Build and export features.csv, timeline.csv, train_reference_features.csv, and feature_summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    features_df, timeline_df, summary = build_feature_table(raw_df, config=config)
    print(
        f"[{config.protocol}] Computed {len(features_df):,} valid feature rows out of "
        f"{len(timeline_df):,} timeline minutes in {time.perf_counter() - t1:.2f}s."
    )

    features_path = output_dir / "features.csv"
    timeline_path = output_dir / "timeline.csv"
    ref_train_path = output_dir / "train_reference_features.csv"
    summary_json_path = output_dir / "feature_summary.json"

    features_df.to_csv(features_path, index=False, float_format="%.6f", lineterminator="\n")
    timeline_df.to_csv(timeline_path, index=False, lineterminator="\n")

    ref_mask = get_reference_train_mask(timeline_df, window_minutes=config.window_minutes)
    ref_timestamps = set(timeline_df.loc[ref_mask, "timestamp"])
    ref_train_df = features_df[features_df["timestamp"].isin(ref_timestamps)].reset_index(drop=True)
    ref_train_df.to_csv(ref_train_path, index=False, float_format="%.6f", lineterminator="\n")

    checksums = {
        "features.csv": _sha256(features_path),
        "timeline.csv": _sha256(timeline_path),
        "train_reference_features.csv": _sha256(ref_train_path),
    }
    summary["checksums"] = checksums

    with open(summary_json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    for split_name, info in summary["splits"].items():
        print(
            f"  {split_name:12s}: valid={info['valid_minutes']:7,d} / "
            f"total={info['total_minutes']:7,d} (incident_valid={info['valid_incident_minutes']:,d})"
        )
    if "train" in summary["splits"]:
        print(f"  reference_train: {summary['reference_train_minutes']:,d}")
    return summary


def write_feature_report(summary: dict, output_path: Path) -> None:
    """Write a concise markdown summary of a single-protocol feature table generation."""
    cfg = summary["config"]
    clean = summary["cleaning"]
    splits = summary["splits"]
    protocol = summary.get("protocol", "legacy")

    rows = []
    for split_name, info in splits.items():
        valid_pct = (
            (info["valid_minutes"] / info["total_minutes"]) * 100.0
            if info["total_minutes"] > 0
            else 0.0
        )
        rows.append(
            f"| `{split_name}` | {info['total_minutes']:,} | {info['valid_minutes']:,} "
            f"| {info['dropped_minutes']:,} | {valid_pct:.2f}% | {info['valid_incident_minutes']:,} |"
        )
    split_table = "\n".join(rows)
    col_list = ", ".join(f"`{c}`" for c in FEATURE_COLUMNS)

    flatline_thr = cfg.get("flatline_min_minutes")
    flatline_desc = (
        f"`{flatline_thr} phút` (loại bỏ chuỗi cả 7 cảm biến analog giữ nguyên liên tiếp ≥ {flatline_thr} phút, ngắt khi `dt > {cfg['max_gap_seconds']}s`)"
        if flatline_thr is not None
        else "Tắt (`None`)"
    )

    checksum_rows = "\n".join(
        f"| `{name}` | `{digest}` |"
        for name, digest in summary.get("checksums", {}).items()
    )

    content = f"""# Bảng đặc trưng cảm biến theo phút MetroPT-3 (`{protocol}`)

**Issues**: [#3](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) · [#22](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/22)  
**Giao thức**: `{protocol}`  
**Lệnh tái lập**:
```bash
python scripts/build_features.py --protocol {protocol}
```

---

## 1. Cấu hình trích xuất đặc trưng

- **Cửa sổ trượt lùi**: `[t - {cfg['window_minutes']} phút, t)` (nửa mở, không rò rỉ tương lai tại hoặc sau `t`)
- **Bước trượt (stride)**: `{cfg['stride_minutes']} phút`
- **Số mẫu tối thiểu (`min_samples`)**: `{cfg['min_samples']}` mẫu hợp lệ trong cửa sổ 5 phút
- **Ngưỡng loại khoảng trống (`max_gap_seconds`)**: `{cfg['max_gap_seconds']} giây`
- **Rule lọc flatline (`flatline_min_minutes`)**: {flatline_desc}
- **35 cột đặc trưng theo đúng thứ tự `#1`**: {col_list}

---

## 2. Kết quả làm sạch bản ghi thô

| Hạng mục | Số bản ghi |
|---|---:|
| Tổng bản ghi thô ban đầu | {clean['initial_rows']:,} |
| Loại bỏ do timestamp lỗi | {clean['dropped_invalid_ts']:,} |
| Loại bỏ do timestamp trùng lặp (`keep='first'`) | {clean['dropped_duplicates']:,} |
| Loại bỏ do khuyết giá trị (`NaN` trên 7 cảm biến) | {clean['dropped_nan']:,} |
| Loại bỏ do lỗi vật lý ngoài cận | {clean['dropped_physical_faults']:,} |
| Loại bỏ do flatline ({clean.get('dropped_flatline_runs', 0)} chuỗi) | {clean.get('dropped_flatline_records', 0):,} |
| **Bản ghi sạch đưa vào trích xuất** | **{clean['cleaned_rows']:,}** |

---

## 3. Thống kê mốc thời gian hợp lệ theo từng tập

| Tập (`split`) | Tổng số phút timeline | Số mốc hợp lệ (`is_valid=1`) | Số mốc bị loại (`is_valid=0`) | Tỷ lệ hợp lệ | Số mốc sự cố hợp lệ (`label=1`) |
|---|---:|---:|---:|---:|---:|
{split_table}

- **Tổng số phút trên `timeline.csv`**: `{summary['total_timeline_minutes']:,}`
- **Tổng số mốc hợp lệ trên `features.csv`**: `{summary['total_valid_minutes']:,}`
- **Số mốc tập Train tham chiếu (`train_reference_features.csv`)**: `{summary['reference_train_minutes']:,}`
- **Số mốc hợp lệ thuộc `train` bị loại do giao `E01`/`E02`**: `{summary['excluded_train_incident_overlap_minutes']:,}`

---

## 4. Checksum SHA256

| Tệp | SHA256 |
|---|---|
{checksum_rows}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build per-minute 35-feature table and reference timeline for MetroPT-3."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/raw/extracted/MetroPT3(AirCompressor).csv"),
        help="Path to raw MetroPT-3 CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to export features.csv, timeline.csv, and train_reference_features.csv.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("docs/feature-table.md"),
        help="Path to write markdown summary report (skipped for --protocol all-folds unless specified).",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        choices=list(FOLD_SPLIT_BOUNDARIES.keys()) + ["all-folds"],
        default="legacy",
        help="Split protocol: legacy, fold1, fold2, fold2_aug_stability, or all-folds.",
    )
    parser.add_argument("--window-minutes", type=int, default=5)
    parser.add_argument("--stride-minutes", type=int, default=1)
    parser.add_argument("--min-samples", type=int, default=15)
    parser.add_argument("--max-gap-seconds", type=float, default=120.0)
    parser.add_argument(
        "--flatline-min-minutes",
        type=float,
        default=30.0,
        help="Drop all-7-analog flatline runs >= this duration in minutes (0 to disable).",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional: read only first N raw rows for quick smoke test.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    csv_path = args.csv_path if args.csv_path.is_absolute() else (REPO_ROOT / args.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {csv_path}")

    output_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    flatline_min = None if args.flatline_min_minutes <= 0 else args.flatline_min_minutes

    print(f"Loading raw data from {csv_path}...")
    raw_df = load_raw_metropt(csv_path, nrows=args.sample_rows)
    print(f"Loaded {len(raw_df):,} raw records in {time.perf_counter() - t0:.2f}s.")

    if args.protocol == "all-folds":
        for proto in ("fold1", "fold2", "fold2_aug_stability"):
            cfg = FeatureConfig(
                window_minutes=args.window_minutes,
                stride_minutes=args.stride_minutes,
                min_samples=args.min_samples,
                max_gap_seconds=args.max_gap_seconds,
                flatline_min_minutes=flatline_min,
                protocol=proto,
            )
            _export_single_protocol(raw_df, cfg, output_dir / proto)
    else:
        cfg = FeatureConfig(
            window_minutes=args.window_minutes,
            stride_minutes=args.stride_minutes,
            min_samples=args.min_samples,
            max_gap_seconds=args.max_gap_seconds,
            flatline_min_minutes=flatline_min,
            protocol=args.protocol,
        )
        summary = _export_single_protocol(raw_df, cfg, output_dir)
        if args.report_path is not None:
            report_path = (
                args.report_path
                if args.report_path.is_absolute()
                else (REPO_ROOT / args.report_path)
            )
            write_feature_report(summary, report_path)
            print(f"Report written to {report_path}")

    print(f"Total elapsed time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
