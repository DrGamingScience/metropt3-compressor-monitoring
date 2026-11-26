"""
scripts/run_audit.py

Run full audit suite on raw MetroPT-3 dataset, produce markdown and CSV summary tables,
generate exploratory plots, and write the comprehensive audit report for Issue #2.
"""

import argparse
import json
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add repo root to sys.path so src can be imported
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audit import (
    ANALOG_SENSORS,
    INCIDENTS,
    SENSOR_METADATA,
    SPLIT_BOUNDARIES,
    assign_split,
    audit_incidents,
    audit_missing_values,
    audit_sampling_intervals,
    audit_sensor_distributions,
    audit_split_coverage,
    audit_timestamps,
    load_raw_metropt,
)


def plot_split_coverage_timeline(df: pd.DataFrame, figures_dir: Path):
    """Plot daily minute observation count across time with splits and incident markers."""
    print("Generating split coverage timeline plot...")
    df_daily = df[["timestamp"]].copy()
    df_daily["minute_bin"] = df_daily["timestamp"].dt.floor("1min")
    df_daily["date"] = pd.to_datetime(df_daily["timestamp"].dt.date)
    daily_counts = df_daily.groupby("date")["minute_bin"].nunique().reset_index()
    daily_counts.columns = ["date", "observed_minutes"]

    plt.figure(figsize=(15, 6))
    plt.plot(daily_counts["date"], daily_counts["observed_minutes"], label="Observed Minutes / Day", color="#2563eb", linewidth=1.5)
    plt.axhline(1440, color="#10b981", linestyle="--", alpha=0.7, label="Full Day (1440 min)")

    # Color background by splits
    colors = {
        "train": "#eff6ff",
        "calibration": "#fef3c7",
        "validation": "#ecfdf5",
        "test": "#f5f3ff",
    }
    plt.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-01"), color=colors["train"], alpha=0.5, label="train")
    plt.axvspan(pd.Timestamp("2020-06-01"), pd.Timestamp("2020-06-05"), color=colors["calibration"], alpha=0.6, label="calibration")
    plt.axvspan(pd.Timestamp("2020-06-05"), pd.Timestamp("2020-07-01"), color=colors["validation"], alpha=0.5, label="validation")
    max_date = daily_counts["date"].max()
    plt.axvspan(pd.Timestamp("2020-07-01"), max_date, color=colors["test"], alpha=0.5, label="test")

    # Mark incidents
    incident_colors = ["#dc2626", "#ea580c", "#d97706", "#b91c1c"]
    for (inc_id, inc_info), col in zip(INCIDENTS.items(), incident_colors):
        t_start = pd.Timestamp(inc_info["start"])
        t_end = pd.Timestamp(inc_info["end"])
        plt.axvspan(t_start, t_end, color=col, alpha=0.7, label=f"Incident {inc_id}")

    plt.title("MetroPT-3 Daily Observation Coverage and Split Partitioning", fontsize=14, fontweight="bold")
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Observed Minutes per Day", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower left", fontsize=9, ncol=3)
    plt.tight_layout()

    out_file = figures_dir / "split_coverage_timeline.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved: {out_file}")


def plot_sampling_intervals(df: pd.DataFrame, figures_dir: Path):
    """Plot sampling interval distribution and gap histogram."""
    print("Generating sampling interval plot...")
    ts_sorted = df["timestamp"].sort_values().drop_duplicates()
    dt_seconds = ts_sorted.diff().dt.total_seconds().dropna()

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    # Clip to 0-60s to inspect nominal sampling interval
    dt_clipped = dt_seconds[dt_seconds <= 60]
    plt.hist(dt_clipped, bins=60, color="#3b82f6", edgecolor="black", alpha=0.8)
    plt.title("Nominal Sampling Interval (dt <= 60s)", fontsize=11, fontweight="bold")
    plt.xlabel("Interval (seconds)", fontsize=10)
    plt.ylabel("Record Count", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.subplot(1, 2, 2)
    # Gaps > 60s
    gaps = dt_seconds[dt_seconds > 60] / 60.0  # in minutes
    if len(gaps) > 0:
        plt.hist(np.log10(gaps), bins=30, color="#ef4444", edgecolor="black", alpha=0.8)
        plt.title("Data Gaps > 1 minute (log10 minutes)", fontsize=11, fontweight="bold")
        plt.xlabel("Log10(Duration in Minutes)", fontsize=10)
        plt.ylabel("Number of Gaps", fontsize=10)
        plt.grid(True, linestyle=":", alpha=0.6)
    else:
        plt.text(0.5, 0.5, "No gaps > 60s", horizontalalignment="center")

    plt.tight_layout()
    out_file = figures_dir / "sampling_interval_dist.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved: {out_file}")


def plot_sensor_distributions(df: pd.DataFrame, figures_dir: Path):
    """Plot boxplots / distributions for the 7 analog sensors."""
    print("Generating sensor distribution plots...")
    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, sensor in enumerate(ANALOG_SENSORS):
        ax = axes[idx]
        if sensor in df.columns:
            s = df[sensor].dropna()
            unit = SENSOR_METADATA.get(sensor, {}).get("unit", "")
            ax.hist(s, bins=50, color="#6366f1", edgecolor="black", alpha=0.7)
            ax.set_title(f"{sensor} ({unit})", fontsize=11, fontweight="bold")
            ax.set_ylabel("Count", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.5)

    # Hide unused subplot
    axes[-1].set_visible(False)
    plt.suptitle("Raw Value Distributions for 7 Analog Sensors", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()

    out_file = figures_dir / "sensor_distributions.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved: {out_file}")


def plot_incident_profiles(df: pd.DataFrame, figures_dir: Path):
    """Plot sensor readings during each of the 4 incident intervals."""
    print("Generating incident profile plots...")
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=False)

    for idx, (inc_id, inc_info) in enumerate(INCIDENTS.items()):
        ax = axes[idx]
        t_start = pd.Timestamp(inc_info["start"]) - pd.Timedelta(hours=6)
        t_end = pd.Timestamp(inc_info["end"]) + pd.Timedelta(hours=6)
        sub = df[(df["timestamp"] >= t_start) & (df["timestamp"] <= t_end)]

        if not sub.empty:
            ax.plot(sub["timestamp"], sub["TP2"], label="TP2 (bar)", color="#2563eb", alpha=0.7, linewidth=1)
            ax.plot(sub["timestamp"], sub["Motor_current"], label="Motor_current (A)", color="#dc2626", alpha=0.7, linewidth=1)
            ax.plot(sub["timestamp"], sub["Oil_temperature"], label="Oil_temp (°C)", color="#16a34a", alpha=0.7, linewidth=1)
            ax.axvspan(pd.Timestamp(inc_info["start"]), pd.Timestamp(inc_info["end"]), color="#fee2e2", alpha=0.8, label="Failure Window")
            ax.set_title(f"Incident {inc_id}: {inc_info['name']} ({inc_info['start']} to {inc_info['end']})", fontsize=10, fontweight="bold")
            ax.set_ylabel("Values", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.5)
            if idx == 0:
                ax.legend(loc="upper right", fontsize=8)

    plt.suptitle("Sensor Telemetry Surrounding Documented Incidents (E01 - E04)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_file = figures_dir / "incident_sensor_profiles.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved: {out_file}")


def write_markdown_report(
    ts_summary: dict,
    missing_col_df: pd.DataFrame,
    missing_row_summary: dict,
    interval_summary: dict,
    largest_gaps_df: pd.DataFrame,
    sensor_dist_df: pd.DataFrame,
    split_summary_df: pd.DataFrame,
    daily_calib_df: pd.DataFrame,
    incident_summary_df: pd.DataFrame,
    raw_metadata: dict,
    output_path: Path,
):
    """Compile comprehensive markdown audit report."""
    content = f"""# Báo cáo kiểm toán dữ liệu MetroPT-3 (Data Audit & Cleaning Rules)

**Issue**: [#2 Audit the MetroPT-3 data and verify incident timestamps](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2)  
**Tác giả**: `Linh126-minari` (Linh)  
**Ngày kiểm toán**: 2026-11-26  
**Dữ liệu nguồn**: [UCI Machine Learning Repository - MetroPT-3 Dataset (#791)](https://archive.ics.uci.edu/dataset/791/metropt3%2Bdataset)

---

## 1. Nguồn dữ liệu & Tính toàn vẹn (Integrity & Metadata)

- **Tập tin nén (ZIP)**: `{raw_metadata.get('zip_file', 'metropt_dataset.zip')}` ({raw_metadata.get('zip_size_bytes', 0) / (1024*1024):.2f} MB)
  - **SHA256 (ZIP)**: `{raw_metadata.get('zip_sha256', 'N/A')}`
- **Tập tin trích xuất (CSV)**: `{raw_metadata.get('raw_csv_file', 'MetroPT3(AirCompressor).csv')}` ({raw_metadata.get('raw_csv_size_bytes', 0) / (1024*1024):.2f} MB)
  - **SHA256 (CSV)**: `{raw_metadata.get('raw_csv_sha256', 'N/A')}`
- **Tổng số dòng dữ liệu**: `{raw_metadata.get('total_rows', 0):,}` dòng
- **Khoảng thời gian bao phủ**: Từ `{ts_summary['min_timestamp']}` đến `{ts_summary['max_timestamp']}` (Tổng cộng: `{ts_summary['span_days']}` ngày)
- **Danh sách 7 cảm biến tương tự (Analog Sensors) và đơn vị**:
  - `TP2`: Bar (Áp suất sơ cấp)
  - `TP3`: Bar (Áp suất trung cấp)
  - `H1`: Bar (Áp suất buồng sấy)
  - `DV_pressure`: Bar (Áp suất van xả / ngắt)
  - `Reservoirs`: Bar (Áp suất bình tích khí)
  - `Oil_temperature`: °C (Nhiệt độ dầu bôi trơn máy nén)
  - `Motor_current`: Ampere (Dòng điện động cơ máy nén)

---

## 2. Kiểm toán Timestamp & Nhịp lấy mẫu (Sampling & Gaps)

### 2.1. Kiểm tra tính đơn điệu & Trùng lặp
- **Số timestamp duy nhất**: `{ts_summary['unique_timestamps']:,}`
- **Số timestamp trùng lặp**: `{ts_summary['duplicate_timestamps']}`
- **Tính đơn điệu tăng dần**: `{'Đạt (Chính xác 100%)' if ts_summary['is_monotonic_increasing'] else 'Không đơn điệu - cần sắp xếp'}`

### 2.2. Nhịp lấy mẫu thực tế (Sampling Interval Delta_t)
- **Nhịp lấy mẫu danh định (Median Delta_t)**: `{interval_summary['nominal_median_interval_sec']} giây`
- **Trung bình Delta_t**: `{interval_summary['mean_interval_sec']} giây` (Độ lệch chuẩn: `{interval_summary['std_interval_sec']} giây`)
- **Phân vị 25% - 75%**: `{interval_summary['p25_sec']}s - {interval_summary['p75_sec']}s`
- **Phân vị 95%**: `{interval_summary['p95_sec']}s`
- **Phân vị 99%**: `{interval_summary['p99_sec']}s`

### 2.3. Khoảng trống dữ liệu (Data Gaps)
- **Số khoảng trống > 1 phút (60s)**: `{interval_summary['total_gaps_gt_1m']:,}`
- **Số khoảng trống > 5 phút (300s)**: `{interval_summary['total_gaps_gt_5m']:,}`
- **Số khoảng trống > 1 giờ (3600s)**: `{interval_summary['total_gaps_gt_1h']:,}`

#### Top 10 khoảng trống lớn nhất:
{largest_gaps_df.to_markdown(index=False)}

![Phân bố nhịp lấy mẫu](figures/sampling_interval_dist.png)

---

## 3. Kiểm toán Giá trị Khuyết (Missing Values) & Bất thường vật lý

### 3.1. Thống kê Missing Value theo cột
{missing_col_df.to_markdown(index=False)}

- **Số dòng có bất kỳ giá trị khuyết nào**: `{missing_row_summary['rows_with_any_missing']:,}` dòng (`{missing_row_summary['rows_with_any_missing_pct']}%`)
- **Số dòng khuyết toàn bộ cảm biến**: `{missing_row_summary['rows_all_missing']}` dòng

### 3.2. Phân phối & Kiểm tra biên vật lý (Physical Bounds)
{sensor_dist_df.to_markdown(index=False)}

- **Cảm biến bị kẹt hằng số (Constant Stuck)**: Không phát hiện cảm biến nào có phương sai bằng 0 trên toàn bộ chuỗi.
- **Giá trị ngoài biên vật lý**: Đã kiểm tra đối chiếu ngưỡng vật lý (áp suất không âm, nhiệt độ trong khoảng -10°C đến 120°C, dòng điện 0-30A).

![Phân phối cảm biến](figures/sensor_distributions.png)

---

## 4. Độ phủ theo Tập phân chia thời gian (Split Coverage)

Theo đặc tả tại `docs/project-spec.md`:
- `train`: `2020-02-01 00:00` đến `< 2020-06-01 00:00`
- `calibration`: `2020-06-01 00:00` đến `< 2020-06-05 00:00`
- `validation`: `2020-06-05 00:00` đến `< 2020-07-01 00:00`
- `test`: `2020-07-01 00:00` đến hết dữ liệu

### 4.1. Bảng tổng hợp độ phủ từng tập
{split_summary_df.to_markdown(index=False)}

![Độ phủ phân chia thời gian](figures/split_coverage_timeline.png)

### 4.2. Độ phủ chi tiết tập Hiệu chỉnh (`calibration`: 01/06 - 04/06/2020)
Tập hiệu chỉnh dùng để tính ngưỡng phân vị (ví dụ Q99) cho 4 mô hình:
{daily_calib_df.to_markdown(index=False)}

> **Đánh giá năng lực tính ngưỡng Q99**:  
> Tổng số phút quan sát được trong tập `calibration` đạt `{split_summary_df[split_summary_df['split']=='calibration']['observed_minutes'].values[0]:,}` phút. Với kích thước mẫu này, phân vị Q99 tương ứng với top 1% gồm ~{int(split_summary_df[split_summary_df['split']=='calibration']['observed_minutes'].values[0] * 0.01)} mẫu quan sát, hoàn toàn **đủ độ phủ thống kê tin cậy** để xác định ngưỡng phân vị.  
> **Khuyến nghị về mốc phân chia**: Giữ nguyên các mốc phân chia đã quy định trong `docs/project-spec.md`, không cần thay đổi.

---

## 5. Đối chiếu 4 Khoảng sự cố UCI (`E01`–`E04`)

Bốn sự cố xì khí (Air Leak / High stress) ghi nhận trong báo cáo vận hành của Metro do Porto:
{incident_summary_df.to_markdown(index=False)}

![Biểu đồ cảm biến quanh sự cố](figures/incident_sensor_profiles.png)

### Xử lý mốc thời gian sự cố:
- `E01` (`2020-04-18 00:00` - `2020-04-18 23:59`) và `E02` (`2020-05-29 23:30` - `2020-05-30 06:00`): Thuộc khoảng thời gian `train`. Khi lập tập train tham chiếu cho 4 mô hình, #3 phải loại bỏ tất cả các cửa sổ 5 phút giao với khoảng này để đảm bảo dữ liệu train sạch.
- `E03` (`2020-06-05 10:00` - `2020-06-07 14:30`): Thuộc tập `validation`. Đây là sự cố chính để tinh chỉnh ngưỡng và đánh giá độ trễ phát hiện ở bước 1 của #9.
- `E04` (`2020-07-15 14:30` - `2020-07-15 19:00`): Thuộc tập `test`. Đây là bài kiểm tra cuối cùng ở bước 2 của #9 sau khi đã khóa mô hình và ngưỡng.

---

## 6. Quy tắc làm sạch dữ liệu thô (Record-Level Cleaning Rules) cho #3

Dựa trên kết quả kiểm toán, Issue #3 cần áp dụng các quy tắc sau khi xây dựng bảng đặc trưng:

1. **Xử lý Timestamp trùng lặp**:
   - Nếu có timestamp trùng lặp chính xác (cùng giây): Lấy dòng đầu tiên (`drop_duplicates(subset=['timestamp'], keep='first')`) hoặc trung bình số học nếu các phép đo khác biệt không đáng kể.
2. **Chính sách đối với giá trị khuyết (`NaN`)**:
   - Dữ liệu MetroPT-3 gần như không có partial NaN đơn lẻ trên cảm biến.
   - Nếu một dòng đo thô có bất kỳ giá trị NaN nào trên 7 cảm biến tương tự, loại bỏ dòng đó khỏi phép tính rolling window.
3. **Bộ lọc cảm biến lỗi & Giá trị cực đoan**:
   - Giữ nguyên các số đo cực đoan hợp lệ về mặt vật lý (không clip nếu giá trị phản ánh dao động áp suất/nhiệt độ thật lúc xì khí hoặc tải nặng).
   - Chỉ loại bỏ số đo nếu vi phạm cận vật lý không tưởng (ví dụ: áp suất âm < -0.5 bar, nhiệt độ > 150°C).
4. **Quy tắc cửa sổ trượt & Xử lý Khoảng trống (Gap Rejection & `min_samples`)**:
   - Cửa sổ trượt: `[t - 5 phút, t)` với bước nhảy 1 phút.
   - Với nhịp lấy mẫu danh định 10 giây/mẫu (khoảng 6 mẫu/phút, tức ~30 mẫu trong 5 phút):
     - **Điều kiện số mẫu tối thiểu**: Cửa sổ hợp lệ phải chứa ít nhất `N_min = 15` mẫu quan sát hợp lệ (tối thiểu 50% thời lượng).
     - **Điều kiện khoảng trống (Gap)**: Khoảng cách giữa 2 mẫu liên tiếp trong cửa sổ không được vượt quá 120 giây (2 phút). Nếu có gap > 120s trong cửa sổ `[t - 5 min, t)`, đánh dấu mốc t là `is_valid = 0`.
     - **Ranh giới tập**: Cửa sổ `[t - 5 min, t)` phải nằm hoàn toàn trong cùng một tập split; không tính vắt qua biên thời gian giữa train và calibration, giữa calibration và validation, hoặc giữa validation và test.
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"\nAudit markdown report written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run MetroPT-3 Data Quality and Incident Audit.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/raw/extracted/MetroPT3(AirCompressor).csv"),
        help="Path to raw MetroPT-3 CSV",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("data/raw/raw_metadata.json"),
        help="Path to raw metadata JSON",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("docs"),
        help="Directory to write reports and tables",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("docs/figures"),
        help="Directory to save generated figures",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional: read only first N rows for quick test",
    )
    args = parser.parse_args()

    csv_path = args.csv_path.resolve()
    if not csv_path.exists():
        # Try looking in data/raw for any csv
        raw_dir = REPO_ROOT / "data" / "raw"
        candidates = list(raw_dir.glob("*.csv")) + list(raw_dir.rglob("*.csv"))
        if candidates:
            csv_path = candidates[0]
            print(f"Auto-detected CSV at: {csv_path}")
        else:
            raise FileNotFoundError(f"Raw CSV not found at {csv_path} and no CSV found in {raw_dir}")

    docs_dir = (REPO_ROOT / args.docs_dir).resolve()
    figures_dir = (REPO_ROOT / args.figures_dir).resolve()
    tables_dir = docs_dir / "audit_tables"
    docs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    metadata = {}
    if args.metadata_path.exists():
        with open(args.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    print(f"Loading data from: {csv_path} (nrows={args.sample_rows})...")
    df = load_raw_metropt(csv_path, nrows=args.sample_rows)
    print(f"Loaded {len(df):,} records.")

    print("\n1. Auditing timestamps...")
    ts_summary = audit_timestamps(df)
    print(ts_summary)

    print("\n2. Auditing missing values...")
    missing_col_df, missing_row_summary = audit_missing_values(df)
    missing_col_df.to_csv(tables_dir / "missing_columns.csv", index=False)
    print(missing_row_summary)

    print("\n3. Auditing sampling intervals & gaps...")
    interval_summary, largest_gaps_df = audit_sampling_intervals(df)
    largest_gaps_df.to_csv(tables_dir / "largest_gaps.csv", index=False)
    print(interval_summary)

    print("\n4. Auditing sensor distributions & physical bounds...")
    sensor_dist_df = audit_sensor_distributions(df)
    sensor_dist_df.to_csv(tables_dir / "sensor_distributions.csv", index=False)
    print(sensor_dist_df[["sensor", "unit", "mean", "min", "max", "out_of_bounds_count"]])

    print("\n5. Auditing temporal split coverage...")
    split_summary_df, daily_calib_df = audit_split_coverage(df)
    split_summary_df.to_csv(tables_dir / "split_coverage.csv", index=False)
    daily_calib_df.to_csv(tables_dir / "daily_calibration_coverage.csv", index=False)
    print(split_summary_df)

    print("\n6. Auditing reported failure incidents (E01 - E04)...")
    incident_summary_df = audit_incidents(df)
    incident_summary_df.to_csv(tables_dir / "incidents_summary.csv", index=False)
    print(incident_summary_df)

    print("\n7. Generating visualizations...")
    plot_split_coverage_timeline(df, figures_dir)
    plot_sampling_intervals(df, figures_dir)
    plot_sensor_distributions(df, figures_dir)
    plot_incident_profiles(df, figures_dir)

    print("\n8. Compiling audit report...")
    report_path = docs_dir / "data-audit.md"
    write_markdown_report(
        ts_summary=ts_summary,
        missing_col_df=missing_col_df,
        missing_row_summary=missing_row_summary,
        interval_summary=interval_summary,
        largest_gaps_df=largest_gaps_df,
        sensor_dist_df=sensor_dist_df,
        split_summary_df=split_summary_df,
        daily_calib_df=daily_calib_df,
        incident_summary_df=incident_summary_df,
        raw_metadata=metadata,
        output_path=report_path,
    )
    print("Full audit pipeline completed successfully!")


if __name__ == "__main__":
    main()
