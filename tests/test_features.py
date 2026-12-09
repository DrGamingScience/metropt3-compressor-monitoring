"""
tests/test_features.py

Automated unit tests for Issue #3: per-minute 35-feature extraction and
reference timeline generation.

Verifies:
1. Hand-calculated feature values (mean, ddof=1 std, min, max, OLS slope/min)
   on irregular actual observation timestamps.
2. Data gap and insufficient-sample window rejection (including n < 2 and
   zero time span edge cases).
3. Split-boundary window exclusion (windows strictly within split boundaries).
4. Causality check (changes at or after t leave features at t unchanged).
5. Reference training set exclusion for train windows overlapping E01/E02.
6. Record-level cleaning rules (duplicates, NaNs, physical faults, valid extremes).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.audit import ANALOG_SENSORS
from src.features import (
    FEATURE_COLUMNS,
    TIMELINE_COLUMNS,
    FeatureConfig,
    build_feature_table,
    clean_raw_records,
    compute_window_stats,
    get_reference_train_mask,
)


def _make_dense_raw_df(
    start: str,
    end: str,
    freq: str = "10s",
    base_val: float = 5.0,
) -> pd.DataFrame:
    """Create a clean, physically valid synthetic raw sensor DataFrame."""
    ts = pd.date_range(start=start, end=end, freq=freq)
    n = len(ts)
    data = {"timestamp": ts}
    for i, sensor in enumerate(ANALOG_SENSORS):
        if sensor == "Oil_temperature":
            data[sensor] = 60.0 + np.linspace(0.0, 2.0, n)
        elif sensor == "Motor_current":
            data[sensor] = 4.0 + np.linspace(0.0, 1.0, n)
        else:
            data[sensor] = base_val + 0.1 * i + np.linspace(0.0, 1.0, n)
    return pd.DataFrame(data)


def test_hand_calculated_valid_window():
    """
    (1) Verify hand-calculated mean, std (ddof=1), min, max, and OLS slope
    per minute on actual irregularly-spaced timestamps inside [t - 5 min, t).
    """
    # Window for t = 2020-06-10 10:05:00 covers [10:00:00, 10:05:00)
    # Use 4 irregular observations at t_offset = [0, 1, 2, 4] minutes:
    # x = [0.0, 1.0, 2.0, 4.0], x_mean = 1.75
    # x - x_mean = [-1.75, -0.75, 0.25, 2.25]
    # ss_x = 3.0625 + 0.5625 + 0.0625 + 5.0625 = 8.75
    # Choose TP2 = [2.0, 4.0, 5.0, 9.0]:
    #   mean = 5.0
    #   centered_y = [-3.0, -1.0, 0.0, 4.0]
    #   var(ddof=1) = (9 + 1 + 0 + 16) / 3 = 26 / 3 -> std = sqrt(26/3)
    #   min = 2.0, max = 9.0
    #   cov_xy = (-1.75)*(-3) + (-0.75)*(-1) + (0.25)*(0) + (2.25)*(4) = 5.25 + 0.75 + 0 + 9.0 = 15.0
    #   slope = 15.0 / 8.75 = 12 / 7
    ts = pd.to_datetime([
        "2020-06-10 10:00:00",
        "2020-06-10 10:01:00",
        "2020-06-10 10:02:00",
        "2020-06-10 10:04:00",
    ])
    df = pd.DataFrame({"timestamp": ts})
    df["TP2"] = [2.0, 4.0, 5.0, 9.0]
    # Exact linear function for Oil_temperature: y = 60 + 2.5 * x_min -> slope = 2.5
    df["Oil_temperature"] = [60.0, 62.5, 65.0, 70.0]
    # Constant sensor for TP3 -> std = 0.0, slope = 0.0
    df["TP3"] = [8.0, 8.0, 8.0, 8.0]
    df["H1"] = [7.0, 7.1, 7.2, 7.4]
    df["DV_pressure"] = [1.0, 1.0, 1.0, 1.0]
    df["Reservoirs"] = [8.5, 8.5, 8.5, 8.5]
    df["Motor_current"] = [3.0, 3.5, 4.0, 5.0]

    cfg = FeatureConfig(window_minutes=5, stride_minutes=1, min_samples=4, max_gap_seconds=120.0)
    features_df, timeline_df, _ = build_feature_table(
        df,
        config=cfg,
        grid_start=pd.Timestamp("2020-06-10 10:05:00"),
        grid_end=pd.Timestamp("2020-06-10 10:05:00"),
    )

    assert list(features_df.columns) == ["timestamp"] + FEATURE_COLUMNS
    assert list(timeline_df.columns) == TIMELINE_COLUMNS
    assert len(features_df) == 1
    assert timeline_df.loc[0, "timestamp"] == "2020-06-10T10:05:00"
    assert timeline_df.loc[0, "is_valid"] == 1
    assert timeline_df.loc[0, "split"] == "validation"

    row = features_df.iloc[0]
    assert row["TP2_mean"] == pytest.approx(5.0, rel=1e-12)
    assert row["TP2_std"] == pytest.approx(np.sqrt(26.0 / 3.0), rel=1e-12)
    assert row["TP2_min"] == pytest.approx(2.0, rel=1e-12)
    assert row["TP2_max"] == pytest.approx(9.0, rel=1e-12)
    assert row["TP2_slope"] == pytest.approx(15.0 / 8.75, rel=1e-12)

    assert row["Oil_temperature_slope"] == pytest.approx(2.5, rel=1e-12)
    assert row["TP3_std"] == pytest.approx(0.0, abs=1e-12)
    assert row["TP3_slope"] == pytest.approx(0.0, abs=1e-12)


def test_gap_and_insufficient_samples_rejected():
    """
    (2) Verify rejection of windows with insufficient samples, internal data gaps,
    boundary data gaps, and degenerate edge cases (n < 2, zero time span).
    """
    # Build 15 minutes of dense 10s data in validation, then carve a 3-minute gap [10:06, 10:09)
    raw = _make_dense_raw_df("2020-06-10 10:00:00", "2020-06-10 10:14:50", freq="10s")
    gap_mask = (raw["timestamp"] >= "2020-06-10 10:06:00") & (raw["timestamp"] < "2020-06-10 10:09:00")
    raw_with_gap = raw.loc[~gap_mask].reset_index(drop=True)

    cfg = FeatureConfig(window_minutes=5, stride_minutes=1, min_samples=15, max_gap_seconds=120.0)
    features_df, timeline_df, _ = build_feature_table(
        raw_with_gap,
        config=cfg,
        grid_start=pd.Timestamp("2020-06-10 10:05:00"),
        grid_end=pd.Timestamp("2020-06-10 10:15:00"),
    )

    valid_map = dict(zip(timeline_df["timestamp"], timeline_df["is_valid"]))

    # 10:05 uses [10:00, 10:05) -> 30 samples, no gap -> valid
    assert valid_map["2020-06-10T10:05:00"] == 1
    # 10:06 uses [10:01, 10:06) -> 30 samples, no gap -> valid
    assert valid_map["2020-06-10T10:06:00"] == 1
    # 10:09 uses [10:04, 10:09) -> only 12 samples (<15) and 3-min trailing gap -> invalid
    assert valid_map["2020-06-10T10:09:00"] == 0
    # 10:10 uses [10:05, 10:10) -> 12 samples (<15) and 3-min internal gap -> invalid
    assert valid_map["2020-06-10T10:10:00"] == 0
    # 10:11 uses [10:06, 10:11) -> 12 samples (<15) and 3-min leading gap -> invalid
    assert valid_map["2020-06-10T10:11:00"] == 0
    # 10:14 uses [10:09, 10:14) -> 30 samples, completely after gap -> valid
    assert valid_map["2020-06-10T10:14:00"] == 1

    # features.csv must contain only is_valid == 1 timestamps
    assert set(features_df["timestamp"]) == set(
        timeline_df.loc[timeline_df["is_valid"] == 1, "timestamp"]
    )

    # Edge cases on compute_window_stats: n < 2 and zero time span
    vals_1 = np.ones((1, 7), dtype=np.float64)
    assert compute_window_stats(np.array([100.0]), vals_1) is None

    vals_3 = np.ones((3, 7), dtype=np.float64)
    assert compute_window_stats(np.array([100.0, 100.0, 100.0]), vals_3) is None


def test_split_boundary_windows_strictly_within_split():
    """
    (3) Verify windows crossing a split boundary (train -> calibration at
    2020-06-01 00:00:00) are marked is_valid=0 even with continuous raw data.
    """
    raw = _make_dense_raw_df("2020-05-31 23:50:00", "2020-06-01 00:10:00", freq="10s")
    cfg = FeatureConfig(window_minutes=5, stride_minutes=1, min_samples=15, max_gap_seconds=120.0)
    features_df, timeline_df, _ = build_feature_table(
        raw,
        config=cfg,
        grid_start=pd.Timestamp("2020-05-31 23:55:00"),
        grid_end=pd.Timestamp("2020-06-01 00:07:00"),
    )

    row_by_ts = timeline_df.set_index("timestamp")

    # Last train minute 23:59 uses [23:54, 23:59) strictly inside train -> valid
    assert row_by_ts.loc["2020-05-31T23:59:00", "split"] == "train"
    assert row_by_ts.loc["2020-05-31T23:59:00", "is_valid"] == 1

    # First 5 minutes of calibration (00:00 .. 00:04) have window_start < 2020-06-01 00:00 -> invalid
    for minute in range(5):
        ts_str = f"2020-06-01T00:0{minute}:00"
        assert row_by_ts.loc[ts_str, "split"] == "calibration"
        assert row_by_ts.loc[ts_str, "is_valid"] == 0
        assert ts_str not in set(features_df["timestamp"])

    # 00:05 uses [00:00, 00:05) strictly inside calibration -> valid
    assert row_by_ts.loc["2020-06-01T00:05:00", "split"] == "calibration"
    assert row_by_ts.loc["2020-06-01T00:05:00", "is_valid"] == 1


def test_causality_no_future_leakage():
    """
    (4) Confirm that altering raw sensor measurements at or after timestamp `t`
    leaves ALL 35 features at `t` completely unchanged.
    """
    t_target = pd.Timestamp("2020-06-10 10:05:00")
    raw_base = _make_dense_raw_df("2020-06-10 10:00:00", "2020-06-10 10:10:00", freq="10s")
    raw_perturbed = raw_base.copy()

    # Perturb every reading at or after t_target (including exact equality obs_time == t_target)
    future_mask = raw_perturbed["timestamp"] >= t_target
    assert future_mask.any()
    for sensor in ANALOG_SENSORS:
        raw_perturbed.loc[future_mask, sensor] = raw_perturbed.loc[future_mask, sensor] + 1.5

    cfg = FeatureConfig(window_minutes=5, stride_minutes=1, min_samples=15, max_gap_seconds=120.0)
    feat_base, _, _ = build_feature_table(
        raw_base,
        config=cfg,
        grid_start=t_target,
        grid_end=pd.Timestamp("2020-06-10 10:06:00"),
    )
    feat_pert, _, _ = build_feature_table(
        raw_perturbed,
        config=cfg,
        grid_start=t_target,
        grid_end=pd.Timestamp("2020-06-10 10:06:00"),
    )

    row_base_t = feat_base[feat_base["timestamp"] == "2020-06-10T10:05:00"][FEATURE_COLUMNS].to_numpy()
    row_pert_t = feat_pert[feat_pert["timestamp"] == "2020-06-10T10:05:00"][FEATURE_COLUMNS].to_numpy()
    np.testing.assert_array_equal(row_base_t, row_pert_t)

    # Sanity check: at t + 1 min (10:06), features MUST change because [10:01, 10:06) includes 10:05
    row_base_next = feat_base[feat_base["timestamp"] == "2020-06-10T10:06:00"][FEATURE_COLUMNS].to_numpy()
    row_pert_next = feat_pert[feat_pert["timestamp"] == "2020-06-10T10:06:00"][FEATURE_COLUMNS].to_numpy()
    assert not np.allclose(row_base_next, row_pert_next)


def test_reference_train_excludes_e02_and_trailing_overlap():
    """
    Verify that train windows overlapping E02 (ending 2020-05-30 06:00:00)
    are excluded from the reference training set, including label=0 minutes
    06:01..06:05 whose [t - 5 min, t) window still touches 06:00:00.
    """
    raw = _make_dense_raw_df("2020-05-30 05:50:00", "2020-05-30 06:10:00", freq="10s")
    cfg = FeatureConfig(window_minutes=5, stride_minutes=1, min_samples=15, max_gap_seconds=120.0)
    _, timeline_df, _ = build_feature_table(
        raw,
        config=cfg,
        grid_start=pd.Timestamp("2020-05-30 05:59:00"),
        grid_end=pd.Timestamp("2020-05-30 06:07:00"),
    )

    ref_mask = get_reference_train_mask(timeline_df, window_minutes=5)
    ref_map = dict(zip(timeline_df["timestamp"], ref_mask))
    label_map = dict(zip(timeline_df["timestamp"], timeline_df["label"]))
    event_map = dict(zip(timeline_df["timestamp"], timeline_df["event_id"]))

    # 06:00 is inside E02 (inclusive endpoint)
    assert label_map["2020-05-30T06:00:00"] == 1
    assert event_map["2020-05-30T06:00:00"] == "E02"
    assert not ref_map["2020-05-30T06:00:00"]

    # 06:01..06:05 have label=0, but [t - 5 min, t) still intersects [E02_start, 06:00:00]
    for minute in range(1, 6):
        ts_str = f"2020-05-30T06:0{minute}:00"
        assert label_map[ts_str] == 0
        assert event_map[ts_str] == ""
        assert not ref_map[ts_str]

    # 06:06 has window [06:01, 06:06), completely clear of E02 -> included
    assert label_map["2020-05-30T06:06:00"] == 0
    assert bool(ref_map["2020-05-30T06:06:00"]) is True


def test_clean_raw_records_rules():
    """Verify record-level cleaning rules: dedup, NaN drop, physical fault filter, keep valid extremes."""
    raw = _make_dense_raw_df("2020-06-10 10:00:00", "2020-06-10 10:00:40", freq="10s")
    # Row 0: valid extreme reading (Oil_temperature = 95.0, within [-10, 120]) -> keep
    raw.loc[0, "Oil_temperature"] = 95.0
    # Row 1: NaN in one sensor -> drop
    raw.loc[1, "TP2"] = np.nan
    # Row 2: physically impossible negative pressure (-5.0 < -0.5) -> drop
    raw.loc[2, "TP3"] = -5.0
    # Append exact duplicate of row 0 with different value -> drop duplicate (keep first)
    dup_row = raw.iloc[[0]].copy()
    dup_row["Oil_temperature"] = 50.0
    raw = pd.concat([raw, dup_row], ignore_index=True)

    cleaned, stats = clean_raw_records(raw)
    assert stats["dropped_duplicates"] == 1
    assert stats["dropped_nan"] == 1
    assert stats["dropped_physical_faults"] == 1
    assert len(cleaned) == 3
    # Verify keep='first' preserved the valid extreme reading (95.0)
    assert cleaned.iloc[0]["Oil_temperature"] == 95.0


def test_timeline_bounds_preserved_when_leading_or_trailing_records_dropped():
    """
    Verify timeline bounds are derived from parseable raw timestamps before
    sensor-level filtering so dropped leading/trailing faults do not truncate
    the timeline or omit still-valid minutes (e.g., 10:10).
    """
    raw = _make_dense_raw_df("2020-06-10 10:00:00", "2020-06-10 10:09:50", freq="10s")
    # Drop the first 20s and the last 50s via physically impossible TP2 values
    raw.loc[raw["timestamp"] < "2020-06-10 10:00:20", "TP2"] = 99.0
    raw.loc[raw["timestamp"] >= "2020-06-10 10:09:00", "TP2"] = 99.0

    cfg = FeatureConfig(window_minutes=5, stride_minutes=1, min_samples=15, max_gap_seconds=120.0)
    features_df, timeline_df, summary = build_feature_table(raw, config=cfg)

    assert timeline_df["timestamp"].iloc[0] == "2020-06-10T10:00:00"
    assert timeline_df["timestamp"].iloc[-1] == "2020-06-10T10:10:00"

    # At 10:10, window [10:05, 10:10) has 24 valid samples (10:05:00..10:08:50)
    # and trailing gap = 70s <= 120s -> still valid!
    valid_map = dict(zip(timeline_df["timestamp"], timeline_df["is_valid"]))
    assert valid_map["2020-06-10T10:10:00"] == 1
    assert "2020-06-10T10:10:00" in set(features_df["timestamp"])
    assert summary["cleaning"]["dropped_physical_faults"] == 8


def test_all_records_dropped_preserves_timeline_and_complete_summary(tmp_path: Path):
    """
    Verify that when all raw sensor readings are dropped by physical bounds,
    the timeline is still emitted with is_valid=0 and the CLI report succeeds
    without KeyError.
    """
    raw = _make_dense_raw_df("2020-06-10 10:00:00", "2020-06-10 10:09:50", freq="10s")
    raw["TP2"] = 99.0  # All records violate physical max (15.0)

    csv_path = tmp_path / "all_faults.csv"
    out_dir = tmp_path / "processed"
    report_path = tmp_path / "report.md"
    raw.to_csv(csv_path, index=False)

    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "build_features.py"),
            "--csv-path",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--report-path",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    timeline_df = pd.read_csv(out_dir / "timeline.csv", keep_default_na=False)
    features_df = pd.read_csv(out_dir / "features.csv")
    with open(out_dir / "feature_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert len(timeline_df) == 11  # 10:00 through 10:10 inclusive
    assert (timeline_df["is_valid"] == 0).all()
    assert len(features_df) == 0
    assert list(features_df.columns) == ["timestamp"] + FEATURE_COLUMNS
    assert "config" in summary
    assert summary["total_valid_minutes"] == 0
    assert summary["total_timeline_minutes"] == 11
    assert report_path.exists()


def test_cli_handles_invalid_timestamp_row(tmp_path: Path):
    """
    Verify that scripts/build_features.py gracefully handles a malformed
    timestamp string ('broken') among 71 valid records and reports
    dropped_invalid_ts=1.
    """
    raw = _make_dense_raw_df("2020-06-10 10:00:00", "2020-06-10 10:11:40", freq="10s")
    assert len(raw) == 71

    # Convert timestamp to string and insert 1 malformed row in the middle
    raw_str = raw.copy()
    raw_str["timestamp"] = raw_str["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    bad_row = raw_str.iloc[[35]].copy()
    bad_row["timestamp"] = "broken"
    raw_with_broken = pd.concat(
        [raw_str.iloc[:35], bad_row, raw_str.iloc[35:]],
        ignore_index=True,
    )
    assert len(raw_with_broken) == 72

    csv_path = tmp_path / "with_broken_ts.csv"
    out_dir = tmp_path / "processed"
    report_path = tmp_path / "report.md"
    raw_with_broken.to_csv(csv_path, index=False)

    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "build_features.py"),
            "--csv-path",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--report-path",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    with open(out_dir / "feature_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["cleaning"]["initial_rows"] == 72
    assert summary["cleaning"]["dropped_invalid_ts"] == 1
    assert summary["cleaning"]["cleaned_rows"] == 71
    assert summary["total_valid_minutes"] > 0
    assert (out_dir / "features.csv").exists()
    assert (out_dir / "timeline.csv").exists()
    assert (out_dir / "train_reference_features.csv").exists()
    assert report_path.exists()


def test_flatline_cleaning_rule_duration_gap_break_and_single_sensor_variation():
    """
    Verify Issue #22 flatline rule:
    - All-7-analog identical run >= 30 min is dropped.
    - Shorter run (< 30 min) is kept.
    - A gap > 120s splits a flatline run into separate runs.
    - Variation in even 1 of the 7 sensors prevents flatline drop.
    """
    # 1) 35-minute all-7-analog flatline -> dropped
    ts_long = pd.date_range("2020-06-12 02:00:00", "2020-06-12 02:35:00", freq="10s")
    df_long = pd.DataFrame({"timestamp": ts_long})
    for s in ANALOG_SENSORS:
        df_long[s] = 5.0
    df_long["Oil_temperature"] = 55.0
    df_long["Motor_current"] = 1.0

    cleaned_long, stats_long = clean_raw_records(df_long, flatline_min_minutes=30.0)
    assert stats_long["dropped_flatline_runs"] == 1
    assert stats_long["dropped_flatline_records"] == len(df_long)
    assert len(cleaned_long) == 0

    # 2) Same 35-min span split at 17m by a 3-min gap (>120s) -> two runs < 30m -> kept
    gap_mask = (df_long["timestamp"] >= "2020-06-12 02:17:00") & (
        df_long["timestamp"] < "2020-06-12 02:20:00"
    )
    df_split = df_long.loc[~gap_mask].reset_index(drop=True)
    cleaned_split, stats_split = clean_raw_records(df_split, flatline_min_minutes=30.0)
    assert stats_split["dropped_flatline_runs"] == 0
    assert stats_split["dropped_flatline_records"] == 0
    assert len(cleaned_split) == len(df_split)

    # 3) If 1 sensor varies across the 35-min span -> NOT a flatline -> kept
    df_vary = df_long.copy()
    df_vary["Oil_temperature"] = 55.0 + np.linspace(0.0, 0.5, len(df_vary))
    cleaned_vary, stats_vary = clean_raw_records(df_vary, flatline_min_minutes=30.0)
    assert stats_vary["dropped_flatline_runs"] == 0
    assert len(cleaned_vary) == len(df_vary)


def test_two_fold_expanding_window_boundaries_and_detector_compatibility(tmp_path: Path):
    """
    Verify Issue #22 2-Fold Expanding-Window split assignments, strict boundary
    exclusion (no 5-min window crosses a split boundary), Fold 2 E02 buffer
    exclusion, and compatibility with downstream detectors (e.g. src.mad).
    """
    from src import mad
    from src.audit import assign_split

    # Verify Fold 1 split assignments
    ts_f1 = pd.Series(pd.to_datetime([
        "2020-03-31 23:59:00",  # train
        "2020-04-01 00:00:00",  # calibration start
        "2020-04-14 23:59:00",  # calibration end
        "2020-04-15 00:00:00",  # validation start
        "2020-05-31 23:59:00",  # validation end
        "2020-06-01 00:00:00",  # excluded from fold1
    ]))
    assert assign_split(ts_f1, protocol="fold1").tolist() == [
        "train", "calibration", "calibration", "validation", "validation", "excluded"
    ]

    # Verify Fold 2 split assignments (05-29..06-01 buffer excluded)
    ts_f2 = pd.Series(pd.to_datetime([
        "2020-05-14 23:59:00",  # train
        "2020-05-15 00:00:00",  # calibration start
        "2020-05-28 23:59:00",  # calibration end
        "2020-05-29 00:00:00",  # excluded (buffer containing E02)
        "2020-05-31 23:59:00",  # excluded
        "2020-06-01 00:00:00",  # test start
        "2020-07-31 23:59:00",  # test end
        "2020-08-01 00:00:00",  # excluded (belongs to fold2_aug_stability)
    ]))
    assert assign_split(ts_f2, protocol="fold2").tolist() == [
        "train", "calibration", "calibration", "excluded", "excluded", "test", "test", "excluded"
    ]

    # Verify no 5-min window crosses Fold 1 train -> calibration boundary (2020-04-01 00:00)
    raw_b = _make_dense_raw_df("2020-03-31 23:40:00", "2020-04-01 00:10:00", freq="10s")
    cfg_f1 = FeatureConfig(protocol="fold1", flatline_min_minutes=30.0)
    feats_f1, tl_f1, summary_f1 = build_feature_table(raw_b, config=cfg_f1)
    row_by_ts = tl_f1.set_index("timestamp")
    assert row_by_ts.loc["2020-03-31T23:59:00", "split"] == "train"
    assert row_by_ts.loc["2020-03-31T23:59:00", "is_valid"] == 1
    for m in range(5):
        ts_str = f"2020-04-01T00:0{m}:00"
        assert row_by_ts.loc[ts_str, "split"] == "calibration"
        assert row_by_ts.loc[ts_str, "is_valid"] == 0
    assert row_by_ts.loc["2020-04-01T00:05:00", "split"] == "calibration"
    assert row_by_ts.loc["2020-04-01T00:05:00", "is_valid"] == 1
    assert summary_f1["protocol"] == "fold1"

    # Verify downstream detector (src.mad) reads Fold 1 tables via feature_summary.json
    f_path = tmp_path / "features.csv"
    t_path = tmp_path / "timeline.csv"
    s_path = tmp_path / "feature_summary.json"
    feats_f1.to_csv(f_path, index=False)
    tl_f1.to_csv(t_path, index=False)
    s_path.write_text(json.dumps(summary_f1), encoding="utf-8")

    f_loaded, t_loaded = mad.read_tables(f_path, t_path)
    assert len(f_loaded) == len(feats_f1)
    assert set(t_loaded["split"]) == {"train", "calibration"}
