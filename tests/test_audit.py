"""
tests/test_audit.py

Unit tests for data quality and schema audit functions in src/audit.py.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.audit import (
    ANALOG_SENSORS,
    INCIDENTS,
    SENSOR_METADATA,
    assign_split,
    audit_incidents,
    audit_missing_values,
    audit_sampling_intervals,
    audit_sensor_distributions,
    audit_split_coverage,
    audit_timestamps,
)


@pytest.fixture
def sample_audit_df():
    """Create a synthetic DataFrame mimicking MetroPT-3 sensor measurements."""
    # 20 consecutive timestamps at 10-second intervals
    dates = pd.date_range("2020-06-01 00:00:00", periods=20, freq="10s")
    df = pd.DataFrame({"timestamp": dates})

    for s in ANALOG_SENSORS:
        df[s] = np.random.uniform(5.0, 10.0, size=len(df))

    df["Oil_temperature"] = np.random.uniform(50.0, 70.0, size=len(df))
    df["Motor_current"] = np.random.uniform(3.0, 6.0, size=len(df))
    return df


def test_audit_timestamps_monotonic(sample_audit_df):
    """Test timestamp audit on clean monotonic data."""
    res = audit_timestamps(sample_audit_df)
    assert res["total_records"] == 20
    assert res["unique_timestamps"] == 20
    assert res["duplicate_timestamps"] == 0
    assert res["is_monotonic_increasing"] is True


def test_audit_timestamps_with_duplicates(sample_audit_df):
    """Test timestamp audit with duplicate records."""
    df_dup = pd.concat([sample_audit_df, sample_audit_df.iloc[[0, 1]]], ignore_index=True)
    res = audit_timestamps(df_dup)
    assert res["total_records"] == 22
    assert res["unique_timestamps"] == 20
    assert res["duplicate_timestamps"] == 4  # 2 duplicates counted twice with keep=False


def test_audit_missing_values(sample_audit_df):
    """Test column and row level missing value detection."""
    df_missing = sample_audit_df.copy()
    df_missing.loc[0, "TP2"] = np.nan
    df_missing.loc[1, "TP2"] = np.nan
    df_missing.loc[1, "H1"] = np.nan

    col_df, row_summary = audit_missing_values(df_missing)

    tp2_row = col_df[col_df["column"] == "TP2"].iloc[0]
    assert tp2_row["missing_count"] == 2
    assert row_summary["rows_with_any_missing"] == 2
    assert row_summary["rows_all_missing"] == 0


def test_audit_sampling_intervals(sample_audit_df):
    """Test nominal sampling interval detection and gap reporting."""
    # Insert a 15-minute gap between record 10 and 11
    df_gap = sample_audit_df.copy()
    df_gap.loc[10:, "timestamp"] += pd.Timedelta(minutes=15)

    interval_summary, largest_gaps_df = audit_sampling_intervals(df_gap)
    assert interval_summary["nominal_median_interval_sec"] == 10.0
    assert interval_summary["total_gaps_gt_5m"] == 1
    assert len(largest_gaps_df) >= 1
    assert largest_gaps_df.iloc[0]["duration_minutes"] >= 15.0


def test_audit_sensor_distributions_and_bounds(sample_audit_df):
    """Test out-of-bounds and constant stuck sensor detection."""
    df_bounds = sample_audit_df.copy()
    # Inject physically impossible values
    df_bounds.loc[0, "TP2"] = -10.0  # Min physical is -0.5
    df_bounds.loc[1, "Oil_temperature"] = 200.0  # Max physical is 120.0
    # Make H1 constant
    df_bounds["H1"] = 5.0

    dist_df = audit_sensor_distributions(df_bounds)

    tp2_row = dist_df[dist_df["sensor"] == "TP2"].iloc[0]
    assert tp2_row["out_of_bounds_count"] == 1

    oil_row = dist_df[dist_df["sensor"] == "Oil_temperature"].iloc[0]
    assert oil_row["out_of_bounds_count"] == 1

    h1_row = dist_df[dist_df["sensor"] == "H1"].iloc[0]
    assert bool(h1_row["is_constant_stuck"]) is True


def test_assign_split():
    """Verify temporal split boundary assignments."""
    ts = pd.Series([
        pd.Timestamp("2020-01-15 12:00:00"),  # pre_train
        pd.Timestamp("2020-02-01 00:00:00"),  # train start
        pd.Timestamp("2020-05-31 23:59:59"),  # train end
        pd.Timestamp("2020-06-01 00:00:00"),  # calibration start
        pd.Timestamp("2020-06-04 23:59:59"),  # calibration end
        pd.Timestamp("2020-06-05 00:00:00"),  # validation start
        pd.Timestamp("2020-06-30 23:59:59"),  # validation end
        pd.Timestamp("2020-07-01 00:00:00"),  # test start
        pd.Timestamp("2020-08-15 12:00:00"),  # test
    ])
    splits = assign_split(ts)
    expected = [
        "pre_train",
        "train",
        "train",
        "calibration",
        "calibration",
        "validation",
        "validation",
        "test",
        "test",
    ]
    assert splits.tolist() == expected


def test_audit_split_coverage(sample_audit_df):
    """Test split coverage computation."""
    split_summary, daily_calib = audit_split_coverage(sample_audit_df)
    calib_row = split_summary[split_summary["split"] == "calibration"].iloc[0]
    assert calib_row["observed_records"] == 20
    assert len(daily_calib) == 1
