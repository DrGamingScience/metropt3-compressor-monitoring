"""
src/audit.py

Core data quality and schema audit utilities for the MetroPT-3 dataset.
Implements data loading, timestamp validation, missing value analysis,
sampling interval and gap detection, sensor range verification,
split coverage calculations, and incident analysis.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# The 7 analog sensors specified for feature generation in #1, #2, #3
ANALOG_SENSORS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]

# Physical sensor domains and units
SENSOR_METADATA = {
    "TP2": {"unit": "bar", "min_physical": -0.5, "max_physical": 15.0},
    "TP3": {"unit": "bar", "min_physical": -0.5, "max_physical": 15.0},
    "H1": {"unit": "bar", "min_physical": -0.5, "max_physical": 15.0},
    "DV_pressure": {"unit": "bar", "min_physical": -0.5, "max_physical": 15.0},
    "Reservoirs": {"unit": "bar", "min_physical": -0.5, "max_physical": 15.0},
    "Oil_temperature": {"unit": "celsius", "min_physical": -10.0, "max_physical": 120.0},
    "Motor_current": {"unit": "ampere", "min_physical": -0.5, "max_physical": 30.0},
}

# UCI documented failure intervals
INCIDENTS = {
    "E01": {
        "name": "Air Leak 1",
        "start": "2020-04-18 00:00:00",
        "end": "2020-04-18 23:59:00",
        "split": "train",
        "description": "High stress air leak event during training period",
    },
    "E02": {
        "name": "Air Leak 2",
        "start": "2020-05-29 23:30:00",
        "end": "2020-05-30 06:00:00",
        "split": "train",
        "description": "Air leak event before maintenance on May 30 12:00",
    },
    "E03": {
        "name": "Air Leak 3",
        "start": "2020-06-05 10:00:00",
        "end": "2020-06-07 14:30:00",
        "split": "validation",
        "description": "Air leak event before maintenance on June 8 16:00",
    },
    "E04": {
        "name": "Air Leak 4",
        "start": "2020-07-15 14:30:00",
        "end": "2020-07-15 19:00:00",
        "split": "test",
        "description": "Air leak event before maintenance on July 16 00:00",
    },
}

# Temporal split boundaries (legacy v1 single-split, preserved for backward compatibility)
SPLIT_BOUNDARIES = {
    "train": {
        "start": pd.Timestamp("2020-02-01 00:00:00"),
        "end": pd.Timestamp("2020-06-01 00:00:00"),
    },
    "calibration": {
        "start": pd.Timestamp("2020-06-01 00:00:00"),
        "end": pd.Timestamp("2020-06-05 00:00:00"),
    },
    "validation": {
        "start": pd.Timestamp("2020-06-05 00:00:00"),
        "end": pd.Timestamp("2020-07-01 00:00:00"),
    },
    "test": {
        "start": pd.Timestamp("2020-07-01 00:00:00"),
        "end": pd.Timestamp("2021-01-01 00:00:00"),  # End of data
    },
}

# 2-Fold Expanding-Window split boundaries (Issue #22)
FOLD_SPLIT_BOUNDARIES: Dict[str, Dict[str, Dict[str, pd.Timestamp]]] = {
    "legacy": SPLIT_BOUNDARIES,
    "fold1": {
        "train": {
            "start": pd.Timestamp("2020-02-01 00:00:00"),
            "end": pd.Timestamp("2020-04-01 00:00:00"),
        },
        "calibration": {
            "start": pd.Timestamp("2020-04-01 00:00:00"),
            "end": pd.Timestamp("2020-04-15 00:00:00"),
        },
        "validation": {
            "start": pd.Timestamp("2020-04-15 00:00:00"),
            "end": pd.Timestamp("2020-06-01 00:00:00"),
        },
    },
    "fold2": {
        "train": {
            "start": pd.Timestamp("2020-02-01 00:00:00"),
            "end": pd.Timestamp("2020-05-15 00:00:00"),
        },
        "calibration": {
            "start": pd.Timestamp("2020-05-15 00:00:00"),
            "end": pd.Timestamp("2020-05-29 00:00:00"),
        },
        "test": {
            "start": pd.Timestamp("2020-06-01 00:00:00"),
            "end": pd.Timestamp("2020-08-01 00:00:00"),
        },
    },
    "fold2_aug_stability": {
        "test": {
            "start": pd.Timestamp("2020-08-01 00:00:00"),
            "end": pd.Timestamp("2021-01-01 00:00:00"),
        },
    },
}


def get_split_boundaries(protocol: str = "legacy") -> Dict[str, Dict[str, pd.Timestamp]]:
    """Return temporal split boundaries for the requested protocol ('legacy', 'fold1', 'fold2', 'fold2_aug_stability')."""
    if protocol not in FOLD_SPLIT_BOUNDARIES:
        raise ValueError(
            f"Unknown split protocol {protocol!r}. Expected one of {list(FOLD_SPLIT_BOUNDARIES)}."
        )
    return FOLD_SPLIT_BOUNDARIES[protocol]


def read_protocol_from_summary(features_path: Path | str) -> str:
    """Read split protocol from sibling feature_summary.json if present, else default to 'legacy'."""
    import json

    summary_path = Path(features_path).parent / "feature_summary.json"
    if not summary_path.exists():
        return "legacy"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if isinstance(summary, dict):
        proto = summary.get("protocol")
        if isinstance(proto, str) and proto in FOLD_SPLIT_BOUNDARIES:
            return proto
    return "legacy"


def load_raw_metropt(
    csv_path: Path,
    nrows: Optional[int] = None,
    coerce_timestamps: bool = True,
) -> pd.DataFrame:
    """
    Load raw MetroPT-3 CSV and parse timestamp column.
    Handles potential unnamed index column or variations in timestamp header.
    By default, malformed timestamp strings are coerced to NaT so downstream
    cleaning (`clean_raw_records`) can count and drop them cleanly.
    """
    df = pd.read_csv(csv_path, nrows=nrows)

    # Detect unnamed index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Locate timestamp column
    ts_candidates = [c for c in df.columns if "time" in c.lower()]
    if not ts_candidates:
        raise ValueError(f"No timestamp column found. Columns: {list(df.columns)}")
    ts_col = ts_candidates[0]

    # Convert to standard timestamp (coerce invalid values to NaT by default)
    df["timestamp"] = pd.to_datetime(
        df[ts_col],
        errors="coerce" if coerce_timestamps else "raise",
    )
    if ts_col != "timestamp":
        df = df.drop(columns=[ts_col])

    # Ensure timestamp is first column
    cols = ["timestamp"] + [c for c in df.columns if c != "timestamp"]
    return df[cols]


def audit_timestamps(df: pd.DataFrame) -> dict:
    """
    Audit timestamp integrity:
    - Total records
    - Number of duplicate timestamps
    - Monotonicity
    - Min and max timestamps
    - Total span
    """
    total_records = len(df)
    dup_mask = df["timestamp"].duplicated(keep=False)
    dup_count = int(dup_mask.sum())
    unique_timestamps = int(df["timestamp"].nunique())
    is_monotonic = bool(df["timestamp"].is_monotonic_increasing)

    min_ts = df["timestamp"].min()
    max_ts = df["timestamp"].max()
    span_days = (max_ts - min_ts).total_seconds() / 86400.0

    return {
        "total_records": total_records,
        "unique_timestamps": unique_timestamps,
        "duplicate_timestamps": dup_count,
        "is_monotonic_increasing": is_monotonic,
        "min_timestamp": str(min_ts),
        "max_timestamp": str(max_ts),
        "span_days": round(span_days, 2),
    }


def audit_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Audit missing values per column and per row.
    Returns:
    - DataFrame of column-level missing statistics
    - Dictionary of row-level missing statistics
    """
    total_rows = len(df)
    missing_per_col = df.isnull().sum()
    pct_missing_per_col = (missing_per_col / total_rows) * 100.0

    col_stats = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_count": missing_per_col.values,
        "missing_pct": pct_missing_per_col.values.round(4),
    })

    # Row-level missing counts
    missing_per_row = df.isnull().sum(axis=1)
    rows_with_any_missing = int((missing_per_row > 0).sum())
    rows_all_missing = int((missing_per_row == (len(df.columns) - 1)).sum())

    row_stats = {
        "rows_with_any_missing": rows_with_any_missing,
        "rows_with_any_missing_pct": round((rows_with_any_missing / total_rows) * 100.0, 4),
        "rows_all_missing": rows_all_missing,
    }

    return col_stats, row_stats


def audit_sampling_intervals(df: pd.DataFrame) -> Tuple[dict, pd.DataFrame]:
    """
    Analyze dt (time differences between consecutive records) and identify data gaps.
    """
    # Sort by timestamp to evaluate sequential intervals
    ts_sorted = df["timestamp"].sort_values().drop_duplicates()
    dt_seconds = ts_sorted.diff().dt.total_seconds().dropna()

    median_dt = float(dt_seconds.median())
    mean_dt = float(dt_seconds.mean())
    std_dt = float(dt_seconds.std())
    min_dt = float(dt_seconds.min())
    max_dt = float(dt_seconds.max())
    p25 = float(np.percentile(dt_seconds, 25))
    p75 = float(np.percentile(dt_seconds, 75))
    p95 = float(np.percentile(dt_seconds, 95))
    p99 = float(np.percentile(dt_seconds, 99))

    # Identify notable gaps: > 60s (1 min), > 300s (5 min), > 3600s (1 hour)
    gaps_gt_1m = int((dt_seconds > 60.0).sum())
    gaps_gt_5m = int((dt_seconds > 300.0).sum())
    gaps_gt_1h = int((dt_seconds > 3600.0).sum())

    # Find the top 10 largest gaps
    gap_indices = dt_seconds.nlargest(10).index
    largest_gaps = []
    for idx in gap_indices:
        t_end = ts_sorted.loc[idx]
        pos = ts_sorted.index.get_loc(idx)
        t_start = ts_sorted.iloc[pos - 1]
        gap_sec = float(dt_seconds.loc[idx])
        largest_gaps.append({
            "gap_start": str(t_start),
            "gap_end": str(t_end),
            "duration_minutes": round(gap_sec / 60.0, 2),
            "duration_hours": round(gap_sec / 3600.0, 2),
        })

    interval_summary = {
        "nominal_median_interval_sec": round(median_dt, 2),
        "mean_interval_sec": round(mean_dt, 2),
        "std_interval_sec": round(std_dt, 2),
        "min_interval_sec": round(min_dt, 2),
        "p25_sec": round(p25, 2),
        "p75_sec": round(p75, 2),
        "p95_sec": round(p95, 2),
        "p99_sec": round(p99, 2),
        "max_interval_sec": round(max_dt, 2),
        "total_gaps_gt_1m": gaps_gt_1m,
        "total_gaps_gt_5m": gaps_gt_5m,
        "total_gaps_gt_1h": gaps_gt_1h,
    }

    return interval_summary, pd.DataFrame(largest_gaps)


def audit_sensor_distributions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute distribution statistics for analog sensors and check against physical bounds.
    """
    stats_list = []
    for sensor in ANALOG_SENSORS:
        if sensor not in df.columns:
            continue
        s = df[sensor].dropna()
        meta = SENSOR_METADATA.get(sensor, {"unit": "", "min_physical": -np.inf, "max_physical": np.inf})

        min_val = float(s.min())
        max_val = float(s.max())
        mean_val = float(s.mean())
        std_val = float(s.std())
        median_val = float(s.median())
        q01 = float(np.percentile(s, 1))
        q99 = float(np.percentile(s, 99))

        out_of_bounds = int(((s < meta["min_physical"]) | (s > meta["max_physical"])).sum())
        is_stuck = bool(s.nunique() <= 1)

        stats_list.append({
            "sensor": sensor,
            "unit": meta["unit"],
            "count": int(s.count()),
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "min": round(min_val, 4),
            "q01": round(q01, 4),
            "median": round(median_val, 4),
            "q99": round(q99, 4),
            "max": round(max_val, 4),
            "physical_min": meta["min_physical"],
            "physical_max": meta["max_physical"],
            "out_of_bounds_count": out_of_bounds,
            "is_constant_stuck": is_stuck,
        })

    return pd.DataFrame(stats_list)


def assign_split(ts: pd.Series, protocol: str = "legacy") -> pd.Series:
    """Assign temporal split label according to the requested protocol ('legacy', 'fold1', 'fold2', 'fold2_aug_stability')."""
    bounds_map = get_split_boundaries(protocol)
    splits = pd.Series(index=ts.index, dtype="object")
    for split_name, bounds in bounds_map.items():
        mask = (ts >= bounds["start"]) & (ts < bounds["end"])
        splits[mask] = split_name
    if protocol == "legacy":
        splits[ts < pd.Timestamp("2020-02-01 00:00:00")] = "pre_train"
    else:
        splits = splits.fillna("excluded")
    return splits


def audit_split_coverage(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate sample and minute coverage per split and per day,
    with detailed daily breakdown for calibration.
    """
    df_splits = df[["timestamp"]].copy()
    df_splits["split"] = assign_split(df_splits["timestamp"])
    df_splits["minute_bin"] = df_splits["timestamp"].dt.floor("1min")
    df_splits["date"] = df_splits["timestamp"].dt.date

    # Summary per split
    split_rows = []
    for split_name, bounds in SPLIT_BOUNDARIES.items():
        sub = df_splits[df_splits["split"] == split_name]
        start_ts = bounds["start"]
        end_ts = min(bounds["end"], df_splits["timestamp"].max()) if split_name == "test" else bounds["end"]

        # Theoretical minutes in range
        theoretical_minutes = int((end_ts - start_ts).total_seconds() / 60.0)
        observed_records = len(sub)
        observed_minutes = int(sub["minute_bin"].nunique())
        coverage_pct = round((observed_minutes / max(1, theoretical_minutes)) * 100.0, 2)

        split_rows.append({
            "split": split_name,
            "start": str(start_ts),
            "end": str(end_ts),
            "theoretical_minutes": theoretical_minutes,
            "observed_records": observed_records,
            "observed_minutes": observed_minutes,
            "coverage_pct": coverage_pct,
        })
    split_summary = pd.DataFrame(split_rows)

    # Detailed daily coverage for calibration (and overall)
    calib_sub = df_splits[df_splits["split"] == "calibration"]
    daily_calib = []
    for dt, group in calib_sub.groupby("date"):
        obs_records = len(group)
        obs_minutes = int(group["minute_bin"].nunique())
        daily_calib.append({
            "date": str(dt),
            "split": "calibration",
            "theoretical_minutes": 1440,
            "observed_records": obs_records,
            "observed_minutes": obs_minutes,
            "coverage_pct": round((obs_minutes / 1440.0) * 100.0, 2),
        })
    daily_calib_summary = pd.DataFrame(daily_calib)

    return split_summary, daily_calib_summary


def audit_incidents(df: pd.DataFrame) -> pd.DataFrame:
    """
    Examine data coverage and sensor dynamics across the four reported incident intervals.
    """
    incident_rows = []
    for inc_id, inc_info in INCIDENTS.items():
        t_start = pd.Timestamp(inc_info["start"])
        t_end = pd.Timestamp(inc_info["end"])
        mask = (df["timestamp"] >= t_start) & (df["timestamp"] <= t_end)
        sub = df[mask]

        duration_min = int((t_end - t_start).total_seconds() / 60.0) + 1
        obs_records = len(sub)
        obs_minutes = int(sub["timestamp"].dt.floor("1min").nunique()) if obs_records > 0 else 0
        coverage_pct = round((obs_minutes / duration_min) * 100.0, 2) if duration_min > 0 else 0.0

        # Mean oil temperature and current during incident if available
        mean_oil = round(float(sub["Oil_temperature"].mean()), 2) if "Oil_temperature" in sub.columns and obs_records > 0 else np.nan
        mean_current = round(float(sub["Motor_current"].mean()), 2) if "Motor_current" in sub.columns and obs_records > 0 else np.nan
        mean_tp2 = round(float(sub["TP2"].mean()), 2) if "TP2" in sub.columns and obs_records > 0 else np.nan

        incident_rows.append({
            "incident_id": inc_id,
            "name": inc_info["name"],
            "split": inc_info["split"],
            "start": inc_info["start"],
            "end": inc_info["end"],
            "duration_minutes": duration_min,
            "observed_records": obs_records,
            "observed_minutes": obs_minutes,
            "coverage_pct": coverage_pct,
            "mean_TP2": mean_tp2,
            "mean_Oil_temp": mean_oil,
            "mean_Motor_current": mean_current,
        })
    return pd.DataFrame(incident_rows)
