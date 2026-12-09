"""
src/features.py

Per-minute trailing-window feature extraction and timeline construction
for the MetroPT-3 compressor monitoring benchmark (Issue #3).

Conventions (aligned with Issue #1 and Issue #2):
- Trailing window: [t - window_minutes, t) with 1-minute stride.
- 7 analog sensors in fixed order:
  TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current.
- 5 statistics per sensor in fixed order:
  mean, std (ddof=1), min, max, slope (OLS linear regression per minute
  using actual observation timestamps).
- Record-level cleaning rules from #2:
  1. Sort ascending by timestamp and deduplicate exact timestamps (keep first).
  2. Drop rows with any NaN in the 7 analog sensors.
  3. Filter physically impossible sensor faults using SENSOR_METADATA bounds
     while preserving all valid extreme readings.
- Window validity rules:
  1. Window [t - W, t) must lie strictly within its split boundaries.
  2. Window must contain at least `min_samples` (>= 2) valid observations.
  3. No internal or boundary data gap exceeding `max_gap_seconds` (120s).
  4. Positive observation time span (non-zero denominator for OLS slope).
  5. All 35 computed features must be finite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.audit import (
    ANALOG_SENSORS,
    FOLD_SPLIT_BOUNDARIES,
    INCIDENTS,
    SENSOR_METADATA,
    SPLIT_BOUNDARIES,
    assign_split,
    get_split_boundaries,
)

STATS_ORDER = ["mean", "std", "min", "max", "slope"]
FEATURE_COLUMNS: List[str] = [
    f"{sensor}_{stat}" for sensor in ANALOG_SENSORS for stat in STATS_ORDER
]
TIMELINE_COLUMNS: List[str] = [
    "timestamp",
    "split",
    "is_valid",
    "label",
    "event_id",
]
TRAIN_INCIDENTS = ("E01", "E02")


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for trailing-window feature extraction."""

    window_minutes: int = 5
    stride_minutes: int = 1
    min_samples: int = 15
    max_gap_seconds: float = 120.0
    flatline_min_minutes: Optional[float] = 30.0
    protocol: str = "legacy"

    def __post_init__(self) -> None:
        if self.window_minutes <= 0:
            raise ValueError("window_minutes must be positive.")
        if self.stride_minutes <= 0:
            raise ValueError("stride_minutes must be positive.")
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2 for ddof=1 std and slope.")
        if self.max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be positive.")
        if self.flatline_min_minutes is not None and self.flatline_min_minutes <= 0:
            raise ValueError("flatline_min_minutes must be positive or None.")
        if self.protocol not in FOLD_SPLIT_BOUNDARIES:
            raise ValueError(
                f"Unknown protocol {self.protocol!r}. Expected one of {list(FOLD_SPLIT_BOUNDARIES)}."
            )


def detect_flatline_mask(
    df: pd.DataFrame,
    flatline_min_minutes: float = 30.0,
    max_gap_seconds: float = 120.0,
) -> Tuple[np.ndarray, int]:
    """
    Identify records belonging to all-7-analog flatline runs (consecutive identical
    values across all 7 analog sensors, broken whenever dt > max_gap_seconds)
    whose duration is >= flatline_min_minutes.

    Returns:
        is_flatline: Boolean array of shape (len(df),) where True marks records to drop.
        n_runs: Number of flatline runs meeting the duration threshold.
    """
    n = len(df)
    if n < 2 or flatline_min_minutes is None:
        return np.zeros(n, dtype=bool), 0

    ts_sec = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64) / 1e9
    vals = df[ANALOG_SENSORS].to_numpy(dtype=np.float64, copy=False)

    same_vals = np.all(vals[1:] == vals[:-1], axis=1)
    dt_ok = np.diff(ts_sec) <= max_gap_seconds
    same_run = same_vals & dt_ok

    breaks = np.flatnonzero(~same_run) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))
    durations_min = (ts_sec[ends - 1] - ts_sec[starts]) / 60.0

    is_flatline = np.zeros(n, dtype=bool)
    n_runs = 0
    for s, e, dur in zip(starts, ends, durations_min):
        if dur >= flatline_min_minutes:
            is_flatline[s:e] = True
            n_runs += 1
    return is_flatline, n_runs


def clean_raw_records(
    df: pd.DataFrame,
    flatline_min_minutes: Optional[float] = 30.0,
    flatline_max_gap_seconds: float = 120.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply record-level cleaning rules from Issue #2 and flatline rule from Issue #22
    to raw sensor DataFrame.

    Returns:
        cleaned_df: Cleaned DataFrame sorted ascending by `timestamp`.
        cleaning_stats: Dictionary summarizing dropped records per rule.
    """
    required_cols = ["timestamp"] + ANALOG_SENSORS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    work = df[required_cols].copy()
    initial_rows = len(work)

    # Parse timestamps if not already datetime64
    if not pd.api.types.is_datetime64_any_dtype(work["timestamp"]):
        work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")

    invalid_ts_mask = work["timestamp"].isna()
    dropped_invalid_ts = int(invalid_ts_mask.sum())
    if dropped_invalid_ts > 0:
        work = work.loc[~invalid_ts_mask]

    # Sort ascending by timestamp (stable sort preserves original order for duplicates)
    work = work.sort_values("timestamp", kind="mergesort")

    # Deduplicate exact timestamps (keep first)
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["timestamp"], keep="first")
    dropped_duplicates = before_dedup - len(work)

    # Drop rows with any NaN in the 7 analog sensors
    before_nan = len(work)
    work = work.dropna(subset=ANALOG_SENSORS)
    dropped_nan = before_nan - len(work)

    # Filter physically impossible sensor faults (keep valid extremes)
    before_bounds = len(work)
    valid_bounds = np.ones(len(work), dtype=bool)
    for sensor in ANALOG_SENSORS:
        meta = SENSOR_METADATA[sensor]
        vals = work[sensor].to_numpy(dtype=np.float64, copy=False)
        valid_bounds &= (vals >= meta["min_physical"]) & (vals <= meta["max_physical"])
    work = work.loc[valid_bounds].reset_index(drop=True)
    dropped_faults = before_bounds - len(work)

    # Drop all-7-analog flatline runs >= flatline_min_minutes (Issue #22)
    dropped_flatline_records = 0
    dropped_flatline_runs = 0
    if flatline_min_minutes is not None and len(work) >= 2:
        flatline_mask, dropped_flatline_runs = detect_flatline_mask(
            work,
            flatline_min_minutes=flatline_min_minutes,
            max_gap_seconds=flatline_max_gap_seconds,
        )
        dropped_flatline_records = int(flatline_mask.sum())
        if dropped_flatline_records > 0:
            work = work.loc[~flatline_mask].reset_index(drop=True)

    stats: Dict[str, Any] = {
        "initial_rows": initial_rows,
        "dropped_invalid_ts": dropped_invalid_ts,
        "dropped_duplicates": dropped_duplicates,
        "dropped_nan": dropped_nan,
        "dropped_physical_faults": dropped_faults,
        "dropped_flatline_records": dropped_flatline_records,
        "dropped_flatline_runs": dropped_flatline_runs,
        "flatline_min_minutes": flatline_min_minutes,
        "cleaned_rows": len(work),
    }
    return work, stats


# Alias matching Issue #22 terminology
clean_raw_data = clean_raw_records


def _to_ns(ts: pd.Timestamp) -> int:
    """Convert a pandas Timestamp to int64 nanoseconds since epoch safely across pandas versions."""
    return int(np.datetime64(ts.to_datetime64(), "ns").astype(np.int64))


def _get_split_start_map() -> Dict[str, int]:
    """Return split start timestamps in integer seconds since epoch."""
    return {
        name: _to_ns(bounds["start"]) // 10**9
        for name, bounds in SPLIT_BOUNDARIES.items()
    }


def build_incident_labels(
    grid_ts: pd.DatetimeIndex,
    incidents: Dict[str, dict] = INCIDENTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assign binary incident `label` (0/1) and `event_id` for each timestamp `t`
    using inclusive interval boundaries [start, end].
    """
    n = len(grid_ts)
    labels = np.zeros(n, dtype=np.int8)
    event_ids = np.full(n, "", dtype=object)

    for inc_id, info in incidents.items():
        t_start = pd.Timestamp(info["start"])
        t_end = pd.Timestamp(info["end"])
        mask = (grid_ts >= t_start) & (grid_ts <= t_end)
        labels[mask] = 1
        event_ids[mask] = inc_id

    return labels, event_ids


def get_reference_train_mask(
    timeline_df: pd.DataFrame,
    window_minutes: int = 5,
    incidents: Dict[str, dict] = INCIDENTS,
    excluded_events: Tuple[str, ...] = TRAIN_INCIDENTS,
) -> np.ndarray:
    """
    Identify rows eligible for the reference training set:
    - split == 'train'
    - is_valid == 1
    - label == 0
    - trailing window [t - window_minutes, t) does NOT overlap any excluded train
      incident [inc_start, inc_end].

    Overlap condition between half-open [t - W, t) and closed [I_start, I_end]:
        (t - W <= I_end) and (t > I_start)
    """
    ts = pd.to_datetime(timeline_df["timestamp"])
    win_start = ts - pd.Timedelta(minutes=window_minutes)

    mask = (
        (timeline_df["split"].to_numpy() == "train")
        & (timeline_df["is_valid"].to_numpy() == 1)
        & (timeline_df["label"].to_numpy() == 0)
    )

    for inc_id in excluded_events:
        if inc_id not in incidents:
            continue
        inc_start = pd.Timestamp(incidents[inc_id]["start"])
        inc_end = pd.Timestamp(incidents[inc_id]["end"])
        overlaps = (win_start <= inc_end) & (ts > inc_start)
        mask &= ~overlaps.to_numpy()

    return mask


def compute_window_stats(
    obs_times_sec: np.ndarray,
    sensor_values: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Compute the 35 features (mean, std ddof=1, min, max, OLS slope per minute)
    for a single window of observations.

    Args:
        obs_times_sec: 1D float64 array of observation timestamps in seconds, shape (k,).
        sensor_values: 2D float64 array of 7 sensor readings, shape (k, 7).

    Returns:
        1D float64 array of length 35 in exact FEATURE_COLUMNS order,
        or None if degenerate (k < 2, zero time span, or non-finite output).
    """
    k = len(obs_times_sec)
    if k < 2:
        return None

    # Convert observation times to minutes relative to first sample in window
    x_min = (obs_times_sec - obs_times_sec[0]) / 60.0
    x_centered = x_min - x_min.mean()
    ss_x = float(np.dot(x_centered, x_centered))
    if ss_x <= 0.0:
        return None

    means = sensor_values.mean(axis=0)
    centered_y = sensor_values - means
    stds = np.sqrt(np.sum(centered_y * centered_y, axis=0) / (k - 1))
    mins = sensor_values.min(axis=0)
    maxs = sensor_values.max(axis=0)
    slopes = (x_centered @ centered_y) / ss_x

    # Stack in exact <sensor>_<stat> order: shape (7, 5) -> flatten to (35,)
    out = np.column_stack((means, stds, mins, maxs, slopes)).ravel()
    if not np.all(np.isfinite(out)):
        return None
    return out


def build_feature_table(
    raw_df: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
    grid_start: Optional[pd.Timestamp] = None,
    grid_end: Optional[pd.Timestamp] = None,
    incidents: Dict[str, dict] = INCIDENTS,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Build the shared per-minute feature table (`features.csv`) and reference
    timeline (`timeline.csv`) from raw MetroPT-3 observations.

    Args:
        raw_df: Raw DataFrame with `timestamp` and the 7 analog sensor columns.
        config: FeatureConfig (defaults to W=5min, stride=1min, min_samples=15, max_gap=120s).
        grid_start: Optional start timestamp for the 1-minute grid (inclusive).
                    Defaults to max(train_start, floor_1min(min_ts)) or floor_1min(min_ts).
        grid_end: Optional end timestamp for the 1-minute grid (inclusive).
                  Defaults to ceil_1min(max_ts).
        incidents: Incident interval dictionary.

    Returns:
        features_df: DataFrame with columns ['timestamp'] + FEATURE_COLUMNS (valid rows only).
        timeline_df: DataFrame with columns TIMELINE_COLUMNS (all grid minutes).
        summary: Dictionary of cleaning stats, valid counts per split, and reference train counts.
    """
    cfg = config or FeatureConfig()
    bounds_map = get_split_boundaries(cfg.protocol)
    cleaned_df, cleaning_stats = clean_raw_records(
        raw_df,
        flatline_min_minutes=cfg.flatline_min_minutes,
        flatline_max_gap_seconds=cfg.max_gap_seconds,
    )

    # Derive default timeline bounds from all parseable raw timestamps BEFORE
    # sensor-level filtering (NaN / physical bounds / flatline), so dropped
    # leading/trailing records do not truncate the timeline.
    if pd.api.types.is_datetime64_any_dtype(raw_df["timestamp"]):
        raw_valid_ts = raw_df["timestamp"].dropna()
    else:
        raw_valid_ts = pd.to_datetime(raw_df["timestamp"], errors="coerce").dropna()

    if grid_start is not None and grid_end is not None:
        start_ts, end_ts = grid_start, grid_end
    elif not raw_valid_ts.empty:
        start_ts = grid_start if grid_start is not None else raw_valid_ts.min().floor("1min")
        end_ts = grid_end if grid_end is not None else raw_valid_ts.max().ceil("1min")
    else:
        start_ts, end_ts = None, None

    if start_ts is not None and end_ts is not None and start_ts <= end_ts:
        grid_ts = pd.date_range(
            start=start_ts,
            end=end_ts,
            freq=f"{cfg.stride_minutes}min",
        )
    else:
        grid_ts = pd.DatetimeIndex([])

    # Assign temporal splits for the requested protocol
    grid_splits = assign_split(pd.Series(grid_ts), protocol=cfg.protocol).to_numpy()

    # For 2-fold protocols, retain only minutes belonging to active splits in this fold
    if cfg.protocol != "legacy" and len(grid_ts) > 0:
        in_protocol = np.isin(grid_splits, list(bounds_map.keys()))
        grid_ts = grid_ts[in_protocol]
        grid_splits = grid_splits[in_protocol]

    labels, event_ids = build_incident_labels(grid_ts, incidents=incidents)

    # Extract numpy arrays in seconds for fast window indexing
    # Use datetime64[ns] explicitly so unit conversion is invariant across pandas versions
    obs_ns = cleaned_df["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    obs_sec = obs_ns / 1e9
    sensor_mat = cleaned_df[ANALOG_SENSORS].to_numpy(dtype=np.float64, copy=False)

    grid_end_ns = grid_ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    window_ns = int(cfg.window_minutes * 60 * 10**9)
    grid_start_ns = grid_end_ns - window_ns
    grid_start_sec = grid_start_ns / 1e9
    grid_end_sec = grid_end_ns / 1e9

    # Locate half-open window slices [t - W, t) in O(M log N)
    left_idx = np.searchsorted(obs_ns, grid_start_ns, side="left")
    right_idx = np.searchsorted(obs_ns, grid_end_ns, side="left")
    counts = right_idx - left_idx

    # 1. Split boundary check: window_start >= split_start and window_end < split_end
    split_start_ns_map = {
        name: _to_ns(bounds["start"])
        for name, bounds in bounds_map.items()
    }
    split_end_ns_map = {
        name: _to_ns(bounds["end"])
        for name, bounds in bounds_map.items()
    }
    in_split_bounds = np.zeros(len(grid_ts), dtype=bool)
    for split_name, s_start_ns in split_start_ns_map.items():
        s_end_ns = split_end_ns_map[split_name]
        s_mask = grid_splits == split_name
        in_split_bounds[s_mask] = (
            (grid_start_ns[s_mask] >= s_start_ns)
            & (grid_end_ns[s_mask] < s_end_ns)
        )

    # 2. Minimum samples check
    has_min_samples = counts >= cfg.min_samples

    # 3. Vectorized internal gap check using prefix sum of gaps > max_gap_seconds
    if len(obs_sec) > 1:
        dt_sec = np.diff(obs_sec)
        bad_gap = (dt_sec > cfg.max_gap_seconds).astype(np.int64)
        bad_gap_csum = np.empty(len(obs_sec), dtype=np.int64)
        bad_gap_csum[0] = 0
        bad_gap_csum[1:] = np.cumsum(bad_gap)
    else:
        bad_gap_csum = np.zeros(len(obs_sec), dtype=np.int64)

    candidate_mask = in_split_bounds & has_min_samples
    cand_positions = np.flatnonzero(candidate_mask)

    # Check internal gaps, boundary gaps, and positive time span on candidates
    is_valid = np.zeros(len(grid_ts), dtype=np.int8)
    valid_feature_rows: List[np.ndarray] = []
    valid_grid_indices: List[int] = []

    if len(cand_positions) > 0:
        c_left = left_idx[cand_positions]
        c_right = right_idx[cand_positions]

        # Internal gap check: no consecutive dt > max_gap_seconds inside [l, r)
        internal_bad = (bad_gap_csum[c_right - 1] - bad_gap_csum[c_left]) > 0

        # Boundary gap check: gap from window_start to first sample, and last sample to window_end
        leading_gap = obs_sec[c_left] - grid_start_sec[cand_positions]
        trailing_gap = grid_end_sec[cand_positions] - obs_sec[c_right - 1]
        boundary_bad = (leading_gap > cfg.max_gap_seconds) | (trailing_gap > cfg.max_gap_seconds)

        # Zero time span check
        zero_span = obs_sec[c_right - 1] <= obs_sec[c_left]

        pass_gap_and_span = ~(internal_bad | boundary_bad | zero_span)
        passing_positions = cand_positions[pass_gap_and_span]

        for pos in passing_positions:
            l_i = int(left_idx[pos])
            r_i = int(right_idx[pos])
            feats = compute_window_stats(obs_sec[l_i:r_i], sensor_mat[l_i:r_i])
            if feats is not None:
                is_valid[pos] = 1
                valid_grid_indices.append(int(pos))
                valid_feature_rows.append(feats)

    # Format timestamps as ISO-8601 YYYY-MM-DDTHH:MM:SS
    iso_timestamps = grid_ts.strftime("%Y-%m-%dT%H:%M:%S")

    timeline_df = pd.DataFrame({
        "timestamp": iso_timestamps,
        "split": grid_splits,
        "is_valid": is_valid,
        "label": labels,
        "event_id": event_ids,
    })

    if valid_feature_rows:
        feat_array = np.vstack(valid_feature_rows)
        features_df = pd.DataFrame(feat_array, columns=FEATURE_COLUMNS)
        features_df.insert(0, "timestamp", iso_timestamps[valid_grid_indices])
    else:
        features_df = pd.DataFrame(columns=["timestamp"] + FEATURE_COLUMNS)

    # Compute summary counts per split and reference train count
    ref_train_mask = get_reference_train_mask(
        timeline_df,
        window_minutes=cfg.window_minutes,
        incidents=incidents,
    )
    split_counts: Dict[str, Dict[str, int]] = {}
    for split_name in bounds_map.keys():
        s_mask = timeline_df["split"] == split_name
        total_m = int(s_mask.sum())
        valid_m = int((s_mask & (timeline_df["is_valid"] == 1)).sum())
        dropped_m = total_m - valid_m
        incident_valid_m = int((s_mask & (timeline_df["is_valid"] == 1) & (timeline_df["label"] == 1)).sum())
        split_counts[split_name] = {
            "total_minutes": total_m,
            "valid_minutes": valid_m,
            "dropped_minutes": dropped_m,
            "valid_incident_minutes": incident_valid_m,
        }

    train_valid_minutes = split_counts["train"]["valid_minutes"] if "train" in split_counts else 0
    summary = {
        "protocol": cfg.protocol,
        "config": {
            "window_minutes": cfg.window_minutes,
            "stride_minutes": cfg.stride_minutes,
            "min_samples": cfg.min_samples,
            "max_gap_seconds": cfg.max_gap_seconds,
            "flatline_min_minutes": cfg.flatline_min_minutes,
        },
        "cleaning": cleaning_stats,
        "splits": split_counts,
        "total_timeline_minutes": len(timeline_df),
        "total_valid_minutes": len(features_df),
        "reference_train_minutes": int(ref_train_mask.sum()),
        "excluded_train_incident_overlap_minutes": int(
            train_valid_minutes - int(ref_train_mask.sum())
        ),
    }

    return features_df, timeline_df, summary
