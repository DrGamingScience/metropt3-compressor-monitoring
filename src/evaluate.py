"""
src/evaluate.py

Layer 1 of the MetroPT-3 shared evaluator:
- Strict CSV loading and schema/timestamp/value validation (load_scores, load_timeline)
- Split alignment with exact 1-to-1 valid-timestamp enforcement (align_split)
- Calibration quantile threshold calculation (compute_quantile_threshold)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
VALID_SPLITS: Tuple[str, ...] = ("train", "calibration", "validation", "test")
SCORES_COLUMNS = ["timestamp", "score"]
TIMELINE_COLUMNS = ["timestamp", "split", "is_valid", "label", "event_id"]


def _parse_and_validate_timestamps(raw_ts: pd.Series, source_name: str) -> pd.Series:
    """Parse strict ISO-8601 timestamps on a unique, ascending 1-minute grid."""
    if raw_ts.empty:
        return pd.Series(dtype="datetime64[ns]")

    if (raw_ts == "").any():
        raise ValueError(f"{source_name} contains empty timestamp values.")

    ts = pd.to_datetime(raw_ts, format=TIMESTAMP_FORMAT, errors="raise").astype(
        "datetime64[ns]"
    )
    if ts.isna().any():
        raise ValueError(f"{source_name} contains NaT timestamps.")
    if not ts.eq(ts.dt.floor("min")).all():
        raise ValueError(f"{source_name} timestamps must lie on the 1-minute grid.")
    if not ts.is_unique:
        raise ValueError(f"{source_name} contains duplicate timestamps.")
    if not ts.is_monotonic_increasing:
        raise ValueError(f"{source_name} timestamps must be monotonically increasing.")
    return ts


def _parse_binary_flag(raw_col: pd.Series, column_name: str) -> pd.Series:
    """Parse a strict {0, 1} integer flag column from raw string values."""
    if not raw_col.isin(["0", "1"]).all():
        raise ValueError(
            f"timeline column '{column_name}' must contain only integer values in {{0, 1}}."
        )
    return raw_col.astype("int64")


def load_scores(path: Path | str) -> pd.DataFrame:
    """Load and strictly validate a prediction scores CSV (`timestamp,score`).

    Accepts a header-only 0-row CSV (returning an empty DataFrame with
    `datetime64[ns]` and `float64` dtypes) so empty valid splits can be
    represented cleanly.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != SCORES_COLUMNS:
        raise ValueError(
            f"scores CSV must have exact columns {SCORES_COLUMNS}, got {list(df.columns)}."
        )

    if df.empty:
        return pd.DataFrame(
            {
                "timestamp": pd.Series(dtype="datetime64[ns]"),
                "score": pd.Series(dtype="float64"),
            }
        )

    ts = _parse_and_validate_timestamps(df["timestamp"], "scores")
    scores = pd.to_numeric(df["score"], errors="raise").astype("float64")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("scores CSV contains non-finite score values.")

    return pd.DataFrame({"timestamp": ts, "score": scores})


def load_timeline(path: Path | str) -> pd.DataFrame:
    """Load and strictly validate a reference timeline CSV."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != TIMELINE_COLUMNS:
        raise ValueError(
            f"timeline CSV must have exact columns {TIMELINE_COLUMNS}, got {list(df.columns)}."
        )

    if df.empty:
        return pd.DataFrame(
            {
                "timestamp": pd.Series(dtype="datetime64[ns]"),
                "split": pd.Series(dtype="object"),
                "is_valid": pd.Series(dtype="int64"),
                "label": pd.Series(dtype="int64"),
                "event_id": pd.Series(dtype="object"),
            }
        )

    ts = _parse_and_validate_timestamps(df["timestamp"], "timeline")

    split = df["split"]
    if not split.isin(VALID_SPLITS).all():
        bad_splits = sorted(set(split) - set(VALID_SPLITS))
        raise ValueError(
            f"timeline contains unknown split(s) {bad_splits}; expected {VALID_SPLITS}."
        )

    is_valid = _parse_binary_flag(df["is_valid"], "is_valid")
    label = _parse_binary_flag(df["label"], "label")
    event_id = df["event_id"].astype(str)

    if not ((label == 1) == (event_id != "")).all():
        raise ValueError(
            "timeline violates (label == 1) == (event_id != '') consistency."
        )

    return pd.DataFrame(
        {
            "timestamp": ts,
            "split": split,
            "is_valid": is_valid,
            "label": label,
            "event_id": event_id,
        }
    )


def align_split(
    scores_df: pd.DataFrame, timeline_df: pd.DataFrame, split: str
) -> pd.DataFrame:
    """Align `scores_df` to a single `split` of `timeline_df` with exact valid-row match."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {VALID_SPLITS}.")
    if list(scores_df.columns) != SCORES_COLUMNS:
        raise ValueError(
            f"scores_df must have exact columns {SCORES_COLUMNS}, got {list(scores_df.columns)}."
        )
    if list(timeline_df.columns) != TIMELINE_COLUMNS:
        raise ValueError(
            f"timeline_df must have exact columns {TIMELINE_COLUMNS}, got {list(timeline_df.columns)}."
        )
    if not scores_df["timestamp"].is_unique:
        raise ValueError("scores_df contains duplicate timestamps.")
    if not np.isfinite(scores_df["score"].to_numpy(dtype=np.float64)).all():
        raise ValueError("scores_df contains non-finite scores.")

    split_timeline = timeline_df.loc[timeline_df["split"] == split].copy()
    if not split_timeline["is_valid"].isin([0, 1]).all():
        raise ValueError("timeline_df 'is_valid' must contain only values in {0, 1}.")
    valid_timeline = split_timeline.loc[split_timeline["is_valid"] == 1]

    score_ts = scores_df["timestamp"].to_numpy(dtype="datetime64[ns]")
    valid_ts = valid_timeline["timestamp"].to_numpy(dtype="datetime64[ns]")
    if not np.array_equal(score_ts, valid_ts):
        raise ValueError(
            f"scores_df timestamps ({len(score_ts)}) do not match valid timeline "
            f"timestamps ({len(valid_ts)}) for split={split!r}."
        )

    aligned = split_timeline.merge(
        scores_df[["timestamp", "score"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    return aligned.reset_index(drop=True)


def compute_quantile_threshold(
    calibration_scores: pd.DataFrame | np.ndarray, quantile: float = 0.99
) -> float:
    """Compute a calibration threshold at `quantile` from non-empty finite scores."""
    if isinstance(quantile, bool) or not isinstance(quantile, (int, float, np.number)):
        raise ValueError(f"quantile must be a real number in (0, 1), got {quantile!r}.")
    q = float(quantile)
    if not (0.0 < q < 1.0):
        raise ValueError(f"quantile must satisfy 0.0 < quantile < 1.0, got {quantile!r}.")

    if isinstance(calibration_scores, pd.DataFrame):
        if "score" not in calibration_scores.columns:
            raise ValueError("calibration_scores DataFrame must contain a 'score' column.")
        values = calibration_scores["score"].to_numpy(dtype=np.float64)
    else:
        values = np.asarray(calibration_scores, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(
                f"calibration_scores array must be 1D, got shape {values.shape}."
            )

    if values.size == 0:
        raise ValueError("calibration_scores must be non-empty.")
    if not np.isfinite(values).all():
        raise ValueError("calibration_scores contains non-finite values.")

    return float(np.quantile(values, q))
