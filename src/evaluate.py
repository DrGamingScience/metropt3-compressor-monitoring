"""
src/evaluate.py

MetroPT-3 shared evaluator:
- Layer 1: strict CSV loading and schema/timestamp/value validation (load_scores,
  load_timeline), split alignment (align_split), and calibration quantile
  thresholding (compute_quantile_threshold).
- Layer 2: pointwise metrics, alert episode extraction, and incident
  detection/delay evaluation (extract_alert_episodes, evaluate_incidents,
  evaluate_split).
- Layer 3: CLI interface (`main`, `python -m src.evaluate`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
VALID_SPLITS: Tuple[str, ...] = ("train", "calibration", "validation", "test")
SCORES_COLUMNS = ["timestamp", "score"]
TIMELINE_COLUMNS = ["timestamp", "split", "is_valid", "label", "event_id"]


def _coerce_and_validate_timestamps(
    raw_ts: pd.Series, source_name: str
) -> pd.Series:
    """Coerce naive datetime or strict ISO-8601 strings on a unique ascending 1-min grid."""
    if isinstance(raw_ts.dtype, pd.DatetimeTZDtype):
        raise ValueError(f"{source_name} timestamps must be timezone-naive.")

    if raw_ts.empty:
        return pd.Series(dtype="datetime64[ns]", index=raw_ts.index)

    if pd.api.types.is_datetime64_any_dtype(raw_ts):
        ts = raw_ts.astype("datetime64[ns]")
    else:
        if raw_ts.isna().any() or (raw_ts.astype(str) == "").any():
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


def _validate_binary_flag_series(
    series: pd.Series, column_name: str, source_name: str
) -> pd.Series:
    """Validate an in-memory integer flag Series strictly in {0, 1}."""
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_integer_dtype(series):
        raise ValueError(
            f"{source_name} '{column_name}' must have integer dtype with values in {{0, 1}}, "
            f"got dtype {series.dtype}."
        )
    if series.isna().any() or not series.isin([0, 1]).all():
        raise ValueError(
            f"{source_name} '{column_name}' must contain only integer values in {{0, 1}}."
        )
    return series.astype("int64")


def _coerce_real_float64_1d(raw: Any, name: str) -> np.ndarray:
    """Convert a 1D real numeric sequence/Series to float64, rejecting bool/complex."""
    if isinstance(raw, pd.DataFrame):
        raise ValueError(f"{name} must be 1D, got DataFrame with shape {raw.shape}.")

    if isinstance(raw, pd.Series):
        if pd.api.types.is_bool_dtype(raw) or pd.api.types.is_complex_dtype(raw):
            raise ValueError(f"{name} must be real numeric, got dtype {raw.dtype}.")
        if pd.api.types.is_numeric_dtype(raw):
            return raw.to_numpy(dtype=np.float64, na_value=np.nan)
        arr = raw.to_numpy()
    else:
        arr = np.asarray(raw)

    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.bool_) or np.issubdtype(
        arr.dtype, np.complexfloating
    ):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    if arr.dtype == object:
        for item in arr:
            if isinstance(item, (bool, np.bool_, complex, np.complexfloating)):
                raise ValueError(f"{name} must be real numeric, got {item!r}.")
    try:
        return arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numeric values.") from exc


def load_scores(path: Path | str) -> pd.DataFrame:
    """Load and strictly validate a prediction scores CSV (`timestamp,score`).

    Accepts a header-only 0-row CSV (returning an empty DataFrame with
    `datetime64[ns]` and `float64` dtypes) so empty valid splits can be
    represented cleanly.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not isinstance(df.index, pd.RangeIndex):
        raise ValueError(
            "scores CSV has unexpected extra column(s) absorbed into the index."
        )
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

    ts = _coerce_and_validate_timestamps(df["timestamp"], "scores")
    scores = pd.to_numeric(df["score"], errors="raise").astype("float64")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("scores CSV contains non-finite score values.")

    return pd.DataFrame({"timestamp": ts, "score": scores})


def load_timeline(path: Path | str) -> pd.DataFrame:
    """Load and strictly validate a reference timeline CSV."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not isinstance(df.index, pd.RangeIndex):
        raise ValueError(
            "timeline CSV has unexpected extra column(s) absorbed into the index."
        )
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

    ts = _coerce_and_validate_timestamps(df["timestamp"], "timeline")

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


def _normalize_and_validate_event_ids(
    df: pd.DataFrame, source_name: str
) -> tuple[pd.Series, pd.Series]:
    """Validate binary integer label, normalize event_id (NaN -> ''), and verify consistency."""
    label = _validate_binary_flag_series(df["label"], "label", source_name)
    event_id = df["event_id"].fillna("").astype(str)
    if not ((label == 1) == (event_id != "")).all():
        raise ValueError(
            f"{source_name} violates (label == 1) == (event_id != '') consistency."
        )
    return label, event_id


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

    scores_clean = scores_df.copy()
    scores_clean["timestamp"] = _coerce_and_validate_timestamps(
        scores_clean["timestamp"], "scores_df"
    )
    score_values = _coerce_real_float64_1d(scores_clean["score"], "scores_df['score']")
    if not np.isfinite(score_values).all():
        raise ValueError("scores_df contains non-finite scores.")
    scores_clean["score"] = score_values

    timeline_clean = timeline_df.copy()
    timeline_clean["timestamp"] = _coerce_and_validate_timestamps(
        timeline_clean["timestamp"], "timeline_df"
    )
    if not timeline_clean["split"].isin(VALID_SPLITS).all():
        bad_splits = sorted(set(timeline_clean["split"].astype(str)) - set(VALID_SPLITS))
        raise ValueError(
            f"timeline_df contains unknown split(s) {bad_splits}; expected {VALID_SPLITS}."
        )
    timeline_clean["is_valid"] = _validate_binary_flag_series(
        timeline_clean["is_valid"], "is_valid", "timeline_df"
    )
    timeline_clean["label"], timeline_clean["event_id"] = (
        _normalize_and_validate_event_ids(timeline_clean, "timeline_df")
    )

    split_timeline = timeline_clean.loc[timeline_clean["split"] == split].copy()
    valid_timeline = split_timeline.loc[split_timeline["is_valid"] == 1]

    score_ts = scores_clean["timestamp"].to_numpy(dtype="datetime64[ns]")
    valid_ts = valid_timeline["timestamp"].to_numpy(dtype="datetime64[ns]")
    if not np.array_equal(score_ts, valid_ts):
        raise ValueError(
            f"scores_df timestamps ({len(score_ts)}) do not match valid timeline "
            f"timestamps ({len(valid_ts)}) for split={split!r}."
        )

    aligned = split_timeline.merge(
        scores_clean[["timestamp", "score"]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    return aligned.reset_index(drop=True)


def compute_quantile_threshold(
    calibration_scores: pd.DataFrame | np.ndarray, quantile: float = 0.99
) -> float:
    """Compute a calibration threshold at `quantile` from non-empty finite scores."""
    if isinstance(quantile, bool) or not isinstance(
        quantile, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"quantile must be a real number in (0, 1), got {quantile!r}.")
    q = float(quantile)
    if not (0.0 < q < 1.0):
        raise ValueError(f"quantile must satisfy 0.0 < quantile < 1.0, got {quantile!r}.")

    if isinstance(calibration_scores, pd.DataFrame):
        if "score" not in calibration_scores.columns:
            raise ValueError("calibration_scores DataFrame must contain a 'score' column.")
        raw_scores: Any = calibration_scores["score"]
    else:
        raw_scores = calibration_scores

    values = _coerce_real_float64_1d(raw_scores, "calibration_scores")

    if values.size == 0:
        raise ValueError("calibration_scores must be non-empty.")
    if not np.isfinite(values).all():
        raise ValueError("calibration_scores contains non-finite values.")

    threshold = float(np.quantile(values, q))
    if not np.isfinite(threshold):
        raise ValueError(
            f"computed quantile threshold is non-finite ({threshold!r})."
        )
    return threshold


def _validate_threshold(threshold: float) -> float:
    """Validate that `threshold` is a finite real number (not bool)."""
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"threshold must be a finite real number, got {threshold!r}."
        )
    value = float(threshold)
    if not np.isfinite(value):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")
    return value


def _validate_aligned_df(aligned_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an aligned DataFrame for Layer-2 metric functions."""
    required = ["timestamp", "is_valid", "label", "event_id", "score"]
    missing = [col for col in required if col not in aligned_df.columns]
    if missing:
        raise ValueError(f"aligned_df is missing required columns {missing}.")

    df = aligned_df.copy()
    df["timestamp"] = _coerce_and_validate_timestamps(df["timestamp"], "aligned_df")
    df["is_valid"] = _validate_binary_flag_series(
        df["is_valid"], "is_valid", "aligned_df"
    )
    df["label"], df["event_id"] = _normalize_and_validate_event_ids(df, "aligned_df")

    valid_mask = df["is_valid"] == 1
    score_col = np.full(len(df), np.nan, dtype=np.float64)
    if valid_mask.any():
        valid_scores = _coerce_real_float64_1d(
            df.loc[valid_mask, "score"], "aligned_df['score']"
        )
        if not np.isfinite(valid_scores).all():
            raise ValueError("aligned_df contains non-finite scores on valid rows.")
        score_col[valid_mask.to_numpy()] = valid_scores
    df["score"] = score_col
    return df


def extract_alert_episodes(
    aligned_df: pd.DataFrame, threshold: float
) -> list[dict[str, Any]]:
    """Group consecutive valid alert minutes (`score > threshold`) into episodes."""
    threshold_val = _validate_threshold(threshold)
    df = _validate_aligned_df(aligned_df)

    alert_mask = (df["is_valid"] == 1) & (df["score"] > threshold_val)
    return _extract_alert_episodes(df.loc[alert_mask])


def _extract_alert_episodes(alert_rows: pd.DataFrame) -> list[dict[str, Any]]:
    if alert_rows.empty:
        return []

    timestamps = alert_rows["timestamp"].tolist()
    labels = alert_rows["label"].to_numpy(dtype=np.int64).tolist()
    event_ids = alert_rows["event_id"].tolist()
    one_minute = pd.Timedelta(minutes=1)

    episodes: list[dict[str, Any]] = []
    ep_start = timestamps[0]
    ep_end = timestamps[0]
    ep_duration = 1
    ep_overlaps = labels[0] == 1
    ep_events: set[str] = {event_ids[0]} if event_ids[0] != "" else set()

    def _finalize_episode() -> dict[str, Any]:
        return {
            "start": ep_start.strftime(TIMESTAMP_FORMAT),
            "end": ep_end.strftime(TIMESTAMP_FORMAT),
            "duration_minutes": int(ep_duration),
            "overlaps_incident": bool(ep_overlaps),
            "event_ids": sorted(ep_events),
        }

    for ts, lbl, eid in zip(timestamps[1:], labels[1:], event_ids[1:]):
        if ts - ep_end == one_minute:
            ep_end = ts
            ep_duration += 1
            if lbl == 1:
                ep_overlaps = True
            if eid != "":
                ep_events.add(eid)
        else:
            episodes.append(_finalize_episode())
            ep_start = ts
            ep_end = ts
            ep_duration = 1
            ep_overlaps = lbl == 1
            ep_events = {eid} if eid != "" else set()

    episodes.append(_finalize_episode())
    return episodes


def evaluate_incidents(
    aligned_df: pd.DataFrame, threshold: float
) -> list[dict[str, Any]]:
    """Evaluate detection and delay for each incident (`event_id != ''`) in `aligned_df`."""
    threshold_val = _validate_threshold(threshold)
    df = _validate_aligned_df(aligned_df)

    alert_mask = (df["is_valid"] == 1) & (df["score"] > threshold_val)
    return _evaluate_incidents(df, alert_mask.to_numpy(dtype=bool))


def _evaluate_incidents(
    df: pd.DataFrame, alert_mask: np.ndarray
) -> list[dict[str, Any]]:
    incident_rows = df.assign(alert=alert_mask).loc[df["event_id"] != ""]
    if incident_rows.empty:
        return []

    records: list[tuple[pd.Timestamp, str, dict[str, Any]]] = []
    for raw_event_id, grp in incident_rows.groupby("event_id", sort=False):
        event_id = str(raw_event_id)
        start_ts = grp["timestamp"].min()
        end_ts = grp["timestamp"].max()
        total_minutes = int(len(grp))
        valid_mask = grp["is_valid"] == 1
        valid_minutes = int(valid_mask.sum())

        alert_grp = grp.loc[grp["alert"]]
        if alert_grp.empty:
            detected = False
            first_alert_timestamp: str | None = None
            delay_minutes: float | None = None
        else:
            first_alert_ts = alert_grp["timestamp"].min()
            detected = True
            first_alert_timestamp = first_alert_ts.strftime(TIMESTAMP_FORMAT)
            delay_minutes = float((first_alert_ts - start_ts).total_seconds() / 60.0)

        records.append(
            (
                start_ts,
                event_id,
                {
                    "event_id": event_id,
                    "start": start_ts.strftime(TIMESTAMP_FORMAT),
                    "end": end_ts.strftime(TIMESTAMP_FORMAT),
                    "total_minutes": total_minutes,
                    "valid_minutes": valid_minutes,
                    "detected": detected,
                    "first_alert_timestamp": first_alert_timestamp,
                    "delay_minutes": delay_minutes,
                },
            )
        )

    records.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in records]


def evaluate_split(
    scores_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    split: str,
    threshold: float,
    *,
    alerts: pd.Series | None = None,
) -> dict[str, Any]:
    """Evaluate one split using a threshold or supplied boolean alert decisions.

    ``alerts`` must have one boolean per split timeline row, in timestamp order,
    including False on invalid rows. AP always uses the original scores.
    """
    threshold_val = _validate_threshold(threshold)
    aligned_df = align_split(scores_df, timeline_df, split=split)

    total_minutes = int(len(aligned_df))
    valid_mask = aligned_df["is_valid"].eq(1).to_numpy(dtype=bool)
    valid_df = aligned_df.loc[valid_mask]
    valid_minutes = int(len(valid_df))
    valid_days = float(valid_minutes / 1440.0)

    y_true = valid_df["label"].to_numpy(dtype=np.int64)
    y_score = valid_df["score"].to_numpy(dtype=np.float64)
    if alerts is None:
        alert_mask = valid_mask & aligned_df["score"].gt(threshold_val).to_numpy()
    else:
        if (
            not isinstance(alerts, pd.Series)
            or not pd.api.types.is_bool_dtype(alerts.dtype)
            or alerts.isna().any()
            or not alerts.index.equals(pd.DatetimeIndex(aligned_df["timestamp"]))
        ):
            raise ValueError(
                "alerts must be boolean and indexed by aligned timestamps in order."
            )
        alert_mask = alerts.to_numpy(dtype=bool)
        if (alert_mask & ~valid_mask).any():
            raise ValueError("alerts must be False on invalid timeline rows.")
    y_pred = alert_mask[valid_mask]

    tp = int(np.sum((y_true == 1) & y_pred))
    fp = int(np.sum((y_true == 0) & y_pred))
    fn = int(np.sum((y_true == 1) & (~y_pred)))
    tn = int(np.sum((y_true == 0) & (~y_pred)))

    if valid_minutes > 0 and bool((y_true == 1).any()):
        ap: float | None = float(average_precision_score(y_true, y_score))
    else:
        ap = None

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_denom = 2 * tp + fp + fn
    f1 = float((2 * tp) / f1_denom) if f1_denom > 0 else 0.0

    episodes = _extract_alert_episodes(aligned_df.loc[alert_mask])
    total_episodes = int(len(episodes))
    false_alarm_episodes = int(
        sum(1 for ep in episodes if not ep["overlaps_incident"])
    )
    false_alarm_episodes_per_day: float | None = (
        float(false_alarm_episodes / valid_days) if valid_minutes > 0 else None
    )

    incidents = _evaluate_incidents(aligned_df, alert_mask)
    incidents_total = int(len(incidents))
    incidents_detected = int(sum(1 for inc in incidents if inc["detected"]))

    return {
        "split": str(split),
        "threshold": threshold_val,
        "total_minutes": total_minutes,
        "valid_minutes": valid_minutes,
        "valid_days": valid_days,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_episodes": total_episodes,
        "false_alarm_episodes": false_alarm_episodes,
        "false_alarm_episodes_per_day": false_alarm_episodes_per_day,
        "incidents_total": incidents_total,
        "incidents_detected": incidents_detected,
        "incidents": incidents,
        "episodes": episodes,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `python -m src.evaluate`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluate",
        description="Evaluate MetroPT-3 anomaly scores against a reference timeline.",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="Path to target split scores CSV (columns: timestamp,score).",
    )
    parser.add_argument(
        "--timeline",
        type=Path,
        required=True,
        help="Path to reference timeline CSV.",
    )
    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        required=True,
        help="Target split to evaluate.",
    )

    threshold_group = parser.add_mutually_exclusive_group(required=True)
    threshold_group.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Fixed numeric alert threshold (alerts trigger when score > threshold).",
    )
    threshold_group.add_argument(
        "--calibration-scores",
        type=Path,
        default=None,
        help="Path to calibration split scores CSV used to derive quantile threshold.",
    )

    parser.add_argument(
        "--quantile",
        type=float,
        default=None,
        help="Quantile in (0, 1) when --calibration-scores is used (default: 0.99).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the JSON evaluation report.",
    )
    return parser


def _format_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable evaluation summary for stdout."""
    ap_str = f"{report['ap']:.6f}" if report["ap"] is not None else "N/A"
    fa_rate = report["false_alarm_episodes_per_day"]
    fa_rate_str = f"{fa_rate:.4f}" if fa_rate is not None else "N/A"

    source = report["threshold_source"]
    if source["type"] == "calibration_quantile":
        source_str = f"calibration_quantile(q={source['quantile']})"
    else:
        source_str = "fixed"

    lines = [
        f"Split: {report['split']} | Threshold: {report['threshold']:.6f} ({source_str})",
        (
            f"Minutes: valid={report['valid_minutes']}/{report['total_minutes']} "
            f"({report['valid_days']:.4f} valid days)"
        ),
        (
            f"Counts: TP={report['tp']} FP={report['fp']} "
            f"FN={report['fn']} TN={report['tn']}"
        ),
        (
            f"Metrics: AP={ap_str} Precision={report['precision']:.4f} "
            f"Recall={report['recall']:.4f} F1={report['f1']:.4f}"
        ),
        (
            f"Episodes: total={report['total_episodes']} "
            f"false_alarms={report['false_alarm_episodes']} "
            f"false_alarms_per_day={fa_rate_str}"
        ),
        (
            f"Incidents: detected={report['incidents_detected']}/"
            f"{report['incidents_total']}"
        ),
    ]
    for inc in report["incidents"]:
        delay_str = (
            f"{inc['delay_minutes']:.1f}m"
            if inc["delay_minutes"] is not None
            else "N/A"
        )
        first_alert = inc["first_alert_timestamp"] or "None"
        lines.append(
            f"  - {inc['event_id']}: detected={inc['detected']} "
            f"first_alert={first_alert} delay={delay_str} "
            f"valid_minutes={inc['valid_minutes']}/{inc['total_minutes']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for evaluating MetroPT-3 scores on a timeline split."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.threshold is not None and args.quantile is not None:
        parser.error("--quantile cannot be used with --threshold.")

    scores_df = load_scores(args.scores)
    timeline_df = load_timeline(args.timeline)

    if args.calibration_scores is not None:
        quantile = 0.99 if args.quantile is None else args.quantile
        cal_df = load_scores(args.calibration_scores)
        align_split(cal_df, timeline_df, "calibration")
        threshold = compute_quantile_threshold(cal_df, quantile=quantile)
        threshold_source: dict[str, Any] = {
            "type": "calibration_quantile",
            "quantile": float(quantile),
            "calibration_scores": str(args.calibration_scores),
        }
    else:
        threshold = _validate_threshold(args.threshold)
        threshold_source = {"type": "fixed"}

    report = evaluate_split(
        scores_df, timeline_df, split=args.split, threshold=threshold
    )
    report["threshold_source"] = threshold_source

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    print(_format_summary(report))
    return report


if __name__ == "__main__":
    main()
