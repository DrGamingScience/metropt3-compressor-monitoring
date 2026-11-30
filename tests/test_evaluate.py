"""
tests/test_evaluate.py

Unit tests for Layer 1 of src/evaluate.py:
- Strict CSV loading and schema/timestamp/value validation (load_scores, load_timeline)
- Split alignment with exact 1-to-1 valid timestamp checks (align_split)
- Calibration quantile thresholding (compute_quantile_threshold)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    TIMESTAMP_FORMAT,
    VALID_SPLITS,
    align_split,
    compute_quantile_threshold,
    load_scores,
    load_timeline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_SCORES = REPO_ROOT / "examples" / "scores.csv"
EXAMPLES_TIMELINE = REPO_ROOT / "examples" / "timeline.csv"


def _write_csv(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_load_scores_and_timeline_accept_examples():
    assert TIMESTAMP_FORMAT == "%Y-%m-%dT%H:%M:%S"
    assert VALID_SPLITS == ("train", "calibration", "validation", "test")

    scores_df = load_scores(EXAMPLES_SCORES)
    assert list(scores_df.columns) == ["timestamp", "score"]
    assert len(scores_df) == 8
    assert scores_df["timestamp"].dtype == np.dtype("datetime64[ns]")
    assert scores_df["score"].dtype == np.dtype("float64")
    assert np.isfinite(scores_df["score"]).all()

    timeline_df = load_timeline(EXAMPLES_TIMELINE)
    assert list(timeline_df.columns) == [
        "timestamp",
        "split",
        "is_valid",
        "label",
        "event_id",
    ]
    assert len(timeline_df) == 9
    assert timeline_df["timestamp"].dtype == np.dtype("datetime64[ns]")
    assert pd.api.types.is_integer_dtype(timeline_df["is_valid"])
    assert pd.api.types.is_integer_dtype(timeline_df["label"])

    non_incident = timeline_df.loc[timeline_df["label"] == 0, "event_id"]
    assert (non_incident == "").all()
    incident = timeline_df.loc[timeline_df["label"] == 1, "event_id"]
    assert (incident == "DEMO-1").all()


def test_load_scores_accepts_empty_header_only_csv(tmp_path: Path):
    path = _write_csv(tmp_path, "empty_scores.csv", "timestamp,score\n")
    scores_df = load_scores(path)
    assert list(scores_df.columns) == ["timestamp", "score"]
    assert len(scores_df) == 0
    assert scores_df["timestamp"].dtype == np.dtype("datetime64[ns]")
    assert scores_df["score"].dtype == np.dtype("float64")


@pytest.mark.parametrize(
    "csv_content",
    [
        # Wrong column names / order
        "score,timestamp\n0.5,2020-06-10T10:05:00\n",
        "timestamp,score,extra\n2020-06-10T10:05:00,0.5,1\n",
        # Bad timestamp format (space instead of T)
        "timestamp,score\n2020-06-10 10:05:00,0.5\n",
        # Off-minute timestamp
        "timestamp,score\n2020-06-10T10:05:30,0.5\n",
        # Duplicate timestamps
        (
            "timestamp,score\n"
            "2020-06-10T10:05:00,0.5\n"
            "2020-06-10T10:05:00,0.6\n"
        ),
        # Descending timestamps
        (
            "timestamp,score\n"
            "2020-06-10T10:06:00,0.5\n"
            "2020-06-10T10:05:00,0.6\n"
        ),
        # Non-finite scores: NaN and inf
        "timestamp,score\n2020-06-10T10:05:00,NaN\n",
        "timestamp,score\n2020-06-10T10:05:00,\n",
        "timestamp,score\n2020-06-10T10:05:00,inf\n",
        "timestamp,score\n2020-06-10T10:05:00,-inf\n",
        "timestamp,score\n2020-06-10T10:05:00,not_a_float\n",
    ],
)
def test_load_scores_rejects_bad_schema_order_duplicates_and_non_finite(
    tmp_path: Path, csv_content: str
):
    path = _write_csv(tmp_path, "bad_scores.csv", csv_content)
    with pytest.raises(ValueError):
        load_scores(path)


@pytest.mark.parametrize(
    "csv_content",
    [
        # Wrong column names / order
        "split,timestamp,is_valid,label,event_id\nvalidation,2020-06-10T10:05:00,1,0,\n",
        # Unknown split
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:00,dev,1,0,\n",
        # Invalid is_valid
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:00,validation,2,0,\n",
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:00,validation,1.0,0,\n",
        # Invalid label
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:00,validation,1,-1,\n",
        # label=1 with empty event_id
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:00,validation,1,1,\n",
        # label=0 with non-empty event_id
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:00,validation,1,0,DEMO-1\n",
        # Off-minute timestamp
        "timestamp,split,is_valid,label,event_id\n2020-06-10T10:05:15,validation,1,0,\n",
        # Duplicate timestamp
        (
            "timestamp,split,is_valid,label,event_id\n"
            "2020-06-10T10:05:00,validation,1,0,\n"
            "2020-06-10T10:05:00,validation,1,0,\n"
        ),
    ],
)
def test_load_timeline_rejects_bad_schema_and_flags(
    tmp_path: Path, csv_content: str
):
    path = _write_csv(tmp_path, "bad_timeline.csv", csv_content)
    with pytest.raises(ValueError):
        load_timeline(path)


def test_align_split_matches_valid_timestamps_and_rejects_mismatch():
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)

    aligned = align_split(scores_df, timeline_df, split="validation")
    assert len(aligned) == 9
    assert list(aligned.columns) == [
        "timestamp",
        "split",
        "is_valid",
        "label",
        "event_id",
        "score",
    ]
    invalid_row = aligned.loc[
        aligned["timestamp"] == pd.Timestamp("2020-06-10T10:09:00")
    ].iloc[0]
    assert invalid_row["is_valid"] == 0
    assert np.isnan(invalid_row["score"])
    assert aligned.loc[aligned["is_valid"] == 1, "score"].notna().all()

    # Missing a valid timestamp
    with pytest.raises(ValueError):
        align_split(scores_df.iloc[:-1].copy(), timeline_df, split="validation")

    # Extra timestamp matching an is_valid == 0 row
    extra_invalid = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2020-06-10T10:09:00")],
            "score": [0.5],
        }
    )
    scores_with_invalid = (
        pd.concat([scores_df, extra_invalid], ignore_index=True)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    with pytest.raises(ValueError):
        align_split(scores_with_invalid, timeline_df, split="validation")

    # Extra timestamp from another split
    other_split_timeline = pd.concat(
        [
            timeline_df,
            pd.DataFrame(
                {
                    "timestamp": [pd.Timestamp("2020-06-10T10:14:00")],
                    "split": ["test"],
                    "is_valid": [1],
                    "label": [0],
                    "event_id": [""],
                }
            ),
        ],
        ignore_index=True,
    )
    scores_with_other_split = pd.concat(
        [
            scores_df,
            pd.DataFrame(
                {
                    "timestamp": [pd.Timestamp("2020-06-10T10:14:00")],
                    "score": [0.1],
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError):
        align_split(scores_with_other_split, other_split_timeline, split="validation")

    # Unknown split
    with pytest.raises(ValueError):
        align_split(scores_df, timeline_df, split="unknown_split")


def test_align_split_supports_empty_valid_split(tmp_path: Path):
    scores_path = _write_csv(tmp_path, "empty_scores.csv", "timestamp,score\n")
    timeline_path = _write_csv(
        tmp_path,
        "invalid_only_timeline.csv",
        (
            "timestamp,split,is_valid,label,event_id\n"
            "2020-06-10T10:05:00,validation,0,0,\n"
        ),
    )
    scores_df = load_scores(scores_path)
    timeline_df = load_timeline(timeline_path)

    aligned = align_split(scores_df, timeline_df, split="validation")
    assert len(aligned) == 1
    assert aligned["is_valid"].iloc[0] == 0
    assert np.isnan(aligned["score"].iloc[0])


def test_compute_quantile_threshold_values_and_validation():
    arr = np.linspace(0.0, 1.0, 101)
    expected = float(np.quantile(arr, 0.99))

    assert compute_quantile_threshold(arr, quantile=0.99) == pytest.approx(expected)
    df = pd.DataFrame({"score": arr})
    assert compute_quantile_threshold(df, quantile=0.99) == pytest.approx(expected)

    # Empty inputs
    with pytest.raises(ValueError):
        compute_quantile_threshold(np.array([], dtype=float), quantile=0.99)
    with pytest.raises(ValueError):
        compute_quantile_threshold(pd.DataFrame({"score": pd.Series(dtype=float)}), quantile=0.99)

    # Non-finite scores
    with pytest.raises(ValueError):
        compute_quantile_threshold(np.array([0.1, np.nan, 0.3]), quantile=0.99)
    with pytest.raises(ValueError):
        compute_quantile_threshold(np.array([0.1, np.inf, 0.3]), quantile=0.99)

    # Invalid quantiles
    for bad_q in (0.0, -0.1, 1.0, 1.2, np.nan):
        with pytest.raises(ValueError):
            compute_quantile_threshold(arr, quantile=bad_q)
