"""
tests/test_evaluate.py

Unit tests for src/evaluate.py:
- Layer 1: strict CSV loading, split alignment, calibration quantile thresholding
- Layer 2: pointwise metrics, alert episode extraction, incident detection/delay
- Layer 3: CLI entrypoint and end-to-end report generation
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import evaluate
from src.evaluate import (
    DEFAULT_GRID_PERSISTENCES,
    DEFAULT_GRID_QUANTILES,
    TIMESTAMP_FORMAT,
    VALID_SPLITS,
    align_split,
    compute_alert_mask,
    compute_quantile_threshold,
    evaluate_grid,
    evaluate_incidents,
    evaluate_split,
    extract_alert_episodes,
    load_scores,
    load_timeline,
    parse_persistence,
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


def _build_timeline_and_scores(
    rows: list[tuple[str, str, int, int, str, float | None]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Helper to construct validated timeline_df and scores_df from minute rows."""
    timeline_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r[0] for r in rows], format=TIMESTAMP_FORMAT),
            "split": [r[1] for r in rows],
            "is_valid": pd.Series([r[2] for r in rows], dtype="int64"),
            "label": pd.Series([r[3] for r in rows], dtype="int64"),
            "event_id": [r[4] for r in rows],
        }
    )
    valid_rows = [r for r in rows if r[2] == 1]
    scores_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [r[0] for r in valid_rows], format=TIMESTAMP_FORMAT
            ),
            "score": pd.Series([r[5] for r in valid_rows], dtype="float64"),
        }
    )
    return scores_df, timeline_df


def test_evaluate_examples_matches_spec_exact_numbers():
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)

    result = evaluate_split(scores_df, timeline_df, split="validation", threshold=0.80)

    # Pure Python JSON-serializable primitives
    json.dumps(result, allow_nan=False)

    assert result["split"] == "validation"
    assert result["threshold"] == pytest.approx(0.80)
    assert result["total_minutes"] == 9
    assert result["valid_minutes"] == 8
    assert result["valid_days"] == pytest.approx(8 / 1440.0)
    assert result["tp"] == 3
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 3
    assert result["ap"] == pytest.approx(11 / 12)
    assert result["precision"] == pytest.approx(0.75)
    assert result["recall"] == pytest.approx(0.75)
    assert result["f1"] == pytest.approx(0.75)
    assert result["total_episodes"] == 3
    assert result["false_alarm_episodes"] == 1
    assert result["false_alarm_episodes_per_day"] == pytest.approx(1 / (8 / 1440.0))
    assert result["incidents_total"] == 1
    assert result["incidents_detected"] == 1

    assert len(result["incidents"]) == 1
    inc = result["incidents"][0]
    assert inc["event_id"] == "DEMO-1"
    assert inc["start"] == "2020-06-10T10:07:00"
    assert inc["end"] == "2020-06-10T10:11:00"
    assert inc["total_minutes"] == 5
    assert inc["valid_minutes"] == 4
    assert inc["detected"] is True
    assert inc["first_alert_timestamp"] == "2020-06-10T10:08:00"
    assert inc["delay_minutes"] == pytest.approx(1.0)

    assert result["episodes"] == [
        {
            "start": "2020-06-10T10:06:00",
            "end": "2020-06-10T10:06:00",
            "duration_minutes": 1,
            "overlaps_incident": False,
            "event_ids": [],
        },
        {
            "start": "2020-06-10T10:08:00",
            "end": "2020-06-10T10:08:00",
            "duration_minutes": 1,
            "overlaps_incident": True,
            "event_ids": ["DEMO-1"],
        },
        {
            "start": "2020-06-10T10:10:00",
            "end": "2020-06-10T10:11:00",
            "duration_minutes": 2,
            "overlaps_incident": True,
            "event_ids": ["DEMO-1"],
        },
    ]


def test_boundary_equality_does_not_trigger_alert():
    scores_df, timeline_df = _build_timeline_and_scores(
        [
            ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.80),
            ("2020-06-10T10:01:00", "validation", 1, 1, "INC-EQ", 0.80),
        ]
    )
    result = evaluate_split(scores_df, timeline_df, split="validation", threshold=0.80)
    assert result["tp"] == 0
    assert result["fp"] == 0
    assert result["fn"] == 1
    assert result["tn"] == 1
    assert result["total_episodes"] == 0
    assert result["incidents_detected"] == 0
    assert result["incidents"][0]["detected"] is False


def test_missed_incident_and_invalid_start_delay():
    scores_df, timeline_df = _build_timeline_and_scores(
        [
            # INC-MISSED: valid minutes exist, none > threshold
            ("2020-06-10T10:00:00", "validation", 1, 1, "INC-MISSED", 0.50),
            ("2020-06-10T10:01:00", "validation", 1, 1, "INC-MISSED", 0.79),
            ("2020-06-10T10:02:00", "validation", 1, 0, "", 0.10),
            # INC-INVALID-START: first minute 10:07 is invalid, alert at 10:09 -> delay 2.0
            ("2020-06-10T10:07:00", "validation", 0, 1, "INC-INVALID-START", None),
            ("2020-06-10T10:08:00", "validation", 1, 1, "INC-INVALID-START", 0.40),
            ("2020-06-10T10:09:00", "validation", 1, 1, "INC-INVALID-START", 0.95),
            ("2020-06-10T10:10:00", "validation", 1, 0, "", 0.10),
            # INC-NO-VALID: all minutes have is_valid=0
            ("2020-06-10T10:12:00", "validation", 0, 1, "INC-NO-VALID", None),
            ("2020-06-10T10:13:00", "validation", 0, 1, "INC-NO-VALID", None),
        ]
    )

    result = evaluate_split(scores_df, timeline_df, split="validation", threshold=0.80)
    assert result["incidents_total"] == 3
    assert result["incidents_detected"] == 1

    inc_missed, inc_delayed, inc_no_valid = result["incidents"]
    assert inc_missed["event_id"] == "INC-MISSED"
    assert inc_missed["detected"] is False
    assert inc_missed["first_alert_timestamp"] is None
    assert inc_missed["delay_minutes"] is None
    assert inc_missed["valid_minutes"] == 2

    assert inc_delayed["event_id"] == "INC-INVALID-START"
    assert inc_delayed["start"] == "2020-06-10T10:07:00"
    assert inc_delayed["end"] == "2020-06-10T10:09:00"
    assert inc_delayed["total_minutes"] == 3
    assert inc_delayed["valid_minutes"] == 2
    assert inc_delayed["detected"] is True
    assert inc_delayed["first_alert_timestamp"] == "2020-06-10T10:09:00"
    assert inc_delayed["delay_minutes"] == pytest.approx(2.0)

    assert inc_no_valid["event_id"] == "INC-NO-VALID"
    assert inc_no_valid["total_minutes"] == 2
    assert inc_no_valid["valid_minutes"] == 0
    assert inc_no_valid["detected"] is False
    assert inc_no_valid["first_alert_timestamp"] is None
    assert inc_no_valid["delay_minutes"] is None


def test_episode_splits_on_missing_minute_gap_and_partial_overlap_not_false_alarm():
    scores_df, timeline_df = _build_timeline_and_scores(
        [
            # Two valid alert rows separated by a missing minute (10:01 absent from timeline)
            ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.90),
            ("2020-06-10T10:02:00", "validation", 1, 0, "", 0.90),
            ("2020-06-10T10:04:00", "validation", 1, 0, "", 0.10),
            # Single episode spanning label=0 (10:05) -> label=1 (10:06)
            ("2020-06-10T10:05:00", "validation", 1, 0, "", 0.95),
            ("2020-06-10T10:06:00", "validation", 1, 1, "INC-1", 0.95),
        ]
    )

    result = evaluate_split(scores_df, timeline_df, split="validation", threshold=0.80)
    assert result["total_episodes"] == 3
    assert result["false_alarm_episodes"] == 2

    ep1, ep2, ep3 = result["episodes"]
    assert ep1 == {
        "start": "2020-06-10T10:00:00",
        "end": "2020-06-10T10:00:00",
        "duration_minutes": 1,
        "overlaps_incident": False,
        "event_ids": [],
    }
    assert ep2 == {
        "start": "2020-06-10T10:02:00",
        "end": "2020-06-10T10:02:00",
        "duration_minutes": 1,
        "overlaps_incident": False,
        "event_ids": [],
    }
    assert ep3 == {
        "start": "2020-06-10T10:05:00",
        "end": "2020-06-10T10:06:00",
        "duration_minutes": 2,
        "overlaps_incident": True,
        "event_ids": ["INC-1"],
    }


def test_single_class_and_empty_valid_split():
    # All label=0 (e.g. calibration)
    scores_cal, timeline_cal = _build_timeline_and_scores(
        [
            ("2020-06-01T00:00:00", "calibration", 1, 0, "", 0.20),
            ("2020-06-01T00:01:00", "calibration", 1, 0, "", 0.90),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cal_result = evaluate_split(
            scores_cal, timeline_cal, split="calibration", threshold=0.80
        )
    assert caught == []
    json.dumps(cal_result, allow_nan=False)
    assert cal_result["ap"] is None
    assert cal_result["precision"] == pytest.approx(0.0)
    assert cal_result["recall"] == pytest.approx(0.0)
    assert cal_result["f1"] == pytest.approx(0.0)
    assert cal_result["false_alarm_episodes"] == 1

    # 0 valid minutes in target split with 0-row scores_df
    scores_empty, timeline_empty = _build_timeline_and_scores(
        [
            ("2020-06-10T10:00:00", "validation", 0, 0, "", None),
        ]
    )
    with warnings.catch_warnings(record=True) as caught_empty:
        warnings.simplefilter("always")
        empty_result = evaluate_split(
            scores_empty, timeline_empty, split="validation", threshold=0.80
        )
    assert caught_empty == []
    json.dumps(empty_result, allow_nan=False)
    assert empty_result["total_minutes"] == 1
    assert empty_result["valid_minutes"] == 0
    assert empty_result["valid_days"] == pytest.approx(0.0)
    assert empty_result["ap"] is None
    assert empty_result["precision"] == pytest.approx(0.0)
    assert empty_result["recall"] == pytest.approx(0.0)
    assert empty_result["f1"] == pytest.approx(0.0)
    assert empty_result["false_alarm_episodes_per_day"] is None
    assert empty_result["total_episodes"] == 0
    assert empty_result["false_alarm_episodes"] == 0


@pytest.mark.parametrize("bad_threshold", [np.nan, np.inf, -np.inf, True, "0.8"])
def test_evaluate_rejects_invalid_threshold(bad_threshold):
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)
    aligned_df = align_split(scores_df, timeline_df, split="validation")

    with pytest.raises(ValueError):
        extract_alert_episodes(aligned_df, bad_threshold)
    with pytest.raises(ValueError):
        evaluate_incidents(aligned_df, bad_threshold)
    with pytest.raises(ValueError):
        evaluate_split(scores_df, timeline_df, split="validation", threshold=bad_threshold)


def test_cli_fixed_threshold_writes_json_report(tmp_path: Path):
    out_json = tmp_path / "nested" / "report.json"
    report = evaluate.main(
        [
            "--scores",
            str(EXAMPLES_SCORES),
            "--timeline",
            str(EXAMPLES_TIMELINE),
            "--split",
            "validation",
            "--threshold",
            "0.80",
            "--out",
            str(out_json),
        ]
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == report
    assert loaded["split"] == "validation"
    assert loaded["threshold"] == pytest.approx(0.80)
    assert loaded["threshold_source"] == {"type": "fixed"}
    assert loaded["tp"] == 3
    assert loaded["ap"] == pytest.approx(11 / 12)
    assert loaded["false_alarm_episodes"] == 1
    assert len(loaded["incidents"]) == 1
    assert loaded["incidents"][0]["delay_minutes"] == pytest.approx(1.0)


def test_cli_calibration_quantile_mode(tmp_path: Path):
    cal_scores_values = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    cal_csv = _write_csv(
        tmp_path,
        "cal_scores.csv",
        "timestamp,score\n"
        + "\n".join(
            f"2020-06-01T00:0{i}:00,{val}"
            for i, val in enumerate(cal_scores_values)
        )
        + "\n",
    )
    val_csv = _write_csv(
        tmp_path,
        "val_scores.csv",
        (
            "timestamp,score\n"
            "2020-06-05T00:00:00,0.20\n"
            "2020-06-05T00:01:00,0.90\n"
            "2020-06-05T00:02:00,0.95\n"
        ),
    )
    timeline_csv = _write_csv(
        tmp_path,
        "timeline.csv",
        (
            "timestamp,split,is_valid,label,event_id\n"
            + "\n".join(
                f"2020-06-01T00:0{i}:00,calibration,1,0,"
                for i in range(len(cal_scores_values))
            )
            + "\n"
            "2020-06-05T00:00:00,validation,1,0,\n"
            "2020-06-05T00:01:00,validation,1,1,E-VAL\n"
            "2020-06-05T00:02:00,validation,1,1,E-VAL\n"
        ),
    )
    out_json = tmp_path / "cal_report.json"

    report = evaluate.main(
        [
            "--scores",
            str(val_csv),
            "--timeline",
            str(timeline_csv),
            "--split",
            "validation",
            "--calibration-scores",
            str(cal_csv),
            "--quantile",
            "0.95",
            "--out",
            str(out_json),
        ]
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == report
    expected_threshold = float(np.quantile(cal_scores_values, 0.95))
    assert loaded["threshold"] == pytest.approx(expected_threshold)
    assert loaded["threshold_source"] == {
        "type": "calibration_quantile",
        "quantile": 0.95,
        "calibration_scores": str(cal_csv),
    }
    assert loaded["tp"] == 2
    assert loaded["incidents_detected"] == 1


@pytest.mark.parametrize(
    "bad_argv",
    [
        [
            "--scores",
            str(EXAMPLES_SCORES),
            "--timeline",
            str(EXAMPLES_TIMELINE),
            "--split",
            "validation",
        ],
        [
            "--scores",
            str(EXAMPLES_SCORES),
            "--timeline",
            str(EXAMPLES_TIMELINE),
            "--split",
            "validation",
            "--threshold",
            "0.80",
            "--calibration-scores",
            str(EXAMPLES_SCORES),
        ],
        [
            "--scores",
            str(EXAMPLES_SCORES),
            "--timeline",
            str(EXAMPLES_TIMELINE),
            "--split",
            "validation",
            "--threshold",
            "0.80",
            "--quantile",
            "0.95",
        ],
    ],
)
def test_cli_rejects_conflicting_or_missing_threshold_args(bad_argv: list[str]):
    with pytest.raises(SystemExit):
        evaluate.main(bad_argv)


def test_cli_calibration_default_quantile(tmp_path: Path):
    cal_scores_values = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    cal_csv = _write_csv(
        tmp_path,
        "cal_scores.csv",
        "timestamp,score\n"
        + "\n".join(
            f"2020-06-01T00:0{i}:00,{val}"
            for i, val in enumerate(cal_scores_values)
        )
        + "\n",
    )
    val_csv = _write_csv(
        tmp_path,
        "val_scores.csv",
        (
            "timestamp,score\n"
            "2020-06-05T00:00:00,0.20\n"
            "2020-06-05T00:01:00,0.90\n"
        ),
    )
    timeline_csv = _write_csv(
        tmp_path,
        "timeline.csv",
        (
            "timestamp,split,is_valid,label,event_id\n"
            + "\n".join(
                f"2020-06-01T00:0{i}:00,calibration,1,0,"
                for i in range(len(cal_scores_values))
            )
            + "\n"
            "2020-06-05T00:00:00,validation,1,0,\n"
            "2020-06-05T00:01:00,validation,1,1,E-VAL\n"
        ),
    )

    report = evaluate.main(
        [
            "--scores",
            str(val_csv),
            "--timeline",
            str(timeline_csv),
            "--split",
            "validation",
            "--calibration-scores",
            str(cal_csv),
        ]
    )

    expected_threshold = float(np.quantile(cal_scores_values, 0.99))
    assert report["threshold"] == pytest.approx(expected_threshold)
    assert report["threshold_source"] == {
        "type": "calibration_quantile",
        "quantile": 0.99,
        "calibration_scores": str(cal_csv),
    }


def test_cli_subprocess_entrypoint():
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "--scores",
            "examples/scores.csv",
            "--timeline",
            "examples/timeline.csv",
            "--split",
            "validation",
            "--threshold",
            "0.80",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = proc.stdout
    assert "validation" in stdout
    assert "0.8000" in stdout or "0.8" in stdout
    assert "TP=3" in stdout
    assert "FP=1" in stdout
    assert "FN=1" in stdout
    assert "TN=3" in stdout
    assert "AP=" in stdout
    assert "Incidents" in stdout or "incidents" in stdout.lower()


def test_cli_rejects_misaligned_calibration_scores():
    with pytest.raises(ValueError):
        evaluate.main(
            [
                "--scores",
                str(EXAMPLES_SCORES),
                "--timeline",
                str(EXAMPLES_TIMELINE),
                "--split",
                "validation",
                "--calibration-scores",
                str(EXAMPLES_SCORES),
            ]
        )


def test_compute_quantile_threshold_rejects_complex_bool_2d_missing_col_and_overflow():
    arr = np.linspace(0.0, 1.0, 11)
    for bad_q in (True, False, np.complex128(0.5 + 0j), 0.5 + 0j):
        with pytest.raises(ValueError):
            compute_quantile_threshold(arr, quantile=bad_q)

    with pytest.raises(ValueError):
        compute_quantile_threshold(np.ones((2, 2)), quantile=0.5)

    with pytest.raises(ValueError):
        compute_quantile_threshold(pd.DataFrame({"value": [0.1, 0.2]}), quantile=0.5)

    # Duplicate 'score' columns in DataFrame must be rejected
    dup_score_df = pd.DataFrame([[0.1, 0.2], [0.3, 0.4]], columns=["score", "score"])
    with pytest.raises(ValueError, match="1D"):
        compute_quantile_threshold(dup_score_df, quantile=0.5)

    # Complex and boolean calibration score inputs must be rejected
    for bad_scores in (
        np.array([1 + 2j, 3 + 4j]),
        np.array([True, False, True]),
        pd.DataFrame({"score": [True, False]}),
        pd.DataFrame({"score": [1 + 0j, 2 + 1j]}),
    ):
        with pytest.raises(ValueError, match="real numeric"):
            compute_quantile_threshold(bad_scores, quantile=0.5)

    # Extreme float64 range where linear interpolation overflows to inf/-inf
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="non-finite"):
            compute_quantile_threshold(np.array([-1e308, 1e308]), quantile=0.5)


def test_align_split_accepts_string_timestamps_and_rejects_unsorted_or_off_grid():
    scores_df = load_scores(EXAMPLES_SCORES)
    string_timeline = pd.read_csv(EXAMPLES_TIMELINE, dtype=str, keep_default_na=False)
    string_timeline["is_valid"] = string_timeline["is_valid"].astype(int)
    string_timeline["label"] = string_timeline["label"].astype(int)

    aligned = align_split(scores_df, string_timeline, split="validation")
    assert len(aligned) == 9
    assert aligned["timestamp"].dtype == np.dtype("datetime64[ns]")

    # Unsorted in-memory DataFrame must be rejected
    with pytest.raises(ValueError, match="monotonically increasing"):
        align_split(
            scores_df.iloc[::-1].reset_index(drop=True),
            load_timeline(EXAMPLES_TIMELINE),
            split="validation",
        )

    # Off-minute timestamp in-memory DataFrame must be rejected
    bad_ts_scores = scores_df.copy()
    bad_ts_scores.loc[0, "timestamp"] = pd.Timestamp("2020-06-10T10:05:30")
    with pytest.raises(ValueError, match="1-minute grid"):
        align_split(bad_ts_scores, load_timeline(EXAMPLES_TIMELINE), split="validation")


def test_align_split_and_evaluate_reject_duplicate_timestamp_across_splits():
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)

    # Duplicate one validation row into calibration split (same timestamp across two splits)
    dup_row = timeline_df.iloc[[0]].copy()
    dup_row["split"] = "calibration"
    leaky_timeline = pd.concat([dup_row, timeline_df], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate timestamps"):
        align_split(scores_df, leaky_timeline, split="validation")
    with pytest.raises(ValueError, match="duplicate timestamps"):
        evaluate_split(scores_df, leaky_timeline, split="validation", threshold=0.80)

    # Also reject unknown split or out-of-order rows outside the target split
    bad_other_split = pd.concat(
        [
            timeline_df,
            pd.DataFrame(
                {
                    "timestamp": [pd.Timestamp("2020-06-10T10:14:00")],
                    "split": ["invalid_split"],
                    "is_valid": [1],
                    "label": [0],
                    "event_id": [""],
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="unknown split"):
        align_split(scores_df, bad_other_split, split="validation")


def test_episodes_and_incidents_handle_nan_event_id_and_reject_inconsistent_labels():
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)
    aligned = align_split(scores_df, timeline_df, split="validation")

    # NaN in event_id for label==0 rows should be normalized cleanly to ""
    with_nan = aligned.copy()
    with_nan.loc[with_nan["label"] == 0, "event_id"] = np.nan
    episodes = extract_alert_episodes(with_nan, threshold=0.80)
    incidents = evaluate_incidents(with_nan, threshold=0.80)
    assert len(episodes) == 3
    assert episodes[0]["event_ids"] == []
    assert len(incidents) == 1
    assert incidents[0]["event_id"] == "DEMO-1"

    # Inconsistent label=1 with empty/NaN event_id must raise ValueError in both
    bad_aligned = aligned.copy()
    bad_aligned.loc[bad_aligned["label"] == 1, "event_id"] = ""
    with pytest.raises(ValueError, match="consistency"):
        extract_alert_episodes(bad_aligned, threshold=0.80)
    with pytest.raises(ValueError, match="consistency"):
        evaluate_incidents(bad_aligned, threshold=0.80)


def test_evaluate_split_all_positive_labels():
    scores_df, timeline_df = _build_timeline_and_scores(
        [
            ("2020-06-10T10:00:00", "validation", 1, 1, "INC-ALL", 0.50),
            ("2020-06-10T10:01:00", "validation", 1, 1, "INC-ALL", 0.90),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = evaluate_split(
            scores_df, timeline_df, split="validation", threshold=0.80
        )
    assert caught == []
    assert result["tp"] == 1
    assert result["fp"] == 0
    assert result["fn"] == 1
    assert result["tn"] == 0
    assert result["ap"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["false_alarm_episodes"] == 0
    assert result["incidents_detected"] == 1
    assert result["incidents"][0]["delay_minutes"] == pytest.approx(1.0)


def test_align_split_rejects_bool_complex_scores_non_int_flags_and_tz_aware():
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)

    # Complex and boolean scores
    for bad_score_vals in (
        scores_df["score"].to_numpy() + 1j,
        np.array([True, False] * 4),
    ):
        bad_scores = scores_df.copy()
        bad_scores["score"] = bad_score_vals
        with pytest.raises(ValueError, match="real numeric"):
            align_split(bad_scores, timeline_df, split="validation")

    # Boolean and float flags on is_valid / label
    for col in ("is_valid", "label"):
        for bad_dtype in (bool, float):
            bad_tl = timeline_df.copy()
            bad_tl[col] = bad_tl[col].astype(bad_dtype)
            with pytest.raises(ValueError, match="integer dtype"):
                align_split(scores_df, bad_tl, split="validation")

    # Timezone-aware timestamps must raise ValueError (not TypeError)
    tz_scores = scores_df.copy()
    tz_scores["timestamp"] = tz_scores["timestamp"].dt.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        align_split(tz_scores, timeline_df, split="validation")

    tz_timeline = timeline_df.copy()
    tz_timeline["timestamp"] = tz_timeline["timestamp"].dt.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone-naive"):
        align_split(scores_df, tz_timeline, split="validation")


def test_layer2_direct_calls_validate_timestamps_flags_and_valid_scores():
    scores_df = load_scores(EXAMPLES_SCORES)
    timeline_df = load_timeline(EXAMPLES_TIMELINE)
    aligned = align_split(scores_df, timeline_df, split="validation")

    # Duplicate timestamp must be rejected
    dup_aligned = pd.concat([aligned.iloc[[1]], aligned], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate timestamps"):
        extract_alert_episodes(dup_aligned, threshold=0.80)
    with pytest.raises(ValueError, match="duplicate timestamps"):
        evaluate_incidents(dup_aligned, threshold=0.80)

    # NaN score on a valid row must be rejected
    nan_valid = aligned.copy()
    nan_valid.loc[0, "score"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_alert_episodes(nan_valid, threshold=0.80)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_incidents(nan_valid, threshold=0.80)

    # Invalid is_valid value (2) must be rejected
    bad_valid_flag = aligned.copy()
    bad_valid_flag.loc[0, "is_valid"] = 2
    with pytest.raises(ValueError, match="is_valid"):
        extract_alert_episodes(bad_valid_flag, threshold=0.80)
    with pytest.raises(ValueError, match="is_valid"):
        evaluate_incidents(bad_valid_flag, threshold=0.80)

    # String ISO timestamps are coerced cleanly in direct calls
    str_aligned = aligned.copy()
    str_aligned["timestamp"] = str_aligned["timestamp"].dt.strftime(TIMESTAMP_FORMAT)
    assert len(extract_alert_episodes(str_aligned, threshold=0.80)) == 3
    assert len(evaluate_incidents(str_aligned, threshold=0.80)) == 1


def test_loaders_reject_leading_extra_column_absorbed_into_index(tmp_path: Path):
    bad_scores = _write_csv(
        tmp_path,
        "indexed_scores.csv",
        "timestamp,score\n0,2020-06-10T10:05:00,0.20\n",
    )
    with pytest.raises(ValueError, match="index"):
        load_scores(bad_scores)

    bad_timeline = _write_csv(
        tmp_path,
        "indexed_timeline.csv",
        "timestamp,split,is_valid,label,event_id\n0,2020-06-10T10:05:00,validation,1,0,\n",
    )
    with pytest.raises(ValueError, match="index"):
        load_timeline(bad_timeline)


# ---------------------------------------------------------------------------
# Issue #23: m/k persistence alerting & fixed false-alarm budget grid search
# ---------------------------------------------------------------------------


def test_parse_persistence_valid_and_invalid():
    assert parse_persistence("1/1") == (1, 1)
    assert parse_persistence("3/5") == (3, 5)
    assert parse_persistence("5/10") == (5, 10)
    assert parse_persistence((3, 5)) == (3, 5)

    invalid_values = [
        "0/5",
        "6/5",
        "-1/5",
        "3/0",
        "3/5/1",
        " 3/5",
        "3/5 ",
        "3/5\n",
        "a/b",
        "",
        (0, 5),
        (6, 5),
        (True, 5),
        (3, True),
        (3.0, 5),
        (3,),
        None,
        3,
    ]
    for bad in invalid_values:
        with pytest.raises(ValueError):
            parse_persistence(bad)  # type: ignore[arg-type]


def test_persistence_rule_exact_behavior_and_strict_threshold():
    # Scores relative to threshold=0.50:
    # 00: 0.9 (T), 01: 0.5 (F, strict >), 02: 0.8 (T), 03: 0.7 (T),
    # 04: 0.2 (F), 05: 0.9 (T), 06: 0.1 (F), 07: 0.1 (F), 08: 0.1 (F), 09: 0.9 (T)
    rows = [
        ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:01:00", "validation", 1, 0, "", 0.50),
        ("2020-06-10T10:02:00", "validation", 1, 0, "", 0.80),
        ("2020-06-10T10:03:00", "validation", 1, 0, "", 0.70),
        ("2020-06-10T10:04:00", "validation", 1, 0, "", 0.20),
        ("2020-06-10T10:05:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:06:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:07:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:08:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:09:00", "validation", 1, 0, "", 0.90),
    ]
    scores_df, timeline_df = _build_timeline_and_scores(rows)
    aligned = align_split(scores_df, timeline_df, split="validation")

    mask_1_1 = compute_alert_mask(aligned, threshold=0.50, persistence="1/1")
    assert mask_1_1.tolist() == [
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        False,
        False,
        True,
    ]

    # Under 3/5:
    # 00: [T] -> 1/1 -> F
    # 01: [T, F] -> current F -> F
    # 02: [T, F, T] -> 2/3 -> F
    # 03: [T, F, T, T] -> 3/4 and current T -> T
    # 04: [T, F, T, T, F] -> current F -> F (must not fire when current minute <= thresh)
    # 05: [F, T, T, F, T] -> 3/5 and current T -> T
    # 06..08: current F -> F
    # 09: [T, F, F, F, T] -> 2/5 -> F
    mask_3_5 = compute_alert_mask(aligned, threshold=0.50, persistence="3/5")
    assert mask_3_5.tolist() == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
        False,
        False,
        False,
    ]


def test_persistence_resets_across_invalid_rows_and_timestamp_gaps():
    # Case A: gap via is_valid == 0 at 10:02 resets history.
    rows_invalid_gap = [
        ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:01:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:02:00", "validation", 0, 0, "", None),
        ("2020-06-10T10:03:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:04:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:05:00", "validation", 1, 0, "", 0.90),
    ]
    scores_a, tl_a = _build_timeline_and_scores(rows_invalid_gap)
    aligned_a = align_split(scores_a, tl_a, split="validation")
    mask_a = compute_alert_mask(aligned_a, threshold=0.50, persistence="3/5")
    # 10:03 and 10:04 must NOT fire (count is 1 and 2 after reset); 10:05 fires (count=3).
    assert mask_a.tolist() == [False, False, False, False, False, True]

    # Case B: gap via missing timestamp (10:02 omitted -> dt = 2 min > 1 min) resets history.
    rows_missing_ts = [
        ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:01:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:03:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:04:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:05:00", "validation", 1, 0, "", 0.90),
    ]
    scores_b, tl_b = _build_timeline_and_scores(rows_missing_ts)
    aligned_b = align_split(scores_b, tl_b, split="validation")
    mask_b = compute_alert_mask(aligned_b, threshold=0.50, persistence="3/5")
    assert mask_b.tolist() == [False, False, False, False, True]


def test_persistence_has_no_lookahead():
    rng = np.random.default_rng(42)
    base_scores = rng.uniform(0.0, 1.0, size=25)
    rows = [
        (
            f"2020-06-10T10:{minute:02d}:00",
            "validation",
            0 if minute in (7, 16) else 1,
            0,
            "",
            None if minute in (7, 16) else float(base_scores[minute]),
        )
        for minute in range(25)
    ]
    scores_df, timeline_df = _build_timeline_and_scores(rows)
    aligned = align_split(scores_df, timeline_df, split="validation")

    for rule in ("1/1", "3/5", "5/10"):
        baseline = compute_alert_mask(aligned, threshold=0.50, persistence=rule)
        for cutoff in range(len(aligned)):
            for future_val in (1e6, -1e6):
                mutated = aligned.copy()
                future_valid = (mutated.index > cutoff) & (mutated["is_valid"] == 1)
                mutated.loc[future_valid, "score"] = future_val
                mutated_mask = compute_alert_mask(
                    mutated, threshold=0.50, persistence=rule
                )
                assert np.array_equal(
                    mutated_mask[: cutoff + 1], baseline[: cutoff + 1]
                ), f"Lookahead detected at cutoff={cutoff} for rule={rule}"


def test_ap_remains_invariant_under_persistence_while_alerts_change():
    # Two isolated normal spikes (suppressed by 3/5) + quiet gap before sustained incident.
    rows = [
        ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.95),  # isolated FP spike
        ("2020-06-10T10:01:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:02:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:03:00", "validation", 1, 0, "", 0.92),  # isolated FP spike
        ("2020-06-10T10:04:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:05:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:06:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:07:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:08:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:09:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:10:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:11:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:12:00", "validation", 1, 0, "", 0.10),
        ("2020-06-10T10:13:00", "validation", 1, 1, "E01", 0.85),
        ("2020-06-10T10:14:00", "validation", 1, 1, "E01", 0.88),
        ("2020-06-10T10:15:00", "validation", 1, 1, "E01", 0.91),
        ("2020-06-10T10:16:00", "validation", 1, 1, "E01", 0.94),
        ("2020-06-10T10:17:00", "validation", 1, 1, "E01", 0.96),
    ]
    scores_df, timeline_df = _build_timeline_and_scores(rows)

    rep_1_1 = evaluate_split(
        scores_df, timeline_df, split="validation", threshold=0.80, persistence="1/1"
    )
    rep_3_5 = evaluate_split(
        scores_df, timeline_df, split="validation", threshold=0.80, persistence="3/5"
    )
    rep_5_10 = evaluate_split(
        scores_df, timeline_df, split="validation", threshold=0.80, persistence="5/10"
    )

    # Continuous-score AP MUST be identical regardless of persistence rule.
    assert rep_1_1["ap"] == pytest.approx(rep_3_5["ap"], abs=1e-12)
    assert rep_1_1["ap"] == pytest.approx(rep_5_10["ap"], abs=1e-12)

    # Persistence suppresses isolated false alarms and shifts incident delay.
    assert rep_1_1["false_alarm_episodes"] == 2
    assert rep_3_5["false_alarm_episodes"] == 0
    assert rep_5_10["false_alarm_episodes"] == 0

    assert rep_1_1["incidents"][0]["delay_minutes"] == pytest.approx(0.0)
    assert rep_3_5["incidents"][0]["delay_minutes"] == pytest.approx(2.0)
    assert rep_5_10["incidents"][0]["delay_minutes"] == pytest.approx(4.0)

    assert rep_3_5["persistence"] == "3/5"
    assert rep_3_5["tp"] == 3
    assert rep_3_5["fp"] == 0
    assert rep_3_5["fn"] == 2
    assert rep_3_5["tn"] == 13


def test_persistence_incident_boundary_carryover_vs_gap_reset():
    # Pre-incident exceedances at 10:00, 10:01 carry over into E01 at 10:02 -> delay = 0.0m
    rows_contiguous = [
        ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:01:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:02:00", "validation", 1, 1, "E01", 0.90),
        ("2020-06-10T10:03:00", "validation", 1, 1, "E01", 0.90),
        ("2020-06-10T10:04:00", "validation", 1, 1, "E01", 0.90),
    ]
    s1, t1 = _build_timeline_and_scores(rows_contiguous)
    r1 = evaluate_split(s1, t1, split="validation", threshold=0.80, persistence="3/5")
    assert r1["incidents"][0]["delay_minutes"] == pytest.approx(0.0)

    # Insert invalid minute right before E01 -> history resets -> delay = 2.0m
    rows_with_gap = [
        ("2020-06-10T10:00:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:01:00", "validation", 1, 0, "", 0.90),
        ("2020-06-10T10:02:00", "validation", 0, 0, "", None),
        ("2020-06-10T10:03:00", "validation", 1, 1, "E01", 0.90),
        ("2020-06-10T10:04:00", "validation", 1, 1, "E01", 0.90),
        ("2020-06-10T10:05:00", "validation", 1, 1, "E01", 0.90),
    ]
    s2, t2 = _build_timeline_and_scores(rows_with_gap)
    r2 = evaluate_split(s2, t2, split="validation", threshold=0.80, persistence="3/5")
    assert r2["incidents"][0]["delay_minutes"] == pytest.approx(2.0)


def _build_two_incident_grid_fixture():
    """Build a synthetic 2-day validation split with 2 incidents (E01, E02) and calibration split."""
    cal_ts = pd.date_range("2020-04-01T00:00:00", periods=100, freq="min")
    # Uniformly spaced calibration scores in [0.01, 1.00]:
    # q=0.90 -> ~0.901, q=0.95 -> ~0.9505, q=0.975 -> ~0.97525, q=0.99 -> ~0.9901
    cal_scores = np.linspace(0.01, 1.00, 100)

    val_minutes = 2880  # exactly 2.0 valid days
    val_ts = pd.date_range("2020-04-15T00:00:00", periods=val_minutes, freq="min")
    val_scores = np.full(val_minutes, 0.20, dtype=np.float64)
    val_labels = np.zeros(val_minutes, dtype=np.int64)
    val_events = np.full(val_minutes, "", dtype=object)

    # Inject 16 isolated 1-minute spikes at 0.96 (exceeds q=0.90 and q=0.95):
    # Under 1/1 -> 16/2 = 8.0 FA/day (> 5.0 budget!).
    # Under 3/5 -> 0 FA/day (all suppressed!).
    for idx in range(100, 1700, 100):
        val_scores[idx] = 0.96

    # Incident E01 (10 minutes): strong sustained anomaly (0.985 > q=0.975, < q=0.99)
    val_labels[1800:1810] = 1
    val_events[1800:1810] = "E01"
    val_scores[1800:1810] = 0.985

    # Incident E02 (6 minutes): moderate sustained anomaly (0.96 > q=0.95, < q=0.975)
    # Only detected by q <= 0.95; missed by q=0.975 and q=0.99.
    val_labels[2400:2406] = 1
    val_events[2400:2406] = "E02"
    val_scores[2400:2406] = 0.96

    timeline_df = pd.DataFrame(
        {
            "timestamp": list(cal_ts) + list(val_ts),
            "split": ["calibration"] * len(cal_ts) + ["validation"] * val_minutes,
            "is_valid": [1] * (len(cal_ts) + val_minutes),
            "label": [0] * len(cal_ts) + val_labels.tolist(),
            "event_id": [""] * len(cal_ts) + val_events.tolist(),
        }
    )
    cal_scores_df = pd.DataFrame({"timestamp": cal_ts, "score": cal_scores})
    val_scores_df = pd.DataFrame({"timestamp": val_ts, "score": val_scores})
    return val_scores_df, cal_scores_df, timeline_df


def test_evaluate_grid_selects_best_config_under_false_alarm_budget():
    val_scores_df, cal_scores_df, timeline_df = _build_two_incident_grid_fixture()

    grid_df = evaluate_grid(
        scores_df=val_scores_df,
        calibration_scores_df=cal_scores_df,
        timeline_df=timeline_df,
        split="validation",
        quantiles=DEFAULT_GRID_QUANTILES,
        persistences=DEFAULT_GRID_PERSISTENCES,
        max_false_alarm_rate=5.0,
        require_all_incidents=True,
    )

    assert len(grid_df) == len(DEFAULT_GRID_QUANTILES) * len(DEFAULT_GRID_PERSISTENCES)
    # AP is continuous-score and must be identical across all 12 grid rows.
    assert grid_df["ap"].nunique() == 1

    # (q=0.90, 1/1) and (q=0.95, 1/1) have 8.0 FA/day > 5.0 -> fail budget.
    for q in (0.90, 0.95):
        row_1_1 = grid_df[(grid_df["quantile"] == q) & (grid_df["persistence"] == "1/1")].iloc[0]
        assert row_1_1["false_alarm_episodes_per_day"] == pytest.approx(8.0)
        assert bool(row_1_1["meets_budget"]) is False

    # q=0.975 and q=0.99 miss E02 -> incidents_detected < 2 -> fail budget.
    for q in (0.975, 0.99):
        sub = grid_df[grid_df["quantile"] == q]
        assert (sub["incidents_detected"] < 2).all()
        assert (~sub["meets_budget"]).all()

    # Best config must be selected from (q in {0.90, 0.95}, persistence in {"3/5", "5/10"}).
    # 3/5 has higher F1 (and lower delay: 2.0m vs 4.0m) than 5/10; tie between q=0.90 and q=0.95
    # breaks in favor of higher quantile (0.95).
    best_rows = grid_df[grid_df["is_best"]]
    assert len(best_rows) == 1
    best = best_rows.iloc[0]
    assert best["quantile"] == pytest.approx(0.95)
    assert best["persistence"] == "3/5"
    assert best["incidents_detected"] == 2
    assert best["incidents_total"] == 2
    assert best["false_alarm_episodes_per_day"] == pytest.approx(0.0)
    assert best["mean_delay_minutes"] == pytest.approx(2.0)


def test_evaluate_grid_no_best_when_budget_unmet_and_validation():
    val_scores_df, cal_scores_df, timeline_df = _build_two_incident_grid_fixture()

    # Restrict to 1/1 only where q<=0.95 has 8.0 FA/day and q>=0.975 misses E02.
    grid_none = evaluate_grid(
        scores_df=val_scores_df,
        calibration_scores_df=cal_scores_df,
        timeline_df=timeline_df,
        split="validation",
        quantiles=DEFAULT_GRID_QUANTILES,
        persistences=("1/1",),
        max_false_alarm_rate=5.0,
        require_all_incidents=True,
    )
    assert not grid_none["meets_budget"].any()
    assert not grid_none["is_best"].any()

    # Validation errors on bad arguments
    with pytest.raises(ValueError, match="quantiles"):
        evaluate_grid(val_scores_df, cal_scores_df, timeline_df, quantiles=[])
    with pytest.raises(ValueError, match="quantile"):
        evaluate_grid(val_scores_df, cal_scores_df, timeline_df, quantiles=[None])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="quantile"):
        evaluate_grid(val_scores_df, cal_scores_df, timeline_df, quantiles=[0.5 + 0j])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="persistences"):
        evaluate_grid(val_scores_df, cal_scores_df, timeline_df, persistences=[])
    with pytest.raises(ValueError, match="max_false_alarm_rate"):
        evaluate_grid(
            val_scores_df, cal_scores_df, timeline_df, max_false_alarm_rate=-1.0
        )


def test_evaluate_grid_allow_missed_incidents_prefers_more_detected_on_f1_tie():
    # Construct two configs with identical F1 (2 TP, 0 FP, 8 FN -> F1 = 1/3) where:
    # - q=0.90 detects 2/2 incidents (1 min in E01 at delay 0m, 1 min in E02 at delay 4m -> mean delay 2.0m)
    # - q=0.95 detects 1/2 incidents (2 mins in E01 at delay 0m -> mean delay 0.0m, misses E02)
    # With require_all_incidents=False, q=0.90 MUST win because it detects 2/2 vs 1/2.
    cal_ts = pd.date_range("2020-04-01T00:00:00", periods=100, freq="min")
    cal_scores = np.linspace(0.01, 1.00, 100)

    val_ts = pd.date_range("2020-04-15T00:00:00", periods=1440, freq="min")
    val_scores = np.full(1440, 0.10, dtype=np.float64)
    val_labels = np.zeros(1440, dtype=np.int64)
    val_events = np.full(1440, "", dtype=object)

    # E01: 5 minutes; minute 0 is 0.99 (> q95), minute 1 is 0.96 (> q95), others 0.10
    val_labels[100:105] = 1
    val_events[100:105] = "E01"
    val_scores[100] = 0.99
    val_scores[101] = 0.96

    # E02: 5 minutes; minute 4 (delay=4m) is 0.92 (> q90, < q95)
    val_labels[500:505] = 1
    val_events[500:505] = "E02"
    val_scores[504] = 0.92

    # Make q=0.90 have 1 extra FP so TP=3, FP=1? Simpler: match exact TP=2, FP=0 for both!
    # At q=0.90: E01[100]=0.99, E01[101]=0.96, E02[504]=0.92 -> TP=3 (higher F1).
    # Instead: E01[100]=0.99, E01[101]=0.96 (2 hits for q95), and add 1 FP=0.92 so:
    # Wait: if E01[100]=0.99 (1 hit), E01[101]=0.96 (1 hit), E02[504]=0.92 (1 hit):
    # To tie F1 exactly: at q=0.90 -> TP=3, FP=3 (F1 = 6/(6+3+7) = 6/16 = 0.375? No, 10 pos -> FN=7, 2*3/(6+3+7)=6/16=0.375)
    # At q=0.95 -> TP=2, FP=0 -> FN=8 -> F1 = 4/(4+0+8) = 4/12 = 1/3.
    # Let's make TP=3, FP=5 at q=0.90 -> F1 = 6/(6+5+7) = 6/18 = 1/3! Exact tie!
    # Put 5 consecutive FP minutes at 0.92 (1 false alarm episode = 1.0 FA/day <= 5.0).
    val_scores[200:205] = 0.92

    timeline_df = pd.DataFrame(
        {
            "timestamp": list(cal_ts) + list(val_ts),
            "split": ["calibration"] * len(cal_ts) + ["validation"] * len(val_ts),
            "is_valid": [1] * (len(cal_ts) + len(val_ts)),
            "label": [0] * len(cal_ts) + val_labels.tolist(),
            "event_id": [""] * len(cal_ts) + val_events.tolist(),
        }
    )
    cal_df = pd.DataFrame({"timestamp": cal_ts, "score": cal_scores})
    val_df = pd.DataFrame({"timestamp": val_ts, "score": val_scores})

    grid_df = evaluate_grid(
        scores_df=val_df,
        calibration_scores_df=cal_df,
        timeline_df=timeline_df,
        split="validation",
        quantiles=(0.90, 0.95),
        persistences=("1/1",),
        max_false_alarm_rate=5.0,
        require_all_incidents=False,
    )
    assert grid_df.loc[0, "f1"] == pytest.approx(grid_df.loc[1, "f1"], abs=1e-12)
    assert grid_df.loc[0, "incidents_detected"] == 2
    assert grid_df.loc[1, "incidents_detected"] == 1
    assert bool(grid_df.loc[0, "is_best"]) is True
    assert bool(grid_df.loc[1, "is_best"]) is False


def test_evaluate_grid_zero_incident_and_empty_valid_splits():
    cal_ts = pd.date_range("2020-04-01T00:00:00", periods=100, freq="min")
    cal_scores = np.linspace(0.01, 1.00, 100)
    cal_df = pd.DataFrame({"timestamp": cal_ts, "score": cal_scores})

    # 1. Zero-incident split (like fold2_aug_stability)
    test_ts = pd.date_range("2020-08-01T00:00:00", periods=1440, freq="min")
    test_scores = np.full(1440, 0.20, dtype=np.float64)
    test_scores[100] = 0.92  # 1 FA under q=0.90, 0 FA under q=0.95
    tl_zero_inc = pd.DataFrame(
        {
            "timestamp": list(cal_ts) + list(test_ts),
            "split": ["calibration"] * len(cal_ts) + ["test"] * len(test_ts),
            "is_valid": [1] * (len(cal_ts) + len(test_ts)),
            "label": [0] * (len(cal_ts) + len(test_ts)),
            "event_id": [""] * (len(cal_ts) + len(test_ts)),
        }
    )
    test_df = pd.DataFrame({"timestamp": test_ts, "score": test_scores})
    grid_zero = evaluate_grid(
        scores_df=test_df,
        calibration_scores_df=cal_df,
        timeline_df=tl_zero_inc,
        split="test",
        quantiles=(0.90, 0.95),
        persistences=("1/1", "3/5"),
        max_false_alarm_rate=5.0,
    )
    assert grid_zero["ap"].isna().all()
    assert grid_zero["mean_delay_minutes"].isna().all()
    assert int(grid_zero["is_best"].sum()) == 1
    best_zero = grid_zero[grid_zero["is_best"]].iloc[0]
    assert best_zero["false_alarm_episodes_per_day"] == pytest.approx(0.0)
    assert best_zero["quantile"] == pytest.approx(0.95)
    assert best_zero["persistence"] == "1/1"

    # 2. Empty valid split (all test rows is_valid=0)
    tl_empty = pd.DataFrame(
        {
            "timestamp": list(cal_ts) + list(test_ts[:5]),
            "split": ["calibration"] * len(cal_ts) + ["test"] * 5,
            "is_valid": [1] * len(cal_ts) + [0] * 5,
            "label": [0] * (len(cal_ts) + 5),
            "event_id": [""] * (len(cal_ts) + 5),
        }
    )
    empty_scores = pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "score": pd.Series(dtype="float64"),
        }
    )
    grid_empty = evaluate_grid(
        scores_df=empty_scores,
        calibration_scores_df=cal_df,
        timeline_df=tl_empty,
        split="test",
        quantiles=(0.95,),
        persistences=("1/1",),
        max_false_alarm_rate=5.0,
    )
    assert not grid_empty["meets_budget"].any()
    assert not grid_empty["is_best"].any()


def test_cli_persistence_and_grid_modes(tmp_path: Path, capsys):
    val_scores_df, cal_scores_df, timeline_df = _build_two_incident_grid_fixture()

    tl_path = tmp_path / "timeline.csv"
    cal_path = tmp_path / "calibration_scores.csv"
    val_path = tmp_path / "validation_scores.csv"

    tl_out = timeline_df.copy()
    tl_out["timestamp"] = tl_out["timestamp"].dt.strftime(TIMESTAMP_FORMAT)
    tl_out.to_csv(tl_path, index=False)

    for df, path in ((cal_scores_df, cal_path), (val_scores_df, val_path)):
        out = df.copy()
        out["timestamp"] = out["timestamp"].dt.strftime(TIMESTAMP_FORMAT)
        out.to_csv(path, index=False)

    # 1. Single mode with --persistence 3/5
    single_out = tmp_path / "single_report.json"
    rep = evaluate.main(
        [
            "--scores",
            str(val_path),
            "--timeline",
            str(tl_path),
            "--split",
            "validation",
            "--calibration-scores",
            str(cal_path),
            "--quantile",
            "0.95",
            "--persistence",
            "3/5",
            "--out",
            str(single_out),
        ]
    )
    stdout_single = capsys.readouterr().out
    assert "Persistence: 3/5" in stdout_single
    assert rep["persistence"] == "3/5"
    loaded_single = json.loads(single_out.read_text(encoding="utf-8"))
    assert loaded_single["persistence"] == "3/5"
    assert loaded_single["incidents_detected"] == 2
    assert loaded_single["false_alarm_episodes"] == 0

    # 2. Grid mode outputting CSV
    grid_csv = tmp_path / "grid.csv"
    grid_rep = evaluate.main(
        [
            "--scores",
            str(val_path),
            "--timeline",
            str(tl_path),
            "--split",
            "validation",
            "--calibration-scores",
            str(cal_path),
            "--grid",
            "--max-false-alarm-rate",
            "5.0",
            "--out",
            str(grid_csv),
        ]
    )
    stdout_grid = capsys.readouterr().out
    assert "BEST" in stdout_grid
    assert grid_rep["best_config"]["quantile"] == pytest.approx(0.95)
    assert grid_rep["best_config"]["persistence"] == "3/5"

    loaded_csv = pd.read_csv(grid_csv)
    assert len(loaded_csv) == 12
    assert int(loaded_csv["is_best"].sum()) == 1

    # 3. Grid mode outputting JSON (including q=0.99 where 0 incidents detected -> NaN -> null)
    grid_json = tmp_path / "grid.json"
    evaluate.main(
        [
            "--scores",
            str(val_path),
            "--timeline",
            str(tl_path),
            "--split",
            "validation",
            "--calibration-scores",
            str(cal_path),
            "--grid",
            "--grid-quantiles",
            "0.95",
            "0.99",
            "--grid-persistences",
            "1/1",
            "3/5",
            "--out",
            str(grid_json),
        ]
    )
    capsys.readouterr()
    loaded_json = json.loads(grid_json.read_text(encoding="utf-8"))
    assert loaded_json["mode"] == "grid"
    assert len(loaded_json["rows"]) == 4
    assert loaded_json["best_config"]["persistence"] == "3/5"
    q99_rows = [r for r in loaded_json["rows"] if r["quantile"] == pytest.approx(0.99)]
    assert all(r["mean_delay_minutes"] is None for r in q99_rows)
    assert all(r["max_delay_minutes"] is None for r in q99_rows)

    # 4. Conflicting CLI flag combinations must fail cleanly
    for bad_argv in (
        [
            "--scores", str(val_path),
            "--timeline", str(tl_path),
            "--split", "validation",
            "--threshold", "0.5",
            "--grid",
        ],
        [
            "--scores", str(val_path),
            "--timeline", str(tl_path),
            "--split", "validation",
            "--calibration-scores", str(cal_path),
            "--quantile", "0.95",
            "--grid",
        ],
        [
            "--scores", str(val_path),
            "--timeline", str(tl_path),
            "--split", "validation",
            "--calibration-scores", str(cal_path),
            "--persistence", "3/5",
            "--grid",
        ],
        [
            "--scores", str(val_path),
            "--timeline", str(tl_path),
            "--split", "validation",
            "--calibration-scores", str(cal_path),
            "--grid-quantiles", "0.95",
        ],
        [
            "--scores", str(val_path),
            "--timeline", str(tl_path),
            "--split", "validation",
            "--calibration-scores", str(cal_path),
            "--max-false-alarm-rate", "5.0",
        ],
        [
            "--scores", str(val_path),
            "--timeline", str(tl_path),
            "--split", "validation",
            "--calibration-scores", str(cal_path),
            "--allow-missed-incidents",
        ],
    ):
        with pytest.raises(SystemExit):
            evaluate.main(bad_argv)
