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
    TIMESTAMP_FORMAT,
    VALID_SPLITS,
    align_split,
    compute_quantile_threshold,
    evaluate_incidents,
    evaluate_split,
    extract_alert_episodes,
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
