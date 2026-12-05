"""Exercise the causal decision rule and the validation-only experiment."""

import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest

from src.alert_tuning import apply_persistence, run_grid
from src.evaluate import evaluate_split


def aligned(scores, *, offsets=None, valid=None):
    n = len(scores)
    start = pd.Timestamp("2020-06-05")
    return pd.DataFrame({
        "timestamp": start + pd.to_timedelta(
            range(n) if offsets is None else offsets, unit="min"
        ),
        "is_valid": [1] * n if valid is None else valid,
        "score": scores,
    })


def test_appended_scores_never_change_previous_alerts():
    frame = aligned([0.4, 0.8, 0.9, 0.9])
    short = apply_persistence(frame.iloc[:2], 0.5, 2, 3)
    full = apply_persistence(frame, 0.5, 2, 3)
    pd.testing.assert_series_equal(full.iloc[:2], short)
    assert full.tolist() == [False, False, True, True]


@pytest.mark.parametrize("frame", [
    aligned([0.8] * 5, offsets=[0, 1, 3, 4, 5]),
    aligned([0.8] * 6, valid=[1, 1, 0, 1, 1, 1]),
], ids=["missing-minute", "invalid-minute"])
def test_persistence_restarts_after_clock_or_validity_break(frame):
    assert apply_persistence(frame, 0.5, 2, 3).tolist() == (
        [False] * (len(frame) - 1) + [True]
    )


def test_current_score_equal_to_threshold_turns_alert_off():
    frame = aligned([0.8, 0.9, 0.5, 0.8])
    assert apply_persistence(frame, 0.5, 2, 3).tolist() == [False, False, False, True]


def test_warmup_requires_all_k_minutes():
    assert apply_persistence(aligned([0.8] * 3), 0.5, 2, 3).tolist() == [
        False, False, True,
    ]


def test_warm_window_still_requires_enough_exceedances():
    frame = aligned([0.2, 0.3, 0.8, 0.9])
    assert apply_persistence(frame, 0.5, 2, 3).tolist() == [False, False, False, True]


@pytest.fixture
def tables():
    timeline = pd.DataFrame([
        ("2020-06-04T23:58:00", "calibration", 1, 0, ""),
        ("2020-06-04T23:59:00", "calibration", 1, 0, ""),
        ("2020-06-05T00:00:00", "validation", 1, 1, "E03"),
        ("2020-06-05T00:01:00", "validation", 1, 1, "E03"),
        ("2020-06-05T00:02:00", "validation", 1, 1, "E03"),
        ("2020-06-05T00:03:00", "validation", 0, 1, "E03"),
        ("2020-06-12T02:05:00", "validation", 1, 0, ""),
        ("2020-06-12T02:06:00", "validation", 1, 0, ""),
        ("2020-06-22T00:00:00", "validation", 1, 0, ""),
    ], columns=["timestamp", "split", "is_valid", "label", "event_id"])
    timeline["timestamp"] = pd.to_datetime(timeline["timestamp"])
    cal = timeline.loc[:1, ["timestamp"]].assign(score=[0.1, 0.5])
    val = timeline.loc[[2, 3, 4, 6, 7, 8], ["timestamp"]].assign(
        score=[0.9, 0.2, 0.8, 0.6, 0.4, 0.99]
    )
    return cal, val, timeline


def test_q95_one_of_one_matches_shared_evaluator(tables):
    cal, val, timeline = tables
    result = run_grid(cal, val, timeline)
    baseline = result["baseline"].copy()
    assert (baseline.pop("quantile"), baseline.pop("m"), baseline.pop("k")) == (
        0.95, 1, 1,
    )
    baseline["ap"] = baseline.pop("raw_score_ap")
    reference = evaluate_split(val.iloc[:-1], timeline.iloc[2:-1], "validation", 0.48)
    assert baseline == reference


def test_grid_keeps_raw_score_ap_and_applies_causal_alert_metrics(tables):
    result = run_grid(*tables)
    assert len(result["candidates"]) == 35
    assert {row["raw_score_ap"] for row in result["candidates"]} == {
        result["baseline"]["raw_score_ap"]
    }
    row = next(
        row for row in result["candidates"]
        if (row["quantile"], row["m"], row["k"]) == (0.95, 2, 3)
    )
    assert row["raw_score_ap"] == pytest.approx((1.0 + 1.0 + 3 / 5) / 3)
    assert row["valid_minutes"] == 5 and row["total_minutes"] == 6
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 0, 2, 2)
    assert row["f1"] == 0.5
    assert row["total_episodes"] == 1 and row["false_alarm_episodes"] == 0
    assert row["episodes"][0]["start"] == "2020-06-05T00:02:00"
    assert row["incidents"][0]["total_minutes"] == 4
    assert row["incidents"][0]["delay_minutes"] == 2.0


def test_grid_validates_full_coverage_before_cutting(tables):
    cal, val, timeline = tables
    with pytest.raises(ValueError, match="match valid timeline"):
        run_grid(cal, val.iloc[:-1], timeline)
    with pytest.raises(ValueError, match="match valid timeline"):
        run_grid(cal.iloc[:-1], val, timeline)


def test_grid_rejects_excluding_an_incident_minute(tables):
    cal, val, timeline = tables
    timeline.loc[8, ["label", "event_id"]] = [1, "E03"]
    with pytest.raises(ValueError, match="incident"):
        run_grid(cal, val, timeline)


@pytest.mark.parametrize("change", ["reordered", "short", "integer", "missing", "invalid"])
def test_evaluator_rejects_malformed_applied_decisions(tables, change):
    _, val, timeline = tables
    period = timeline.iloc[2:-1]
    decisions = pd.Series(False, index=pd.DatetimeIndex(period["timestamp"]))
    if change == "reordered":
        decisions = decisions.iloc[::-1]
    elif change == "short":
        decisions = decisions.iloc[:-1]
    elif change == "integer":
        decisions = decisions.astype(int)
    elif change == "missing":
        decisions = decisions.astype("boolean")
        decisions.iloc[0] = pd.NA
    elif change == "invalid":
        decisions.iloc[3] = True
    with pytest.raises(ValueError, match="alerts"):
        evaluate_split(val.iloc[:-1], period, "validation", 0.48, alerts=decisions)


def test_budgets_report_feasibility_and_best_f1(tables):
    result = run_grid(*tables)
    assert result["best_f1"]["m"] == result["best_f1"]["k"] == 1
    assert result["best_f1"]["f1"] == pytest.approx(2 / 3)
    assert [row["budget"] for row in result["budgets"]] == [1, 5, 10]
    for row in result["budgets"]:
        assert row["feasible_candidates"] == 28
        assert row["incident_detecting_candidates"] == 7
        assert row["best_f1"]["f1"] == 0.5
        assert row["best_f1"]["false_alarm_episodes_per_day"] == 0
    assert result["coverage"]["june12_valid_minutes"] == 2


def test_cli_writes_grid_with_model_and_code_provenance(tmp_path, tables):
    cal, val, timeline = tables
    for name, frame in (("calibration", cal), ("validation", val), ("timeline", timeline)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S")
    weights = b"weights (provenance only)"
    scaler = b"scaler (provenance only)"
    weights_hash = hashlib.sha256(weights).hexdigest()
    scaler_hash = hashlib.sha256(scaler).hexdigest()
    (tmp_path / "weights.pt").write_bytes(weights)
    (tmp_path / "scaler.json").write_bytes(scaler)
    (tmp_path / "config.json").write_text(json.dumps({
        "training": {"seed": 42},
        "artifact": {"filename": "weights.pt", "sha256": weights_hash},
        "scaler_artifact": {"filename": "scaler.json", "sha256": scaler_hash},
    }))
    out = tmp_path / "reports"
    subprocess.run([
        sys.executable, "-m", "src.alert_tuning",
        "--calibration-scores", str(tmp_path / "calibration.csv"),
        "--validation-scores", str(tmp_path / "validation.csv"),
        "--timeline", str(tmp_path / "timeline.csv"),
        "--model-dir", str(tmp_path),
        "--out-dir", str(out),
    ], check=True, capture_output=True, text=True)
    report = json.loads((out / "alert_tuning.json").read_text())
    candidate_csv = pd.read_csv(out / "candidates.csv")
    assert len(candidate_csv) == 35
    assert candidate_csv["raw_score_ap"].nunique() == 1
    assert "ap" not in candidate_csv
    assert report["test_scored"] is False
    provenance = report["provenance"]
    assert provenance["seeds"] == {"evaluation": None, "model_training": 42}
    assert provenance["model"]["weights"]["sha256"] == weights_hash
    assert provenance["model"]["scaler"]["sha256"] == scaler_hash
    assert len(provenance["inputs"]["validation_scores"]["sha256"]) == 64
    assert len(provenance["code"]["src/evaluate.py"]) == 64
    assert provenance["command"][1:3] == ["-m", "src.alert_tuning"]
