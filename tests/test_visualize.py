"""
tests/test_visualize.py

Tests for the shared figures in src/visualize.py (#11).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import visualize as viz
from src.audit import ANALOG_SENSORS, INCIDENTS
from src.evaluate import align_split, extract_alert_episodes, load_scores, load_timeline

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def is_png(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:8] == PNG_MAGIC


def test_runs_groups_contiguous_minutes():
    ts = pd.Series(pd.date_range("2020-06-10 10:00", periods=6, freq="1min"))
    mask = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    got = viz.runs(mask, ts, pd.Timedelta(minutes=1))
    assert got == [
        (pd.Timestamp("2020-06-10 10:01"), pd.Timestamp("2020-06-10 10:03")),
        (pd.Timestamp("2020-06-10 10:04"), pd.Timestamp("2020-06-10 10:05")),
    ]
    assert viz.runs(np.zeros(6, dtype=bool), ts, pd.Timedelta(minutes=1)) == []


def test_sampling_gaps_and_line_breaks():
    ts = pd.Series(pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10", "2020-01-01 00:10:00"]))
    gaps = viz.sampling_gaps(ts, pd.Timedelta(seconds=120))
    assert gaps == [(ts[1], ts[2])]

    frame = pd.DataFrame({"timestamp": ts, "TP2": [1.0, 2.0, 3.0]})
    broken = viz.break_at_gaps(frame, gaps)
    assert len(broken) == 4
    assert broken["timestamp"].is_monotonic_increasing
    assert broken["TP2"].isna().sum() == 1  # one NaN inside the gap stops the line


def test_example_timeline_matches_spec_expectations():
    # docs/project-spec.md: threshold 0.80 on the example tables alerts at
    # 10:06, 10:08, 10:10, 10:11; minute 10:09 is invalid; DEMO-1 covers 10:07-10:11.
    timeline = load_timeline(EXAMPLES / "timeline.csv")
    aligned = align_split(load_scores(EXAMPLES / "scores.csv"), timeline, "validation")

    assert viz.event_intervals(aligned) == {
        "DEMO-1": (pd.Timestamp("2020-06-10 10:07"), pd.Timestamp("2020-06-10 10:12"))
    }
    fig, ax = plt.subplots()
    stats = viz.score_panel(ax, aligned, 0.80, "threshold = 0.8")
    plt.close(fig)
    assert stats == {"alert_minutes": 4, "invalid_minutes": 1}


def test_timeline_cli_renders_png(tmp_path):
    out = tmp_path / "timeline.png"
    viz.main([
        "timeline", "--scores", str(EXAMPLES / "scores.csv"), "--timeline", str(EXAMPLES / "timeline.csv"),
        "--split", "validation", "--threshold", "0.80", "--label", "Example", "--out", str(out),
    ])
    assert is_png(out)


def test_compare_cli_renders_png_with_fixed_thresholds(tmp_path):
    shifted = tmp_path / "scores_x10.csv"
    scores = pd.read_csv(EXAMPLES / "scores.csv")
    scores.assign(score=scores["score"] * 10).to_csv(shifted, index=False)

    out = tmp_path / "compare.png"
    viz.main([
        "compare",
        "--detector", "A", str(EXAMPLES / "scores.csv"), "-",
        "--detector", "B", str(shifted), "-",
        "--threshold", "A=0.8", "--threshold", "B=8",
        "--log-scale", "B",
        "--timeline", str(EXAMPLES / "timeline.csv"), "--split", "validation", "--out", str(out),
    ])
    assert is_png(out)


def test_compare_uses_calibration_quantile(tmp_path):
    out = tmp_path / "compare_q.png"
    viz.main([
        "compare", "--detector", "A", str(EXAMPLES / "scores.csv"), str(EXAMPLES / "scores.csv"),
        "--quantile", "0.5", "--timeline", str(EXAMPLES / "timeline.csv"),
        "--split", "validation", "--out", str(out),
    ])
    assert is_png(out)


def test_window_outside_data_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no rows"):
        viz.main([
            "timeline", "--scores", str(EXAMPLES / "scores.csv"), "--timeline", str(EXAMPLES / "timeline.csv"),
            "--split", "validation", "--threshold", "0.8", "--start", "2020-07-01T00:00:00",
            "--out", str(tmp_path / "x.png"),
        ])


def test_raw_incident_plot_marks_gaps(tmp_path):
    info = INCIDENTS["E04"]
    start = pd.Timestamp(info["start"]) - pd.Timedelta(hours=1)
    ts = pd.date_range(start, pd.Timestamp(info["end"]) + pd.Timedelta(hours=1), freq="10s")
    ts = ts[(ts < "2020-07-15 16:00") | (ts >= "2020-07-15 16:30")]  # 30-minute hole
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"timestamp": ts})
    for sensor in ANALOG_SENSORS:
        raw[sensor] = rng.normal(5, 1, len(ts))

    assert len(viz.sampling_gaps(raw["timestamp"], pd.Timedelta(seconds=120))) == 1
    out = viz.plot_raw_incident(raw, "E04", tmp_path / "raw_E04.png", pad=pd.Timedelta(hours=1))
    assert is_png(out)

    with pytest.raises(ValueError, match="no raw samples"):
        viz.plot_raw_incident(raw, "E01", tmp_path / "raw_E01.png")


# --------------------------------------------------------------------------- #
# PR #20 review cases
# --------------------------------------------------------------------------- #
def test_runs_split_at_missing_minutes():
    # [10:00, 10:05] both True but 5 minutes apart: two runs, as in extract_alert_episodes.
    ts = pd.Series(pd.to_datetime(["2020-06-10 10:00", "2020-06-10 10:05", "2020-06-10 10:06"]))
    got = viz.runs(np.array([True, True, True]), ts, pd.Timedelta(minutes=1))
    assert got == [
        (pd.Timestamp("2020-06-10 10:00"), pd.Timestamp("2020-06-10 10:01")),
        (pd.Timestamp("2020-06-10 10:05"), pd.Timestamp("2020-06-10 10:07")),
    ]


def test_runs_match_evaluator_episodes():
    timeline = load_timeline(EXAMPLES / "timeline.csv")
    aligned = align_split(load_scores(EXAMPLES / "scores.csv"), timeline, "validation")
    alert = (aligned["is_valid"] == 1).to_numpy() & (aligned["score"] > 0.80).to_numpy()
    spans = viz.runs(alert, aligned["timestamp"], pd.Timedelta(minutes=1))
    episodes = extract_alert_episodes(aligned, 0.80)
    assert [(a, b - pd.Timedelta(minutes=1)) for a, b in spans] == [
        (pd.Timestamp(e["start"]), pd.Timestamp(e["end"])) for e in episodes
    ]


def make_raw(start, end, hole=None, seed=0):
    ts = pd.date_range(start, end, freq="10s")
    if hole is not None:
        ts = ts[(ts < hole[0]) | (ts >= hole[1])]
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({"timestamp": ts})
    for sensor in ANALOG_SENSORS:
        raw[sensor] = rng.normal(5, 1, len(ts))
    return raw


def test_raw_window_handles_unsorted_rows_and_nat():
    lo, hi = pd.Timestamp("2020-07-15 13:30"), pd.Timestamp("2020-07-15 20:00")
    raw = make_raw(lo, hi, hole=("2020-07-15 16:00", "2020-07-15 16:30"))
    messy = raw.sample(frac=1, random_state=0).reset_index(drop=True)
    messy.loc[len(messy)] = [pd.NaT] + [1.0] * len(ANALOG_SENSORS)

    max_gap = pd.Timedelta(seconds=120)
    sub, gaps = viz.raw_window(messy, lo, hi, max_gap)
    expected_sub, expected_gaps = viz.raw_window(raw, lo, hi, max_gap)

    assert sub["timestamp"].is_monotonic_increasing and sub["timestamp"].notna().all()
    pd.testing.assert_frame_equal(sub, expected_sub)
    # Only the 30-minute hole; shuffling must not create gaps at the window edges.
    assert gaps == expected_gaps == [(pd.Timestamp("2020-07-15 15:59:50"), pd.Timestamp("2020-07-15 16:30:00"))]


def test_raw_window_counts_missing_edges_as_gaps():
    lo, hi = pd.Timestamp("2020-07-15 13:00"), pd.Timestamp("2020-07-15 15:00")
    raw = make_raw("2020-07-15 13:30", "2020-07-15 14:00")
    _, gaps = viz.raw_window(raw, lo, hi, pd.Timedelta(seconds=120))
    assert gaps == [
        (lo, pd.Timestamp("2020-07-15 13:30")),
        (pd.Timestamp("2020-07-15 14:00"), hi),
    ]


def compare_args(tmp_path, *extra, calibration=None):
    cal = str(EXAMPLES / "scores.csv") if calibration is None else calibration
    return [
        "compare", "--detector", "A", str(EXAMPLES / "scores.csv"), cal, *extra,
        "--timeline", str(EXAMPLES / "timeline.csv"), "--split", "validation",
        "--out", str(tmp_path / "x.png"),
    ]


@pytest.mark.parametrize("bad", ["A0.5", "A=", "=0.5", "A=abc", "A=nan", "A=inf"])
def test_compare_rejects_malformed_threshold(tmp_path, capsys, bad):
    with pytest.raises(SystemExit):
        viz.main(compare_args(tmp_path, "--threshold", bad))
    assert "--threshold" in capsys.readouterr().err
    assert not (tmp_path / "x.png").exists()


def test_parse_thresholds_rejects_duplicates():
    assert viz.parse_thresholds([" A = 0.5 ", "B=2"]) == {"A": 0.5, "B": 2.0}
    with pytest.raises(ValueError, match="twice"):
        viz.parse_thresholds(["A=1", "A=2"])


@pytest.mark.parametrize(
    "extra, calibration, message",
    [
        (["--threshold", "TYPO=0.5"], None, "TYPO"),
        (["--log-scale", "TYPO"], None, "TYPO"),
        ([], "-", "no --threshold A=X"),
    ],
)
def test_compare_rejects_names_that_match_no_detector(tmp_path, extra, calibration, message):
    with pytest.raises(ValueError, match=message):
        viz.main(compare_args(tmp_path, *extra, calibration=calibration))
    assert not (tmp_path / "x.png").exists()
