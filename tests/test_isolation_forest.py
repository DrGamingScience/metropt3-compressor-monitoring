"""
tests/test_isolation_forest.py

Unit tests for the Isolation Forest detector in src/isolation_forest.py (#5).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import isolation_forest as iforest
from src.isolation_forest import FEATURE_COLUMNS, TIMESTAMP_FORMAT

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_FEATURES = REPO_ROOT / "examples" / "features.csv"

# Test tables are smaller than max_samples=256; sklearn warns and uses n_samples.
pytestmark = pytest.mark.filterwarnings("ignore:max_samples .* is greater than")


def make_tables(timestamps, seed=0):
    """Synthetic feature table + timeline with one valid row per timestamp."""
    ts = pd.DatetimeIndex(timestamps)
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(rng.normal(size=(len(ts), len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    features.insert(0, "timestamp", ts.strftime(TIMESTAMP_FORMAT))

    split = np.select(
        [ts < "2020-06-01", ts < "2020-06-05", ts < "2020-07-01"],
        ["train", "calibration", "validation"],
        default="test",
    )
    timeline = pd.DataFrame(
        {
            "timestamp": ts.strftime(TIMESTAMP_FORMAT),
            "split": split,
            "is_valid": 1,
            "label": 0,
            "event_id": "",
        }
    )
    return features, timeline


@pytest.fixture
def tables(tmp_path):
    ts = (
        list(pd.date_range("2020-05-29 22:00", periods=600, freq="1min"))
        + list(pd.date_range("2020-06-02 00:00", periods=60, freq="1min"))
        + list(pd.date_range("2020-06-10 10:00", periods=60, freq="1min"))
    )
    features, timeline = make_tables(ts)
    # One invalid calibration minute: present on the timeline, absent from features.
    gap = timeline.index[timeline["timestamp"] == "2020-06-02T00:30:00"][0]
    timeline.loc[gap, "is_valid"] = 0
    features = features.drop(index=gap).reset_index(drop=True)

    f_path, t_path = tmp_path / "features.csv", tmp_path / "timeline.csv"
    features.to_csv(f_path, index=False)
    timeline.to_csv(t_path, index=False)
    return f_path, t_path


def test_feature_columns_follow_spec_order():
    assert len(FEATURE_COLUMNS) == 35
    assert FEATURE_COLUMNS[:5] == ["TP2_mean", "TP2_std", "TP2_min", "TP2_max", "TP2_slope"]
    assert FEATURE_COLUMNS[-1] == "Motor_current_slope"


def test_load_features_rejects_wrong_schema(tmp_path):
    features, _ = make_tables(pd.date_range("2020-06-01", periods=3, freq="1min"))
    path = tmp_path / "f.csv"

    features[["timestamp"] + FEATURE_COLUMNS[::-1]].to_csv(path, index=False)
    with pytest.raises(ValueError, match="35-feature schema"):
        iforest.load_features(path)

    bad = features.copy()
    bad.loc[1, "TP2_mean"] = np.nan
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        iforest.load_features(path)

    features.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="sorted ascending"):
        iforest.load_features(path)


def test_window_overlap_follows_spec_example():
    # E02 ends at 2020-05-30 06:00. The spec's example: 06:02 has label 0 but its
    # window [05:57, 06:02) contains incident time, so it is excluded.
    ts = pd.Series(pd.to_datetime([
        "2020-05-29 23:30",  # window [23:25, 23:30) ends at incident start -> no overlap
        "2020-05-29 23:31",  # window reaches 23:30 -> overlap
        "2020-05-30 06:02",  # spec example -> overlap
        "2020-05-30 06:05",  # window [06:00, 06:05) includes 06:00 -> overlap
        "2020-05-30 06:06",  # window [06:01, 06:06) -> clear
    ]))
    assert iforest.window_overlaps_incidents(ts).tolist() == [False, True, True, True, False]


def test_reference_mask_keeps_only_clean_train_rows(tables):
    _, t_path = tables
    timeline = iforest.load_timeline(t_path)
    mask = iforest.reference_mask(timeline)
    selected = timeline[mask]
    assert (selected["split"] == "train").all()
    assert not iforest.window_overlaps_incidents(selected["timestamp"]).any()
    # 05-29 22:00 .. 05-30 07:59 minus the E02 windows (23:31 through 06:05):
    # 22:00-23:30 (91 rows) + 06:06-07:59 (114 rows).
    assert len(selected) == 205


def test_scores_are_finite_and_higher_for_outliers():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, len(FEATURE_COLUMNS)))
    model = iforest.fit(X)
    inlier = iforest.score(model, np.zeros((1, len(FEATURE_COLUMNS))))
    outlier = iforest.score(model, np.full((1, len(FEATURE_COLUMNS)), 8.0))
    assert np.isfinite(inlier).all() and np.isfinite(outlier).all()
    assert outlier[0] > inlier[0]


def test_fixed_seed_gives_identical_models():
    X = np.random.default_rng(2).normal(size=(300, len(FEATURE_COLUMNS)))
    np.testing.assert_array_equal(
        iforest.score(iforest.fit(X), X), iforest.score(iforest.fit(X), X)
    )


def test_save_reload_is_deterministic(tables, tmp_path):
    f_path, t_path = tables
    model_dir = tmp_path / "model"
    iforest.main(["fit", "--features", str(f_path), "--timeline", str(t_path), "--model-dir", str(model_dir)])

    features = iforest.load_features(f_path)
    X = features[FEATURE_COLUMNS].to_numpy()
    first = iforest.score(iforest.load(model_dir), X)
    second = iforest.score(iforest.load(model_dir), X)
    np.testing.assert_array_equal(first, second)

    meta = iforest.json.loads((model_dir / iforest.CONFIG_FILENAME).read_text())
    assert meta["params"]["random_state"] == 42
    assert meta["reference_set"]["n_rows"] == 205
    assert meta["library_versions"]["scikit-learn"] == iforest.sklearn.__version__


def test_load_rejects_tampered_model(tables, tmp_path):
    f_path, t_path = tables
    model_dir = tmp_path / "model"
    iforest.main(["fit", "--features", str(f_path), "--timeline", str(t_path), "--model-dir", str(model_dir)])
    with open(model_dir / iforest.MODEL_FILENAME, "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(ValueError, match="checksum"):
        iforest.load(model_dir)


def test_export_writes_one_row_per_valid_timestamp(tables, tmp_path):
    f_path, t_path = tables
    model_dir, out_dir = tmp_path / "model", tmp_path / "scores"
    iforest.main(["fit", "--features", str(f_path), "--timeline", str(t_path), "--model-dir", str(model_dir)])
    iforest.main([
        "export", "--features", str(f_path), "--timeline", str(t_path),
        "--model-dir", str(model_dir), "--out-dir", str(out_dir),
    ])

    timeline = pd.read_csv(t_path)
    for split in ("calibration", "validation"):
        scores = pd.read_csv(out_dir / f"{split}_scores.csv")
        expected = timeline.loc[(timeline["split"] == split) & (timeline["is_valid"] == 1), "timestamp"]
        assert list(scores.columns) == ["timestamp", "score"]
        assert scores["timestamp"].tolist() == expected.tolist()
        assert np.isfinite(scores["score"]).all()

    calibration = pd.read_csv(out_dir / "calibration_scores.csv")
    assert "2020-06-02T00:30:00" not in set(calibration["timestamp"])
    assert len(calibration) == 59


@pytest.mark.skipif(not EXAMPLE_FEATURES.exists(), reason="examples/features.csv from #1 not on this branch")
def test_scores_example_features(tmp_path):
    features = iforest.load_features(EXAMPLE_FEATURES)
    X = features[FEATURE_COLUMNS].to_numpy()
    model = iforest.fit(X)
    out = tmp_path / "scores.csv"
    iforest.write_scores(features["timestamp"], iforest.score(model, X), out)

    scores = pd.read_csv(out)
    assert list(scores.columns) == ["timestamp", "score"]
    assert scores["timestamp"].tolist() == pd.read_csv(EXAMPLE_FEATURES)["timestamp"].tolist()
    assert np.isfinite(scores["score"]).all()
