"""
tests/test_isolation_forest.py

Unit tests for the Isolation Forest detector in src/isolation_forest.py (#5).
"""

import json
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


def write_tables(tmp_path, features, timeline, window_minutes=None):
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    f_path, t_path = data_dir / "features.csv", data_dir / "timeline.csv"
    features.to_csv(f_path, index=False)
    timeline.to_csv(t_path, index=False)
    if window_minutes is not None:
        summary = {"config": {"window_minutes": window_minutes, "stride_minutes": 1}}
        (data_dir / "feature_summary.json").write_text(json.dumps(summary))
    return f_path, t_path


def run_fit(f_path, t_path, model_dir):
    iforest.main(["fit", "--features", str(f_path), "--timeline", str(t_path), "--model-dir", str(model_dir)])


def run_export(f_path, t_path, model_dir, out_dir):
    iforest.main([
        "export", "--features", str(f_path), "--timeline", str(t_path),
        "--model-dir", str(model_dir), "--out-dir", str(out_dir),
    ])


@pytest.fixture
def tables(tmp_path):
    ts = (
        list(pd.date_range("2020-05-29 22:00", periods=600, freq="1min"))
        + list(pd.date_range("2020-06-02 00:00", periods=60, freq="1min"))
        + list(pd.date_range("2020-06-10 10:00", periods=60, freq="1min"))
    )
    features, timeline = make_tables(ts)
    # E02 (2020-05-29 23:30 .. 2020-05-30 06:00) carries label 1 on the timeline.
    in_e02 = timeline["timestamp"].between("2020-05-29T23:30:00", "2020-05-30T06:00:00")
    timeline.loc[in_e02, ["label", "event_id"]] = [1, "E02"]
    # One invalid calibration minute: present on the timeline, absent from features.
    gap = timeline.index[timeline["timestamp"] == "2020-06-02T00:30:00"][0]
    timeline.loc[gap, "is_valid"] = 0
    features = features.drop(index=gap).reset_index(drop=True)
    return write_tables(tmp_path, features, timeline, window_minutes=5)


def test_feature_columns_follow_spec_order():
    assert len(FEATURE_COLUMNS) == 35
    assert FEATURE_COLUMNS[:5] == ["TP2_mean", "TP2_std", "TP2_min", "TP2_max", "TP2_slope"]
    assert FEATURE_COLUMNS[-1] == "Motor_current_slope"


def test_read_features_rejects_wrong_schema(tmp_path):
    features, _ = make_tables(pd.date_range("2020-06-01", periods=3, freq="1min"))
    path = tmp_path / "f.csv"

    features[["timestamp"] + FEATURE_COLUMNS[::-1]].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ordered 35 features"):
        iforest.read_features(path)

    bad = features.copy()
    bad.loc[1, "TP2_mean"] = np.nan
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="numeric|NaN"):
        iforest.read_features(path)

    features.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="sorted ascending"):
        iforest.read_features(path)


def test_rejects_features_built_with_other_window(tmp_path):
    # PR #14 review: with --window-minutes 10 the 5-minute exclusion rule let
    # 2020-05-30T06:06..06:10 into the reference set although their windows
    # still contain the end of E02. Such tables must be rejected before fit.
    features, timeline = make_tables(pd.date_range("2020-05-30 05:50", periods=30, freq="1min"))
    f_path, t_path = write_tables(tmp_path, features, timeline, window_minutes=10)
    with pytest.raises(ValueError, match="window_minutes=10"):
        run_fit(f_path, t_path, tmp_path / "model")
    assert not (tmp_path / "model").exists()


def test_reference_set_excludes_e02_windows(tables):
    f_path, t_path = tables
    features, timeline = iforest.read_tables(f_path, t_path)
    selected = iforest.reference_rows(features, timeline)["timestamp"].dt.strftime(TIMESTAMP_FORMAT)
    # Spec example: 06:02 has label 0 but its window [05:57, 06:02) touches E02.
    assert "2020-05-30T06:02:00" not in set(selected)
    assert "2020-05-30T06:05:00" not in set(selected)  # window [06:00, 06:05) includes 06:00
    assert "2020-05-30T06:06:00" in set(selected)
    assert "2020-05-29T23:30:00" not in set(selected)  # label 1
    # 05-29 22:00 .. 05-30 07:59 minus 23:30 through 06:05:
    # 22:00-23:29 (90 rows) + 06:06-07:59 (114 rows).
    assert len(selected) == 204


def test_fit_cross_checks_train_reference_file(tables, tmp_path):
    f_path, t_path = tables
    features = pd.read_csv(f_path)
    # A reference file that disagrees with the rule (one extra E02 row) is rejected.
    wrong = features[features["timestamp"].between("2020-05-30T06:05:00", "2020-05-30T07:59:00")]
    wrong.to_csv(f_path.parent / "train_reference_features.csv", index=False)
    with pytest.raises(ValueError, match="does not match"):
        run_fit(f_path, t_path, tmp_path / "model")

    feats, timeline = iforest.read_tables(f_path, t_path)
    right = iforest.reference_rows(feats, timeline).copy()
    right["timestamp"] = right["timestamp"].dt.strftime(TIMESTAMP_FORMAT)
    right.to_csv(f_path.parent / "train_reference_features.csv", index=False)
    run_fit(f_path, t_path, tmp_path / "model")
    config = json.loads((tmp_path / "model" / "config.json").read_text())
    assert config["reference_set"]["matches_train_reference_features"] is True


def test_scores_are_finite_and_higher_for_outliers():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, len(FEATURE_COLUMNS)))
    model = iforest.fit(X)
    inlier = iforest.score(model, np.zeros((1, len(FEATURE_COLUMNS))))
    outlier = iforest.score(model, np.full((1, len(FEATURE_COLUMNS)), 8.0))
    assert np.isfinite(inlier).all() and np.isfinite(outlier).all()
    assert 0 < inlier[0] < outlier[0] <= 1


def test_fixed_seed_gives_identical_models():
    X = np.random.default_rng(2).normal(size=(300, len(FEATURE_COLUMNS)))
    np.testing.assert_array_equal(iforest.score(iforest.fit(X), X), iforest.score(iforest.fit(X), X))


def test_score_empty_input_returns_empty():
    model = iforest.fit(np.random.default_rng(3).normal(size=(50, len(FEATURE_COLUMNS))))
    assert iforest.score(model, np.empty((0, len(FEATURE_COLUMNS)))).shape == (0,)


def test_save_reload_is_deterministic(tables, tmp_path):
    f_path, t_path = tables
    model_dir = tmp_path / "model"
    run_fit(f_path, t_path, model_dir)

    features = iforest.read_features(f_path)
    X = features[FEATURE_COLUMNS].to_numpy()
    first = iforest.score(iforest.load(model_dir), X)
    second = iforest.score(iforest.load(model_dir), X)
    np.testing.assert_array_equal(first, second)

    config = json.loads((model_dir / "config.json").read_text())
    assert config["detector"] == "isolation_forest"
    assert config["seed"] == 42 and config["params"]["n_estimators"] == 100
    assert config["window_minutes"] == 5
    assert config["feature_columns"] == FEATURE_COLUMNS
    assert config["reference_set"]["n_rows"] == 204
    assert config["library_versions"]["scikit-learn"] == iforest.sklearn.__version__
    assert (model_dir / config["artifact"]["filename"]).exists()
    assert not list(model_dir.glob("*.tmp"))


def test_fit_cli_seed_sets_random_state(tables, tmp_path):
    f_path, t_path = tables
    X = iforest.read_features(f_path)[FEATURE_COLUMNS].to_numpy()
    scores = {}
    for seed in (7, 123):
        model_dir = tmp_path / f"seed{seed}"
        iforest.main([
            "fit", "--features", str(f_path), "--timeline", str(t_path),
            "--model-dir", str(model_dir), "--seed", str(seed),
        ])
        config = json.loads((model_dir / "config.json").read_text())
        assert config["seed"] == seed and config["params"]["random_state"] == seed
        model = iforest.load(model_dir)
        scores[seed] = iforest.score(model, X)
        train = iforest.reference_rows(*iforest.read_tables(f_path, t_path))
        reference = iforest.fit(train[FEATURE_COLUMNS].to_numpy(), {"random_state": seed})
        np.testing.assert_array_equal(scores[seed], iforest.score(reference, X))
    assert not np.array_equal(scores[7], scores[123])


def test_load_rejects_tampered_model(tables, tmp_path):
    f_path, t_path = tables
    model_dir = tmp_path / "model"
    run_fit(f_path, t_path, model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    with open(model_dir / config["artifact"]["filename"], "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(ValueError, match="checksum"):
        iforest.load(model_dir)


def test_export_writes_one_row_per_valid_timestamp(tables, tmp_path):
    f_path, t_path = tables
    model_dir, out_dir = tmp_path / "model", tmp_path / "scores"
    run_fit(f_path, t_path, model_dir)
    run_export(f_path, t_path, model_dir, out_dir)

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


def test_export_keeps_going_when_calibration_is_empty(tmp_path):
    # PR #14 review: 0 valid calibration rows and 1 valid validation row must give
    # a header-only calibration_scores.csv and a 1-row validation_scores.csv.
    ts = list(pd.date_range("2020-05-01", periods=300, freq="1min")) + [
        pd.Timestamp("2020-06-02 00:00"),
        pd.Timestamp("2020-06-10 00:00"),
    ]
    features, timeline = make_tables(ts)
    timeline.loc[timeline["split"] == "calibration", "is_valid"] = 0
    features = features[timeline["is_valid"] == 1].reset_index(drop=True)
    f_path, t_path = write_tables(tmp_path, features, timeline, window_minutes=5)

    model_dir, out_dir = tmp_path / "model", tmp_path / "scores"
    run_fit(f_path, t_path, model_dir)
    run_export(f_path, t_path, model_dir, out_dir)

    assert (out_dir / "calibration_scores.csv").read_text().strip() == "timestamp,score"
    validation = pd.read_csv(out_dir / "validation_scores.csv")
    assert validation["timestamp"].tolist() == ["2020-06-10T00:00:00"]
    assert np.isfinite(validation["score"]).all()


def test_score_cli_matches_export(tables, tmp_path):
    f_path, t_path = tables
    model_dir, out_dir = tmp_path / "model", tmp_path / "scores"
    run_fit(f_path, t_path, model_dir)
    run_export(f_path, t_path, model_dir, out_dir)
    iforest.main(["score", "--features", str(f_path), "--model-dir", str(model_dir), "--out", str(tmp_path / "all.csv")])

    every = pd.read_csv(tmp_path / "all.csv").set_index("timestamp")["score"]
    validation = pd.read_csv(out_dir / "validation_scores.csv").set_index("timestamp")["score"]
    pd.testing.assert_series_equal(every.loc[validation.index], validation)


def test_scores_example_features(tmp_path):
    features = iforest.read_features(EXAMPLE_FEATURES)
    X = features[FEATURE_COLUMNS].to_numpy()
    model = iforest.fit(X)
    out = tmp_path / "scores.csv"
    iforest.write_scores(features["timestamp"], iforest.score(model, X), out)

    scores = pd.read_csv(out)
    assert list(scores.columns) == ["timestamp", "score"]
    assert scores["timestamp"].tolist() == pd.read_csv(EXAMPLE_FEATURES)["timestamp"].tolist()
    assert np.isfinite(scores["score"]).all()
