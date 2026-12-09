"""Unit and integration tests for the MAD statistical baseline detector (#4)."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def detector():
    from src import mad
    return mad


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_hand_calculated_mad_formula_with_constant_column():
    """Verify exact median, scaled MAD (b=1.4826), zero-MAD exclusion, and aggregation."""
    mad = detector()
    # 5 reference rows, 35 features:
    # - col 0: [1, 2, 3, 4, 5] -> median=3.0, |x-m|=[2,1,0,1,2] -> raw_mad=1.0, scaled=1.4826
    # - col 1: [10, 12, 12, 14, 20] -> median=12.0, |x-m|=[2,0,0,2,8] -> raw_mad=2.0, scaled=2.9652
    # - cols 2..34: constant 5.0 -> median=5.0, raw_mad=0.0, scaled=0.0 (excluded from active set)
    X_ref = np.full((5, 35), 5.0, dtype=np.float64)
    X_ref[:, 0] = [1.0, 2.0, 3.0, 4.0, 5.0]
    X_ref[:, 1] = [10.0, 12.0, 12.0, 14.0, 20.0]

    bundle = mad.fit(X_ref)
    assert bundle["n_samples"] == 5
    assert bundle["n_active_features"] == 2
    assert bundle["median"][0] == pytest.approx(3.0)
    assert bundle["median"][1] == pytest.approx(12.0)
    assert bundle["raw_mad"][0] == pytest.approx(1.0)
    assert bundle["raw_mad"][1] == pytest.approx(2.0)
    assert bundle["scaled_mad"][0] == pytest.approx(1.4826)
    assert bundle["scaled_mad"][1] == pytest.approx(2.0 * 1.4826)
    assert bool(bundle["active_mask"][0]) is True
    assert bool(bundle["active_mask"][1]) is True
    assert np.all(~bundle["active_mask"][2:])

    # Query row:
    # - col 0 = 6.0 -> |6 - 3| / 1.4826 = 3.0 / 1.4826
    # - col 1 = 18.0 -> |18 - 12| / (2 * 1.4826) = 3.0 / 1.4826
    # - col 2 (constant in train) = 999.0 -> excluded, contribution = 0.0 (finite!)
    q = np.full((1, 35), 5.0, dtype=np.float64)
    q[0, 0] = 6.0
    q[0, 1] = 18.0
    q[0, 2] = 999.0

    z = mad.modified_z_scores(bundle, q)
    assert z[0, 0] == pytest.approx(3.0 / 1.4826)
    assert z[0, 1] == pytest.approx(3.0 / 1.4826)
    assert z[0, 2] == 0.0
    assert np.all(z[0, 2:] == 0.0)

    expected_score = (np.log1p(3.0 / 1.4826) + np.log1p(3.0 / 1.4826)) / 2.0
    scores = mad.score(bundle, q)
    assert np.isfinite(scores).all()
    assert scores[0] == pytest.approx(expected_score)

    # Contributions sum to score
    feat_c = mad.feature_contributions(bundle, q)
    sens_c = mad.sensor_contributions(bundle, q)
    assert feat_c[0, 0] == pytest.approx(expected_score / 2.0)
    assert feat_c[0, 1] == pytest.approx(expected_score / 2.0)
    assert feat_c[0, 2] == 0.0
    assert feat_c.sum(axis=1)[0] == pytest.approx(scores[0])
    assert sens_c.sum(axis=1)[0] == pytest.approx(scores[0])

    # Top contributing features
    q2 = np.full((1, 35), 5.0, dtype=np.float64)
    q2[0, 0] = 3.0  # z_0 = 0
    q2[0, 1] = 24.0  # z_1 = 12 / (2 * 1.4826) > 0 -> must be #1
    top = mad.top_contributing_features(bundle, q2, top_k=3)[0]
    assert top[0][0] == mad.FEATURE_COLUMNS[1]
    assert top[0][1] == pytest.approx(np.log1p(12.0 / (2.0 * 1.4826)) / 2.0)


def test_all_constant_features_returns_finite_zero_scores():
    """When all 35 training columns are constant (MAD=0), score must be finite 0.0."""
    mad = detector()
    X_const = np.full((10, 35), 7.5, dtype=np.float64)
    bundle = mad.fit(X_const)
    assert bundle["n_active_features"] == 0

    X_query = np.full((4, 35), 100.0, dtype=np.float64)
    scores = mad.score(bundle, X_query)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(scores, np.zeros(4, dtype=np.float64))


def test_examples_features_finite_and_batch_invariant():
    """Confirm finite, batch-invariant scores on examples/features.csv."""
    mad = detector()
    examples_path = Path(__file__).resolve().parents[1] / "examples" / "features.csv"
    df = mad.read_features(examples_path)
    X = df[mad.FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    bundle = mad.fit(X)
    batch_scores = mad.score(bundle, X)
    single_scores = np.concatenate([mad.score(bundle, X[i : i + 1]) for i in range(len(X))])
    reversed_scores = mad.score(bundle, X[::-1])[::-1]

    assert batch_scores.shape == (len(X),)
    assert np.isfinite(batch_scores).all()
    assert np.all(batch_scores >= 0.0)
    np.testing.assert_allclose(single_scores, batch_scores, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(reversed_scores, batch_scores, rtol=1e-14, atol=1e-15)

    # Empty query handling
    empty = np.empty((0, 35), dtype=np.float64)
    assert mad.score(bundle, empty).shape == (0,)
    assert mad.feature_contributions(bundle, empty).shape == (0, 35)
    assert mad.sensor_contributions(bundle, empty).shape == (0, 7)


@pytest.mark.parametrize(
    "bad_X",
    [
        np.ones((1, 35), dtype=np.float64),
        np.ones((0, 35), dtype=np.float64),
        np.ones((10, 34), dtype=np.float64),
        np.ones((35,), dtype=np.float64),
        np.full((10, 35), np.nan, dtype=np.float64),
        np.full((10, 35), np.inf, dtype=np.float64),
        np.full((10, 35), -np.inf, dtype=np.float64),
        np.ones((10, 35), dtype=bool),
        np.ones((10, 35), dtype=np.complex128),
    ],
)
def test_fit_rejects_invalid_inputs(bad_X):
    with pytest.raises(ValueError):
        detector().fit(bad_X)


def test_save_load_roundtrip_tamper_detection_and_atomic_cleanup(tmp_path, monkeypatch):
    mad = detector()
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 35))
    X[:, 34] = 3.0  # One constant column
    Q = rng.normal(size=(10, 35))

    bundle = mad.fit(X)
    expected_scores = mad.score(bundle, Q)
    expected_feat = mad.feature_contributions(bundle, Q)
    expected_sensor = mad.sensor_contributions(bundle, Q)

    model_dir = tmp_path / "model"
    config = mad.save(bundle, model_dir, {"git_commit": "deadbeef"})
    assert config["detector"] == "mad"
    assert config["format_version"] == 1
    assert config["feature_columns"] == mad.FEATURE_COLUMNS
    assert config["window_minutes"] == 5
    assert config["seed"] is None
    assert "higher = more anomalous" in config["score"]
    assert config["parameters"]["scaling_constant"] == pytest.approx(1.4826)
    assert config["parameters"]["n_active_features"] == 34
    assert config["parameters"]["constant_features"] == [mad.FEATURE_COLUMNS[34]]
    assert "src.mad score" in config["scoring_command"]

    loaded = mad.load(model_dir)
    np.testing.assert_array_equal(mad.score(loaded, Q), expected_scores)
    np.testing.assert_array_equal(mad.feature_contributions(loaded, Q), expected_feat)
    np.testing.assert_array_equal(mad.sensor_contributions(loaded, Q), expected_sensor)

    # Atomic replace failure preserves old config.json AND cleans up orphan temp/npz files
    before_files = set(p.name for p in model_dir.iterdir())
    previous_config_bytes = (model_dir / "config.json").read_bytes()
    replacement = mad.fit(X + 10.0)

    def fail_replace(src, dst):
        raise PermissionError("simulated failure")

    monkeypatch.setattr(mad.os, "replace", fail_replace)
    with pytest.raises(PermissionError):
        mad.save(replacement, model_dir, {"git_commit": "new"})
    assert (model_dir / "config.json").read_bytes() == previous_config_bytes
    assert set(p.name for p in model_dir.iterdir()) == before_files
    np.testing.assert_array_equal(mad.score(mad.load(model_dir), Q), expected_scores)
    monkeypatch.undo()

    # Checksum mismatch detection
    tamper_dir = tmp_path / "tamper_checksum"
    mad.save(bundle, tamper_dir, {})
    tamper_cfg = json.loads((tamper_dir / "config.json").read_text(encoding="utf-8"))
    with (tamper_dir / tamper_cfg["artifact"]["filename"]).open("ab") as fh:
        fh.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        mad.load(tamper_dir)

    # Path traversal rejection
    trav_dir = tmp_path / "tamper_traversal"
    mad.save(bundle, trav_dir, {})
    trav_cfg = json.loads((trav_dir / "config.json").read_text(encoding="utf-8"))
    trav_cfg["artifact"]["filename"] = "../evil.npz"
    (trav_dir / "config.json").write_text(json.dumps(trav_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="local"):
        mad.load(trav_dir)

    # Mismatched active_mask rejection
    bad_mask_dir = tmp_path / "tamper_mask"
    mad.save(bundle, bad_mask_dir, {})
    bm_cfg = json.loads((bad_mask_dir / "config.json").read_text(encoding="utf-8"))
    npz_path = bad_mask_dir / bm_cfg["artifact"]["filename"]
    flipped_mask = ~bundle["active_mask"]
    np.savez_compressed(
        npz_path,
        median=bundle["median"],
        raw_mad=bundle["raw_mad"],
        scaled_mad=bundle["scaled_mad"],
        active_mask=flipped_mask,
    )
    bm_cfg["artifact"]["sha256"] = _sha256(npz_path)
    (bad_mask_dir / "config.json").write_text(json.dumps(bm_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="active_mask"):
        mad.load(bad_mask_dir)

    # Unsupported format_version, window_minutes, and bad scaling_constant rejection
    ver_dir = tmp_path / "tamper_version"
    mad.save(bundle, ver_dir, {})
    for bad_ver in (2, True):
        ver_cfg = json.loads((ver_dir / "config.json").read_text(encoding="utf-8"))
        ver_cfg["format_version"] = bad_ver
        (ver_dir / "config.json").write_text(json.dumps(ver_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="format_version"):
            mad.load(ver_dir)

    win_dir = tmp_path / "tamper_window"
    mad.save(bundle, win_dir, {})
    for bad_win in (10, True):
        win_cfg = json.loads((win_dir / "config.json").read_text(encoding="utf-8"))
        win_cfg["window_minutes"] = bad_win
        (win_dir / "config.json").write_text(json.dumps(win_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="window_minutes"):
            mad.load(win_dir)

    scale_dir = tmp_path / "tamper_scale"
    mad.save(bundle, scale_dir, {})
    for bad_scale in (True, -1.0, 2.0):
        sc_cfg = json.loads((scale_dir / "config.json").read_text(encoding="utf-8"))
        sc_cfg["parameters"]["scaling_constant"] = bad_scale
        (scale_dir / "config.json").write_text(json.dumps(sc_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="scaling_constant|scaled_mad"):
            mad.load(scale_dir)

    # Negative MAD in .npz rejection
    neg_dir = tmp_path / "tamper_neg"
    mad.save(bundle, neg_dir, {})
    neg_cfg = json.loads((neg_dir / "config.json").read_text(encoding="utf-8"))
    neg_npz = neg_dir / neg_cfg["artifact"]["filename"]
    neg_raw = bundle["raw_mad"].copy()
    neg_raw[0] = -1.0
    np.savez_compressed(
        neg_npz,
        median=bundle["median"],
        raw_mad=neg_raw,
        scaled_mad=bundle["scaled_mad"],
        active_mask=bundle["active_mask"],
    )
    neg_cfg["artifact"]["sha256"] = _sha256(neg_npz)
    (neg_dir / "config.json").write_text(json.dumps(neg_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative"):
        mad.load(neg_dir)


@pytest.fixture
def tables(tmp_path):
    mad = detector()
    train_e02 = list(pd.date_range("2020-05-30 05:55:00", periods=6, freq="min"))
    train_post = list(pd.date_range("2020-05-30 06:01:00", periods=5, freq="min"))
    train_clean = list(pd.date_range("2020-05-30 06:06:00", periods=20, freq="min"))
    train_invalid = [pd.Timestamp("2020-05-30 06:26:00")]
    cal_ts = list(pd.date_range("2020-06-02 00:00:00", periods=5, freq="min"))
    val_ts = list(pd.date_range("2020-06-05 10:00:00", periods=2, freq="min")) + list(
        pd.date_range("2020-06-10 00:00:00", periods=2, freq="min")
    )
    timestamps = pd.DatetimeIndex(train_e02 + train_post + train_clean + train_invalid + cal_ts + val_ts)

    n_train = len(train_e02) + len(train_post) + len(train_clean) + len(train_invalid)
    rng = np.random.default_rng(23)
    values = rng.normal(loc=0.0, scale=1.0, size=(len(timestamps), 35))
    values[n_train:] = 1e6  # Must never leak into fit

    features = pd.DataFrame(values, columns=mad.FEATURE_COLUMNS)
    features.insert(0, "timestamp", timestamps.strftime(mad.TIMESTAMP_FORMAT))

    timeline = pd.DataFrame(
        {
            "timestamp": timestamps.strftime(mad.TIMESTAMP_FORMAT),
            "split": ["train"] * n_train + ["calibration"] * len(cal_ts) + ["validation"] * len(val_ts),
            "is_valid": 1,
            "label": 0,
            "event_id": "",
        }
    )
    timeline.loc[: len(train_e02) - 1, "label"] = 1
    timeline.loc[: len(train_e02) - 1, "event_id"] = "E02"
    val_e03_start = n_train + len(cal_ts)
    timeline.loc[val_e03_start : val_e03_start + 1, "label"] = 1
    timeline.loc[val_e03_start : val_e03_start + 1, "event_id"] = "E03"

    invalid_indices = [n_train - 1, n_train + 1]
    timeline.loc[invalid_indices, "is_valid"] = 0
    features = features.drop(index=invalid_indices).reset_index(drop=True)

    features_path = tmp_path / "features.csv"
    timeline_path = tmp_path / "timeline.csv"
    features.to_csv(features_path, index=False)
    timeline.to_csv(timeline_path, index=False)
    return features_path, timeline_path


def test_cli_fit_export_score_explain_and_evaluator_alignment(tables, tmp_path, capsys):
    from src.audit import ANALOG_SENSORS
    from src.evaluate import align_split, load_scores, load_timeline

    mad = detector()
    features_path, timeline_path = tables
    model_dir = tmp_path / "model"
    out_dir = tmp_path / "out"

    mad.main([
        "fit",
        "--features", str(features_path),
        "--timeline", str(timeline_path),
        "--model-dir", str(model_dir),
    ])
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    assert config["reference_set"] == {
        "n_rows": 20,
        "first_timestamp": "2020-05-30T06:06:00",
        "last_timestamp": "2020-05-30T06:25:00",
    }

    mad.main([
        "export",
        "--features", str(features_path),
        "--timeline", str(timeline_path),
        "--model-dir", str(model_dir),
        "--out-dir", str(out_dir),
    ])
    eval_tl = load_timeline(timeline_path)
    for split in ("calibration", "validation"):
        scores_df = load_scores(out_dir / f"{split}_scores.csv")
        aligned = align_split(scores_df, eval_tl, split=split)
        expected_ts = eval_tl.loc[(eval_tl["split"] == split) & (eval_tl["is_valid"] == 1), "timestamp"]
        assert scores_df["timestamp"].tolist() == expected_ts.tolist()
        assert len(aligned) == int((eval_tl["split"] == split).sum())

    examples_path = Path(__file__).resolve().parents[1] / "examples" / "features.csv"
    scores_main_path = tmp_path / "scores_main.csv"
    scores_sub_path = tmp_path / "scores_sub.csv"
    mad.main([
        "score",
        "--features", str(examples_path),
        "--model-dir", str(model_dir),
        "--out", str(scores_main_path),
    ])
    subprocess.run(
        [
            sys.executable, "-m", "src.mad", "score",
            "--features", str(examples_path),
            "--model-dir", str(model_dir),
            "--out", str(scores_sub_path),
        ],
        check=True,
    )
    scores_main = pd.read_csv(scores_main_path)
    scores_sub = pd.read_csv(scores_sub_path)
    assert len(scores_main) == 8
    assert np.isfinite(scores_main["score"]).all()
    pd.testing.assert_frame_equal(scores_main, scores_sub)

    explain_path = tmp_path / "explain.csv"
    mad.main([
        "explain",
        "--features", str(examples_path),
        "--model-dir", str(model_dir),
        "--out", str(explain_path),
        "--top-k", "3",
    ])
    captured = capsys.readouterr().out
    assert "Top 3 contributing features" in captured
    explained = pd.read_csv(explain_path)
    assert list(explained.columns) == ["timestamp"] + ANALOG_SENSORS
    assert len(explained) == 1
    np.testing.assert_allclose(
        explained[ANALOG_SENSORS].to_numpy().sum(axis=1),
        scores_main["score"].iloc[:1].to_numpy(),
    )

    # Cross-platform POSIX paths in config.json (no Windows backslashes)
    assert "\\" not in config["source"]["features"]
    assert "\\" not in config["source"]["timeline"]
    assert "\\" not in config["scoring_command"]

    # Empty features rejected by explain
    empty_features = tmp_path / "empty_features.csv"
    empty_features.write_text(",".join(["timestamp"] + mad.FEATURE_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="explain requires at least one"):
        mad.main([
            "explain",
            "--features", str(empty_features),
            "--model-dir", str(model_dir),
            "--out", str(tmp_path / "empty_explain.csv"),
        ])

    # Invalid top_k rejected
    with pytest.raises(ValueError, match="top_k"):
        mad.top_contributing_features(mad.load(model_dir), np.zeros((1, 35)), top_k=0)


def test_readers_and_sibling_reference_validation(tables, tmp_path):
    mad = detector()
    features_path, timeline_path = tables
    features, timeline = mad.read_tables(features_path, timeline_path)

    # Missing feature row for valid timeline timestamp
    missing_ref = features.loc[features["timestamp"] != pd.Timestamp("2020-05-30T06:06:00")]
    with pytest.raises(ValueError, match="missing feature"):
        mad.reference_rows(missing_ref, timeline)

    # Bad sibling feature_summary.json
    summary_path = features_path.parent / "feature_summary.json"
    for bad_cfg in (
        {"window_minutes": 10, "stride_minutes": 1},
        {"window_minutes": 5, "stride_minutes": 2},
        {"window_minutes": True, "stride_minutes": 1},
    ):
        summary_path.write_text(json.dumps({"config": bad_cfg}), encoding="utf-8")
        with pytest.raises(ValueError):
            mad.read_features(features_path)
    summary_path.unlink()

    # Reversed columns, NaN, bool string, extra CSV column, off-minute/unsorted/duplicate timestamps
    raw_df = pd.read_csv(features_path)
    rev_path = tmp_path / "reversed.csv"
    raw_df.iloc[:, ::-1].to_csv(rev_path, index=False)
    with pytest.raises(ValueError):
        mad.read_features(rev_path)

    nan_df = raw_df.copy()
    nan_df.loc[0, "TP2_mean"] = np.nan
    nan_path = tmp_path / "nan.csv"
    nan_df.to_csv(nan_path, index=False)
    with pytest.raises(ValueError):
        mad.read_features(nan_path)

    bool_df = raw_df.copy().astype(object)
    bool_df.loc[0, "TP2_mean"] = "True"
    bool_path = tmp_path / "bool.csv"
    bool_df.to_csv(bool_path, index=False)
    with pytest.raises(ValueError):
        mad.read_features(bool_path)

    extra_path = tmp_path / "extra.csv"
    lines = features_path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1] + ",999.0"
    extra_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mad.read_features(extra_path)

    offmin_df = raw_df.copy()
    offmin_df.loc[0, "timestamp"] = "2020-05-30T05:55:30"
    offmin_path = tmp_path / "offmin.csv"
    offmin_df.to_csv(offmin_path, index=False)
    with pytest.raises(ValueError):
        mad.read_features(offmin_path)

    unsorted_df = raw_df.iloc[[1, 0] + list(range(2, len(raw_df)))].copy()
    unsorted_path = tmp_path / "unsorted.csv"
    unsorted_df.to_csv(unsorted_path, index=False)
    with pytest.raises(ValueError):
        mad.read_features(unsorted_path)

    dup_df = raw_df.copy()
    dup_df.loc[1, "timestamp"] = dup_df.loc[0, "timestamp"]
    dup_path = tmp_path / "dup.csv"
    dup_df.to_csv(dup_path, index=False)
    with pytest.raises(ValueError):
        mad.read_features(dup_path)

    # Bad timeline split boundary and label/event_id mismatch
    bad_tl = pd.read_csv(timeline_path, dtype=str, keep_default_na=False)
    cal_idx = bad_tl.index[bad_tl["split"] == "calibration"][0]
    bad_tl.loc[cal_idx, "split"] = "train"
    bad_tl_path = tmp_path / "bad_split.csv"
    bad_tl.to_csv(bad_tl_path, index=False)
    with pytest.raises(ValueError):
        mad.read_tables(features_path, bad_tl_path)

    bad_lbl = pd.read_csv(timeline_path, dtype=str, keep_default_na=False)
    bad_lbl.loc[0, "event_id"] = ""
    bad_lbl_path = tmp_path / "bad_lbl.csv"
    bad_lbl.to_csv(bad_lbl_path, index=False)
    with pytest.raises(ValueError):
        mad.read_tables(features_path, bad_lbl_path)

    # Sibling train_reference_features.csv mismatch rejected by fit CLI
    sibling_ref = features_path.parent / "train_reference_features.csv"
    raw_df.iloc[:2].to_csv(sibling_ref, index=False)
    with pytest.raises(ValueError, match="train_reference_features.csv"):
        mad.main([
            "fit",
            "--features", str(features_path),
            "--timeline", str(timeline_path),
            "--model-dir", str(tmp_path / "m_bad"),
        ])
    sibling_ref.unlink()


def test_empty_calibration_and_empty_score_exports_header_only(tables, tmp_path):
    from src.evaluate import align_split, load_scores, load_timeline

    mad = detector()
    features_path, timeline_path = tables
    tl_df = pd.read_csv(timeline_path, dtype=str, keep_default_na=False)
    tl_df.loc[tl_df["split"] == "calibration", "is_valid"] = "0"
    tl_df.to_csv(timeline_path, index=False)

    model_dir = tmp_path / "model"
    out_dir = tmp_path / "out"
    mad.main([
        "fit",
        "--features", str(features_path),
        "--timeline", str(timeline_path),
        "--model-dir", str(model_dir),
    ])
    mad.main([
        "export",
        "--features", str(features_path),
        "--timeline", str(timeline_path),
        "--model-dir", str(model_dir),
        "--out-dir", str(out_dir),
    ])

    eval_tl = load_timeline(timeline_path)
    cal_scores = load_scores(out_dir / "calibration_scores.csv")
    assert list(cal_scores.columns) == ["timestamp", "score"]
    assert len(cal_scores) == 0
    align_split(cal_scores, eval_tl, split="calibration")

    val_scores = load_scores(out_dir / "validation_scores.csv")
    assert len(val_scores) == 4
    align_split(val_scores, eval_tl, split="validation")

    empty_features = tmp_path / "empty_features.csv"
    empty_features.write_text(",".join(["timestamp"] + mad.FEATURE_COLUMNS) + "\n", encoding="utf-8")
    empty_scores_path = tmp_path / "empty_scores.csv"
    mad.main([
        "score",
        "--features", str(empty_features),
        "--model-dir", str(model_dir),
        "--out", str(empty_scores_path),
    ])
    empty_scores = load_scores(empty_scores_path)
    assert list(empty_scores.columns) == ["timestamp", "score"]
    assert len(empty_scores) == 0
