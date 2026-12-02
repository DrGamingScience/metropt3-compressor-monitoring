"""Unit tests for core fixed-reference ECOD math, validation, and persistence."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def detector():
    from src import ecod
    return ecod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_hand_calculated_ecod_math_ties_floor_and_skewness():
    ecod = detector()
    X_ref = np.full((4, 35), 5.0, dtype=np.float64)
    X_ref[:, 0] = [1.0, 2.0, 2.0, 10.0]
    X_ref[:, 1] = [0.0, 8.0, 8.0, 9.0]

    bundle = ecod.fit(X_ref)
    expected_skew_0 = 53.15625 / ((52.75 / 3.0) ** 1.5)
    assert bundle["n_samples"] == 4
    assert bundle["zero_prob_floor"] == pytest.approx(0.2)
    assert bundle["skewness"][0] == pytest.approx(expected_skew_0)
    assert bundle["skewness"][1] == pytest.approx(-expected_skew_0)
    assert np.all(bundle["skewness"][2:] == 0.0)

    # q_tie: z_0 = 2.0 (tie in both tails -> ln(4/3)), z_1 = -5.0 (below min -> ln(5) left, 0 right)
    # O_left = ln(4/3) + ln(5), O_right = ln(4/3), O_auto = ln(4/3) + ln(5)
    q_tie = np.full((1, 35), 5.0, dtype=np.float64)
    q_tie[0, 0] = 2.0
    q_tie[0, 1] = -5.0
    expected_tie = np.log(4.0 / 3.0) + np.log(5.0)
    assert ecod.score(bundle, q_tie)[0] == pytest.approx(expected_tie)
    contrib_tie = ecod.feature_contributions(bundle, q_tie)
    assert contrib_tie[0, 0] == pytest.approx(np.log(4.0 / 3.0))
    assert contrib_tie[0, 1] == pytest.approx(np.log(5.0))
    assert np.all(contrib_tie[0, 2:] == 0.0)

    # q_both_tails: z_0 = 20.0 (above max on +gamma_0), z_1 = -5.0 (below min on -gamma_1)
    # O_left = ln(5), O_right = ln(5), O_auto = 2 * ln(5)
    q_both_tails = np.full((1, 35), 5.0, dtype=np.float64)
    q_both_tails[0, 0] = 20.0
    q_both_tails[0, 1] = -5.0
    assert ecod.score(bundle, q_both_tails)[0] == pytest.approx(2.0 * np.log(5.0))

    # q_boundary_vs_beyond on single-varying-column fixture (cols 1..34 constant 5.0)
    X_single = np.full((4, 35), 5.0, dtype=np.float64)
    X_single[:, 0] = [1.0, 2.0, 2.0, 10.0]
    single_bundle = ecod.fit(X_single)
    q_boundary_single = np.full((1, 35), 5.0, dtype=np.float64)
    q_boundary_single[0, 0] = 10.0
    q_beyond_single = np.full((1, 35), 5.0, dtype=np.float64)
    q_beyond_single[0, 0] = 10.1
    s_boundary_single = ecod.score(single_bundle, q_boundary_single)[0]
    s_beyond_single = ecod.score(single_bundle, q_beyond_single)[0]
    assert s_boundary_single == pytest.approx(np.log(4.0))
    assert s_beyond_single == pytest.approx(np.log(5.0))
    assert np.isfinite(s_beyond_single) and s_beyond_single > s_boundary_single

    # Also verify exact ln(5) - ln(4) jump on the 2-varying-col fixture with z_1 = 8.0
    q_boundary_two = np.full((1, 35), 5.0, dtype=np.float64)
    q_boundary_two[0, 0] = 10.0
    q_boundary_two[0, 1] = 8.0
    q_beyond_two = q_boundary_two.copy()
    q_beyond_two[0, 0] = 10.1
    s_boundary_two = ecod.score(bundle, q_boundary_two)[0]
    s_beyond_two = ecod.score(bundle, q_beyond_two)[0]
    assert s_beyond_two > s_boundary_two
    assert (s_beyond_two - s_boundary_two) == pytest.approx(np.log(5.0) - np.log(4.0))


def test_batch_invariance_single_vs_adversarial_batch():
    ecod = detector()
    rng = np.random.default_rng(11)
    X_ref = rng.normal(size=(80, 35))
    bundle = ecod.fit(X_ref)

    queries = np.vstack([
        rng.normal(size=(5, 35)),
        X_ref[:5],
        np.full((5, 35), 25.0),
    ])
    queries[11] = -25.0
    queries[12, :10] = 1e4

    batch_scores = ecod.score(bundle, queries)
    single_scores = np.concatenate([ecod.score(bundle, queries[i : i + 1]) for i in range(len(queries))])
    reversed_scores = ecod.score(bundle, queries[::-1])[::-1]

    pad_hi = np.full((50, 35), 1e9, dtype=np.float64)
    pad_lo = np.full((50, 35), -1e9, dtype=np.float64)
    padded_queries = np.vstack([pad_hi, queries, pad_lo])
    padded_scores = ecod.score(bundle, padded_queries)[50 : 50 + len(queries)]

    np.testing.assert_array_equal(single_scores, batch_scores)
    np.testing.assert_array_equal(reversed_scores, batch_scores)
    np.testing.assert_array_equal(padded_scores, batch_scores)

    batch_feat = ecod.feature_contributions(bundle, queries)
    padded_feat = ecod.feature_contributions(bundle, padded_queries)[50 : 50 + len(queries)]
    np.testing.assert_array_equal(padded_feat, batch_feat)


def test_sensor_and_feature_contributions_sum_to_score_and_handle_empty():
    ecod = detector()
    rng = np.random.default_rng(21)
    X_ref = rng.normal(size=(50, 35))
    bundle = ecod.fit(X_ref)

    X_query = rng.normal(size=(12, 35)) * 3.0
    scores = ecod.score(bundle, X_query)
    feat_contrib = ecod.feature_contributions(bundle, X_query)
    sensor_contrib = ecod.sensor_contributions(bundle, X_query)

    assert feat_contrib.shape == (12, 35)
    assert feat_contrib.dtype == np.float64
    assert np.all(feat_contrib >= 0.0)
    assert sensor_contrib.shape == (12, 7)
    assert sensor_contrib.dtype == np.float64
    assert np.all(sensor_contrib >= 0.0)
    np.testing.assert_allclose(feat_contrib.sum(axis=1), scores)
    np.testing.assert_allclose(sensor_contrib.sum(axis=1), scores)

    empty = np.empty((0, 35), dtype=np.float64)
    assert ecod.score(bundle, empty).shape == (0,)
    assert ecod.score(bundle, empty).dtype == np.float64
    assert ecod.feature_contributions(bundle, empty).shape == (0, 35)
    assert ecod.feature_contributions(bundle, empty).dtype == np.float64
    assert ecod.sensor_contributions(bundle, empty).shape == (0, 7)
    assert ecod.sensor_contributions(bundle, empty).dtype == np.float64


def test_branch_tie_break_priority_auto_then_left_then_right():
    ecod = detector()
    X_ref = np.full((4, 35), 5.0, dtype=np.float64)
    # col 0: +skewness (gamma_0 > 0)
    X_ref[:, 0] = [1.0, 2.0, 2.0, 10.0]
    # col 1: -skewness (gamma_1 < 0)
    X_ref[:, 1] = [0.0, 8.0, 8.0, 9.0]
    bundle = ecod.fit(X_ref)

    # Case 1: O_auto == O_left > O_right -> auto wins over left
    # At z_0 = 2.0 (l_0 = r_0 = a_0 = ln(4/3)), z_1 = -5.0 (l_1 = ln(5), r_1 = 0, a_1 = l_1 = ln(5))
    # Here auto and left coincide, so construct z_0 = -1.0 (l_0=ln(5), r_0=0, a_0=0) and z_1 = 9.0 (l_1=0, r_1=ln(4), a_1=0)?
    # Better: use 2 positively skewed columns vs 1 negatively skewed:
    X_ref2 = np.full((4, 35), 5.0, dtype=np.float64)
    X_ref2[:, 0] = [1.0, 2.0, 2.0, 10.0]  # +gamma_0
    X_ref2[:, 1] = [1.0, 2.0, 2.0, 10.0]  # +gamma_1
    bundle2 = ecod.fit(X_ref2)
    # q_auto_vs_left: z_0 = -1.0 (l_0=ln(5), r_0=0, a_0=0), z_1 = 11.0 (l_1=0, r_1=ln(5), a_1=ln(5))
    # O_left = ln(5), O_right = ln(5), O_auto = ln(5) -> auto must win (contrib[0]=0, contrib[1]=ln(5))
    q_tie_all = np.full((1, 35), 5.0, dtype=np.float64)
    q_tie_all[0, 0] = -1.0
    q_tie_all[0, 1] = 11.0
    contrib_auto = ecod.feature_contributions(bundle2, q_tie_all)
    assert contrib_auto[0, 0] == 0.0
    assert contrib_auto[0, 1] == pytest.approx(np.log(5.0))

    # Case 2: O_left == O_right > O_auto -> left wins over right
    # Use bundle (+gamma_0, -gamma_1): z_0 = -1.0 (l_0=ln(5), r_0=0, a_0=0), z_1 = 11.0 (l_1=0, r_1=ln(5), a_1=0)
    # O_left = ln(5), O_right = ln(5), O_auto = 0 -> left must win (contrib[0]=ln(5), contrib[1]=0)
    q_lr_tie = np.full((1, 35), 5.0, dtype=np.float64)
    q_lr_tie[0, 0] = -1.0
    q_lr_tie[0, 1] = 11.0
    contrib_left = ecod.feature_contributions(bundle, q_lr_tie)
    assert contrib_left[0, 0] == pytest.approx(np.log(5.0))
    assert contrib_left[0, 1] == 0.0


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


@pytest.mark.parametrize(
    "bad_X",
    [
        np.ones((10, 34), dtype=np.float64),
        np.ones((35,), dtype=np.float64),
        np.full((10, 35), np.nan, dtype=np.float64),
        np.full((10, 35), np.inf, dtype=np.float64),
        np.full((10, 35), -np.inf, dtype=np.float64),
        np.ones((10, 35), dtype=bool),
        np.ones((10, 35), dtype=np.complex128),
    ],
)
def test_score_and_contributions_reject_invalid_inputs(bad_X):
    ecod = detector()
    bundle = ecod.fit(np.random.default_rng(5).normal(size=(10, 35)))
    for fn in (ecod.score, ecod.feature_contributions, ecod.sensor_contributions):
        with pytest.raises(ValueError):
            fn(bundle, bad_X)


def test_save_load_roundtrip_tamper_detection_and_atomic_publication(tmp_path, monkeypatch):
    ecod = detector()
    rng = np.random.default_rng(13)
    X = rng.normal(size=(40, 35))
    Q = rng.normal(size=(15, 35))

    bundle = ecod.fit(X)
    expected_scores = ecod.score(bundle, Q)
    expected_feat = ecod.feature_contributions(bundle, Q)
    expected_sensor = ecod.sensor_contributions(bundle, Q)

    model_dir = tmp_path / "model"
    config = ecod.save(bundle, model_dir, {"git_commit": "deadbeef"})
    assert config["detector"] == "ecod"
    assert config["format_version"] == 1
    assert config["feature_columns"] == ecod.FEATURE_COLUMNS
    assert config["window_minutes"] == 5
    assert config["dtype"] == "float64"
    assert config["seed"] is None
    assert config["parameters"]["n_samples"] == 40
    assert config["parameters"]["n_features"] == 35
    assert config["parameters"]["zero_prob_floor"] == pytest.approx(1.0 / 41.0)
    assert set(config["library_versions"]) == {"python", "numpy", "pandas", "scipy", "scikit-learn"}
    assert Path(config["artifact"]["filename"]).name == config["artifact"]["filename"]
    assert "src.ecod score" in config["scoring_command"]

    loaded = ecod.load(model_dir)
    assert set(loaded.keys()) == {"sorted_ref", "skewness", "n_samples", "zero_prob_floor"}
    assert loaded["n_samples"] == bundle["n_samples"]
    assert loaded["zero_prob_floor"] == bundle["zero_prob_floor"]
    np.testing.assert_array_equal(ecod.score(loaded, Q), expected_scores)
    np.testing.assert_array_equal(ecod.feature_contributions(loaded, Q), expected_feat)
    np.testing.assert_array_equal(ecod.sensor_contributions(loaded, Q), expected_sensor)

    # Atomic publication failure preserves previous config.json and model
    previous_config_bytes = (model_dir / "config.json").read_bytes()
    replacement = ecod.fit(X + 10.0)

    def fail_replace(src, dst):
        raise PermissionError("simulated failure")

    monkeypatch.setattr(ecod.os, "replace", fail_replace)
    with pytest.raises(PermissionError):
        ecod.save(replacement, model_dir, {"git_commit": "new"})
    assert (model_dir / "config.json").read_bytes() == previous_config_bytes
    np.testing.assert_array_equal(ecod.score(ecod.load(model_dir), Q), expected_scores)
    monkeypatch.undo()

    # Checksum mismatch detection
    tamper_dir = tmp_path / "tamper_checksum"
    ecod.save(bundle, tamper_dir, {})
    tamper_cfg = json.loads((tamper_dir / "config.json").read_text(encoding="utf-8"))
    with (tamper_dir / tamper_cfg["artifact"]["filename"]).open("ab") as fh:
        fh.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        ecod.load(tamper_dir)

    # Path traversal rejection
    traversal_dir = tmp_path / "tamper_traversal"
    ecod.save(bundle, traversal_dir, {})
    trav_cfg = json.loads((traversal_dir / "config.json").read_text(encoding="utf-8"))
    trav_cfg["artifact"]["filename"] = "../evil.npz"
    (traversal_dir / "config.json").write_text(json.dumps(trav_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="local"):
        ecod.load(traversal_dir)

    # Unsorted sorted_ref rejection
    unsorted_dir = tmp_path / "tamper_unsorted"
    ecod.save(bundle, unsorted_dir, {})
    unsorted_cfg = json.loads((unsorted_dir / "config.json").read_text(encoding="utf-8"))
    npz_path = unsorted_dir / unsorted_cfg["artifact"]["filename"]
    unsorted_ref = bundle["sorted_ref"].copy()
    unsorted_ref[0, 0], unsorted_ref[-1, 0] = unsorted_ref[-1, 0], unsorted_ref[0, 0]
    np.savez_compressed(npz_path, sorted_ref=unsorted_ref, skewness=bundle["skewness"])
    unsorted_cfg["artifact"]["sha256"] = _sha256(npz_path)
    (unsorted_dir / "config.json").write_text(json.dumps(unsorted_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="sorted"):
        ecod.load(unsorted_dir)

    # Unsupported format_version and bool format_version rejection
    ver_dir = tmp_path / "tamper_version"
    ecod.save(bundle, ver_dir, {})
    for bad_ver in (2, True):
        ver_cfg = json.loads((ver_dir / "config.json").read_text(encoding="utf-8"))
        ver_cfg["format_version"] = bad_ver
        (ver_dir / "config.json").write_text(json.dumps(ver_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="format"):
            ecod.load(ver_dir)
