"""Behavioral checks for the nondefault GPU sweep path and fixed-window ranking."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from src import autoencoder as ae


@pytest.mark.parametrize("latent", [4, 8, 16])
def test_model_accepts_each_bottleneck_size(latent):
    model = ae.Autoencoder(latent)
    values = torch.ones((3, 35), dtype=torch.float64)
    with torch.inference_mode():
        assert model.encoder(values).shape == (3, latent)
        assert model(values).shape == values.shape


def test_tuned_fit_scales_on_optimization_rows_and_restores_best_state(tmp_path):
    values = np.random.default_rng(0).normal(size=(100, 35))
    values[80:] += 5
    bundle = ae.fit(values, latent_dim=4, weight_decay=1e-4, max_epochs=80, patience=3)
    history = bundle["training"]
    assert history["optimization_rows"] == 80
    assert history["holdout_rows"] == 20
    np.testing.assert_allclose(bundle["scaler"].mean_, values[:80].mean(axis=0))
    np.testing.assert_allclose(bundle["scaler"].var_, values[:80].var(axis=0))
    assert history["best_epoch"] < history["epochs_run"] < 80
    assert ae.score(bundle, values[80:]).mean() == pytest.approx(min(history["holdout_mse"]))
    assert min(history["holdout_mse"]) < history["holdout_mse"][-1]

    config = ae.save(bundle, tmp_path, {})
    assert config["architecture"] == [35, 24, 4, 24, 35]
    assert config["optimizer"]["weight_decay"] == 1e-4
    restored = ae.load(tmp_path)
    assert restored["model"].encoder[2].out_features == 4
    assert restored["training"] == history
    np.testing.assert_array_equal(ae.score(bundle, values), ae.score(restored, values))


def test_weight_decay_changes_a_tuned_fit_with_fixed_seed():
    values = np.random.default_rng(12).normal(size=(100, 35))
    kwargs = dict(latent_dim=16, max_epochs=8, seed=7)
    unregularized = ae.fit(values, weight_decay=0, **kwargs)
    regularized = ae.fit(values, weight_decay=1e-4, **kwargs)
    assert not np.array_equal(ae.score(unregularized, values), ae.score(regularized, values))


@pytest.fixture
def evaluation_input():
    timeline = pd.DataFrame([
        ("2020-06-02T00:00:00", "calibration", 1, 0, ""),
        ("2020-06-02T00:01:00", "calibration", 1, 0, ""),
        ("2020-06-05T00:00:00", "validation", 0, 1, "E03"),
        ("2020-06-05T00:01:00", "validation", 1, 1, "E03"),
        ("2020-06-12T00:00:00", "validation", 1, 0, ""),
        ("2020-06-22T00:00:00", "validation", 1, 0, ""),
        ("2020-07-15T00:00:00", "test", 1, 1, "E04"),
    ], columns=["timestamp", "split", "is_valid", "label", "event_id"])
    timeline["timestamp"] = pd.to_datetime(timeline.timestamp)
    calibration = timeline.loc[[0, 1], ["timestamp"]].assign(score=[0.0, 1.0])
    validation = timeline.loc[[3, 4, 5], ["timestamp"]].assign(score=[2.0, .1, 20.0])
    return calibration, validation, timeline


def test_validation_excludes_cutoff_and_keeps_all_incident_and_june12_minutes(evaluation_input):
    from src.model_tuning import evaluate_candidate

    reports = evaluate_candidate(*evaluation_input)
    assert [report["quantile"] for report in reports] == [.90, .95, .975, .99, .995]
    for report in reports:
        assert report["threshold"] == report["quantile"]
        assert report["ap"] == 1.0
        assert report["valid_minutes"] == 2
        assert report["total_minutes"] == 3
        assert report["incidents"][0]["total_minutes"] == 2
        assert report["incidents"][0]["delay_minutes"] == 1.0


def test_cutoff_does_not_hide_a_missing_validation_score(evaluation_input):
    from src.model_tuning import evaluate_candidate

    calibration, validation, timeline = evaluation_input
    with pytest.raises(ValueError, match="match valid timeline"):
        evaluate_candidate(calibration, validation.iloc[:-1], timeline)


def test_cutoff_rejects_excluded_incident_even_without_valid_features(evaluation_input):
    from src.model_tuning import evaluate_candidate

    calibration, validation, timeline = evaluation_input
    timeline.loc[5, ["is_valid", "label", "event_id"]] = [0, 1, "E03"]
    with pytest.raises(ValueError, match="incident"):
        evaluate_candidate(calibration, validation.iloc[:-1], timeline)


def test_shortlist_ranks_mean_ap_over_all_three_seeds():
    from src.model_tuning import rank_shortlist

    runs = [
        dict(latent_dim=latent, weight_decay=0, seed=seed, ap=ap)
        for latent, aps in [(4, [.9, .3, .6]), (8, [.8, .82, .84])]
        for seed, ap in zip([42, 7, 123], aps)
    ]
    ranked = rank_shortlist(runs, [(4, 0), (8, 0)])
    assert [row["latent_dim"] for row in ranked] == [8, 4]
    assert ranked[0]["mean_ap"] == pytest.approx(.82)
    assert ranked[1]["std_ap"] == pytest.approx(.2449489742783178)
    assert ranked[1]["seed_ap"] == {"42": .9, "7": .3, "123": .6}
    with pytest.raises(ValueError, match="seed"):
        rank_shortlist(runs[:-1], [(4, 0), (8, 0)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cuda_fit_scores_on_device_without_moving_model(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    values = np.random.default_rng(21).normal(size=(20, 35))
    bundle = ae.fit(values, max_epochs=1, latent_dim=4, device="cuda:0")

    actual = ae.score(bundle, values)

    assert next(bundle["model"].parameters()).device.type == "cuda"
    cpu_bundle = dict(bundle, model=deepcopy(bundle["model"]).cpu())
    np.testing.assert_allclose(actual, ae.score(cpu_bundle, values), rtol=1e-12, atol=1e-14)
