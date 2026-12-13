"""Behavioral checks for the reconstruction detector and its CLI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


def reconstruction(bundle, values):
    scaled = bundle['scaler'].transform(values)
    with torch.inference_mode():
        return bundle['model'](torch.as_tensor(scaled, dtype=torch.float64)).numpy()


def detector():
    from src import autoencoder
    return autoencoder


@pytest.fixture
def tables(tmp_path):
    ae = detector()
    timestamps = list(pd.date_range('2020-05-29 22:00', periods=600, freq='min'))
    timestamps += list(pd.date_range('2020-06-02', periods=4, freq='min'))
    timestamps += list(pd.date_range('2020-06-10', periods=4, freq='min'))
    timestamps = pd.DatetimeIndex(timestamps)
    values = np.random.default_rng(3).normal(size=(608, 35))
    values[600:] = 1000  # Detect accidental fitting on calibration/validation.
    features = pd.DataFrame(values, columns=ae.FEATURE_COLUMNS)
    features.insert(0, 'timestamp', timestamps.strftime(ae.TIMESTAMP_FORMAT))
    timeline = features[['timestamp']].copy()
    timeline['split'] = ['train'] * 600 + ['calibration'] * 4 + ['validation'] * 4
    timeline['is_valid'] = 1
    timeline['label'] = 0
    timeline['event_id'] = ''
    timeline.loc[601, 'is_valid'] = 0
    features = features.drop(index=601)
    features.to_csv(tmp_path / 'features.csv', index=False)
    timeline.to_csv(tmp_path / 'timeline.csv', index=False)
    return tmp_path / 'features.csv', tmp_path / 'timeline.csv'


def test_reference_excludes_labels_and_post_incident_windows(tables):
    ae = detector()
    features, timeline = ae.read_tables(*tables)
    train = ae.reference_rows(features, timeline)
    # label=0 in this fixture, so t=23:30 may be selected. Exclude 23:31..06:05.
    assert len(train) == 205
    assert '2020-05-30T06:05:00' not in train.timestamp.dt.strftime(ae.TIMESTAMP_FORMAT).tolist()
    timeline.loc[timeline.timestamp.eq('2020-05-29 22:00'), 'label'] = 1
    assert len(ae.reference_rows(features, timeline)) == 204


def test_fit_restores_best_epoch_and_reload_scores_exactly(tmp_path):
    ae = detector()
    X = np.random.default_rng(7).normal(size=(100, 35))
    bundle = ae.fit(X, max_epochs=20, patience=3)
    assert isinstance(bundle['model'], torch.nn.Module)
    assert reconstruction(bundle, X).shape == (100, 35)
    with torch.inference_mode():
        latent = bundle['model'].encoder(torch.zeros((2, 35), dtype=torch.float64))
        assert latent.shape == (2, 8)
        assert bundle['model'].decoder(latent).shape == (2, 35)
    # Last 20 rows are exclusively for early stopping.
    np.testing.assert_allclose(bundle['scaler'].mean_, X[:80].mean(axis=0))
    assert bundle['training']['best_epoch'] <= bundle['training']['epochs_run']
    heldout = bundle['scaler'].transform(X[80:])
    best_loss = np.mean((reconstruction(bundle, X[80:]) - heldout) ** 2)
    assert best_loss == pytest.approx(min(bundle['training']['holdout_mse']))
    score = ae.score(bundle, X)
    assert score.shape == (100,) and np.isfinite(score).all() and (score >= 0).all()
    assert ae.score(bundle, np.full((1, 35), 50))[0] > np.median(score)
    ae.save(bundle, tmp_path, {'test': True})
    loaded = ae.load(tmp_path)
    np.testing.assert_array_equal(score, ae.score(loaded, X))
    np.testing.assert_array_equal(score, ae.score(ae.fit(X, max_epochs=20, patience=3), X))
    reconstructed = reconstruction(bundle, X)
    expected = np.mean((bundle['scaler'].transform(X) - reconstructed) ** 2, axis=1)
    np.testing.assert_allclose(score, expected)
    assert ae.score(bundle, np.empty((0, 35))).size == 0


def test_sensor_breakdown_agrees_with_score():
    ae = detector()
    X = np.random.default_rng(2).normal(size=(20, 35))
    bundle = ae.fit(X, max_epochs=3)
    breakdown = ae.sensor_errors(bundle, X[:1])
    assert breakdown.shape == (1, 7)
    np.testing.assert_allclose(breakdown.mean(axis=1), ae.score(bundle, X[:1]))


def test_early_stopping_restores_an_earlier_epoch():
    ae = detector()
    X = np.random.default_rng(0).normal(size=(100, 35))
    X[80:] += 5  # Distribution change in the chronological holdout.
    bundle = ae.fit(X, max_epochs=80, patience=3)
    training = bundle['training']
    assert training['best_epoch'] < training['epochs_run'] < 80
    heldout = bundle['scaler'].transform(X[80:])
    actual_mse = np.mean((reconstruction(bundle, X[80:]) - heldout) ** 2)
    assert actual_mse == pytest.approx(min(training['holdout_mse']))
    assert actual_mse < training['holdout_mse'][-1]


def test_patience_stops_and_preserves_torch_runtime_state():
    ae = detector()
    X = np.random.default_rng(6).normal(size=(80, 35))
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    rng_state = torch.random.get_rng_state().clone()
    bundle = ae.fit(X, max_epochs=50, patience=3, min_delta=1e6)
    assert bundle['training']['epochs_run'] == 4
    ae.score(bundle, X)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert torch.equal(torch.random.get_rng_state(), rng_state)


def test_cli_exports_valid_timestamps_and_scores_examples(tables, tmp_path):
    ae = detector()
    f, t = tables
    args = ['--features', str(f), '--timeline', str(t), '--model-dir', str(tmp_path / 'model')]
    ae.main(['fit', *args, '--max-epochs', '4', '--seed', '7'])
    ae.main(['export', *args, '--out-dir', str(tmp_path / 'out')])
    timeline = pd.read_csv(t)
    for split in ['calibration', 'validation']:
        scores = pd.read_csv(tmp_path / 'out' / f'{split}_scores.csv')
        expected = timeline.loc[timeline.split.eq(split) & timeline.is_valid.eq(1), 'timestamp']
        assert scores.timestamp.tolist() == expected.tolist()
        assert scores.columns.tolist() == ['timestamp', 'score']
        assert np.isfinite(scores.score).all()
    bundle = ae.load(tmp_path / 'model')
    assert np.abs(bundle['scaler'].mean_).max() < 1
    meta = json.loads((tmp_path / 'model' / 'config.json').read_text())
    assert meta['reference_set']['n_rows'] == 205
    assert meta['training']['seed'] == 7
    calibration_only = tmp_path / 'calibration-only'
    ae.main(['export', *args, '--out-dir', str(calibration_only), '--split', 'calibration'])
    assert sorted(p.name for p in calibration_only.iterdir()) == ['calibration_scores.csv']
    assert (calibration_only / 'calibration_scores.csv').read_bytes() == (
        tmp_path / 'out' / 'calibration_scores.csv'
    ).read_bytes()
    examples = Path(__file__).resolve().parents[1] / 'examples' / 'features.csv'
    ae.main(['score', '--features', str(examples), '--model-dir', str(tmp_path / 'model'),
             '--out', str(tmp_path / 'sample.csv')])
    scores = pd.read_csv(tmp_path / 'sample.csv')
    assert scores.timestamp.tolist() == pd.read_csv(examples).timestamp.tolist()
    assert np.isfinite(scores.score).all()
    ae.main(['explain', '--features', str(examples), '--model-dir', str(tmp_path / 'model'),
             '--out', str(tmp_path / 'explain.csv')])
    explained = pd.read_csv(tmp_path / 'explain.csv')
    assert len(explained) == 1
    np.testing.assert_allclose(explained.iloc[:, 1:].mean(axis=1), scores.score.iloc[:1])


def test_empty_calibration_does_not_prevent_validation_export(tables, tmp_path):
    ae = detector()
    f, t = tables
    timeline = pd.read_csv(t)
    timeline.loc[timeline.split.eq('calibration'), 'is_valid'] = 0
    timeline.to_csv(t, index=False)
    args = ['--features', str(f), '--timeline', str(t), '--model-dir', str(tmp_path / 'model')]
    ae.main(['fit', *args, '--max-epochs', '2'])
    ae.main(['export', *args, '--out-dir', str(tmp_path / 'out')])
    assert pd.read_csv(tmp_path / 'out' / 'calibration_scores.csv').empty
    assert len(pd.read_csv(tmp_path / 'out' / 'validation_scores.csv')) == 4


def test_rejects_bad_schema_missing_rows_and_corrupt_artifact(tables, tmp_path):
    ae = detector()
    f, t = tables
    features, timeline = ae.read_tables(f, t)
    with pytest.raises(ValueError, match='missing feature'):
        ae.reference_rows(features.iloc[1:], timeline)
    bad = pd.read_csv(f)
    bad.iloc[:, ::-1].to_csv(tmp_path / 'bad.csv', index=False)
    with pytest.raises(ValueError, match='schema'):
        ae.read_features(tmp_path / 'bad.csv')
    bad.loc[0, 'TP2_mean'] = np.nan
    bad.to_csv(tmp_path / 'bad.csv', index=False)
    with pytest.raises(ValueError, match='finite'):
        ae.read_features(tmp_path / 'bad.csv')
    bundle = ae.fit(features.iloc[:20, 1:].to_numpy(), max_epochs=2)
    ae.save(bundle, tmp_path / 'model', {})
    meta = json.loads((tmp_path / 'model' / 'config.json').read_text())
    with (tmp_path / 'model' / meta['artifact']['filename']).open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        ae.load(tmp_path / 'model')


def test_rejects_corrupt_scaler_and_legacy_format(tmp_path):
    ae = detector()
    bundle = ae.fit(np.random.default_rng(9).normal(size=(20, 35)), max_epochs=2)
    meta = ae.save(bundle, tmp_path, {})
    with (tmp_path / meta['scaler_artifact']['filename']).open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        ae.load(tmp_path)
    (tmp_path / 'config.json').write_text(json.dumps({'detector': 'autoencoder'}))
    with pytest.raises(ValueError, match='refit'):
        ae.load(tmp_path)


def test_interrupted_save_preserves_previous_model(tmp_path, monkeypatch):
    ae = detector()
    values = np.random.default_rng(4).normal(size=(30, 35))
    first = ae.fit(values, max_epochs=2)
    ae.save(first, tmp_path, {})
    previous_config = (tmp_path / 'config.json').read_bytes()
    expected = ae.score(first, values)
    replacement = ae.fit(values + 2, max_epochs=3)

    def fail_publication(source, destination):
        raise PermissionError('simulated config publication failure')

    monkeypatch.setattr(ae.os, 'replace', fail_publication)
    with pytest.raises(PermissionError):
        ae.save(replacement, tmp_path, {})
    assert (tmp_path / 'config.json').read_bytes() == previous_config
    np.testing.assert_array_equal(ae.score(ae.load(tmp_path), values), expected)


def test_artifact_allows_same_pytorch_release_with_other_build_tag(tmp_path):
    ae = detector()
    values = np.random.default_rng(8).normal(size=(20, 35))
    bundle = ae.fit(values, max_epochs=2)
    config = ae.save(bundle, tmp_path, {})
    config['library_versions']['torch'] = torch.__version__.split('+')[0] + '+otherbuild'
    (tmp_path / 'config.json').write_text(json.dumps(config))
    np.testing.assert_array_equal(ae.score(bundle, values), ae.score(ae.load(tmp_path), values))
    config['library_versions']['torch'] = '0.0.0'
    (tmp_path / 'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='version mismatch'):
        ae.load(tmp_path)


@pytest.mark.parametrize('X', [np.ones((1, 35)), np.ones((10, 34)), np.full((10, 35), np.nan)])
def test_fit_rejects_unusable_training_data(X):
    with pytest.raises(ValueError):
        detector().fit(X)


@pytest.mark.parametrize('reader', ['features', 'tables'])
def test_rejects_non_benchmark_window_metadata(tables, reader):
    ae = detector()
    features, timeline = tables
    (features.parent / 'feature_summary.json').write_text(
        json.dumps({'config': {'window_minutes': 10, 'stride_minutes': 1}}))
    with pytest.raises(ValueError, match='5-minute'):
        if reader == 'features':
            ae.read_features(features)
        else:
            ae.read_tables(features, timeline)
