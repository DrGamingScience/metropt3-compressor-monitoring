"""Scoring transform and fixed validation experiment behavior."""

import importlib
import json

import numpy as np
import pandas as pd
import pytest

from src import autoencoder
from src.audit import ANALOG_SENSORS
from src.evaluate import load_scores
from src.features import FEATURE_COLUMNS


def tuning():
    return importlib.import_module('src.score_tuning')


def test_q95_ratios_use_linear_quantile_and_floor_before_aggregation():
    reference = np.array([[0, 0, 0, 0, 0, 0, 0], [0, 20, 20, 20, 20, 20, 20]])
    values = [[2e-12, 19, 38, 57, 76, 95, 114]]
    result = tuning().ResidualReference.fit(reference).scores(values)
    assert result['q95_mean'][0] == pytest.approx(23 / 7)
    assert result['q95_top2_mean'][0] == pytest.approx(5.5)
    assert result['q95_max'][0] == pytest.approx(6.0)


def test_upper_tail_counts_strictly_greater_errors_with_smoothing():
    reference = np.tile([[3.0], [1.0], [1.0], [5.0]], (1, 7))
    values = [[0, 1, 2, 3, 4, 4, 9]]
    result = tuning().ResidualReference.fit(reference).scores(values)
    assert result['tail_mean'][0] == pytest.approx((2 * np.log(5 / 3) + 3 * np.log(5 / 2) + np.log(5)) / 7)
    assert result['tail_top2_mean'][0] == pytest.approx((np.log(5) + np.log(5 / 2)) / 2)
    assert result['tail_max'][0] == pytest.approx(np.log(5))


def test_scores_are_finite_for_zero_reference_and_out_of_range_residuals():
    fitted = tuning().ResidualReference.fit(np.zeros((5, 7)))
    result = fitted.scores([np.zeros(7), np.full(7, 1.0e10)])
    for score in result.values():
        assert score.shape == (2,)
        assert np.isfinite(score).all()
    assert result['q95_mean'][0] == 0
    assert result['tail_mean'][1] == pytest.approx(np.log(6))


def test_scoring_does_not_depend_on_other_rows_in_the_batch():
    rng = np.random.default_rng(3)
    fitted = tuning().ResidualReference.fit(rng.uniform(size=(20, 7)))
    inputs = rng.uniform(size=(5, 7))
    bulk = fitted.scores(inputs)
    assert len(bulk) == 7
    for index, item in enumerate(inputs):
        single = fitted.scores(item[None, :])
        for candidate in bulk:
            assert single[candidate][0] == bulk[candidate][index]


def test_raw_mean_matches_the_existing_autoencoder_score():
    values = np.random.default_rng(7).normal(size=(15, 35))
    bundle = autoencoder.fit(values[:10], max_epochs=1)
    fitted = tuning().ResidualReference.fit(autoencoder.sensor_errors(bundle, values[8:10]))
    residuals = autoencoder.sensor_errors(bundle, values[10:])
    np.testing.assert_array_equal(fitted.scores(residuals)['raw_mean'],
                                  autoencoder.score(bundle, values[10:]))


@pytest.mark.parametrize('reference', [np.zeros((0, 7)), np.zeros((2, 6)),
                                       np.full((2, 7), np.inf), np.full((2, 7), -1.0)])
def test_invalid_holdout_residuals_are_rejected(reference):
    with pytest.raises(ValueError):
        tuning().ResidualReference.fit(reference)


@pytest.mark.parametrize('values', [np.full((2, 7), np.nan), np.full((2, 7), 1e308)])
def test_unusable_scoring_residuals_are_rejected(values):
    fitted = tuning().ResidualReference.fit(np.zeros((2, 7)))
    with pytest.raises(ValueError, match='finite'):
        fitted.scores(values)


def validation_tables():
    timeline = pd.DataFrame([
        ('2020-06-02 10:00', 'calibration', 1, 0, ''),
        ('2020-06-02 10:01', 'calibration', 1, 0, ''),
        ('2020-06-05 10:00', 'validation', 1, 1, 'E03'),
        ('2020-06-05 10:01', 'validation', 0, 1, 'E03'),
        ('2020-06-12 15:00', 'validation', 1, 0, ''),
        ('2020-06-22 00:00', 'validation', 1, 0, ''),
        ('2020-07-01 00:00', 'test', 1, 0, ''),
    ], columns=['timestamp', 'split', 'is_valid', 'label', 'event_id'])
    timeline['timestamp'] = pd.to_datetime(timeline.timestamp)

    cal = pd.DataFrame(dict(timestamp=timeline.timestamp.iloc[:2].to_numpy(), score=[0, 10]))
    val = pd.DataFrame(dict(timestamp=timeline.timestamp.iloc[[2, 4, 5]].to_numpy(), score=[20, 9.5, 100]))
    return cal, val, timeline


def test_evaluation_uses_independent_calibration_and_strict_alerts_on_prefix():
    cal, val, timeline = validation_tables()
    result = tuning().evaluate_candidate(cal, val, timeline)
    assert [item['quantile'] for item in result] == [.90, .95, .975, .99, .995]
    q95 = result[1]
    assert q95['threshold'] == 9.5
    assert (q95['total_minutes'], q95['valid_minutes']) == (3, 2)
    assert (q95['ap'], q95['tp'], q95['fp'], q95['f1']) == (1.0, 1, 0, 1.0)
    assert q95['incidents'][0]['total_minutes'] == 2
    assert q95['incidents'][0]['delay_minutes'] == 0.0
    assert result[0]['false_alarm_episodes_per_day'] == 720


def test_evaluation_validates_missing_later_scores_before_cropping():
    cal, val, timeline = validation_tables()
    with pytest.raises(ValueError, match='match valid timeline'):
        tuning().evaluate_candidate(cal, val.iloc[:-1], timeline)


def test_evaluation_rejects_an_incident_minute_at_the_cutoff():
    cal, val, timeline = validation_tables()
    timeline.loc[5, ['label', 'event_id']] = [1, 'E03']
    with pytest.raises(ValueError, match='incident'):
        tuning().evaluate_candidate(cal, val, timeline)


def test_cli_fits_reference_from_chronological_holdout_and_exports_full_scores(tmp_path):
    cal, val, rest = validation_tables()
    train_ts = pd.date_range('2020-05-25', periods=10, freq='min')
    rest = rest.loc[rest.is_valid.eq(1)].copy()
    train = pd.DataFrame(dict(timestamp=train_ts, split='train', is_valid=1, label=0, event_id=''))
    timeline = pd.concat([train, rest], ignore_index=True)
    rng = np.random.default_rng(13)
    values = rng.normal(size=(len(timeline), 35))
    values[8:10] += 17
    values[10:] += 45
    feature_table = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    feature_table.insert(0, 'timestamp', timeline.timestamp)
    features_path = tmp_path / 'features.csv'
    feature_table.to_csv(features_path, index=False, date_format=autoencoder.TIMESTAMP_FORMAT)
    timeline_path = tmp_path / 'timeline.csv'
    timeline.to_csv(timeline_path, index=False, date_format=autoencoder.TIMESTAMP_FORMAT)
    reference_path = tmp_path / 'train_reference_features.csv'
    feature_table.iloc[:10].to_csv(reference_path, index=False, date_format=autoencoder.TIMESTAMP_FORMAT)

    # Fit the real baseline model and export scores via its existing entry point.
    model_dir = tmp_path / 'model'
    legacy_dir = tmp_path / 'legacy'
    detector_args = ['--features', str(features_path), '--timeline', str(timeline_path),
                     '--model-dir', str(model_dir)]
    autoencoder.main(['fit', *detector_args, '--max-epochs', '1'])
    autoencoder.main(['export', *detector_args, '--out-dir', str(legacy_dir)])

    out = tmp_path / 'out'
    snapshot = tmp_path / 'result.json'
    tuning().main([*detector_args, '--reference-features', str(reference_path),
                   '--baseline-calibration-scores', str(legacy_dir / 'calibration_scores.csv'),
                   '--baseline-validation-scores', str(legacy_dir / 'validation_scores.csv'),
                   '--out-dir', str(out), '--snapshot', str(snapshot)])
    report = json.loads(snapshot.read_text(encoding='utf-8'))
    assert len(report['candidates']) == 7
    assert len(report['candidates']['raw_mean']['operating_points']) == 5
    assert report['reference']['holdout_rows'] == 2
    assert report['reference']['holdout_first_timestamp'] == '2020-05-25T00:08:00'
    bundle = autoencoder.load(model_dir)
    inputs = autoencoder.read_features(features_path).iloc[8:10][FEATURE_COLUMNS].to_numpy()
    expected = np.sort(autoencoder.sensor_errors(bundle, inputs), axis=0)
    with np.load(out / 'residual_reference.npz') as saved:
        assert saved['sensor_names'].tolist() == ANALOG_SENSORS
        np.testing.assert_array_equal(saved['sorted_mse'], expected)
    assert load_scores(out / 'selected_calibration_scores.csv').timestamp.tolist() == cal.timestamp.tolist()
    assert load_scores(out / 'selected_validation_scores.csv').timestamp.tolist() == val.timestamp.tolist()
