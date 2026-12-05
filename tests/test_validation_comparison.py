"""Protect the evaluation boundary and paired comparison from silent leakage."""
import importlib
import json
import subprocess
import sys

import pandas as pd
import pytest


def tables():
    timeline = pd.DataFrame([
        ('2020-06-01T00:05:00', 'calibration', 1, 0, ''),
        ('2020-06-01T00:06:00', 'calibration', 1, 0, ''),
        ('2020-06-05T10:00:00', 'validation', 1, 1, 'E03'),
        ('2020-06-05T10:01:00', 'validation', 0, 1, 'E03'),
        ('2020-06-21T23:59:00', 'validation', 1, 0, ''),
        ('2020-06-22T00:00:00', 'validation', 1, 0, ''),
        ('2020-07-15T14:30:00', 'test', 1, 1, 'E04'),
    ], columns=['timestamp', 'split', 'is_valid', 'label', 'event_id'])
    timeline['timestamp'] = pd.to_datetime(timeline.timestamp)
    cal = pd.DataFrame({'timestamp': timeline.timestamp.iloc[:2].to_numpy(), 'score': [.2, .8]})
    val = pd.DataFrame({'timestamp': timeline.timestamp.iloc[[2, 4, 5]].to_numpy(), 'score': [.9, .3, .95]})
    return cal, val, timeline


def compare(*args, **kwargs):
    return importlib.import_module('src.validation_comparison').compare_validation_periods(*args, **kwargs)


def test_exclusive_cutoff_preserves_threshold_incident_and_original_inputs():
    cal, val, timeline = tables()
    original = timeline.copy(deep=True)
    result = compare(cal, val, timeline, '2020-06-22T00:00:00', [.5])
    full, short = result['reports']
    assert full['threshold'] == short['threshold'] == .5
    assert (full['valid_minutes'], short['valid_minutes']) == (3, 2)
    assert (full['total_minutes'], short['total_minutes']) == (4, 3)
    assert (full['fp'], short['fp']) == (1, 0)
    assert full['ap'] == .5 and short['ap'] == 1.0
    assert full['f1'] == pytest.approx(2 / 3) and short['f1'] == 1.0
    assert short['valid_days'] == pytest.approx(2 / 1440)
    assert short['incidents_total'] == short['incidents_detected'] == 1
    assert short['incidents'][0]['total_minutes'] == 2
    assert short['incidents'][0]['delay_minutes'] == 0.0
    pd.testing.assert_frame_equal(timeline, original)


def test_missing_excluded_score_is_rejected_before_cutting():
    cal, val, timeline = tables()
    with pytest.raises(ValueError, match='match valid timeline'):
        compare(cal, val.iloc[:-1], timeline, '2020-06-22T00:00:00', [.5])


def test_corrupt_excluded_timeline_row_is_rejected_before_cutting():
    cal, val, timeline = tables()
    timeline.loc[5, 'is_valid'] = 2
    with pytest.raises(ValueError):
        compare(cal, val, timeline, '2020-06-22T00:00:00', [.5])


def test_cutoff_must_retain_even_invalid_incident_minutes():
    cal, val, timeline = tables()
    with pytest.raises(ValueError, match='incident'):
        compare(cal, val, timeline, '2020-06-05T10:01:00', [.5])


@pytest.mark.parametrize('cutoff', ['NaT', '2020-06-01', '2020-07-02',
    '2020-06-22T00:00:01', '2020-06-22T00:00:00+07:00'])
def test_invalid_cutoff_is_rejected(cutoff):
    cal, val, timeline = tables()
    with pytest.raises(ValueError):
        compare(cal, val, timeline, cutoff, [.5])


def test_calibration_alignment_is_required():
    cal, val, timeline = tables()
    with pytest.raises(ValueError, match='match valid timeline'):
        compare(cal.iloc[:1], val, timeline, '2020-06-22', [.5])


def test_cli_writes_comparison_and_provenance(tmp_path):
    cal, val, timeline = tables()
    for name, frame in [('calibration', cal), ('validation', val), ('timeline', timeline)]:
        frame.to_csv(tmp_path / f'{name}.csv', index=False, date_format='%Y-%m-%dT%H:%M:%S')
    out = tmp_path / 'report'
    subprocess.run([sys.executable, '-m', 'src.validation_comparison',
        '--calibration-scores', str(tmp_path / 'calibration.csv'),
        '--validation-scores', str(tmp_path / 'validation.csv'),
        '--timeline', str(tmp_path / 'timeline.csv'), '--validation-end', '2020-06-22',
        '--quantiles', '.5', '--out-dir', str(out)], check=True, capture_output=True, text=True)
    report = json.loads((out / 'comparison.json').read_text())
    csv = pd.read_csv(out / 'comparison.csv')
    assert len(csv) == 2 and csv.fp.tolist() == [1, 0]
    assert report['test_scored'] is False
    assert report['calibration_valid_minutes'] == 2
    assert len(report['inputs']['timeline']['sha256']) == 64
