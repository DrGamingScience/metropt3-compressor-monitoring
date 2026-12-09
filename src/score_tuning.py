"""Compare reconstruction-error scores on the fixed pre-June-22 validation window."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import sklearn
import torch

from src import autoencoder
from src.audit import ANALOG_SENSORS, get_split_boundaries, read_protocol_from_summary
from src.evaluate import (
    TIMELINE_COLUMNS, TIMESTAMP_FORMAT, align_split, compute_quantile_threshold,
    evaluate_split, load_scores,
)
from src.features import FEATURE_COLUMNS


VALIDATION_START = pd.Timestamp('2020-06-05')
VALIDATION_END = pd.Timestamp('2020-06-22')
QUANTILES = (.90, .95, .975, .99, .995)
BUDGETS = (1, 5, 10)
DENOMINATOR_FLOOR = 1e-12


def _residual_matrix(values):
    errors = np.asarray(values, dtype=np.float64)
    if (errors.ndim != 2 or errors.shape[1] != len(ANALOG_SENSORS)
            or not np.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError('expected seven columns of finite, nonnegative sensor MSEs')
    return errors


@dataclass(frozen=True)
class ResidualReference:
    """Holdout statistics in the existing sensor order."""

    sorted_mse: np.ndarray
    sensor_q95: np.ndarray
    q95_denominator: np.ndarray

    @classmethod
    def fit(cls, holdout_mse):
        errors = _residual_matrix(holdout_mse)
        if not len(errors):
            raise ValueError('residual reference requires a nonempty holdout')
        q95 = np.quantile(errors, .95, axis=0)
        return cls(np.sort(errors, axis=0), q95, np.maximum(q95, DENOMINATOR_FLOOR))

    def scores(self, sensor_mse):
        """Apply the fixed transforms independently to each scored row."""
        errors = _residual_matrix(sensor_mse)
        n = len(self.sorted_mse)
        right_ranks = np.column_stack([
            np.searchsorted(column, values, side='right')
            for column, values in zip(self.sorted_mse.T, errors.T)
        ])
        surprise = -np.log((n - right_ranks + 1) / (n + 1))
        with np.errstate(over='ignore'):
            result = {'raw_mean': errors.mean(axis=1)}
            for name, transformed in [('q95', errors / self.q95_denominator),
                                      ('tail', surprise)]:
                highest_two = np.partition(transformed, -2, axis=1)[:, -2:]
                result[f'{name}_mean'] = transformed.mean(axis=1)
                result[f'{name}_top2_mean'] = highest_two.mean(axis=1)
                result[f'{name}_max'] = transformed.max(axis=1)
        if not all(np.isfinite(scores).all() for scores in result.values()):
            raise ValueError('transformed scores must be finite')
        return result


def _resolve_validation_window(features_path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    protocol = read_protocol_from_summary(features_path)
    if protocol == 'legacy':
        return VALIDATION_START, VALIDATION_END
    bounds = get_split_boundaries(protocol)['validation']
    return bounds['start'], bounds['end']


def evaluate_candidate(
    calibration,
    validation,
    timeline,
    validation_start: pd.Timestamp = VALIDATION_START,
    validation_end: pd.Timestamp = VALIDATION_END,
):
    """Align full inputs, then evaluate only the fixed validation period."""
    align_split(calibration, timeline, 'calibration')
    aligned = align_split(validation, timeline, 'validation')
    in_period = aligned.timestamp.ge(validation_start) & aligned.timestamp.lt(validation_end)
    if aligned.loc[~in_period, 'label'].eq(1).any():
        raise ValueError('validation crop would remove incident minutes')
    period = aligned.loc[in_period]
    period_scores = period.loc[period.is_valid.eq(1), ['timestamp', 'score']]
    if period_scores.empty:
        raise ValueError('validation period requires at least one valid minute')
    reports = []
    for quantile in QUANTILES:
        threshold = compute_quantile_threshold(calibration, quantile)
        report = evaluate_split(period_scores, period[TIMELINE_COLUMNS], 'validation', threshold)
        report['quantile'] = quantile
        reports.append(report)
    return reports


def _best_point(points):
    return max(points, key=lambda point: (point['f1'], -point['false_alarm_episodes_per_day']))


def _summarize_candidate(reports):
    point_fields = ('quantile', 'threshold', 'precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'tn',
                    'total_episodes', 'false_alarm_episodes', 'false_alarm_episodes_per_day',
                    'incidents_detected')
    points = []
    for report in reports:
        point = {key: report[key] for key in point_fields}
        point['incidents'] = [
            {key: event[key] for key in ('event_id', 'detected', 'first_alert_timestamp', 'delay_minutes')}
            for event in report['incidents']
        ]
        points.append(point)
    budget_summary = {}
    for budget in BUDGETS:
        feasible = [point for point in points if point['false_alarm_episodes_per_day'] <= budget]
        detected = [point for point in feasible if point['incidents_detected']]
        budget_summary[str(budget)] = {
            'feasible_quantiles': [point['quantile'] for point in feasible],
            'best_f1_quantile': _best_point(feasible)['quantile'] if feasible else None,
            'best_f1_detecting_quantile': _best_point(detected)['quantile'] if detected else None,
        }
    return {
        'ap': reports[0]['ap'],
        'best_f1_quantile': _best_point(points)['quantile'],
        'operating_points': points,
        'false_alarm_episodes_per_valid_day_budgets': budget_summary,
    }


def _file_info(path):
    return {'path': path.as_posix(), 'sha256': autoencoder._sha256(path)}


def _load_holdout(features, timeline, reference_features, config, bundle):
    canonical_reference = autoencoder.reference_rows(features, timeline).reset_index(drop=True)
    if not canonical_reference.equals(reference_features):
        raise ValueError('reference features do not match the canonical normal train rows')
    cut = int(len(reference_features) * .8)
    training = bundle['training']
    if (cut < 1 or cut != training['optimization_rows']
            or len(reference_features) - cut != training['holdout_rows']):
        raise ValueError('chronological reference split does not match the saved model')
    holdout = reference_features.iloc[cut:]
    saved_reference = config['reference_set']
    boundaries = (
        (reference_features.timestamp.iloc[0], saved_reference['first_timestamp']),
        (reference_features.timestamp.iloc[cut - 1], saved_reference['optimization_last_timestamp']),
        (holdout.timestamp.iloc[0], saved_reference['holdout_first_timestamp']),
        (holdout.timestamp.iloc[-1], saved_reference['last_timestamp']),
    )
    if (len(reference_features) != saved_reference['n_rows']
            or any(current != pd.Timestamp(saved) for current, saved in boundaries)):
        raise ValueError('reference time boundaries do not match the saved model')
    return holdout


def _score_frames(reference, bundle, rows):
    errors = autoencoder.sensor_errors(bundle, rows[FEATURE_COLUMNS].to_numpy())
    return {
        candidate: pd.DataFrame({'timestamp': rows.timestamp.to_numpy(), 'score': scores})
        for candidate, scores in reference.scores(errors).items()
    }


def _baseline_check(computed, saved, timeline, split):
    align_split(saved, timeline, split)
    align_split(computed, timeline, split)
    expected = saved.score.to_numpy()
    observed = computed.score.to_numpy()
    if not np.allclose(observed, expected, rtol=1e-12, atol=1e-15):
        raise ValueError(f'recomputed raw mean does not match saved {split} baseline scores')
    return {'rows': len(computed), 'max_absolute_difference': float(np.max(np.abs(observed - expected)))}


def _select_candidate(candidates):
    # Resolve a F1 tie by higher AP, then fewer false alarm episodes per valid day.
    def rank(item):
        _, candidate = item
        best = _best_point(candidate['operating_points'])
        return (best['f1'], candidate['ap'], -best['false_alarm_episodes_per_day'])

    return max(candidates.items(), key=rank)[0]


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('features', 'timeline', 'reference-features', 'model-dir',
                 'baseline-calibration-scores', 'baseline-validation-scores', 'out-dir', 'snapshot'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    command_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(command_args)

    config_path = args.model_dir / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    input_names = ('features', 'timeline', 'reference_features',
                   'baseline_calibration_scores', 'baseline_validation_scores')
    inputs = {name: _file_info(getattr(args, name)) for name in input_names}
    for name in ('features', 'timeline'):
        if inputs[name]['sha256'] != config['source'][f'{name}_sha256']:
            raise ValueError(f'{name} hash does not match the saved model')
    feature_metadata = args.features.parent / 'feature_summary.json'
    if feature_metadata.exists():
        inputs['feature_summary'] = _file_info(feature_metadata)

    features, timeline = autoencoder.read_tables(args.features, args.timeline)
    reference_features = autoencoder.read_features(args.reference_features)
    bundle = autoencoder.load(args.model_dir)
    holdout = _load_holdout(features, timeline, reference_features, config, bundle)
    reference = ResidualReference.fit(
        autoencoder.sensor_errors(bundle, holdout[FEATURE_COLUMNS].to_numpy())
    )
    frames = {}
    baseline_checks = {}
    for split in ('calibration', 'validation'):
        rows = autoencoder._selected_rows(features, timeline,
                                          timeline.split.eq(split) & timeline.is_valid.eq(1))
        frames[split] = _score_frames(reference, bundle, rows)
        saved = load_scores(getattr(args, f'baseline_{split}_scores'))
        baseline_checks[split] = _baseline_check(frames[split]['raw_mean'], saved, timeline, split)

    val_start, val_end = _resolve_validation_window(args.features)
    candidates = {}
    for candidate, calibration in frames['calibration'].items():
        reports = evaluate_candidate(
            calibration,
            frames['validation'][candidate],
            timeline,
            validation_start=val_start,
            validation_end=val_end,
        )
        candidates[candidate] = _summarize_candidate(reports)
    selected = _select_candidate(candidates)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reference_path = args.out_dir / 'residual_reference.npz'
    np.savez_compressed(reference_path, sensor_names=ANALOG_SENSORS, sorted_mse=reference.sorted_mse,
                        sensor_q95=reference.sensor_q95, q95_denominator=reference.q95_denominator)
    selected_paths = {}
    for split in ('calibration', 'validation'):
        path = args.out_dir / f'selected_{split}_scores.csv'
        frames[split][selected].to_csv(path, index=False, date_format=TIMESTAMP_FORMAT)
        selected_paths[split] = _file_info(path)

    baseline_validation = frames['validation']['raw_mean']
    period_timestamps = baseline_validation.loc[
        baseline_validation.timestamp.ge(val_start)
        & baseline_validation.timestamp.lt(val_end), 'timestamp'
    ]
    repo_dir = Path(__file__).resolve().parents[1]
    code_paths = ('src/score_tuning.py', 'src/autoencoder.py', 'src/audit.py',
                  'src/evaluate.py', 'src/features.py', 'requirements.txt')
    report = {
        'experiment': 'exploratory autoencoder score comparison',
        'test_scored': False,
        'alert_rule': 'score > independent calibration quantile',
        'quantiles': QUANTILES,
        'episode_budgets_per_valid_day': BUDGETS,
        'calibration_valid_minutes': len(frames['calibration']['raw_mean']),
        'baseline_checks': baseline_checks,
        'validation': {
            'start_inclusive': val_start.strftime(TIMESTAMP_FORMAT),
            'end_exclusive': val_end.strftime(TIMESTAMP_FORMAT),
            'valid_minutes': reports[0]['valid_minutes'],
            'total_minutes': reports[0]['total_minutes'],
            'valid_days': reports[0]['valid_days'],
            'june12_valid_minutes': int(period_timestamps.dt.normalize().eq('2020-06-12').sum()),
            'incidents': [
                {key: event[key] for key in ('event_id', 'start', 'end', 'total_minutes', 'valid_minutes')}
                for event in reports[0]['incidents']
            ],
        },
        'reference': {
            'total_rows': len(reference_features),
            'optimization_rows': bundle['training']['optimization_rows'],
            'holdout_rows': len(holdout),
            'holdout_first_timestamp': holdout.timestamp.iloc[0].strftime(TIMESTAMP_FORMAT),
            'holdout_last_timestamp': holdout.timestamp.iloc[-1].strftime(TIMESTAMP_FORMAT),
            'sensor_q95': dict(zip(ANALOG_SENSORS, reference.sensor_q95.tolist())),
            'q95_denominator': dict(zip(ANALOG_SENSORS, reference.q95_denominator.tolist())),
            'q95_denominator_floor': DENOMINATOR_FLOOR,
            'empirical_reference': _file_info(reference_path),
        },
        'candidates': candidates,
        'selected_candidate': {
            'name': selected,
            'selection_rule': 'highest observed validation F1, then higher AP and lower false-alarm rate',
            'quantile': candidates[selected]['best_f1_quantile'],
            'scores': selected_paths,
        },
        'inputs': inputs,
        'model': {
            'config': _file_info(config_path),
            'weights': _file_info(args.model_dir / config['artifact']['filename']),
            'scaler': _file_info(args.model_dir / config['scaler_artifact']['filename']),
            'training_git_commit': config['git_commit'],
            'training_seed': bundle['training']['seed'],
            'best_epoch': bundle['training']['best_epoch'],
            'training_environment': config['library_versions'],
        },
        'code': {
            'git_commit_at_run': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=repo_dir, text=True).strip(),
            'sha256': {path: autoencoder._sha256(repo_dir / path) for path in code_paths},
        },
        'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
            'torch': str(torch.__version__), 'inference_device': 'cpu', 'random_seed': None,
        },
        'command': [Path(sys.executable).as_posix(), '-m', 'src.score_tuning', *command_args],
    }
    _write_json(args.snapshot, report)
    print(pd.DataFrame([
        {'candidate': name, 'ap': summary['ap'], **_best_point(summary['operating_points'])}
        for name, summary in candidates.items()
    ])[['candidate', 'ap', 'quantile', 'precision', 'recall', 'f1',
        'false_alarm_episodes_per_day']].to_string(index=False))
    return report


if __name__ == '__main__':
    main()
