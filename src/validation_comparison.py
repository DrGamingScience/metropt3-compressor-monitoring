"""Compare full validation with an earlier exclusive endpoint, without refitting.

The canonical timeline and training/calibration/test splits are not rewritten.
Validate complete score coverage before restricting evaluation to a prefix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from src.evaluate import (
    TIMESTAMP_FORMAT, align_split, compute_quantile_threshold, evaluate_split,
    load_scores, load_timeline,
)


def compare_validation_periods(calibration_scores, validation_scores, timeline,
                               validation_end, quantiles=(.90, .95, .99)):
    """Return paired reports with identical calibration-derived thresholds.

    The prefix must retain every validation incident minute, including invalid
    minutes used to describe event coverage. Full inputs are checked first so
    bad or missing rows beyond the cutoff cannot silently disappear.
    """
    align_split(calibration_scores, timeline, 'calibration')
    aligned = align_split(validation_scores, timeline, 'validation')
    cutoff = pd.Timestamp(validation_end)
    if (pd.isna(cutoff) or cutoff.tzinfo is not None
            or cutoff != cutoff.floor('min')
            or not pd.Timestamp('2020-06-05') < cutoff < pd.Timestamp('2020-07-01')):
        raise ValueError('validation_end must be a naive minute within validation')
    if ((aligned.timestamp >= cutoff) & aligned.label.eq(1)).any():
        raise ValueError('cutoff would remove validation incident minutes')
    short_timeline = aligned.loc[aligned.timestamp < cutoff,
        ['timestamp', 'split', 'is_valid', 'label', 'event_id']].copy()
    if not short_timeline.is_valid.eq(1).any():
        raise ValueError('cutoff leaves no valid validation minutes')
    # Use normalized, strictly aligned scores rather than mutating caller tables.
    full_scores = aligned.loc[aligned.is_valid.eq(1), ['timestamp', 'score']]
    short_scores = full_scores.loc[full_scores.timestamp < cutoff]
    quantiles = tuple(quantiles)
    if not quantiles:
        raise ValueError('at least one quantile is required')
    reports = []
    for quantile in quantiles:
        threshold = compute_quantile_threshold(calibration_scores, quantile)
        for period, scores, period_timeline in [
            ('full_validation', full_scores, timeline),
            ('before_cutoff', short_scores, short_timeline),
        ]:
            report = evaluate_split(scores, period_timeline, 'validation', threshold)
            report.update(period=period, quantile=float(quantile))
            reports.append(report)
    return {
        'experiment': 'validation prefix comparison; not a locked benchmark',
        'validation_end_exclusive': cutoff.strftime(TIMESTAMP_FORMAT),
        'calibration_valid_minutes': len(calibration_scores),
        'canonical_splits_changed': False,
        'test_scored': False,
        'reports': reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-scores', required=True, type=Path)
    parser.add_argument('--validation-scores', required=True, type=Path)
    parser.add_argument('--timeline', required=True, type=Path)
    parser.add_argument('--validation-end', default='2020-06-22T00:00:00')
    parser.add_argument('--quantiles', nargs='+', type=float, default=[.90, .95, .99])
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    report = compare_validation_periods(
        load_scores(args.calibration_scores), load_scores(args.validation_scores),
        load_timeline(args.timeline), args.validation_end, args.quantiles,
    )
    report['inputs'] = {}
    for name, path in [('calibration_scores', args.calibration_scores),
                       ('validation_scores', args.validation_scores), ('timeline', args.timeline)]:
        with path.open('rb') as handle:
            checksum = hashlib.file_digest(handle, 'sha256').hexdigest()
        report['inputs'][name] = {'path': str(path), 'sha256': checksum}
    try:
        report['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent.parent,
            text=True, stderr=subprocess.DEVNULL).strip()
        report['git_dirty'] = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=Path(__file__).resolve().parent.parent,
            text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        report['git_commit'] = None
        report['git_dirty'] = None
    summary = []
    for item in report['reports']:
        row = {k: v for k, v in item.items() if k not in ('episodes', 'incidents')}
        delays = [event['delay_minutes'] for event in item['incidents'] if event['detected']]
        row['max_detected_incident_delay_minutes'] = max(delays) if delays else None
        summary.append(row)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'comparison.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pd.DataFrame(summary).to_csv(args.out_dir / 'comparison.csv', index=False)
    print(pd.DataFrame(summary)[['period', 'quantile', 'valid_minutes', 'ap',
        'precision', 'recall', 'f1', 'false_alarm_episodes_per_day',
        'max_detected_incident_delay_minutes']].to_string(index=False))
    return report


if __name__ == '__main__':
    main()
