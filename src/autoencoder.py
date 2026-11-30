"""Reconstruction detector for #7. Run ``python -m src.autoencoder --help``."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.audit import ANALOG_SENSORS, INCIDENTS, assign_split


FEATURE_COLUMNS = [f'{sensor}_{stat}' for sensor in ANALOG_SENSORS
                   for stat in ['mean', 'std', 'min', 'max', 'slope']]
TIMESTAMP_FORMAT = '%Y-%m-%dT%H:%M:%S'
DEFAULTS = dict(max_epochs=200, patience=15, min_delta=1e-6, seed=42)


def _timestamps(frame):
    frame['timestamp'] = pd.to_datetime(frame['timestamp'], format=TIMESTAMP_FORMAT, errors='raise')
    ts = frame['timestamp']
    if ts.isna().any() or ts.duplicated().any() or not ts.is_monotonic_increasing:
        raise ValueError('timestamps must be finite, unique and sorted ascending')
    if not ts.eq(ts.dt.floor('min')).all():
        raise ValueError('timestamps must lie on the minute grid')
    return frame


def read_features(path):
    summary_path = Path(path).parent / 'feature_summary.json'
    if summary_path.exists():
        config = json.loads(summary_path.read_text(encoding='utf-8'))['config']
        if config['window_minutes'] != 5 or config['stride_minutes'] != 1:
            raise ValueError('expected 5-minute windows at 1-minute stride')
    frame = pd.read_csv(path)
    if list(frame.columns) != ['timestamp'] + FEATURE_COLUMNS:
        raise ValueError('feature schema must be timestamp followed by the ordered 35 features')
    _timestamps(frame)
    if not np.isfinite(frame[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError('features must be finite')
    return frame


def read_tables(features_path, timeline_path):
    features = read_features(features_path)
    timeline = pd.read_csv(timeline_path)
    if list(timeline.columns) != ['timestamp', 'split', 'is_valid', 'label', 'event_id']:
        raise ValueError('invalid timeline schema')
    _timestamps(timeline)
    if not timeline[['is_valid', 'label']].isin([0, 1]).all().all():
        raise ValueError('timeline flags must be 0 or 1')
    expected = assign_split(timeline.timestamp)
    if not timeline.split.isin(['train', 'calibration', 'validation', 'test']).all():
        raise ValueError('unknown split')
    if not timeline.split.eq(expected).all():
        raise ValueError('timeline splits disagree with the shared temporal boundaries')
    return features, timeline


def _selected_rows(features, timeline, mask):
    wanted = timeline.loc[mask, 'timestamp']
    rows = features.loc[features.timestamp.isin(wanted)].copy()
    if len(rows) != len(wanted):
        raise ValueError('selected timeline has missing feature rows')
    return rows


def reference_rows(features, timeline):
    """Use the fixed benchmark window and closed incident endpoints."""
    mask = timeline.split.eq('train') & timeline.is_valid.eq(1) & timeline.label.eq(0)
    for event in ['E01', 'E02']:
        start, end = pd.Timestamp(INCIDENTS[event]['start']), pd.Timestamp(INCIDENTS[event]['end'])
        mask &= ~((timeline.timestamp > start) &
                  (timeline.timestamp - pd.Timedelta(minutes=5) <= end))
    return _selected_rows(features, timeline, mask)


def _values(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 35 or not np.isfinite(X).all():
        raise ValueError('expected a finite matrix with 35 columns')
    return X


def fit(X, max_epochs=200, patience=15, min_delta=1e-6, seed=42):
    """Last 20% of sorted clean train is held out for MSE early stopping.

    StandardScaler is fitted exclusively on the optimization subset. Each
    partial_fit call performs one Adam epoch. Restore the epoch with lowest
    held-out MSE before returning. CPU BLAS uses one thread for reproducibility.
    """
    X = _values(X)
    if len(X) < 2 or max_epochs < 1 or patience < 1 or min_delta < 0:
        raise ValueError('need at least two reference rows and positive epoch/patience limits')
    cut = max(1, int(len(X) * 0.8))
    scaler = StandardScaler().fit(X[:cut])
    train, holdout = scaler.transform(X[:cut]), scaler.transform(X[cut:])
    model = MLPRegressor(hidden_layer_sizes=(24, 8, 24), activation='relu',
                         solver='adam', alpha=0.0, batch_size=min(256, cut),
                         learning_rate_init=0.001, random_state=seed, shuffle=True)
    best_loss, best_model, best_epoch, stale = np.inf, None, 0, 0
    history = []
    with threadpool_limits(limits=1):
        for epoch in range(1, max_epochs + 1):
            model.partial_fit(train, train)
            loss = float(np.mean((model.predict(holdout) - holdout) ** 2))
            if not np.isfinite(loss):
                raise ValueError('training produced a non-finite reconstruction loss')
            history.append(loss)
            improvement = best_loss - loss
            stale += 1
            if loss < best_loss:
                best_loss, best_model, best_epoch = loss, deepcopy(model), epoch
            if improvement > min_delta:
                stale = 0
            if stale >= patience:
                break
    return {'model': best_model, 'scaler': scaler, 'training': {
        'optimization_rows': cut, 'holdout_rows': len(X) - cut,
        'best_epoch': best_epoch, 'epochs_run': len(history),
        'best_holdout_mse': best_loss, 'holdout_mse': history,
        'seed': seed, 'max_epochs': max_epochs, 'patience': patience, 'min_delta': min_delta,
    }}


def sensor_errors(bundle, X):
    """Mean squared standardized error per sensor over its five features."""
    X = _values(X)
    if not len(X):
        return np.empty((0, 7))
    scaled = bundle['scaler'].transform(X)
    with threadpool_limits(limits=1):
        reconstruction = bundle['model'].predict(scaled)
    errors = ((scaled - reconstruction) ** 2).reshape(-1, 7, 5).mean(axis=2)
    if not np.isfinite(errors).all():
        raise ValueError('reconstruction errors must be finite')
    return errors


def score(bundle, X):
    """Mean squared standardized reconstruction error, higher is anomalous."""
    return sensor_errors(bundle, X).mean(axis=1)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(bundle, model_dir, metadata):
    """Publish config last, so interrupted saves preserve the previous model."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / f'model-{uuid.uuid4().hex}.joblib'
    joblib.dump(bundle, artifact)
    config = {
        **metadata, 'detector': 'autoencoder', 'architecture': [35, 24, 8, 24, 35],
        'feature_columns': FEATURE_COLUMNS, 'window_minutes': 5,
        'preprocessing': 'StandardScaler fitted on the first 80% of clean reference train',
        'score': 'mean squared standardized reconstruction error; higher = more anomalous',
        'model_params': bundle['model'].get_params(), 'training': bundle['training'],
        'library_versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
                             'joblib': joblib.__version__},
        'artifact': {'filename': artifact.name, 'sha256': _sha256(artifact)},
        'scoring_command': f'python -m src.autoencoder score --features FEATURES.csv '
                           f'--model-dir "{model_dir}" --out SCORES.csv',
    }
    temporary = model_dir / f'config-{uuid.uuid4().hex}.tmp'
    temporary.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, model_dir / 'config.json')
    return config


def load(model_dir):
    """Load only trusted artifacts. Joblib files contain executable pickle data."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    if config['feature_columns'] != FEATURE_COLUMNS or config['window_minutes'] != 5:
        raise ValueError('incompatible feature schema or window')
    if config['library_versions']['scikit-learn'] != sklearn.__version__:
        raise ValueError('scikit-learn version mismatch; use the artifact environment')
    filename = config['artifact']['filename']
    if Path(filename).name != filename:
        raise ValueError('artifact filename must be local to model directory')
    artifact = model_dir / filename
    if _sha256(artifact) != config['artifact']['sha256']:
        raise ValueError('artifact checksum mismatch')
    return joblib.load(artifact)


def _write_scores(bundle, rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'timestamp': rows.timestamp.dt.strftime(TIMESTAMP_FORMAT),
                  'score': score(bundle, rows[FEATURE_COLUMNS].to_numpy())}).to_csv(path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['fit', 'export', 'score', 'explain']:
        command = sub.add_parser(name)
        command.add_argument('--features', type=Path, required=True)
        command.add_argument('--model-dir', type=Path, required=True)
        if name in ['fit', 'export']:
            command.add_argument('--timeline', type=Path, required=True)
        if name == 'fit':
            command.add_argument('--max-epochs', type=int, default=DEFAULTS['max_epochs'])
            command.add_argument('--patience', type=int, default=DEFAULTS['patience'])
        elif name == 'export':
            command.add_argument('--out-dir', type=Path, required=True)
        else:
            command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ['fit', 'export']:
        features, timeline = read_tables(args.features, args.timeline)
    else:
        features = read_features(args.features)
    if args.command == 'fit':
        train = reference_rows(features, timeline)
        bundle = fit(train[FEATURE_COLUMNS].to_numpy(), max_epochs=args.max_epochs, patience=args.patience)
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                             capture_output=True, text=True, check=True)
        meta = {'git_commit': git.stdout.strip(), 'source': {
            'features': str(args.features), 'features_sha256': _sha256(args.features),
            'timeline': str(args.timeline), 'timeline_sha256': _sha256(args.timeline)},
            'reference_set': {'n_rows': len(train),
                              'first_timestamp': train.timestamp.iloc[0].strftime(TIMESTAMP_FORMAT),
                              'last_timestamp': train.timestamp.iloc[-1].strftime(TIMESTAMP_FORMAT),
                              'optimization_last_timestamp': train.timestamp.iloc[
                                  bundle['training']['optimization_rows'] - 1].strftime(TIMESTAMP_FORMAT),
                              'holdout_first_timestamp': train.timestamp.iloc[
                                  bundle['training']['optimization_rows']].strftime(TIMESTAMP_FORMAT)}}
        save(bundle, args.model_dir, meta)
        print(f'Fitted {len(train)} reference rows; best epoch {bundle["training"]["best_epoch"]}')
        return
    bundle = load(args.model_dir)
    if args.command == 'export':
        for split in ['calibration', 'validation']:
            rows = _selected_rows(features, timeline, timeline.split.eq(split) & timeline.is_valid.eq(1))
            _write_scores(bundle, rows, args.out_dir / f'{split}_scores.csv')
            print(f'{split}: {len(rows)} rows')
    elif args.command == 'score':
        _write_scores(bundle, features, args.out)
    else:
        if features.empty:
            raise ValueError('explain requires at least one feature row')
        row = features.iloc[:1]
        errors = sensor_errors(bundle, row[FEATURE_COLUMNS].to_numpy())
        out = pd.DataFrame(errors, columns=ANALOG_SENSORS)
        out.insert(0, 'timestamp', row.timestamp.dt.strftime(TIMESTAMP_FORMAT).to_numpy())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
