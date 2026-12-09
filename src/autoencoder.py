"""Reconstruction detector for #7. Run ``python -m src.autoencoder --help``."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from src.audit import ANALOG_SENSORS, assign_split, read_protocol_from_summary
from src.features import FEATURE_COLUMNS, get_reference_train_mask


TIMESTAMP_FORMAT = '%Y-%m-%dT%H:%M:%S'
DEFAULTS = dict(max_epochs=200, patience=15, min_delta=1e-6, seed=42)


class Autoencoder(nn.Module):
    """Compress 35 standardized features into a configurable bottleneck and decode."""

    def __init__(self, latent_dim=8):
        super().__init__()
        if type(latent_dim) is not int or latent_dim < 1:
            raise ValueError('latent_dim must be a positive integer')
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(35, 24, dtype=torch.float64), nn.ReLU(),
            nn.Linear(24, latent_dim, dtype=torch.float64), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 24, dtype=torch.float64), nn.ReLU(),
            nn.Linear(24, 35, dtype=torch.float64),
        )

    def forward(self, values):
        return self.decoder(self.encoder(values))


@contextmanager
def _cpu_execution():
    """Bound runtime settings to this call, preserving the caller's RNG state."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]), threadpool_limits(limits=1):
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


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
    timeline = pd.read_csv(timeline_path, dtype={'split': str, 'event_id': str})
    if list(timeline.columns) != ['timestamp', 'split', 'is_valid', 'label', 'event_id']:
        raise ValueError('invalid timeline schema')
    _timestamps(timeline)
    if not timeline[['is_valid', 'label']].isin([0, 1]).all().all():
        raise ValueError('timeline flags must be 0 or 1')
    expected = assign_split(timeline.timestamp, protocol=read_protocol_from_summary(features_path))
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
    return _selected_rows(features, timeline, get_reference_train_mask(timeline))


def _values(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 35 or not np.isfinite(X).all():
        raise ValueError('expected a finite matrix with 35 columns')
    return X


def fit(X, max_epochs=200, patience=15, min_delta=1e-6, seed=42, verbose=False,
        *, latent_dim=8, weight_decay=0.0, device='cpu'):
    """Last 20% of sorted clean train is held out for MSE early stopping.

    Fit StandardScaler exclusively on the optimization subset. Train with
    minibatch Adam and restore the state with lowest held-out MSE.
    """
    X = _values(X)
    if len(X) < 2 or max_epochs < 1 or patience < 1 or not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError('need at least two reference rows and positive epoch/patience limits')
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    device = torch.device(device)
    cut = max(1, int(len(X) * 0.8))
    scaler = StandardScaler().fit(X[:cut])
    train = torch.as_tensor(scaler.transform(X[:cut]), dtype=torch.float64, device=device)
    holdout = torch.as_tensor(scaler.transform(X[cut:]), dtype=torch.float64, device=device)
    best_loss, stop_best_loss, best_epoch, stale = np.inf, np.inf, 0, 0
    history, train_history = [], []
    with _cpu_execution():
        torch.random.default_generator.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        # Match the CPU initialization and minibatch order across training devices.
        with torch.device('cpu'):
            model = Autoencoder(latent_dim)
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
        criterion = nn.MSELoss()
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = torch.randperm(cut, generator=generator, device='cpu')
            total_loss = 0.0
            for indices in order.split(256):
                batch = train[indices.to(device)]
                optimizer.zero_grad(set_to_none=True)
                batch_loss = criterion(model(batch), batch)
                batch_loss.backward()
                optimizer.step()
                total_loss += batch_loss.item() * len(batch)
            model.eval()
            with torch.inference_mode():
                loss = criterion(model(holdout), holdout).item()
            if not np.isfinite(loss):
                raise ValueError('training produced a non-finite reconstruction loss')
            history.append(loss)
            train_history.append(total_loss / cut)
            if loss < best_loss:
                best_loss, best_state, best_epoch = loss, deepcopy(model.state_dict()), epoch
            if loss < stop_best_loss - min_delta:
                stop_best_loss = loss
                stale = 0
            else:
                stale += 1
            if verbose and (epoch == 1 or epoch % 10 == 0 or stale >= patience):
                print(f'epoch {epoch}: train MSE={train_history[-1]:.6g}, holdout MSE={loss:.6g}', flush=True)
            if stale >= patience:
                break
        model.load_state_dict(best_state)
        model.eval()
    return {'model': model, 'scaler': scaler, 'training': {
        'optimization_rows': cut, 'holdout_rows': len(X) - cut,
        'best_epoch': best_epoch, 'epochs_run': len(history),
        'best_holdout_mse': best_loss, 'holdout_mse': history, 'train_mse': train_history,
        'seed': seed, 'max_epochs': max_epochs, 'patience': patience, 'min_delta': min_delta,
        'weight_decay': float(weight_decay),
    }}


def sensor_errors(bundle, X):
    """Mean squared standardized error per sensor over its five features."""
    X = _values(X)
    if not len(X):
        return np.empty((0, 7))
    scaled = bundle['scaler'].transform(X)
    with _cpu_execution(), torch.inference_mode():
        model = bundle['model']
        model.eval()
        device = next(model.parameters()).device
        inputs = torch.as_tensor(scaled, dtype=torch.float64, device=device)
        reconstruction = model(inputs).cpu().numpy()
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
    artifact_id = uuid.uuid4().hex
    artifact = model_dir / f'weights-{artifact_id}.pt'
    scaler_path = model_dir / f'scaler-{artifact_id}.json'
    torch.save({key: tensor.cpu() for key, tensor in bundle['model'].state_dict().items()}, artifact)
    scaler = bundle['scaler']
    scaler_path.write_text(json.dumps({
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'var': scaler.var_.tolist(), 'n_samples_seen': int(scaler.n_samples_seen_),
    }, allow_nan=False) + '\n', encoding='utf-8')
    config = {
        **metadata, 'detector': 'autoencoder', 'framework': 'pytorch', 'format_version': 2,
        'architecture': [35, 24, bundle['model'].latent_dim, 24, 35], 'dtype': 'float64', 'device': 'cpu',
        'feature_columns': FEATURE_COLUMNS, 'window_minutes': 5,
        'preprocessing': 'StandardScaler fitted on the first 80% of clean reference train',
        'score': 'mean squared standardized reconstruction error; higher = more anomalous',
        'optimizer': {'name': 'Adam', 'lr': 0.001, 'batch_size': 256,
                      'weight_decay': bundle['training'].get('weight_decay', 0.0)},
        'activation': 'ReLU hidden, linear output', 'training': bundle['training'],
        'library_versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
                             'torch': str(torch.__version__)},
        'artifact': {'filename': artifact.name, 'sha256': _sha256(artifact)},
        'scaler_artifact': {'filename': scaler_path.name, 'sha256': _sha256(scaler_path)},
        'scoring_command': f'python -m src.autoencoder score --features FEATURES.csv '
                           f'--model-dir "{model_dir}" --out SCORES.csv',
    }
    temporary = model_dir / f'config-{uuid.uuid4().hex}.tmp'
    temporary.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, model_dir / 'config.json')
    return config


def load(model_dir):
    """Restore CPU weights and the exact saved scaler statistics."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    if config.get('framework') != 'pytorch' or config.get('format_version') != 2:
        raise ValueError('unsupported artifact format; refit with the PyTorch implementation')
    if config['feature_columns'] != FEATURE_COLUMNS or config['window_minutes'] != 5:
        raise ValueError('incompatible feature schema or window')
    architecture = config.get('architecture')
    if (not isinstance(architecture, list) or len(architecture) != 5
            or architecture[:2] != [35, 24] or architecture[3:] != [24, 35]):
        raise ValueError('incompatible autoencoder architecture')
    saved_release = config['library_versions']['torch'].split('+')[0]
    if saved_release != str(torch.__version__).split('+')[0]:
        raise ValueError('PyTorch version mismatch; use the artifact environment')
    for key in ['artifact', 'scaler_artifact']:
        filename = config[key]['filename']
        if Path(filename).name != filename:
            raise ValueError('artifact filename must be local to model directory')
        if _sha256(model_dir / filename) != config[key]['sha256']:
            raise ValueError('artifact checksum mismatch')
    stats = json.loads((model_dir / config['scaler_artifact']['filename']).read_text(encoding='utf-8'))
    scaler = StandardScaler()
    scaler.mean_, scaler.var_, scaler.scale_ = [np.asarray(stats[key], dtype=float)
                                               for key in ['mean', 'var', 'scale']]
    scaler.n_features_in_, scaler.n_samples_seen_ = 35, stats['n_samples_seen']
    with _cpu_execution():
        model = Autoencoder(architecture[2])
        state = torch.load(model_dir / config['artifact']['filename'], map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        model.eval()
    return {'model': model, 'scaler': scaler, 'training': config['training']}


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
        bundle = fit(train[FEATURE_COLUMNS].to_numpy(), max_epochs=args.max_epochs,
                     patience=args.patience, verbose=True)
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
