"""
src/isolation_forest.py

Isolation Forest detector for MetroPT-3 (issue #5).

The detector reads the per-minute feature table from #3 (``timestamp`` + 35
sensor features in the fixed ``<sensor>_<stat>`` order) and writes a
``timestamp, score`` table where a higher score means a more anomalous row.

Decisions
---------
- Model: ``sklearn.ensemble.IsolationForest`` with one fixed configuration,
  t = 100 trees and psi = 256 samples per tree as recommended by Liu et al.
  (``DEFAULT_CONFIG``) and ``random_state=42``.
- Score: ``-score_samples(X)``. ``score_samples`` returns the opposite of the
  anomaly score from Liu et al. (2008), so negating it gives
  ``s(x, n) = 2^(-E[h(x)] / c(n))`` in ``(0, 1]``, higher = more anomalous.
- No scaler. Each tree picks a split value uniformly between the feature's
  min and max at that node, so per-feature affine rescaling does not change
  the trees or the scores. Fitting only the 35 raw feature columns keeps the
  artifact to a single model file.
- ``contamination`` stays at ``"auto"``. It only sets ``predict()``'s internal
  cutoff, which this project does not use: thresholds come from
  ``calibration_scores.csv`` in #9.

CLI
---
    python -m src.isolation_forest fit    --features F --timeline T --model-dir D
    python -m src.isolation_forest score  --features F --model-dir D --out S.csv
    python -m src.isolation_forest export --features F --timeline T --model-dir D --out-dir O
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from src.audit import ANALOG_SENSORS, INCIDENTS

STATS = ["mean", "std", "min", "max", "slope"]
FEATURE_COLUMNS: List[str] = [f"{s}_{stat}" for s in ANALOG_SENSORS for stat in STATS]

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
WINDOW = pd.Timedelta(minutes=5)
# Incidents whose trailing windows must be excluded from the reference set.
REFERENCE_EXCLUDED_INCIDENTS = ("E01", "E02")

DEFAULT_CONFIG: Dict = {
    "n_estimators": 100,
    "max_samples": 256,
    "max_features": 1.0,
    "bootstrap": False,
    "contamination": "auto",
    "random_state": 42,
}

MODEL_FILENAME = "model.joblib"
CONFIG_FILENAME = "config.json"


# --------------------------------------------------------------------------- #
# I/O and validation
# --------------------------------------------------------------------------- #
def _parse_timestamps(series: pd.Series, name: str) -> pd.Series:
    ts = pd.to_datetime(series, format=TIMESTAMP_FORMAT, errors="coerce")
    if ts.isna().any():
        bad = series[ts.isna()].iloc[0]
        raise ValueError(f"{name}: timestamp {bad!r} is not in {TIMESTAMP_FORMAT} format")
    if ts.duplicated().any():
        raise ValueError(f"{name}: duplicate timestamps found")
    if not ts.is_monotonic_increasing:
        raise ValueError(f"{name}: timestamps must be sorted ascending")
    return ts


def load_features(path: Path) -> pd.DataFrame:
    """Load a feature table and check its schema against the shared spec."""
    df = pd.read_csv(path)
    expected = ["timestamp"] + FEATURE_COLUMNS
    if list(df.columns) != expected:
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        raise ValueError(
            f"{path}: columns do not match the 35-feature schema "
            f"(missing={missing}, extra={extra}, or wrong order)"
        )
    df["timestamp"] = _parse_timestamps(df["timestamp"], str(path))
    values = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: feature table contains NaN or infinite values")
    return df


def load_timeline(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"split": str, "event_id": str})
    required = ["timestamp", "split", "is_valid", "label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: timeline is missing columns {missing}")
    df["timestamp"] = _parse_timestamps(df["timestamp"], str(path))
    return df


def write_scores(timestamps: pd.Series, scores: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {"timestamp": pd.to_datetime(timestamps).dt.strftime(TIMESTAMP_FORMAT), "score": scores}
    )
    out.to_csv(path, index=False, float_format="%.10g")


# --------------------------------------------------------------------------- #
# Reference training set
# --------------------------------------------------------------------------- #
def window_overlaps_incidents(
    timestamps: pd.Series,
    incident_ids: Sequence[str] = REFERENCE_EXCLUDED_INCIDENTS,
    window: pd.Timedelta = WINDOW,
) -> np.ndarray:
    """True where the trailing window ``[t - window, t)`` intersects an incident.

    Incident intervals are closed ``[start, end]``. The window intersects it when
    ``t - window <= end`` and ``t > start``.
    """
    ts = pd.to_datetime(timestamps)
    hit = np.zeros(len(ts), dtype=bool)
    for eid in incident_ids:
        start = pd.Timestamp(INCIDENTS[eid]["start"])
        end = pd.Timestamp(INCIDENTS[eid]["end"])
        hit |= ((ts - window <= end) & (ts > start)).to_numpy()
    return hit


def reference_mask(timeline: pd.DataFrame) -> np.ndarray:
    """Reference training rows: train split, valid, label 0, no E01/E02 overlap."""
    return (
        (timeline["split"] == "train").to_numpy()
        & (timeline["is_valid"] == 1).to_numpy()
        & (timeline["label"] == 0).to_numpy()
        & ~window_overlaps_incidents(timeline["timestamp"])
    )


def rows_for(features: pd.DataFrame, timeline: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Feature rows whose timestamps are selected by ``mask`` on the timeline."""
    wanted = timeline.loc[mask, "timestamp"]
    rows = features[features["timestamp"].isin(wanted)]
    missing = len(wanted) - len(rows)
    if missing:
        raise ValueError(f"{missing} selected timeline rows have no feature row")
    return rows


def split_rows(features: pd.DataFrame, timeline: pd.DataFrame, split: str) -> pd.DataFrame:
    mask = (timeline["split"] == split).to_numpy() & (timeline["is_valid"] == 1).to_numpy()
    return rows_for(features, timeline, mask)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def fit(X: np.ndarray, config: Optional[Dict] = None) -> IsolationForest:
    params = {**DEFAULT_CONFIG, **(config or {})}
    model = IsolationForest(**params)
    model.fit(np.asarray(X, dtype=float))
    return model


def score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Anomaly score, higher = more anomalous."""
    return -model.score_samples(np.asarray(X, dtype=float))


def library_versions() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(model: IsolationForest, model_dir: Path, train: pd.DataFrame, source: Dict) -> Dict:
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / MODEL_FILENAME
    joblib.dump(model, model_path)
    meta = {
        "detector": "isolation_forest",
        "params": model.get_params(),
        "score": "-IsolationForest.score_samples(X); higher = more anomalous",
        "preprocessing": "none (raw 35 feature columns, no scaler)",
        "feature_columns": FEATURE_COLUMNS,
        "reference_set": {
            "rule": "split=train, is_valid=1, label=0, window [t-5min, t) not overlapping E01/E02",
            "n_rows": int(len(train)),
            "first_timestamp": train["timestamp"].min().strftime(TIMESTAMP_FORMAT),
            "last_timestamp": train["timestamp"].max().strftime(TIMESTAMP_FORMAT),
        },
        "source": source,
        "library_versions": library_versions(),
        "model_sha256": _sha256(model_path),
        "fitted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (model_dir / CONFIG_FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load(model_dir: Path) -> IsolationForest:
    model_path = model_dir / MODEL_FILENAME
    meta = json.loads((model_dir / CONFIG_FILENAME).read_text())
    if meta.get("model_sha256") != _sha256(model_path):
        raise ValueError(f"{model_path}: checksum does not match {CONFIG_FILENAME}")
    if meta.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(f"{model_dir}: model was fitted on a different feature schema")
    saved = meta.get("library_versions", {}).get("scikit-learn")
    if saved != sklearn.__version__:
        print(
            f"warning: model saved with scikit-learn {saved}, loading with {sklearn.__version__}",
            file=sys.stderr,
        )
    return joblib.load(model_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_fit(args: argparse.Namespace) -> None:
    features = load_features(args.features)
    timeline = load_timeline(args.timeline)
    train = rows_for(features, timeline, reference_mask(timeline))
    if train.empty:
        raise SystemExit("reference training set is empty; check the timeline splits")
    model = fit(train[FEATURE_COLUMNS].to_numpy())
    source = {
        "features": str(args.features),
        "features_sha256": _sha256(args.features),
        "timeline": str(args.timeline),
        "timeline_sha256": _sha256(args.timeline),
    }
    meta = save(model, args.model_dir, train, source)
    print(f"fitted on {meta['reference_set']['n_rows']} reference rows -> {args.model_dir}")


def cmd_score(args: argparse.Namespace) -> None:
    features = load_features(args.features)
    model = load(args.model_dir)
    write_scores(features["timestamp"], score(model, features[FEATURE_COLUMNS].to_numpy()), args.out)
    print(f"scored {len(features)} rows -> {args.out}")


def cmd_export(args: argparse.Namespace) -> None:
    features = load_features(args.features)
    timeline = load_timeline(args.timeline)
    model = load(args.model_dir)
    for split in ("calibration", "validation"):
        rows = split_rows(features, timeline, split)
        out = args.out_dir / f"{split}_scores.csv"
        write_scores(rows["timestamp"], score(model, rows[FEATURE_COLUMNS].to_numpy()), out)
        print(f"{split}: {len(rows)} rows -> {out}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.isolation_forest", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fit", help="fit on the reference training set and save model + config.json")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("score", help="score every row of a feature table")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("export", help="write calibration_scores.csv and validation_scores.csv")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
