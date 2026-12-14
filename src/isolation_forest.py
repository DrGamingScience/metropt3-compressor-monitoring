"""
src/isolation_forest.py

Isolation Forest detector for MetroPT-3 (issue #5).

The detector reads the per-minute feature table from #3 (``timestamp`` + 35
sensor features in the fixed ``<sensor>_<stat>`` order) and writes a
``timestamp, score`` table where a higher score means a more anomalous row.

Decisions
---------
- Model: ``sklearn.ensemble.IsolationForest`` with one fixed configuration
  (``DEFAULT_PARAMS``): t = 100 trees and psi = 256 samples per tree as
  recommended by Liu et al. (2008), and ``random_state=42``.
- Score: ``-score_samples(X)``. ``score_samples`` returns the opposite of the
  anomaly score from Liu et al. (2008), so negating it gives
  ``s(x, n) = 2^(-E[h(x)] / c(n))`` in ``(0, 1]``, higher = more anomalous.
- No scaler. Each tree picks a split value uniformly between the feature's
  min and max at that node, so per-feature affine rescaling does not change
  the trees or the scores.
- ``contamination`` stays at ``"auto"``. It only sets ``predict()``'s internal
  cutoff, which this project does not use: thresholds come from
  ``calibration_scores.csv`` in #9.
- The benchmark uses 5-minute windows at a 1-minute stride. The reference set
  drops rows whose trailing window touches E01/E02, so a feature table built
  with any other window is rejected (via the sibling ``feature_summary.json``)
  instead of being filtered with the wrong window.

CLI
---
    python -m src.isolation_forest fit    --features F --timeline T --model-dir D [--seed 42]
    python -m src.isolation_forest export --features F --timeline T --model-dir D --out-dir O
    python -m src.isolation_forest score  --features F --model-dir D --out S.csv
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from src.audit import assign_split, read_protocol_from_summary
from src.features import FEATURE_COLUMNS, get_reference_train_mask

DETECTOR = "isolation_forest"
FORMAT_VERSION = 1
WINDOW_MINUTES = 5
STRIDE_MINUTES = 1
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
TIMELINE_COLUMNS = ["timestamp", "split", "is_valid", "label", "event_id"]
VALID_SPLITS = ("train", "calibration", "validation", "test")
EXPORT_SPLITS = ("calibration", "validation")

DEFAULT_PARAMS: Dict[str, Any] = {
    "n_estimators": 100,
    "max_samples": 256,
    "max_features": 1.0,
    "bootstrap": False,
    "contamination": "auto",
    "random_state": 42,
}
SCORE_DIRECTION = "-IsolationForest.score_samples(X); higher = more anomalous"
PREPROCESSING = "none (tree splits are invariant to per-feature affine rescaling)"


# --------------------------------------------------------------------------- #
# Table I/O and validation
# --------------------------------------------------------------------------- #
def _parse_timestamps(raw: pd.Series, name: str) -> pd.Series:
    """Strict ``YYYY-MM-DDTHH:MM:SS`` timestamps on a unique ascending 1-minute grid."""
    if (raw == "").any():
        raise ValueError(f"{name}: empty timestamp values")
    try:
        ts = pd.to_datetime(raw, format=TIMESTAMP_FORMAT, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: timestamps must use {TIMESTAMP_FORMAT}") from exc
    ts = ts.astype("datetime64[ns]")
    if not ts.is_unique:
        raise ValueError(f"{name}: duplicate timestamps found")
    if not ts.is_monotonic_increasing:
        raise ValueError(f"{name}: timestamps must be sorted ascending")
    if not ts.eq(ts.dt.floor("min")).all():
        raise ValueError(f"{name}: timestamps must lie on the 1-minute grid")
    return ts


def check_feature_summary(features_path: Path) -> None:
    """Reject feature tables built with a window other than 5 min / 1 min stride.

    ``scripts/build_features.py`` writes ``feature_summary.json`` next to the CSV.
    When it is absent (e.g. ``examples/``), the caller vouches for the protocol.
    """
    summary_path = Path(features_path).parent / "feature_summary.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = summary.get("config") if isinstance(summary, dict) else None
    window = config.get("window_minutes") if isinstance(config, dict) else None
    stride = config.get("stride_minutes") if isinstance(config, dict) else None
    if window != WINDOW_MINUTES or stride != STRIDE_MINUTES:
        raise ValueError(
            f"{summary_path}: features were built with window_minutes={window}, "
            f"stride_minutes={stride}; the Isolation Forest benchmark requires "
            f"{WINDOW_MINUTES}-minute windows at a {STRIDE_MINUTES}-minute stride"
        )


def read_features(path: Path) -> pd.DataFrame:
    """Load a feature table and check it against the shared 35-feature schema."""
    path = Path(path)
    check_feature_summary(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = ["timestamp"] + FEATURE_COLUMNS
    if list(frame.columns) != expected:
        raise ValueError(f"{path}: columns must be timestamp followed by the ordered 35 features")
    frame["timestamp"] = _parse_timestamps(frame["timestamp"], str(path))
    for col in FEATURE_COLUMNS:
        try:
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: column {col!r} must be numeric") from exc
    if not np.isfinite(frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path}: feature table contains NaN or infinite values")
    return frame


def read_timeline(path: Path) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != TIMELINE_COLUMNS:
        raise ValueError(f"{path}: timeline columns must be {TIMELINE_COLUMNS}")
    frame["timestamp"] = _parse_timestamps(frame["timestamp"], str(path))
    for col in ("is_valid", "label"):
        if not frame[col].isin(["0", "1"]).all():
            raise ValueError(f"{path}: column {col!r} must contain only 0 or 1")
        frame[col] = frame[col].astype(np.int64)
    if not frame["split"].isin(VALID_SPLITS).all():
        raise ValueError(f"{path}: unknown split value")
    protocol = read_protocol_from_summary(path)
    if len(frame) and not frame["split"].eq(assign_split(frame["timestamp"], protocol=protocol)).all():
        raise ValueError(f"{path}: splits disagree with the shared temporal boundaries")
    return frame


def select_rows(features: pd.DataFrame, timeline: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Feature rows for ``timeline[mask]``; every selected timestamp must have one."""
    wanted = timeline.loc[np.asarray(mask, dtype=bool), "timestamp"]
    rows = features.loc[features["timestamp"].isin(wanted)]
    if len(rows) != len(wanted):
        raise ValueError(f"{len(wanted) - len(rows)} selected timeline rows have no feature row")
    return rows


def reference_rows(features: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
    """train, is_valid=1, label=0, and window [t-5min, t) not touching E01/E02."""
    mask = get_reference_train_mask(timeline, window_minutes=WINDOW_MINUTES)
    return select_rows(features, timeline, mask)


def split_rows(features: pd.DataFrame, timeline: pd.DataFrame, split: str) -> pd.DataFrame:
    mask = timeline["split"].eq(split).to_numpy() & timeline["is_valid"].eq(1).to_numpy()
    return select_rows(features, timeline, mask)


def check_reference_file(train: pd.DataFrame, features_path: Path) -> Optional[Path]:
    """Cross-check against #3's ``train_reference_features.csv`` when it sits next to F."""
    ref_path = Path(features_path).parent / "train_reference_features.csv"
    if not ref_path.exists():
        return None
    ref_ts = _parse_timestamps(
        pd.read_csv(ref_path, usecols=["timestamp"], dtype=str, keep_default_na=False)["timestamp"],
        str(ref_path),
    )
    if not np.array_equal(ref_ts.to_numpy(), train["timestamp"].to_numpy()):
        raise ValueError(
            f"reference set ({len(train)} rows) does not match {ref_path} ({len(ref_ts)} rows)"
        )
    return ref_path


def write_scores(timestamps: pd.Series, scores: np.ndarray, path: Path) -> None:
    """Write ``timestamp,score``; an empty split gives a header-only CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {
            "timestamp": pd.Series(timestamps).dt.strftime(TIMESTAMP_FORMAT).to_numpy(dtype=object),
            "score": np.asarray(scores, dtype=np.float64),
        }
    )
    out.to_csv(path, index=False, float_format="%.17g")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def fit(X: np.ndarray, params: Optional[Dict[str, Any]] = None) -> IsolationForest:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("fit needs a non-empty 2-D feature matrix")
    model = IsolationForest(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(X)
    return model


def score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Anomaly score in (0, 1], higher = more anomalous. Empty input -> empty output."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, len(FEATURE_COLUMNS))
    if X.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return -model.score_samples(X)


def library_versions() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def save(model: IsolationForest, model_dir: Path, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Write the model file, then publish ``config.json`` atomically last."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / f"model-{uuid.uuid4().hex}.joblib"
    joblib.dump(model, artifact)

    config: Dict[str, Any] = {
        "detector": DETECTOR,
        "format_version": FORMAT_VERSION,
        **metadata,
        "params": model.get_params(),
        "seed": model.get_params()["random_state"],
        "feature_columns": FEATURE_COLUMNS,
        "window_minutes": WINDOW_MINUTES,
        "preprocessing": PREPROCESSING,
        "score_direction": SCORE_DIRECTION,
        "library_versions": library_versions(),
        "artifact": {"filename": artifact.name, "sha256": _sha256(artifact)},
        "scoring_command": (
            f'python -m src.isolation_forest score --features FEATURES.csv '
            f'--model-dir "{model_dir}" --out SCORES.csv'
        ),
    }
    temporary = model_dir / f"config-{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, model_dir / "config.json")
    return config


def load(model_dir: Path) -> IsolationForest:
    """Load the model named in ``config.json`` after checking schema and checksum."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("detector") != DETECTOR or config.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{model_dir}: not an Isolation Forest artifact (format {FORMAT_VERSION})")
    if config.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(f"{model_dir}: model was fitted on a different feature schema")
    if config.get("window_minutes") != WINDOW_MINUTES:
        raise ValueError(f"{model_dir}: model was fitted on a different window length")

    artifact = config.get("artifact") or {}
    filename = artifact.get("filename")
    if not isinstance(filename, str) or Path(filename).name != filename or filename in {"", ".", ".."}:
        raise ValueError(f"{model_dir}: artifact filename must be local to the model directory")
    model_path = model_dir / filename
    if _sha256(model_path) != artifact.get("sha256"):
        raise ValueError(f"{model_path}: checksum does not match config.json")

    saved = config.get("library_versions", {}).get("scikit-learn")
    if saved != sklearn.__version__:
        print(
            f"warning: model saved with scikit-learn {saved}, loading with {sklearn.__version__}",
            file=sys.stderr,
        )
    # shortcut: joblib uses pickle; only load artifacts from trusted, SHA256-pinned releases.
    return joblib.load(model_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def read_tables(features_path: Path, timeline_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return read_features(features_path), read_timeline(timeline_path)


def cmd_fit(args: argparse.Namespace) -> None:
    features, timeline = read_tables(args.features, args.timeline)
    train = reference_rows(features, timeline)
    if train.empty:
        raise SystemExit("reference training set is empty; check the timeline splits")
    ref_path = check_reference_file(train, args.features)

    model = fit(train[FEATURE_COLUMNS].to_numpy(dtype=np.float64), {"random_state": args.seed})
    source = {
        "features": str(args.features),
        "features_sha256": _sha256(args.features),
        "timeline": str(args.timeline),
        "timeline_sha256": _sha256(args.timeline),
    }
    if ref_path is not None:
        source["train_reference_features"] = str(ref_path)
        source["train_reference_features_sha256"] = _sha256(ref_path)
    metadata = {
        "git_commit": _git_commit(),
        "source": source,
        "reference_set": {
            "rule": "split=train, is_valid=1, label=0, window [t-5min, t) not touching E01/E02",
            "n_rows": int(len(train)),
            "first_timestamp": train["timestamp"].iloc[0].strftime(TIMESTAMP_FORMAT),
            "last_timestamp": train["timestamp"].iloc[-1].strftime(TIMESTAMP_FORMAT),
            "matches_train_reference_features": ref_path is not None,
        },
    }
    save(model, args.model_dir, metadata)
    print(f"fitted on {len(train)} reference rows -> {args.model_dir}")


def cmd_export(args: argparse.Namespace) -> None:
    features, timeline = read_tables(args.features, args.timeline)
    model = load(args.model_dir)
    for split in EXPORT_SPLITS:
        rows = split_rows(features, timeline, split)
        out = Path(args.out_dir) / f"{split}_scores.csv"
        write_scores(rows["timestamp"], score(model, rows[FEATURE_COLUMNS].to_numpy()), out)
        print(f"{split}: {len(rows)} rows -> {out}")


def cmd_score(args: argparse.Namespace) -> None:
    features = read_features(args.features)
    model = load(args.model_dir)
    write_scores(features["timestamp"], score(model, features[FEATURE_COLUMNS].to_numpy()), args.out)
    print(f"scored {len(features)} rows -> {args.out}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.isolation_forest", description="Isolation Forest detector (#5)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fit", help="fit on the reference training set and save model + config.json")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument(
        "--seed", type=int, default=DEFAULT_PARAMS["random_state"],
        help="random_state for IsolationForest (default: %(default)s)",
    )
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("export", help="write calibration_scores.csv and validation_scores.csv")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("score", help="score every row of a feature table")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(list(argv) if argv is not None else None)
    args.func(args)


if __name__ == "__main__":
    main()
