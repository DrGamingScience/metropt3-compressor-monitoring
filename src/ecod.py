"""Fixed-reference ECOD anomaly detector for #6."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Any
import uuid

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.audit import ANALOG_SENSORS
from src.features import FEATURE_COLUMNS


TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
FORMAT_VERSION = 1

_N_SENSORS = len(ANALOG_SENSORS)
_N_FEATURES = len(FEATURE_COLUMNS)
_N_STATS = _N_FEATURES // _N_SENSORS


def _values(X: np.ndarray) -> np.ndarray:
    """Validate and coerce input into a finite 2D float64 matrix with 35 columns."""
    arr = np.asarray(X)
    if np.issubdtype(arr.dtype, np.bool_) or np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError("expected a real numeric matrix, got bool or complex")
    if arr.dtype == np.object_ and any(
        isinstance(item, (bool, np.bool_, complex, np.complexfloating)) for item in arr.flat
    ):
        raise ValueError("expected a real numeric matrix, got bool or complex")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != _N_FEATURES or not np.isfinite(arr).all():
        raise ValueError(f"expected a finite 2D matrix with {_N_FEATURES} columns")
    return arr


def _validate_bundle_arrays(
    sorted_ref: np.ndarray, skewness: np.ndarray, *, check_contents: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes, dtypes, and optionally finiteness/sortedness of bundle arrays."""
    if not isinstance(sorted_ref, np.ndarray) or sorted_ref.dtype != np.float64:
        raise ValueError("sorted_ref must be a float64 ndarray")
    if sorted_ref.ndim != 2 or sorted_ref.shape[1] != _N_FEATURES or sorted_ref.shape[0] < 2:
        raise ValueError(f"sorted_ref must have shape (N, {_N_FEATURES}) with N >= 2")
    if not isinstance(skewness, np.ndarray) or skewness.dtype != np.float64:
        raise ValueError("skewness must be a float64 ndarray")
    if skewness.shape != (_N_FEATURES,):
        raise ValueError(f"skewness must have shape ({_N_FEATURES},)")
    if check_contents:
        if not np.isfinite(sorted_ref).all():
            raise ValueError("sorted_ref must be finite")
        if not np.all(np.diff(sorted_ref, axis=0) >= 0.0):
            raise ValueError("sorted_ref must be monotonically sorted along axis 0")
        if not np.isfinite(skewness).all():
            raise ValueError("skewness must be finite")
    return sorted_ref, skewness


def _extract_bundle(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Extract and validate reference arrays from a fitted or loaded bundle."""
    if not isinstance(bundle, dict) or "sorted_ref" not in bundle or "skewness" not in bundle:
        raise ValueError("invalid ECOD bundle: missing sorted_ref or skewness")
    return _validate_bundle_arrays(bundle["sorted_ref"], bundle["skewness"], check_contents=False)


def fit(X: np.ndarray) -> dict[str, Any]:
    """Fit a fixed-reference ECOD bundle by sorting columns and computing skewness."""
    arr = _values(X)
    n_samples = int(arr.shape[0])
    if n_samples < 2:
        raise ValueError("fit requires at least 2 reference rows")

    sorted_ref = np.sort(arr, axis=0)
    mean = arr.mean(axis=0)
    diff = arr - mean
    m3 = np.mean(diff ** 3, axis=0)
    s2 = np.sum(diff ** 2, axis=0) / (n_samples - 1)
    const = (np.ptp(arr, axis=0) == 0.0) | (s2 <= 0.0)
    denom = np.where(const, 1.0, s2) ** 1.5
    zero_denom = const | (denom <= 0.0)
    skewness = np.where(zero_denom, 0.0, m3 / np.where(zero_denom, 1.0, denom))

    return {
        "sorted_ref": sorted_ref,
        "skewness": skewness,
        "n_samples": n_samples,
        "zero_prob_floor": 1.0 / (n_samples + 1),
    }


def _tail_neg_log_probs(
    sorted_ref: np.ndarray, skewness: np.ndarray, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute left, right, and skewness-selected negative log ECDF tail probabilities."""
    n_samples = sorted_ref.shape[0]
    n_queries = X.shape[0]
    eps = 1.0 / (n_samples + 1)

    f_left = np.empty((n_queries, _N_FEATURES), dtype=np.float64)
    f_right = np.empty((n_queries, _N_FEATURES), dtype=np.float64)
    for j in range(_N_FEATURES):
        col_ref = sorted_ref[:, j]
        col_x = X[:, j]
        f_left[:, j] = np.searchsorted(col_ref, col_x, side="right") / n_samples
        f_right[:, j] = (n_samples - np.searchsorted(col_ref, col_x, side="left")) / n_samples

    # Adding 0.0 normalizes -np.log(1.0) == -0.0 to +0.0 without altering positive values.
    left = -np.log(np.maximum(f_left, eps)) + 0.0
    right = -np.log(np.maximum(f_right, eps)) + 0.0
    auto = np.where(skewness < 0.0, left, right)
    return left, right, auto


def feature_contributions(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Return per-feature negative log-tail contributions for the winning ECOD branch."""
    arr = _values(X)
    sorted_ref, skewness = _extract_bundle(bundle)
    if arr.shape[0] == 0:
        return np.empty((0, _N_FEATURES), dtype=np.float64)

    left, right, auto = _tail_neg_log_probs(sorted_ref, skewness, arr)
    o_left = left.sum(axis=1)
    o_right = right.sum(axis=1)
    o_auto = auto.sum(axis=1)

    use_auto = (o_auto >= o_left) & (o_auto >= o_right)
    use_left = (~use_auto) & (o_left >= o_right)
    return np.where(use_auto[:, None], auto, np.where(use_left[:, None], left, right))


def sensor_contributions(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Aggregate per-feature ECOD contributions by analog sensor (7 sensors x 5 stats)."""
    contrib = feature_contributions(bundle, X)
    if contrib.shape[0] == 0:
        return np.empty((0, _N_SENSORS), dtype=np.float64)
    return contrib.reshape(-1, _N_SENSORS, _N_STATS).sum(axis=2)


def score(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Compute ECOD anomaly scores: max(O_left, O_right, O_auto) per row."""
    arr = _values(X)
    sorted_ref, skewness = _extract_bundle(bundle)
    if arr.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)

    left, right, auto = _tail_neg_log_probs(sorted_ref, skewness, arr)
    o_left = left.sum(axis=1)
    o_right = right.sum(axis=1)
    o_auto = auto.sum(axis=1)
    return np.max(np.column_stack([o_left, o_right, o_auto]), axis=1)


def _sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(bundle: dict[str, Any], model_dir: Path | str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Persist reference arrays and publish config.json atomically last."""
    sorted_ref, skewness = _validate_bundle_arrays(
        bundle["sorted_ref"], bundle["skewness"], check_contents=True
    )
    n_samples = int(sorted_ref.shape[0])
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = uuid.uuid4().hex
    artifact = model_dir / f"reference-{artifact_id}.npz"
    np.savez_compressed(artifact, sorted_ref=sorted_ref, skewness=skewness)

    config: dict[str, Any] = {
        **metadata,
        "detector": "ecod",
        "format_version": FORMAT_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "window_minutes": 5,
        "dtype": "float64",
        "seed": None,
        "preprocessing": (
            "none (univariate ECDFs are invariant to strictly increasing feature transformations)"
        ),
        "parameters": {
            "n_samples": n_samples,
            "n_features": _N_FEATURES,
            "zero_prob_floor": float(1.0 / (n_samples + 1)),
            "tie_handling": "inclusive_both_tails",
            "skewness_method": "sample_skewness_ddof1_const_zero",
        },
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "artifact": {
            "filename": artifact.name,
            "sha256": _sha256(artifact),
        },
        "scoring_command": (
            f'python -m src.ecod score --features FEATURES.csv '
            f'--model-dir "{model_dir}" --out SCORES.csv'
        ),
    }
    temporary = model_dir / f"config-{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, model_dir / "config.json")
    return config


def load(model_dir: Path | str) -> dict[str, Any]:
    """Load and validate an ECOD artifact directory."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    if config.get("detector") != "ecod":
        raise ValueError("unsupported detector in config.json")
    fmt_version = config.get("format_version")
    if type(fmt_version) is not int or fmt_version != FORMAT_VERSION:
        raise ValueError("unsupported format_version in config.json")
    if config.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("incompatible feature_columns schema")
    win_minutes = config.get("window_minutes")
    if type(win_minutes) is not int or win_minutes != 5:
        raise ValueError("incompatible window_minutes")

    artifact_meta = config.get("artifact")
    if not isinstance(artifact_meta, dict):
        raise ValueError("missing artifact metadata")
    filename = artifact_meta.get("filename")
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
    ):
        raise ValueError("artifact filename must be local to model directory")

    artifact_path = model_dir / filename
    if _sha256(artifact_path) != artifact_meta.get("sha256"):
        raise ValueError("artifact checksum mismatch")

    with np.load(artifact_path, allow_pickle=False) as data:
        if "sorted_ref" not in data or "skewness" not in data:
            raise ValueError("artifact archive missing sorted_ref or skewness")
        sorted_ref = np.asarray(data["sorted_ref"])
        skewness = np.asarray(data["skewness"])

    _validate_bundle_arrays(sorted_ref, skewness, check_contents=True)
    n_samples = int(sorted_ref.shape[0])
    return {
        "sorted_ref": sorted_ref,
        "skewness": skewness,
        "n_samples": n_samples,
        "zero_prob_floor": 1.0 / (n_samples + 1),
    }
