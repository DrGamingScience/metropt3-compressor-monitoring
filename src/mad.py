"""Fixed-reference Median Absolute Deviation (MAD) baseline detector for #4.

Implements the univariate robust scale estimator from Leys et al. (2013),
*Detecting outliers: Do not use standard deviation around the mean, use
absolute deviation around the median*, adapted to the shared 35-feature
MetroPT-3 benchmark:

- Per-feature median: m_j = median(X_ref[:, j])
- Per-feature scaled MAD: MAD_j = b * median(|X_ref[:, j] - m_j|), b = 1.4826
- Zero-MAD handling: constant / zero-MAD columns (MAD_j <= 0) are excluded
  from the active feature set (assigned 0.0 contribution) rather than dividing
  by a tiny epsilon floor that would explode normal deviations.
- Aggregation: mean of log1p(|x_j - m_j| / MAD_j) over active features (higher =
  more anomalous). The strictly increasing concave log1p transform prevents
  idle-dominant sensors with tiny MAD (e.g., TP2_std, DV_pressure_std) from
  swamping all other channels while preserving exact additive decomposition
  across all 35 features and 7 sensors. When all 35 features have MAD_j == 0,
  score is 0.0 (finite).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Any
import uuid

import numpy as np
import pandas as pd

from src.audit import ANALOG_SENSORS, assign_split, read_protocol_from_summary
from src.features import FEATURE_COLUMNS, get_reference_train_mask


TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
FORMAT_VERSION = 1
SCALING_CONSTANT = 1.4826
TIMELINE_COLUMNS = ["timestamp", "split", "is_valid", "label", "event_id"]
VALID_SPLITS = ("train", "calibration", "validation", "test")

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
    median: np.ndarray,
    raw_mad: np.ndarray,
    scaled_mad: np.ndarray,
    active_mask: np.ndarray,
    *,
    check_contents: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes, dtypes, and optionally finiteness/non-negativity of MAD stats."""
    for name, arr in (("median", median), ("raw_mad", raw_mad), ("scaled_mad", scaled_mad)):
        if not isinstance(arr, np.ndarray) or arr.dtype != np.float64:
            raise ValueError(f"{name} must be a float64 ndarray")
        if arr.shape != (_N_FEATURES,):
            raise ValueError(f"{name} must have shape ({_N_FEATURES},)")
    if not isinstance(active_mask, np.ndarray) or active_mask.dtype != np.bool_:
        raise ValueError("active_mask must be a bool ndarray")
    if active_mask.shape != (_N_FEATURES,):
        raise ValueError(f"active_mask must have shape ({_N_FEATURES},)")

    if check_contents:
        if not (np.isfinite(median).all() and np.isfinite(raw_mad).all() and np.isfinite(scaled_mad).all()):
            raise ValueError("MAD statistics must be finite")
        if np.any(raw_mad < 0.0) or np.any(scaled_mad < 0.0):
            raise ValueError("MAD values must be non-negative")
        if not np.array_equal(active_mask, scaled_mad > 0.0):
            raise ValueError("active_mask must match scaled_mad > 0.0")
    return median, raw_mad, scaled_mad, active_mask


def _extract_bundle(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract and validate fitted MAD arrays from a bundle."""
    required = ("median", "raw_mad", "scaled_mad", "active_mask")
    if not isinstance(bundle, dict) or any(k not in bundle for k in required):
        raise ValueError("invalid MAD bundle: missing fitted statistics")
    median, _, scaled_mad, active_mask = _validate_bundle_arrays(
        bundle["median"],
        bundle["raw_mad"],
        bundle["scaled_mad"],
        bundle["active_mask"],
        check_contents=False,
    )
    return median, scaled_mad, active_mask


def fit(X: np.ndarray, scaling_constant: float = SCALING_CONSTANT) -> dict[str, Any]:
    """Fit per-feature median and scaled MAD on the reference training matrix."""
    arr = _values(X)
    n_samples = int(arr.shape[0])
    if n_samples < 2:
        raise ValueError("fit requires at least 2 reference rows")
    if not np.isfinite(scaling_constant) or scaling_constant <= 0.0:
        raise ValueError("scaling_constant must be a positive finite float")

    median = np.median(arr, axis=0).astype(np.float64)
    raw_mad = np.median(np.abs(arr - median), axis=0).astype(np.float64)
    scaled_mad = (float(scaling_constant) * raw_mad).astype(np.float64)
    active_mask = (scaled_mad > 0.0).astype(np.bool_)

    return {
        "median": median,
        "raw_mad": raw_mad,
        "scaled_mad": scaled_mad,
        "active_mask": active_mask,
        "scaling_constant": float(scaling_constant),
        "n_samples": n_samples,
        "n_active_features": int(active_mask.sum()),
    }


def modified_z_scores(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Compute per-feature |x_j - median_j| / scaled_mad_j (0.0 for zero-MAD columns)."""
    arr = _values(X)
    median, scaled_mad, active_mask = _extract_bundle(bundle)
    if arr.shape[0] == 0:
        return np.empty((0, _N_FEATURES), dtype=np.float64)

    safe_scale = np.where(active_mask, scaled_mad, 1.0)
    z = np.abs(arr - median) / safe_scale
    z = np.where(active_mask[None, :], z, 0.0)
    return z + 0.0


def feature_contributions(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Return additive per-feature contributions log1p(z_j) / n_active summing to score."""
    z = modified_z_scores(bundle, X)
    if z.shape[0] == 0:
        return np.empty((0, _N_FEATURES), dtype=np.float64)
    _, _, active_mask = _extract_bundle(bundle)
    n_active = int(active_mask.sum())
    if n_active == 0:
        return np.zeros_like(z, dtype=np.float64)
    return np.log1p(z) / float(n_active)


def sensor_contributions(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Aggregate per-feature MAD contributions by analog sensor (7 sensors x 5 stats)."""
    contrib = feature_contributions(bundle, X)
    if contrib.shape[0] == 0:
        return np.empty((0, _N_SENSORS), dtype=np.float64)
    return contrib.reshape(-1, _N_SENSORS, _N_STATS).sum(axis=2)


def score(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Compute MAD anomaly scores: mean modified z-score across active features."""
    contrib = feature_contributions(bundle, X)
    if contrib.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    return contrib.sum(axis=1)


def top_contributing_features(
    bundle: dict[str, Any], X: np.ndarray, top_k: int = 5
) -> list[list[tuple[str, float]]]:
    """Return the top-k contributing (feature_name, contribution) pairs for each row."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    contrib = feature_contributions(bundle, X)
    k = min(top_k, _N_FEATURES)
    results: list[list[tuple[str, float]]] = []
    for row in contrib:
        order = np.argsort(-row, kind="stable")[:k]
        results.append([(FEATURE_COLUMNS[int(idx)], float(row[int(idx)])) for idx in order])
    return results


def _sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(bundle: dict[str, Any], model_dir: Path | str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Persist fitted MAD statistics and publish config.json atomically last."""
    median, raw_mad, scaled_mad, active_mask = _validate_bundle_arrays(
        bundle["median"],
        bundle["raw_mad"],
        bundle["scaled_mad"],
        bundle["active_mask"],
        check_contents=True,
    )
    scaling_constant = float(bundle.get("scaling_constant", SCALING_CONSTANT))
    if not np.isfinite(scaling_constant) or scaling_constant <= 0.0:
        raise ValueError("scaling_constant must be a positive finite float")

    n_samples = int(bundle.get("n_samples", 0))
    n_active = int(active_mask.sum())
    constant_features = [FEATURE_COLUMNS[i] for i, active in enumerate(active_mask) if not active]

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = uuid.uuid4().hex
    artifact = model_dir / f"stats-{artifact_id}.npz"
    temporary = model_dir / f"config-{uuid.uuid4().hex}.tmp"
    try:
        np.savez_compressed(
            artifact,
            median=median,
            raw_mad=raw_mad,
            scaled_mad=scaled_mad,
            active_mask=active_mask,
        )
        config: dict[str, Any] = {
            **metadata,
            "detector": "mad",
            "format_version": FORMAT_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "window_minutes": 5,
            "dtype": "float64",
            "seed": None,
            "preprocessing": (
                "none (per-feature median and scaled MAD computed directly on reference train)"
            ),
            "score": (
                "mean log1p(|x_j - median_j| / (1.4826 * MAD_j)) "
                "across active features (MAD_j > 0); higher = more anomalous"
            ),
            "parameters": {
                "scaling_constant": scaling_constant,
                "zero_mad_policy": "drop_constant_columns",
                "aggregation": "log1p_mean_active",
                "n_samples": n_samples,
                "n_features": _N_FEATURES,
                "n_active_features": n_active,
                "constant_features": constant_features,
            },
            "library_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "artifact": {
                "filename": artifact.name,
                "sha256": _sha256(artifact),
            },
            "scoring_command": (
                f'python -m src.mad score --features FEATURES.csv '
                f'--model-dir "{model_dir.as_posix()}" --out SCORES.csv'
            ),
        }
        temporary.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, model_dir / "config.json")
        return config
    except Exception:
        for leftover in (temporary, artifact):
            if leftover.exists():
                leftover.unlink(missing_ok=True)
        raise


def load(model_dir: Path | str) -> dict[str, Any]:
    """Load and validate a MAD artifact directory."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    if config.get("detector") != "mad":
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
        required = ("median", "raw_mad", "scaled_mad", "active_mask")
        if any(k not in data for k in required):
            raise ValueError("artifact archive missing required MAD arrays")
        median = np.asarray(data["median"])
        raw_mad = np.asarray(data["raw_mad"])
        scaled_mad = np.asarray(data["scaled_mad"])
        active_mask = np.asarray(data["active_mask"])

    _validate_bundle_arrays(median, raw_mad, scaled_mad, active_mask, check_contents=True)
    params = config.get("parameters")
    if not isinstance(params, dict):
        raise ValueError("missing parameters metadata in config.json")
    raw_scale = params.get("scaling_constant", SCALING_CONSTANT)
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
        raise ValueError("invalid scaling_constant in config.json")
    scaling_constant = float(raw_scale)
    if not np.isfinite(scaling_constant) or scaling_constant <= 0.0:
        raise ValueError("scaling_constant in config.json must be positive and finite")
    if not np.allclose(scaled_mad, scaling_constant * raw_mad, rtol=1e-12, atol=1e-15):
        raise ValueError("scaled_mad does not match scaling_constant * raw_mad")
    return {
        "median": median,
        "raw_mad": raw_mad,
        "scaled_mad": scaled_mad,
        "active_mask": active_mask,
        "scaling_constant": scaling_constant,
        "n_samples": int(params.get("n_samples", 0)),
        "n_active_features": int(active_mask.sum()),
    }


def _timestamps(raw_ts: pd.Series, source_name: str) -> pd.Series:
    """Parse strict ISO-8601 timestamps on a unique ascending 1-minute grid."""
    if raw_ts.empty:
        return pd.Series(dtype="datetime64[ns]", index=raw_ts.index)
    if raw_ts.isna().any() or (raw_ts.astype(str) == "").any():
        raise ValueError(f"{source_name} contains empty timestamp values")
    ts = pd.to_datetime(raw_ts, format=TIMESTAMP_FORMAT, errors="raise").astype("datetime64[ns]")
    if ts.isna().any() or not ts.is_unique or not ts.is_monotonic_increasing:
        raise ValueError(f"{source_name} timestamps must be finite, unique, and sorted ascending")
    if not ts.eq(ts.dt.floor("min")).all():
        raise ValueError(f"{source_name} timestamps must lie on the 1-minute grid")
    return ts


def read_features(path: Path | str) -> pd.DataFrame:
    """Load and strictly validate a 5-minute feature CSV and optional sibling metadata."""
    path = Path(path)
    summary_path = path.parent / "feature_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config = summary.get("config") if isinstance(summary, dict) else None
        if not isinstance(config, dict):
            raise ValueError("expected 5-minute windows at 1-minute stride")
        win = config.get("window_minutes")
        stride = config.get("stride_minutes")
        if type(win) is not int or win != 5 or type(stride) is not int or stride != 1:
            raise ValueError("expected 5-minute windows at 1-minute stride")

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not isinstance(frame.index, pd.RangeIndex) or frame.isna().any().any():
        raise ValueError("feature CSV has malformed or ragged columns")
    if list(frame.columns) != ["timestamp"] + FEATURE_COLUMNS:
        raise ValueError("feature schema must be timestamp followed by the ordered 35 features")

    if frame.empty:
        empty_data: dict[str, Any] = {"timestamp": pd.Series(dtype="datetime64[ns]")}
        for col in FEATURE_COLUMNS:
            empty_data[col] = pd.Series(dtype="float64")
        return pd.DataFrame(empty_data)

    frame["timestamp"] = _timestamps(frame["timestamp"], "features")
    for col in FEATURE_COLUMNS:
        raw_col = frame[col]
        if (raw_col == "").any():
            raise ValueError(f"feature column {col!r} contains empty values")
        try:
            frame[col] = pd.to_numeric(raw_col, errors="raise").astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"feature column {col!r} must contain real numeric values") from exc

    if not np.isfinite(frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).all():
        raise ValueError("features must be finite")
    return frame


def read_tables(features_path: Path | str, timeline_path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate both features.csv and timeline.csv against shared split rules."""
    features = read_features(features_path)
    timeline = pd.read_csv(timeline_path, dtype=str, keep_default_na=False)
    if not isinstance(timeline.index, pd.RangeIndex) or timeline.isna().any().any():
        raise ValueError("timeline CSV has malformed or ragged columns")
    if list(timeline.columns) != TIMELINE_COLUMNS:
        raise ValueError("invalid timeline schema")

    if timeline.empty:
        return features, pd.DataFrame(
            {
                "timestamp": pd.Series(dtype="datetime64[ns]"),
                "split": pd.Series(dtype="object"),
                "is_valid": pd.Series(dtype="int64"),
                "label": pd.Series(dtype="int64"),
                "event_id": pd.Series(dtype="object"),
            }
        )

    timeline["timestamp"] = _timestamps(timeline["timestamp"], "timeline")
    for flag_col in ("is_valid", "label"):
        if not timeline[flag_col].isin(["0", "1"]).all():
            raise ValueError(f"timeline column {flag_col!r} must contain only 0 or 1")
        timeline[flag_col] = timeline[flag_col].astype("int64")

    timeline["event_id"] = timeline["event_id"].astype(str)
    if not ((timeline["label"] == 1) == (timeline["event_id"] != "")).all():
        raise ValueError("timeline violates (label == 1) == (event_id != '') consistency")

    if not timeline["split"].isin(VALID_SPLITS).all():
        raise ValueError("unknown split in timeline")
    expected_splits = assign_split(
        timeline["timestamp"], protocol=read_protocol_from_summary(features_path)
    )
    if not timeline["split"].eq(expected_splits).all():
        raise ValueError("timeline splits disagree with the shared temporal boundaries")
    return features, timeline


def _selected_rows(
    features: pd.DataFrame, timeline: pd.DataFrame, mask: pd.Series | np.ndarray
) -> pd.DataFrame:
    """Select feature rows matching `timeline[mask]` in ascending timestamp order."""
    bool_mask = np.asarray(mask, dtype=bool)
    wanted = timeline.loc[bool_mask, "timestamp"]
    rows = features.loc[features["timestamp"].isin(wanted)].sort_values("timestamp").copy()
    if len(rows) != int(bool_mask.sum()) or not rows["timestamp"].is_unique:
        raise ValueError("selected timeline has missing feature rows")
    return rows


def reference_rows(features: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
    """Select clean training rows excluding E01/E02 and trailing 5-minute overlap."""
    return _selected_rows(features, timeline, get_reference_train_mask(timeline))


def _write_scores(bundle: dict[str, Any], rows: pd.DataFrame, path: Path | str) -> None:
    """Score `rows` and write a timestamp,score CSV (header-only if `rows` is empty)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts_str = rows["timestamp"].dt.strftime(TIMESTAMP_FORMAT) if not rows.empty else pd.Series(dtype=str)
    scores = score(bundle, rows[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
    pd.DataFrame({"timestamp": ts_str, "score": scores}).to_csv(
        out_path, index=False, lineterminator="\n"
    )


def _git_commit() -> str:
    """Return current HEAD commit hash, or 'unknown' if git metadata is unavailable."""
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
        return git.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for fitting, exporting, scoring, and explaining MAD."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "export", "score", "explain"):
        command = sub.add_parser(name)
        command.add_argument("--features", type=Path, required=True)
        command.add_argument("--model-dir", type=Path, required=True)
        if name in ("fit", "export"):
            command.add_argument("--timeline", type=Path, required=True)
        if name == "export":
            command.add_argument("--out-dir", type=Path, required=True)
        elif name in ("score", "explain"):
            command.add_argument("--out", type=Path, required=True)
        if name == "explain":
            command.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command in ("fit", "export"):
        features, timeline = read_tables(args.features, args.timeline)
    else:
        features = read_features(args.features)

    if args.command == "fit":
        train = reference_rows(features, timeline)
        ref_sibling = args.features.parent / "train_reference_features.csv"
        if ref_sibling.exists():
            expected_ref = read_features(ref_sibling)
            if not train["timestamp"].reset_index(drop=True).equals(
                expected_ref["timestamp"].reset_index(drop=True)
            ):
                raise ValueError(
                    "selected reference train timestamps disagree with sibling train_reference_features.csv"
                )
        bundle = fit(train[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
        meta = {
            "git_commit": _git_commit(),
            "source": {
                "features": args.features.as_posix(),
                "features_sha256": _sha256(args.features),
                "timeline": args.timeline.as_posix(),
                "timeline_sha256": _sha256(args.timeline),
            },
            "reference_set": {
                "n_rows": len(train),
                "first_timestamp": train["timestamp"].iloc[0].strftime(TIMESTAMP_FORMAT),
                "last_timestamp": train["timestamp"].iloc[-1].strftime(TIMESTAMP_FORMAT),
            },
        }
        save(bundle, args.model_dir, meta)
        print(f"Fitted {len(train)} reference rows ({bundle['n_active_features']}/{_N_FEATURES} active features)")
        return

    bundle = load(args.model_dir)
    if args.command == "export":
        for split in ("calibration", "validation"):
            rows = _selected_rows(
                features,
                timeline,
                timeline["split"].eq(split) & timeline["is_valid"].eq(1),
            )
            _write_scores(bundle, rows, args.out_dir / f"{split}_scores.csv")
            print(f"{split}: {len(rows)} rows")
    elif args.command == "score":
        _write_scores(bundle, features, args.out)
    else:
        if features.empty:
            raise ValueError("explain requires at least one feature row")
        row = features.iloc[:1]
        X_row = row[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        contrib = sensor_contributions(bundle, X_row)
        out = pd.DataFrame(contrib, columns=ANALOG_SENSORS)
        out.insert(0, "timestamp", row["timestamp"].dt.strftime(TIMESTAMP_FORMAT).to_numpy())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False, lineterminator="\n")

        top_feats = top_contributing_features(bundle, X_row, top_k=args.top_k)[0]
        ts_label = row["timestamp"].iloc[0].strftime(TIMESTAMP_FORMAT)
        summary = ", ".join(f"{feat}={val:.4f}" for feat, val in top_feats)
        print(f"Top {len(top_feats)} contributing features at {ts_label}: {summary}")


if __name__ == "__main__":
    main()
