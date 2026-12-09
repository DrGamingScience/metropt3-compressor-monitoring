"""Explore threshold and causal persistence policies on fixed GPU scores."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd

from src.audit import get_split_boundaries, read_protocol_from_summary
from src.evaluate import (
    TIMELINE_COLUMNS,
    TIMESTAMP_FORMAT,
    align_split,
    compute_quantile_threshold,
    evaluate_split,
    load_scores,
    load_timeline,
)

VALIDATION_START = pd.Timestamp("2020-06-05")
VALIDATION_END = pd.Timestamp("2020-06-22")
QUANTILES = (0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995)
POLICIES = ((1, 1), (2, 3), (3, 5), (4, 5), (5, 10))
BUDGETS = (1, 5, 10)
BASELINE = (0.95, 1, 1)


def apply_persistence(
    period: pd.DataFrame, threshold: float, m: int, k: int
) -> pd.Series:
    """Return timestamp-indexed alert decisions for one strictly aligned period."""
    timestamps = period["timestamp"]
    valid = period["is_valid"].eq(1)
    exceeds = valid & period["score"].gt(threshold)

    # Strict alignment guarantees unique, ascending minute-grid timestamps.
    # Equal end-to-end span and k valid rows exclude all missing/invalid minutes.
    consecutive = timestamps.diff(k - 1).eq(pd.Timedelta(minutes=k - 1))
    warm = valid.rolling(k).sum().eq(k)
    enough_exceedances = exceeds.rolling(k).sum().ge(m)
    alerts = (exceeds & consecutive & warm & enough_exceedances).to_numpy()
    return pd.Series(alerts, index=pd.DatetimeIndex(timestamps), name="alert")


def _rank(row: dict[str, Any]) -> tuple[float, float, float]:
    return row["f1"], row["recall"], -row["false_alarm_episodes_per_day"]


def _resolve_validation_window(timeline_path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    protocol = read_protocol_from_summary(timeline_path)
    if protocol == "legacy":
        return VALIDATION_START, VALIDATION_END
    bounds = get_split_boundaries(protocol)["validation"]
    return bounds["start"], bounds["end"]


def run_grid(
    calibration_scores: pd.DataFrame,
    validation_scores: pd.DataFrame,
    timeline: pd.DataFrame,
    validation_start: pd.Timestamp = VALIDATION_START,
    validation_end: pd.Timestamp = VALIDATION_END,
) -> dict[str, Any]:
    """Evaluate the fixed grid on the validation window."""
    aligned_cal = align_split(calibration_scores, timeline, "calibration")
    aligned_val = align_split(validation_scores, timeline, "validation")
    in_period = aligned_val["timestamp"].between(
        validation_start, validation_end, inclusive="left"
    )
    if (aligned_val["label"].eq(1) & ~in_period).any():
        raise ValueError("The validation period must retain all incident minutes.")
    period = aligned_val.loc[in_period]
    valid = period["is_valid"].eq(1)
    if not valid.any():
        raise ValueError("The validation period has no valid minutes.")
    period_timeline = period[TIMELINE_COLUMNS]
    period_scores = period.loc[valid, ["timestamp", "score"]]
    cal_scores = aligned_cal.loc[aligned_cal["is_valid"].eq(1), ["score"]]

    candidates = []
    for quantile in QUANTILES:
        threshold = compute_quantile_threshold(cal_scores, quantile)
        for m, k in POLICIES:
            alerts = apply_persistence(period, threshold, m, k)
            report = evaluate_split(
                period_scores, period_timeline, "validation", threshold, alerts=alerts
            )
            report["raw_score_ap"] = report.pop("ap")
            report.update(quantile=quantile, m=m, k=k)
            candidates.append(report)
    baseline = next(
        row for row in candidates if (row["quantile"], row["m"], row["k"]) == BASELINE
    )
    budgets = []
    for budget in BUDGETS:
        feasible = [
            row for row in candidates if row["false_alarm_episodes_per_day"] <= budget
        ]
        budgets.append({
            "budget": budget,
            "feasible_candidates": len(feasible),
            "incident_detecting_candidates": sum(
                row["incidents_detected"] > 0 for row in feasible
            ),
            "best_f1": max(feasible, key=_rank, default=None),
        })

    timestamp_text = period_scores["timestamp"].dt.strftime(TIMESTAMP_FORMAT)
    timestamp_sha256 = hashlib.sha256(
        ("\n".join(timestamp_text) + "\n").encode("ascii")
    ).hexdigest()
    june12 = period["timestamp"].dt.normalize().eq(pd.Timestamp("2020-06-12"))
    return {
        "experiment": "exploratory GPU autoencoder alert tuning",
        "validation_start_inclusive": validation_start.strftime(TIMESTAMP_FORMAT),
        "validation_end_exclusive": validation_end.strftime(TIMESTAMP_FORMAT),
        "test_scored": False,
        "coverage": {
            "calibration_valid_minutes": len(cal_scores),
            "total_minutes": len(period),
            "valid_minutes": len(period_scores),
            "valid_days": baseline["valid_days"],
            "valid_incident_minutes": int((valid & period["label"].eq(1)).sum()),
            "june12_valid_minutes": int((june12 & valid).sum()),
            "valid_timestamps_sha256": timestamp_sha256,
        },
        "raw_score_ap": baseline["raw_score_ap"],
        "budget_metric": "false_alarm_episodes_per_day",
        "baseline": baseline,
        "best_f1": max(candidates, key=_rank),
        "budgets": budgets,
        "candidates": candidates,
    }


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _file_info(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha256(path)}


def _provenance(args: argparse.Namespace, argv: list[str]) -> dict[str, Any]:
    inputs = {
        name: _file_info(getattr(args, name))
        for name in ("calibration_scores", "validation_scores", "timeline")
    }
    config_path = args.model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = {"config": _file_info(config_path)}
    for name, key in (("weights", "artifact"), ("scaler", "scaler_artifact")):
        model[name] = _file_info(args.model_dir / config[key]["filename"])
        if model[name]["sha256"] != config[key]["sha256"]:
            raise ValueError(f"Model {name} hash differs from model config.")

    repo = Path(__file__).resolve().parent.parent
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
        git_dirty = None
    return {
        "command": [sys.executable, "-m", "src.alert_tuning", *argv],
        "working_directory": str(Path.cwd()),
        "inputs": inputs,
        "model": model,
        "model_feature_sha256": config.get("source", {}).get("features_sha256"),
        "model_training_environment": config.get("library_versions"),
        "model_training_commit": config.get("git_commit"),
        "seeds": {"evaluation": None, "model_training": config["training"]["seed"]},
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            **{package: version(package) for package in ("numpy", "pandas", "scikit-learn")},
        },
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "code": {name: _sha256(repo / name) for name in ("src/alert_tuning.py", "src/evaluate.py")},
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-scores", required=True, type=Path)
    parser.add_argument("--validation-scores", required=True, type=Path)
    parser.add_argument("--timeline", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    val_start, val_end = _resolve_validation_window(args.timeline)
    report = run_grid(
        load_scores(args.calibration_scores), load_scores(args.validation_scores),
        load_timeline(args.timeline),
        validation_start=val_start,
        validation_end=val_end,
    )
    report["provenance"] = _provenance(args, argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "alert_tuning.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = []
    for candidate in report["candidates"]:
        row = {key: value for key, value in candidate.items() if key not in ("episodes", "incidents")}
        row["max_detected_incident_delay_minutes"] = max(
            (event["delay_minutes"] for event in candidate["incidents"] if event["detected"]),
            default=None,
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out_dir / "candidates.csv", index=False)
    print(pd.DataFrame(rows)[[
        "quantile", "m", "k", "raw_score_ap", "precision", "recall", "f1",
        "false_alarm_episodes_per_day", "max_detected_incident_delay_minutes",
    ]].to_string(index=False))
    return report


if __name__ == "__main__":
    main()
