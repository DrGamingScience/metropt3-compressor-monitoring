"""Reproduce Issue #9 Step 2: locked Fold 2 test scoring and evaluation."""
from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate
from src.features import FEATURE_COLUMNS

ROOT = Path("outputs/issue9")
REPORT = Path("docs/issue9")
FOLD2_DIR = Path("data/processed/fold2")
LOCK_PATH = REPORT / "locked_config.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_test_features(timeline: pd.DataFrame, features_path: Path, out_path: Path) -> pd.DataFrame:
    valid_test = timeline.loc[(timeline["split"] == "test") & (timeline["is_valid"]), "timestamp"]
    features = pd.read_csv(features_path, parse_dates=["timestamp"]).set_index("timestamp")
    missing = set(valid_test) - set(features.index)
    if missing:
        raise ValueError(f"Missing {len(missing)} valid test timestamps in {features_path}")
    test_features = features.loc[valid_test, FEATURE_COLUMNS].reset_index()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    test_features.to_csv(out_path, index=False, date_format="%Y-%m-%dT%H:%M:%S", lineterminator="\n")
    return test_features


def run_score_command(score_command: str) -> None:
    tokens = shlex.split(score_command)
    if tokens and tokens[0] == "python":
        tokens[0] = sys.executable
    subprocess.run(tokens, check=True)


def main() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    fold2 = lock["fold2"]
    q = float(lock["quantile"])
    persistence = str(lock["persistence"])

    # Verify Fold 2 inputs match locked SHA256.
    for key in ("timeline", "features"):
        actual = digest(FOLD2_DIR / f"{key}.csv")
        expected = fold2["inputs"][key]
        if actual != expected:
            raise ValueError(f"Fold 2 {key} SHA256 mismatch: {actual} != {expected}")

    timeline = evaluate.load_timeline(FOLD2_DIR / "timeline.csv")
    test_features_path = ROOT / "test_features.csv"
    test_features = build_test_features(timeline, FOLD2_DIR / "features.csv", test_features_path)

    test_timeline = timeline[timeline["split"] == "test"]
    total_test_minutes = int(len(test_timeline))
    valid_test_minutes = int(test_timeline["is_valid"].sum())
    incident_minutes_valid = int((test_timeline["is_valid"].astype(bool) & (test_timeline["label"] == 1)).sum())

    summary_rows = []
    incident_rows = []
    detailed_runs = []

    for run in fold2["runs"]:
        name = run["detector"]
        seed = run["seed"]
        config_path = Path(run["config"])
        cal_path = Path(run["score_files"]["calibration"]["path"])

        if digest(config_path) != run["config_sha256"]:
            raise ValueError(f"Config SHA256 mismatch for {name}: {config_path}")
        if digest(cal_path) != run["score_files"]["calibration"]["sha256"]:
            raise ValueError(f"Calibration SHA256 mismatch for {name}: {cal_path}")

        cal_scores = evaluate.load_scores(cal_path)
        evaluate.align_split(cal_scores, timeline, "calibration")
        recomputed_threshold = evaluate.compute_quantile_threshold(cal_scores, q)
        if not np.isclose(recomputed_threshold, float(run["threshold"]), rtol=1e-12, atol=1e-12):
            raise ValueError(
                f"Threshold mismatch for {name}: {recomputed_threshold} != {run['threshold']}"
            )

        out_scores_path = ROOT / name / "test_scores.csv"
        out_scores_path.parent.mkdir(parents=True, exist_ok=True)
        run_score_command(run["score_command"])

        test_scores = evaluate.load_scores(out_scores_path)
        evaluate.align_split(test_scores, timeline, "test")

        report = evaluate.evaluate_split(
            test_scores,
            timeline,
            "test",
            float(run["threshold"]),
            persistence,
        )

        delays = [
            float(inc["delay_minutes"])
            for inc in report["incidents"]
            if inc["detected"] and inc["delay_minutes"] is not None
        ]
        row = {
            "detector": name,
            "seed": seed if seed is not None else "fixed",
            "quantile": q,
            "persistence": persistence,
            "threshold": float(run["threshold"]),
            "ap": report["ap"],
            "precision": report["precision"],
            "recall": report["recall"],
            "f1": report["f1"],
            "tp": report["tp"],
            "fp": report["fp"],
            "fn": report["fn"],
            "tn": report["tn"],
            "total_episodes": report["total_episodes"],
            "false_alarm_episodes": report["false_alarm_episodes"],
            "false_alarm_episodes_per_day": report["false_alarm_episodes_per_day"],
            "incidents_detected": report["incidents_detected"],
            "incidents_total": report["incidents_total"],
            "mean_delay_minutes": float(np.mean(delays)) if delays else np.nan,
            "max_delay_minutes": float(np.max(delays)) if delays else np.nan,
            "valid_minutes": report["valid_minutes"],
        }
        for inc in report["incidents"]:
            eid = inc["event_id"]
            row[f"{eid}_detected"] = inc["detected"]
            row[f"{eid}_delay_min"] = inc["delay_minutes"]
            incident_rows.append(
                {
                    "detector": name,
                    "seed": seed if seed is not None else "fixed",
                    **inc,
                }
            )
        summary_rows.append(row)
        compact_report = {k: v for k, v in report.items() if k != "episodes"}
        detailed_runs.append(
            {
                "detector": name,
                "seed": seed,
                "threshold": float(run["threshold"]),
                "test_scores_path": out_scores_path.as_posix(),
                "test_scores_sha256": digest(out_scores_path),
                "test_scores_rows": int(len(test_scores)),
                "report": compact_report,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    incidents_df = pd.DataFrame(incident_rows)

    REPORT.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(REPORT / "fold2_test.csv", index=False, float_format="%.12g", lineterminator="\n")
    incidents_df.to_csv(
        REPORT / "fold2_test_incidents.csv", index=False, float_format="%.12g", lineterminator="\n"
    )
    payload = {
        "protocol": lock["protocol"],
        "quantile": q,
        "persistence": persistence,
        "test_features_path": test_features_path.as_posix(),
        "test_features_rows": int(len(test_features)),
        "test_features_sha256": digest(test_features_path),
        "test_split_coverage": {
            "total_minutes": total_test_minutes,
            "valid_minutes": valid_test_minutes,
            "valid_fraction": valid_test_minutes / total_test_minutes,
            "valid_days": valid_test_minutes / 1440.0,
            "valid_incident_minutes": incident_minutes_valid,
        },
        "runs": detailed_runs,
    }
    (REPORT / "fold2_test_summary.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )

    cols = [
        "detector",
        "ap",
        "precision",
        "recall",
        "f1",
        "false_alarm_episodes_per_day",
        "incidents_detected",
        "incidents_total",
        "E03_detected",
        "E03_delay_min",
        "E04_detected",
        "E04_delay_min",
    ]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
