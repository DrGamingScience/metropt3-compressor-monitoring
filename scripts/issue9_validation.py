"""Reproduce the #9 validation grid and lock using pinned #24 releases."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src import autoencoder, ecod, evaluate, isolation_forest, mad
from src.features import FEATURE_COLUMNS

RELEASES = {
    "mad": "a97227bc9ec00575e44e117e39b3bdc2438ed7293d1687114131b85d75f41b3f",
    "ecod": "de23d60d6a605f870831115c9aa5afb69c2c1d16c6aeda230276d84ce8e4bf6b",
    "isolation_forest": "b8880db2a12f18a18bde1b4626c49f0ed815aa1511a0b822e1d5f9998c242b2d",
    "autoencoder": "9d6f552349b85a3f43a0a27b4c8b96a981a75fe2d9b50f5651cd748cd62cb83c",
}
MODELS = {"mad": mad, "ecod": ecod, "isolation_forest": isolation_forest,
          "autoencoder": autoencoder}
ROOT = Path("outputs/issue9")
REPORT = Path("docs/issue9")
FA = "false_alarm_episodes_per_day"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack():
    for name, expected in RELEASES.items():
        filename = name.replace("_", "-") + "-issue-24-2fold-v1.zip"
        archive = Path("outputs/releases") / filename
        if digest(archive) != expected:
            raise ValueError(f"Unexpected release checksum: {archive}")
        with ZipFile(archive) as bundle:
            bundle.extractall(ROOT)


def verify_run(name, seed, fold, timeline, features, hashes):
    module = MODELS[name]
    suffix = Path(name) / fold
    if seed:
        suffix /= f"seed{seed}"
    model_dir = ROOT / "artifacts" / suffix
    config_file = model_dir / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    actual_seed = config.get("training", {}).get("seed", config.get("seed"))
    if actual_seed != seed:
        raise ValueError(f"Seed mismatch: {suffix}")
    for key, checksum in hashes.items():
        if config["source"][key + "_sha256"] != checksum:
            raise ValueError(f"Input mismatch: {suffix} {key}")
    model = module.load(model_dir)
    scores = {}
    info = {"detector": name, "seed": seed, "config": config_file.as_posix(),
            "config_sha256": digest(config_file), "fit_commit": config["git_commit"],
            "score_files": {}}
    info["model_settings"] = {key: config[key] for key in
                              ("parameters", "architecture", "preprocessing", "artifact", "scaler_artifact")
                              if key in config}
    splits = ["calibration", "validation"] if fold == "fold1" else ["calibration"]
    for split in splits:
        path = ROOT / "outputs" / suffix / f"{split}_scores.csv"
        frame = evaluate.load_scores(path)
        evaluate.align_split(frame, timeline, split)
        matrix = features.loc[frame.timestamp, FEATURE_COLUMNS].to_numpy()
        # Both files must be reproducible from the same serialized preprocessing and model.
        np.testing.assert_allclose(module.score(model, matrix), frame.score,
                                   rtol=1e-8, atol=1e-10, err_msg=str(path))
        scores[split] = frame
        info["score_files"][split] = {"path": path.as_posix(), "sha256": digest(path),
                                      "rows": len(frame)}
    return info, scores


def read_fold(fold):
    folder = Path("data/processed") / fold
    summary = json.loads((folder / "feature_summary.json").read_text(encoding="utf-8"))
    if summary["protocol"] != fold:
        raise ValueError(f"Unexpected protocol in {folder}")
    hashes = {key: digest(folder / f"{key}.csv") for key in ("timeline", "features")}
    timeline = evaluate.load_timeline(folder / "timeline.csv")
    features = pd.read_csv(folder / "features.csv", parse_dates=["timestamp"]).set_index("timestamp")
    return timeline, features, hashes, summary["config"]


def main():
    unpack()
    timeline, features, hashes, params = read_fold("fold1")
    grids, runs = [], []
    for name in MODELS:
        seeds = [None] if name in ("mad", "ecod") else [42, 7, 123]
        for seed in seeds:
            info, scores = verify_run(name, seed, "fold1", timeline, features, hashes)
            grid = evaluate.evaluate_grid(scores["validation"], scores["calibration"], timeline)
            grids.append(grid.assign(detector=name, seed=seed or "fixed"))
            runs.append((info, scores))
    grid = pd.concat(grids, ignore_index=True)
    primary = grid[grid.seed.isin(["fixed", 42])]
    shared = primary.groupby(["quantile", "persistence"], as_index=False).agg(
        mean_f1=("f1", "mean"), worst_fa=(FA, "max"),
        min_detected=("incidents_detected", "min"), all_meet_budget=("meets_budget", "all"))
    ranked = shared[shared.min_detected == 2].sort_values(
        ["mean_f1", "worst_fa", "quantile", "persistence"], ascending=[False, True, False, True])
    if ranked.empty:
        raise ValueError("No shared rule detects both incidents for all detectors")
    rule = ranked.iloc[0]
    q, persistence = float(rule["quantile"]), rule["persistence"]
    print(shared.to_string(index=False), flush=True)
    # For display only, retain a full-detection row even if the budget is infeasible.
    budget = (primary[primary.incidents_detected == 2]
              .sort_values(["is_best", "f1", FA], ascending=[False, False, True])
              .drop_duplicates("detector"))
    print(budget[["detector", "quantile", "persistence", "f1", FA, "meets_budget"]], flush=True)
    lock = {
        "protocol": "2-fold expanding window, #22/#24",
        "evaluator_commit": "a9384d70e7b0aebc09f67cc7f8e7eff82a79e232",
        "release_sha256": RELEASES, "feature_parameters": params,
        "selection": "Fold 1: require 2/2 each, maximize mean F1 across four detectors (seed 42 where applicable), then lower worst FA/day, higher q, lexical persistence",
        "quantile": q, "persistence": persistence, "threshold_method": "numpy.quantile linear, strict >",
        "secondary_budget": {"max_fa_per_valid_day": evaluate.DEFAULT_MAX_FALSE_ALARM_RATE,
                             "require_all_incidents": True,
                             "feasible_shared_rules": int(shared.all_meet_budget.sum())},
        "grid_quantiles": list(evaluate.DEFAULT_GRID_QUANTILES),
        "grid_persistence": list(evaluate.DEFAULT_GRID_PERSISTENCES),
        "fold1": {"inputs": hashes, "runs": []},
    }
    metrics = []
    for info, scores in runs:
        threshold = evaluate.compute_quantile_threshold(scores["calibration"], q)
        report = evaluate.evaluate_split(scores["validation"], timeline, "validation", threshold, persistence)
        info["threshold"] = threshold
        lock["fold1"]["runs"].append(info)
        row = {"detector": info["detector"], "seed": info["seed"] or "fixed"}
        for key in ("ap", "precision", "recall", "f1", FA, "incidents_detected", "valid_minutes"):
            row[key] = report[key]
        for incident in report["incidents"]:
            row[incident["event_id"] + "_delay_min"] = incident["delay_minutes"]
        metrics.append(row)
    # Only after selection, derive numerical thresholds from Fold 2 calibration.
    timeline, features, hashes, params2 = read_fold("fold2")
    if params != params2:
        raise ValueError("Feature settings differ between folds")
    lock["fold2"] = {"inputs": hashes, "runs": []}
    for name in MODELS:
        seed = None if name in ("mad", "ecod") else 42
        info, scores = verify_run(name, seed, "fold2", timeline, features, hashes)
        info["threshold"] = evaluate.compute_quantile_threshold(scores["calibration"], q)
        model_dir = Path(info["config"]).parent.as_posix()
        info["score_command"] = (f"python -m src.{name} score --features outputs/issue9/test_features.csv "
                                 f"--model-dir {model_dir} --out outputs/issue9/{name}/test_scores.csv")
        lock["fold2"]["runs"].append(info)
    REPORT.mkdir(parents=True, exist_ok=True)
    for filename, table in [("validation", pd.DataFrame(metrics)), ("grid", grid), ("shared", shared),
                            ("budget", budget)]:
        table.to_csv(REPORT / f"{filename}.csv", index=False, float_format="%.12g", lineterminator="\n")
    (REPORT / "locked_config.json").write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8", newline="\n")
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
