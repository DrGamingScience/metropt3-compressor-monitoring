"""Run the fixed Autoencoder architecture and weight-decay sweep on CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from src import autoencoder as ae
from src.audit import get_split_boundaries, read_protocol_from_summary
from src.evaluate import TIMELINE_COLUMNS, align_split, compute_quantile_threshold, evaluate_split

VALIDATION_START = pd.Timestamp("2020-06-05")
VALIDATION_END = pd.Timestamp("2020-06-22")
QUANTILES = (.90, .95, .975, .99, .995)
SEEDS = (42, 7, 123)
CONFIGS = tuple((latent, decay) for latent in (4, 8, 16) for decay in (0., 1e-4))
BASELINE = (8, 0., 42)
CUDA_WORKSPACE = ":4096:8"


def _resolve_validation_window(features_path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    protocol = read_protocol_from_summary(features_path)
    if protocol == "legacy":
        return VALIDATION_START, VALIDATION_END
    bounds = get_split_boundaries(protocol)["validation"]
    return bounds["start"], bounds["end"]


def evaluate_candidate(
    calibration_scores,
    validation_scores,
    timeline,
    validation_start: pd.Timestamp = VALIDATION_START,
    validation_end: pd.Timestamp = VALIDATION_END,
):
    """Validate complete split coverage, then evaluate only the fixed prefix."""
    calibration = align_split(calibration_scores, timeline, "calibration")
    validation = align_split(validation_scores, timeline, "validation")
    included = validation.timestamp.ge(validation_start) & validation.timestamp.lt(validation_end)
    if (validation.label.eq(1) & ~included).any():
        raise ValueError("validation window would exclude incident minutes")
    period = validation.loc[included]
    scores = period.loc[period.is_valid.eq(1), ["timestamp", "score"]]
    valid_calibration = calibration.loc[calibration.is_valid.eq(1), "score"].to_numpy()
    reports = []
    for quantile in QUANTILES:
        threshold = compute_quantile_threshold(valid_calibration, quantile)
        report = evaluate_split(scores, period[TIMELINE_COLUMNS], "validation", threshold)
        reports.append(dict(report, quantile=quantile))
    return reports


def rank_shortlist(runs, shortlist):
    """Use all three paired seeds and population standard deviation."""
    ranking = []
    for latent, decay in shortlist:
        paired = [run for run in runs if (run["latent_dim"], run["weight_decay"]) == (latent, decay)]
        if sorted(run["seed"] for run in paired) != sorted(SEEDS):
            raise ValueError("shortlisted configurations require exactly one result per seed")
        aps = {str(run["seed"]): run["ap"] for run in paired}
        values = list(aps.values())
        ranking.append(dict(latent_dim=latent, weight_decay=decay, seed_ap=aps,
                            mean_ap=float(np.mean(values)), std_ap=float(np.std(values))))
    return sorted(ranking, key=lambda row: (-row["mean_ap"], row["latent_dim"], row["weight_decay"]))


def write_json(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def baseline_config(model_dir, inputs):
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    source, training = config["source"], config["training"]
    for key in ("features", "timeline"):
        if source[f"{key}_sha256"] != inputs[key]["sha256"]:
            raise ValueError(f"baseline {key} checksum differs from experiment data")
    if (config["architecture"] != [35, 24, 8, 24, 35]
            or config["optimizer"] != dict(name="Adam", lr=.001, weight_decay=0., batch_size=256)
            or any(training[key] != value for key, value in ae.DEFAULTS.items())
            or config["training_device"] != "cuda:0" or config["dtype"] != "float64"):
        raise ValueError("baseline is not the required latent-8, decay-0, seed-42 CUDA model")
    return config


def compact_report(report):
    return {key: value for key, value in report.items() if key != "episodes"}


def run_candidate(config, reference, evaluation_rows, timeline, model_root, output_root,
                  baseline_model, metadata,
                  validation_start: pd.Timestamp = VALIDATION_START,
                  validation_end: pd.Timestamp = VALIDATION_END):
    latent, decay, seed = config
    name = f"latent{latent}-decay{decay:g}-seed{seed}"
    model_dir = model_root / name
    output_dir = output_root / name
    output_dir.mkdir(parents=True, exist_ok=False)
    reused = config == BASELINE and baseline_model is not None
    measurement_start = time.perf_counter()
    if reused:
        saved = baseline_config(baseline_model, metadata["inputs"])
        bundle = ae.load(baseline_model)  # Check both artifact hashes before copying.
        model_dir.mkdir(parents=True, exist_ok=False)
        for filename in ("config.json", saved["artifact"]["filename"], saved["scaler_artifact"]["filename"]):
            shutil.copy2(baseline_model / filename, model_dir / filename)
        if bundle["training"]["optimization_rows"] != int(len(reference) * .8):
            raise ValueError("baseline optimization rows differ from reference handoff")
        scaler = ae.StandardScaler().fit(reference[:int(len(reference) * .8)])
        np.testing.assert_array_equal(scaler.mean_, bundle["scaler"].mean_)
        np.testing.assert_array_equal(scaler.var_, bundle["scaler"].var_)
    else:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        fit_start = time.perf_counter()
        bundle = ae.fit(reference, latent_dim=latent, weight_decay=decay,
                        device="cuda:0", seed=seed, verbose=True)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - fit_start
        assert all(p.device == torch.device("cuda:0") and p.dtype == torch.float64
                   for p in bundle["model"].parameters())
        peak = torch.cuda.max_memory_allocated()
        assert peak > 0, "CUDA training must allocate device memory"
        bundle["model"].cpu()
        saved = ae.save(bundle, model_dir, dict(
            training_device="cuda:0", training_seconds=training_seconds,
            peak_allocated_vram_bytes=peak, gpu_name=torch.cuda.get_device_name(0),
            cuda_version=torch.version.cuda, cublas_workspace_config=CUDA_WORKSPACE,
            deterministic_algorithms=True, **metadata,
        ))
    reloaded = ae.load(model_dir)
    scores, score_files = {}, {}
    for split, (timestamps, values) in evaluation_rows.items():
        original = ae.score(bundle, values)
        restored = ae.score(reloaded, values)
        np.testing.assert_array_equal(original, restored)
        scores[split] = pd.DataFrame({"timestamp": timestamps, "score": restored})
        path = output_dir / f"{split}_scores.csv"
        scores[split].to_csv(path, index=False, date_format=ae.TIMESTAMP_FORMAT)
        score_files[split] = dict(rows=len(restored), sha256=ae._sha256(path))
    reports = evaluate_candidate(
        scores["calibration"],
        scores["validation"],
        timeline,
        validation_start=validation_start,
        validation_end=validation_end,
    )
    write_json(output_dir / "evaluation.json", reports)
    if reused:
        q95 = reports[1]
        np.testing.assert_allclose(
            [q95[name] for name in ("ap", "precision", "recall", "f1", "false_alarm_episodes_per_day")],
            [.7635121, .7677742, .7511360, .7593640, 26.7122], rtol=0,
            atol=5e-5,
        )
        assert q95["incidents"][0]["delay_minutes"] == 0
    result = dict(
        name=name, latent_dim=latent, weight_decay=decay, seed=seed, ap=reports[0]["ap"],
        baseline_reused=reused, reloaded_scores_identical=True,
        training_device=saved["training_device"], score_device=saved["device"],
        training_seconds=saved["training_seconds"], peak_allocated_vram_bytes=saved["peak_allocated_vram_bytes"],
        epochs_run=saved["training"]["epochs_run"], best_epoch=saved["training"]["best_epoch"],
        best_holdout_mse=saved["training"]["best_holdout_mse"],
        config_sha256=ae._sha256(model_dir / "config.json"),
        weights_sha256=saved["artifact"]["sha256"], scaler_sha256=saved["scaler_artifact"]["sha256"],
        score_files=score_files, reports=[compact_report(report) for report in reports],
        processing_seconds=time.perf_counter() - measurement_start,
    )
    best_f1 = max(reports, key=lambda row: row["f1"])
    print(f'Finished {name}: AP={result["ap"]:.7f}, best F1={best_f1["f1"]:.7f} '
          f'at Q={best_f1["quantile"]:g}; train={result["training_seconds"]:.1f}s, '
          f'peak CUDA={result["peak_allocated_vram_bytes"] / 2**20:.1f} MiB', flush=True)
    return result


def summarize(runs):
    operating_points = [dict(run=run["name"], **report) for run in runs for report in run["reports"]]
    best_f1 = max(operating_points, key=lambda report: report["f1"])
    budgets = {}
    for limit in (1, 5, 10):
        feasible = [report for report in operating_points
                    if report["false_alarm_episodes_per_day"] <= limit]
        budgets[str(limit)] = dict(
            qualifying_points=len(feasible),
            detects_incident=sum(report["incidents_detected"] > 0 for report in feasible),
            best_f1=max(feasible, key=lambda report: report["f1"], default=None),
        )
    return dict(best_observed_f1=best_f1, false_alarm_episode_budgets_per_valid_day=budgets)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUDA_WORKSPACE
    assert torch.cuda.is_available(), "CUDA training requires CUDA"
    gpu = torch.cuda.get_device_name(0)
    assert "RTX 5060 Ti" in gpu, f"Experiment requires an RTX 5060 Ti, got {gpu}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    args.artifact_dir.mkdir(parents=True, exist_ok=False)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    command = subprocess.list2cmdline([sys.executable, "-m", "src.model_tuning",
                                      *(sys.argv[1:] if argv is None else argv)])
    environment = dict(
        platform=platform.platform(), executable=sys.executable, python=platform.python_version(),
        torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
        scikit_learn=ae.sklearn.__version__, cuda=torch.version.cuda, gpu=gpu,
        gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        dtype="float64", tf32=False, deterministic_algorithms=True,
        cublas_workspace_config=CUDA_WORKSPACE,
    )
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    freeze_path = args.out_dir / "environment.txt"
    freeze_path.write_text(freeze, encoding="utf-8")
    environment["pip_freeze_sha256"] = ae._sha256(freeze_path)
    print(f'GPU {gpu}, CUDA {environment["cuda"]}, PyTorch {environment["torch"]}', flush=True)

    paths = {name: args.data_dir / f"{name}.csv"
             for name in ("features", "timeline", "train_reference_features")}
    inputs = {name: dict(filename=path.name, sha256=ae._sha256(path)) for name, path in paths.items()}
    features, timeline = ae.read_tables(paths["features"], paths["timeline"])
    reference = ae.reference_rows(features, timeline).reset_index(drop=True)
    pd.testing.assert_frame_equal(reference, ae.read_features(paths["train_reference_features"]))
    X = reference[ae.FEATURE_COLUMNS].to_numpy()
    evaluation_rows = {}
    for split in ("calibration", "validation"):
        rows = ae._selected_rows(features, timeline, timeline.split.eq(split) & timeline.is_valid.eq(1))
        evaluation_rows[split] = rows.timestamp.to_numpy(), rows[ae.FEATURE_COLUMNS].to_numpy()

    repo = Path(__file__).resolve().parents[1]
    code = {f"src/{name}.py": ae._sha256(repo / "src" / f"{name}.py")
            for name in ("autoencoder", "model_tuning", "evaluate", "features", "audit")}
    base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    cut = int(len(reference) * .8)
    reference_set = dict(rows=len(reference), optimization_rows=cut, holdout_rows=len(reference) - cut)
    for name, index in [("first_timestamp", 0), ("last_timestamp", -1),
                        ("optimization_last_timestamp", cut - 1), ("holdout_first_timestamp", cut)]:
        reference_set[name] = reference.timestamp.iloc[index].isoformat()
    val_start, val_end = _resolve_validation_window(paths["features"])
    selected = timeline.loc[
        timeline.split.eq("validation") & timeline.is_valid.eq(1)
        & timeline.timestamp.ge(val_start) & timeline.timestamp.lt(val_end)
    ]
    metadata = dict(git_commit=base_commit, code_sha256=code, inputs=inputs, reference_set=reference_set)
    summary = dict(
        experiment="Autoencoder validation architecture and weight-decay tuning",
        **metadata, environment=environment, command=command,
        validation_start_inclusive=val_start.isoformat(),
        validation_end_exclusive=val_end.isoformat(),
        validation_timestamps_sha256=hashlib.sha256(
            selected.timestamp.dt.strftime(ae.TIMESTAMP_FORMAT).str.cat(sep="\n").encode("ascii")
        ).hexdigest(),
        validation_valid_minutes=len(selected),
        calibration_valid_minutes=len(evaluation_rows["calibration"][0]),
        full_validation_score_rows=len(evaluation_rows["validation"][0]),
        quantiles=QUANTILES, seeds=SEEDS, test_scored=False, runs=[],
    )
    if args.baseline_model:
        path = args.baseline_model / "config.json"
        config = baseline_config(args.baseline_model, inputs)
        summary["baseline_source"] = dict(
            path=str(path), config_sha256=ae._sha256(path), git_commit=config["git_commit"],
            fit_script_sha256=config["fit_script_sha256"], environment=config["library_versions"],
        )
    results_path = args.out_dir / "results.json"

    def execute(latent, decay, seed):
        run = run_candidate((latent, decay, seed), X, evaluation_rows, timeline, args.artifact_dir,
                            args.out_dir, args.baseline_model, metadata,
                            validation_start=val_start, validation_end=val_end)
        summary["runs"].append(run)
        write_json(results_path, summary)

    for latent, decay in CONFIGS:
        execute(latent, decay, SEEDS[0])
    seed42_ranking = sorted(summary["runs"], key=lambda run: (-run["ap"], run["latent_dim"], run["weight_decay"]))
    shortlist = [(run["latent_dim"], run["weight_decay"]) for run in seed42_ranking[:2]]
    summary["seed42_ranking"] = [run["name"] for run in seed42_ranking]
    summary["shortlist"] = [{"latent_dim": latent, "weight_decay": decay} for latent, decay in shortlist]
    print(f"Seed-42 shortlist: {shortlist}; paired repeats: {SEEDS[1:]}", flush=True)
    for latent, decay in shortlist:
        for seed in SEEDS[1:]:
            execute(latent, decay, seed)
    summary["shortlist_ranking"] = rank_shortlist(summary["runs"], shortlist)
    summary.update(summarize(summary["runs"]))
    write_json(results_path, summary)


if __name__ == "__main__":
    main()
