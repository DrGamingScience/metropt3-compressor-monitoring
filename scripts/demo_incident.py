"""End-to-end demo for one reported incident (#12).

Follows a single incident through the whole pipeline, using only the
project's CSV tables and handed-off artifacts:

1. raw sensors around the incident        (src.visualize raw panel)
2. per-minute features: baseline vs incident (35-feature table, #3/#22)
3. anomaly scores of every detector         (src.visualize compare)
4. alert episodes under the locked rule     (src.evaluate, #8/#23)
5. per-sensor attribution                   (MAD contributions #4, AE errors #7)

The baseline is the last ``--baseline-minutes`` valid feature rows before the
incident start (skipping any data gap right before it), so the comparison
never looks past the incident start.

Example (Fold 1, E02, #9 locked config):

    python -m scripts.demo_incident --incident E02 \
      --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv \
      --split validation --quantile 0.90 --persistence 5/10 \
      --detector MAD outputs/mad/fold1/validation_scores.csv outputs/mad/fold1/calibration_scores.csv \
      --detector ECOD ... --detector "Isolation Forest" ... --detector Autoencoder ... \
      --log-scale Autoencoder \
      --mad-model artifacts/mad/fold1 --ae-model artifacts/autoencoder/fold1/seed42 \
      --out-dir docs/demo/E02
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import autoencoder as ae  # noqa: E402
from src import mad  # noqa: E402
from src import visualize as viz  # noqa: E402
from src.audit import ANALOG_SENSORS, INCIDENTS, load_raw_metropt  # noqa: E402
from src.evaluate import (  # noqa: E402
    align_split,
    compute_alert_mask,
    compute_quantile_threshold,
    evaluate_incidents,
    extract_alert_episodes,
    load_scores,
    load_timeline,
    parse_persistence,
)
from src.features import FEATURE_COLUMNS  # noqa: E402

TS = "%Y-%m-%dT%H:%M:%S"


def incident_window(timeline: pd.DataFrame, incident: str):
    rows = timeline.loc[timeline["event_id"] == incident, "timestamp"]
    if rows.empty:
        raise ValueError(f"{incident} has no rows on this timeline")
    return pd.Timestamp(rows.min()), pd.Timestamp(rows.max())


def feature_rows(features: pd.DataFrame, start, end) -> pd.DataFrame:
    ts = pd.to_datetime(features["timestamp"])
    return features.loc[(ts >= start) & (ts <= end)]


def feature_snapshot(base: pd.DataFrame, inc: pd.DataFrame) -> pd.DataFrame:
    """Median of each sensor's mean/std feature, baseline vs incident."""
    out = []
    for sensor in ANALOG_SENSORS:
        for stat in ("mean", "std"):
            col = f"{sensor}_{stat}"
            b, i = float(base[col].median()), float(inc[col].median())
            out.append({"feature": col, "baseline_median": b, "incident_median": i, "change": i - b})
    return pd.DataFrame(out)


def attribution(mad_bundle, ae_bundle, base: pd.DataFrame, inc: pd.DataFrame) -> pd.DataFrame:
    """Mean per-sensor MAD contribution and AE error, baseline vs incident minutes."""
    rows = []
    for name, fn, bundle in (
        ("MAD contribution", mad.sensor_contributions, mad_bundle),
        ("Autoencoder error", ae.sensor_errors, ae_bundle),
    ):
        if bundle is None:
            continue
        b = fn(bundle, base[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).mean(axis=0)
        i = fn(bundle, inc[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).mean(axis=0)
        for sensor, bv, iv in zip(ANALOG_SENSORS, b, i):
            rows.append({"model": name, "sensor": sensor, "baseline": float(bv), "incident": float(iv)})
    return pd.DataFrame(rows)


def plot_attribution(attr: pd.DataFrame, incident: str, out: Path) -> Path:
    models = list(attr["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.1), squeeze=False)
    y = np.arange(len(ANALOG_SENSORS))
    for ax, model in zip(axes[0], models):
        part = attr.loc[attr["model"] == model].set_index("sensor").loc[ANALOG_SENSORS]
        ax.barh(y + 0.2, part["baseline"], height=0.4, color="#adb5bd", label="baseline (before incident)")
        ax.barh(y - 0.2, part["incident"], height=0.4, color="#c92a2a", label=f"during {incident}")
        ax.set_yticks(y, [viz.SENSOR_LABELS[s] for s in ANALOG_SENSORS], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{model} per sensor (mean over minutes)", loc="left", fontsize=10, fontweight="bold")
        ax.grid(True, axis="x", ls=":", alpha=0.5)
        if model.startswith("Autoencoder"):
            ax.set_xscale("log")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=viz.DPI)
    plt.close(fig)
    return out


def detector_alerts(detectors, timeline, split, quantile, rule, start, end):
    """Threshold, incident detection and alert episodes inside [start, end) per detector."""
    out = []
    for name, scores_path, cal_path in detectors:
        thr = compute_quantile_threshold(load_scores(cal_path), quantile)
        aligned = align_split(load_scores(scores_path), timeline, split)
        incidents = evaluate_incidents(aligned, thr, rule)
        episodes = [
            e for e in extract_alert_episodes(aligned, thr, rule)
            if pd.Timestamp(e["end"]) >= start and pd.Timestamp(e["start"]) < end
        ]
        mask = compute_alert_mask(aligned, thr, rule)
        ts = aligned["timestamp"]
        out.append({
            "detector": name,
            "threshold": thr,
            "incidents": incidents,
            "alert_minutes_in_window": int(mask[((ts >= start) & (ts < end)).to_numpy()].sum()),
            "episodes_in_window": episodes,
        })
    return out


def write_markdown(path: Path, args, start, end, snapshot, alerts, attr, base_rows) -> None:
    len_base, base_from, base_to = len(base_rows), base_rows["timestamp"].iloc[0], base_rows["timestamp"].iloc[-1]
    rule = f"{args.persistence[0]}/{args.persistence[1]}"
    info = INCIDENTS[args.incident]
    lines = [
        f"# Demo {args.incident}: từ dữ liệu thô đến cảnh báo",
        "",
        f"{info['name']}, `{start:{TS}}` → `{end:{TS}}` (nhãn trên timeline, gồm cả hai đầu mút). "
        f"Split `{args.split}`, ngưỡng phân vị calibration `q={args.quantile:g}`, persistence `{rule}`. "
        f"Baseline là {len_base} phút hợp lệ gần nhất trước sự cố (`{base_from}` → `{base_to}`).",
        "",
        "## 1. Dữ liệu thô",
        "",
        f"![raw](raw_sensors_{args.incident}.png)",
        "",
        "## 2. Đặc trưng theo phút (trung vị)",
        "",
        "| Đặc trưng | Baseline | Trong sự cố | Thay đổi |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| `{r.feature}` | {r.baseline_median:.4g} | {r.incident_median:.4g} | {r.change:+.4g} |"
        for r in snapshot.itertuples()
    ]
    lines += ["", "## 3. Score của bốn detector", "", "![compare](compare.png)", "",
              "## 4. Cảnh báo", "",
              "| Detector | Ngưỡng | Phát hiện | Cảnh báo đầu tiên | Độ trễ (phút) | Phút cảnh báo trong khung | Đợt trong khung |",
              "|---|---:|---|---|---:|---:|---:|"]
    for a in alerts:
        inc = next((i for i in a["incidents"] if i["event_id"] == args.incident), None)
        det = inc and inc["detected"]
        lines.append(
            f"| {a['detector']} | {a['threshold']:.6g} | {'có' if det else 'không'} | "
            f"{inc['first_alert_timestamp'] if det else '—'} | "
            f"{inc['delay_minutes'] if det else '—'} | {a['alert_minutes_in_window']:,} | {len(a['episodes_in_window'])} |"
        )
    if not attr.empty:
        lines += ["", "## 5. Cảm biến nào gây bất thường", "", "![attribution](attribution.png)", "",
                  "| Mô hình | Cảm biến | Baseline | Trong sự cố | Tỉ lệ |", "|---|---|---:|---:|---:|"]
        for r in attr.itertuples():
            ratio = r.incident / r.baseline if r.baseline else float("inf")
            lines.append(f"| {r.model} | {r.sensor} | {r.baseline:.4g} | {r.incident:.4g} | {ratio:.2f}× |")
    lines += ["", "## Lệnh tái tạo", "", "```bash", args.command, "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m scripts.demo_incident", description=__doc__.splitlines()[0])
    p.add_argument("--incident", required=True, choices=sorted(INCIDENTS))
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--detector", nargs=3, action="append", required=True, metavar=("NAME", "SCORES", "CALIBRATION"))
    p.add_argument("--log-scale", action="append", default=[], metavar="NAME")
    p.add_argument("--quantile", type=float, default=0.90)
    p.add_argument("--persistence", default="5/10")
    p.add_argument("--mad-model", type=Path)
    p.add_argument("--ae-model", type=Path)
    p.add_argument("--raw-csv", type=Path, default=Path("data/raw/extracted/MetroPT3(AirCompressor).csv"))
    p.add_argument("--pad-hours", type=float, default=6.0)
    p.add_argument("--baseline-minutes", type=int, default=360,
                   help="number of valid minutes right before the incident used as baseline")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        args.persistence = parse_persistence(args.persistence)
    except ValueError as exc:
        p.error(f"--persistence: {exc}")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    timeline = load_timeline(args.timeline)
    start, end = incident_window(timeline, args.incident)
    pad = pd.Timedelta(hours=args.pad_hours)
    win_start, win_end = start - pad, end + pd.Timedelta(minutes=1) + pad
    detectors = [(n, Path(s), Path(c)) for n, s, c in args.detector]

    viz.plot_raw_incident(load_raw_metropt(args.raw_csv), args.incident, out / f"raw_sensors_{args.incident}.png", pad=pad)
    viz.plot_comparison(
        detectors, args.timeline, args.split, out / "compare.png", quantile=args.quantile,
        log_scale=args.log_scale, start=f"{win_start:{TS}}", end=f"{win_end:{TS}}", persistence=args.persistence,
    )

    features = pd.read_csv(args.features)
    inc_rows = feature_rows(features, start, end)
    before = features.loc[pd.to_datetime(features["timestamp"]) < start]
    base_rows = before.tail(args.baseline_minutes)
    if inc_rows.empty or base_rows.empty:
        raise SystemExit("no valid feature rows in the incident or its baseline window")
    snapshot = feature_snapshot(base_rows, inc_rows)

    alerts = detector_alerts(detectors, timeline, args.split, args.quantile, args.persistence, win_start, win_end)
    mad_bundle = mad.load(args.mad_model) if args.mad_model else None
    ae_bundle = ae.load(args.ae_model) if args.ae_model else None
    attr = attribution(mad_bundle, ae_bundle, base_rows, inc_rows)
    if not attr.empty:
        plot_attribution(attr, args.incident, out / "attribution.png")

    args.command = "python -m scripts.demo_incident " + " ".join(
        f'"{a}"' if " " in a else a for a in (argv if argv is not None else __import__("sys").argv[1:])
    )
    summary = {
        "incident": args.incident, "start": f"{start:{TS}}", "end": f"{end:{TS}}",
        "split": args.split, "quantile": args.quantile, "persistence": f"{args.persistence[0]}/{args.persistence[1]}",
        "baseline_minutes": int(len(base_rows)),
        "baseline_from": str(base_rows["timestamp"].iloc[0]), "baseline_to": str(base_rows["timestamp"].iloc[-1]), "incident_minutes": int(len(inc_rows)),
        "alerts": alerts, "attribution": attr.to_dict(orient="records"),
        "feature_snapshot": snapshot.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    write_markdown(out / "README.md", args, start, end, snapshot, alerts, attr, base_rows)
    print(f"demo written to {out}")


if __name__ == "__main__":
    main()
