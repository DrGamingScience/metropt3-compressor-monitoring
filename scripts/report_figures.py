"""Run from repo root: python -m scripts.report_figures --raw-csv PATH_TO_METROPT_CSV

Uses the extracted issue9 benchmark and processed fold timelines. No fitting.
"""
import argparse
from pathlib import Path

import pandas as pd
from src import visualize as v
from matplotlib import dates, pyplot as plt, ticker

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "outputs/issue9"
MODELS = {"mad": "MAD", "ecod": "ECOD", "isolation_forest": "IF", "autoencoder": "AE"}
PAD = pd.Timedelta(hours=6)


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_fold(fold, split, out):
    timeline = v.load_timeline(ROOT / f"data/processed/{fold}/timeline.csv")
    panels = {}
    for model, label in MODELS.items():
        folder = BENCH / "outputs" / model / fold
        if label in ("IF", "AE"):
            folder /= "seed42"
        scores = folder / "validation_scores.csv" if split == "validation" else BENCH / model / "test_scores.csv"
        threshold, _ = v.resolve_threshold(None, folder / "calibration_scores.csv", 0.90)
        aligned = v.align_split(v.load_scores(scores), timeline, split)
        full, _ = v.alert_window(aligned, threshold, (5, 10), None, None)
        panels[label] = full, threshold

    events = v.event_intervals(full)
    if len(events) != 2:
        raise ValueError(f"Expected two incidents in {fold}, found {events}")
    windows = {"all": (full.timestamp.iloc[0], full.timestamp.iloc[-1])}
    windows.update({key: (a - PAD, b + PAD) for key, (a, b) in events.items()})
    for key, (left, right) in windows.items():
        fig, axes = plt.subplots(4, 1, figsize=(6.52, 3.93), sharex=True)
        for ax, (label, (data, threshold)) in zip(axes, panels.items()):
            window = data[data.timestamp.between(left, right)].reset_index(drop=True)
            v.score_panel(ax, window, threshold, "Ngưỡng", log=label == "AE", alert_label="Cảnh báo")
            ax.lines[0].set_label("Điểm")
            ax.set_ylabel(label, rotation=0, ha="right", va="center")
            ax.yaxis.set_label_coords(-0.083, 0.5)
            ax.set_xlim(left, right)
            if label != "AE":
                ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
        handles = v.legend_handles(axes[0])
        fig.legend(handles, ["Điểm", "Ngưỡng", "Cảnh báo", "Nhãn sự cố", "Không hợp lệ"],
                   loc="upper center", ncol=5, frameon=False, columnspacing=1.35)
        ticks = pd.date_range(left, right, periods=6 if key == "all" else 5)
        axes[-1].set_xticks(ticks.floor("D") if key == "all" else ticks.round("h"))
        axes[-1].xaxis.set_major_formatter(dates.DateFormatter("%d/%m" if key == "all" else "%d/%m %H:%M"))
        fig.subplots_adjust(left=.14, right=.935, bottom=.073, top=.91, hspace=.18)
        save(fig, out / f"{fold}_{key}.pdf")
    return events


def plot_signals(raw_csv, events, out):
    raw = v.load_raw_metropt(raw_csv).set_index("timestamp")[v.ANALOG_SENSORS].sort_index()
    labels = ["TP2 (bar)", "TP3 (bar)", "H1 (bar)", "DV (bar)", "Bình (bar)", "Dầu (°C)", "Dòng (A)"]
    fig, axes = plt.subplots(7, 4, figsize=(6.52, 8.48), sharex="col", sharey="row")
    for col, (key, (start, end)) in enumerate(sorted(events.items())):
        frame = raw.loc[start-PAD:end+PAD].resample("min").median()
        hours = (frame.index - start).total_seconds() / 3600
        duration = (end - start).total_seconds() / 3600
        for row, sensor in enumerate(v.ANALOG_SENSORS):
            ax = axes[row, col]
            v.shade(ax, [(0, duration)], v.COLORS["incident"], v.INCIDENT_ALPHA)
            ax.plot(hours, frame[sensor], color=v.COLORS["signal"], lw=.6)
            ax.grid(True, axis="y", ls=":", alpha=.5)
            ax.set_xlim(-6, duration + 6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(4, integer=True, prune="both"))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            if col == 0:
                ax.set_ylabel(labels[row])
        axes[0, col].set_title(f"{key}   {start:%d/%m}", fontsize=9)
    fig.supxlabel("Số giờ so với mốc bắt đầu sự cố   •   Vùng hồng biểu thị khoảng nhãn", fontsize=9)
    fig.subplots_adjust(left=.105, right=.985, top=.96, bottom=.07, wspace=.12, hspace=.14)
    save(fig, out / "signals.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs/figures/report_detail")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        events = plot_fold("fold1", "validation", args.out_dir)
        events.update(plot_fold("fold2", "test", args.out_dir))
        plot_signals(args.raw_csv, events, args.out_dir)


if __name__ == "__main__":
    main()
