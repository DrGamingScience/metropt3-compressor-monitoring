"""Run from repo root: python -m scripts.report_figures --raw-csv PATH_TO_METROPT_CSV

Uses the extracted issue9 benchmark and processed fold timelines. No fitting.
"""
import argparse
from pathlib import Path

import pandas as pd
from src import visualize as v
from matplotlib import dates, patches, pyplot as plt, ticker

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "outputs/issue9"
MODELS = {"mad": "MAD", "ecod": "ECOD", "isolation_forest": "IF", "autoencoder": "AE"}
PAD = pd.Timedelta(hours=6)


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_protocol_coverage(out):
    """Plot 2-fold Expanding Window partitions and daily valid minutes (is_valid=1)."""
    timelines = {
        proto: v.load_timeline(ROOT / f"data/processed/{proto}/timeline.csv")
        for proto in ("fold1", "fold2", "fold2_aug_stability")
    }
    # Self-check benchmark coverage invariants before drawing.
    f1_val = int(timelines["fold1"].loc[timelines["fold1"]["split"] == "validation", "is_valid"].sum())
    f2_test = int(timelines["fold2"].loc[timelines["fold2"]["split"] == "test", "is_valid"].sum())
    aug_test = int(timelines["fold2_aug_stability"]["is_valid"].sum())
    if (f1_val, f2_test, aug_test) != (48487, 67912, 36450):
        raise ValueError(f"Unexpected valid totals: {(f1_val, f2_test, aug_test)}")

    def daily_valid(df):
        d = df.assign(day=df["timestamp"].dt.floor("D")).groupby("day")["is_valid"].sum()
        full_idx = pd.date_range(d.index.min(), d.index.max(), freq="D")
        return d.reindex(full_idx)  # NaN marks days outside protocol scope (e.g. 29-31/05 in Fold 2)

    d_f1 = daily_valid(timelines["fold1"])
    d_f2 = daily_valid(timelines["fold2"])
    d_aug = daily_valid(timelines["fold2_aug_stability"])

    zero_f1 = set(d_f1[d_f1 == 0].index.strftime("%d/%m"))
    zero_f2 = set(d_f2[d_f2 == 0].index.strftime("%d/%m"))
    zero_aug = set(d_aug[d_aug == 0].index.strftime("%d/%m"))
    if zero_f1 != {"29/02", "26/04", "27/05"} or zero_f2 != {"29/02", "26/04", "27/05", "23/06", "24/06"} or zero_aug:
        raise ValueError(f"Unexpected 0-valid-minute days: f1={zero_f1}, f2={zero_f2}, aug={zero_aug}")

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6.52, 4.22), sharex=True, gridspec_kw={"height_ratios": [1.0, 2.0]}
    )
    x_min, x_max = pd.Timestamp("2020-02-01"), pd.Timestamp("2020-09-02")

    # Top panel: 2-fold Expanding Window & August timeline bars
    palette = {
        "train": "#93c5fd",
        "cal": "#fde68a",
        "val": "#86efac",
        "test": "#c4b5fd",
        "aug": "#cbd5e1",
        "buf": "#f1f5f9",
    }
    bars = [
        # (y, start, end, color, label_text, hatch)
        (1.0, "2020-02-01", "2020-04-01", palette["train"], "Train", None),
        (1.0, "2020-04-01", "2020-04-15", palette["cal"], "Cal", None),
        (1.0, "2020-04-15", "2020-06-01", palette["val"], "Val (E01, E02)", None),
        (0.0, "2020-02-01", "2020-05-15", palette["train"], "Train (loại E01)", None),
        (0.0, "2020-05-15", "2020-05-29", palette["cal"], "Cal", None),
        (0.0, "2020-05-29", "2020-06-01", palette["buf"], "", "///"),
        (0.0, "2020-06-01", "2020-08-01", palette["test"], "Test (E03, E04)", None),
        (0.0, "2020-08-01", "2020-09-01 04:00", palette["aug"], "Tháng 8", None),
    ]
    for y, s, e, col, text, hatch in bars:
        x0, x1 = dates.date2num(pd.Timestamp(s)), dates.date2num(pd.Timestamp(e))
        rect = patches.Rectangle(
            (x0, y - 0.34), x1 - x0, 0.68,
            facecolor=col, edgecolor="#475569", linewidth=0.55, hatch=hatch, zorder=2
        )
        ax_top.add_patch(rect)
        if text:
            ax_top.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=7.2, color="#0f172a", zorder=4)

    # Mark E01-E04 on both panels
    inc_spans = []
    for eid, info in v.INCIDENTS.items():
        s, e = pd.Timestamp(info["start"]), pd.Timestamp(info["end"])
        inc_spans.append((eid, s, e))
        for ax in (ax_top, ax_bot):
            ax.axvspan(s, e, color="#dc2626", alpha=0.22, lw=0, zorder=1)
            ax.axvline(s, color="#dc2626", lw=0.75, ls="-", alpha=0.85, zorder=3)
    label_offsets = {"E01": 0, "E02": -3.5, "E03": 3.5, "E04": 0}
    for eid, s, _ in inc_spans:
        ax_top.text(
            s + pd.Timedelta(days=label_offsets[eid]), 1.46, eid,
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#b91c1c"
        )

    ax_top.set_ylim(-0.52, 1.82)
    ax_top.set_yticks([0.0, 1.0])
    ax_top.set_yticklabels(["Fold 2\n+ T8", "Fold 1"])
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(True, axis="x", ls=":", alpha=0.4)

    # Bottom panel: daily valid minutes per protocol (no cross-fold addition)
    ax_bot.axhline(1440, color="#059669", ls="--", lw=0.85, alpha=0.8, label="Đủ ngày (1.440 phút)")
    ax_bot.plot(d_f2.index, d_f2.values, color="#1f4e79", lw=1.05, label="Fold 2 (trống đệm 29–31/05)")
    ax_bot.plot(d_aug.index, d_aug.values, color="#475569", lw=1.05, label="Tháng 8 (đến 04:00 01/09)")
    ax_bot.plot(d_f1.index, d_f1.values, color="#0d9488", lw=0.85, ls="--", alpha=0.85, label="Fold 1 (đến 31/05)")

    # Mark 0-valid-minute days inside scope explicitly (unobstructed!)
    zero_dates = sorted(d_f2[d_f2 == 0].index)
    ax_bot.scatter(
        zero_dates, [0] * len(zero_dates),
        s=24, facecolors="white", edgecolors="#dc2626", linewidths=1.1, zorder=5,
        label="0 phút hợp lệ (29/02, 26/04, 27/05, 23–24/06)"
    )
    # Mark boundary days where Fold 1 and Fold 2 differ slightly (due to split-boundary rule B_t)
    common = d_f1.index.intersection(d_f2.dropna().index)
    diff_days = common[d_f1.loc[common] != d_f2.loc[common]]
    for dd in diff_days:
        ax_bot.axvline(dd, color="#94a3b8", lw=0.65, ls=":", zorder=0)

    ax_bot.set_ylim(-95, 1560)
    ax_bot.set_yticks([0, 480, 960, 1440])
    ax_bot.set_ylabel("Phút hợp lệ / ngày")
    ax_bot.set_xlabel("Thời gian (năm 2020)")
    ax_bot.set_xlim(x_min, x_max)
    ax_bot.xaxis.set_major_locator(dates.MonthLocator())
    ax_bot.xaxis.set_major_formatter(dates.DateFormatter("%d/%m"))
    ax_bot.grid(True, axis="y", ls=":", alpha=0.5)

    handles, labels = ax_bot.get_legend_handles_labels()
    handles.append(patches.Patch(facecolor=palette["buf"], edgecolor="#475569", hatch="///", lw=0.55, label="Đệm 29–31/05 (ngoài Fold 2)"))
    labels.append("Đệm 29–31/05 (ngoài Fold 2)")
    fig.legend(
        handles, labels, loc="lower center", ncol=2, fontsize=7.5,
        frameon=False, handlelength=1.8, columnspacing=1.5, labelspacing=0.35
    )

    fig.subplots_adjust(left=0.125, right=0.97, top=0.96, bottom=0.255, hspace=0.09)
    save(fig, out / "protocol_coverage.pdf")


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
            if ax.collections:
                ax.collections[-1].set_sizes([1.8 if key != "all" else 2.2])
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
        plot_protocol_coverage(args.out_dir)
        events = plot_fold("fold1", "validation", args.out_dir)
        events.update(plot_fold("fold2", "test", args.out_dir))
        plot_signals(args.raw_csv, events, args.out_dir)


if __name__ == "__main__":
    main()
