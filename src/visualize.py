"""
src/visualize.py

Shared EDA and anomaly-timeline figures for MetroPT-3 (issue #11).

Three figure types, each rendered straight from the CSV tables the project
already produces:

- ``raw``: the 7 analog sensors around a reported incident, one panel per
  sensor with its own unit. Lines break at sampling gaps longer than
  ``--max-gap-seconds`` and the gaps are shaded, so a missing stretch is never
  drawn as a straight ramp.
- ``timeline``: one detector's score over a split, with the alert threshold,
  alert minutes, reported incident intervals and ``is_valid=0`` minutes.
- ``compare``: several detectors on the same split and time range, one panel
  per detector (scores live on different scales, so each keeps its own axis
  and threshold), plus an alert raster that lines them up minute by minute.

Thresholds and alerts follow the evaluator (#8, #23): a threshold is either
given or taken as a quantile of the calibration scores via
``src.evaluate.compute_quantile_threshold``, and alert minutes come from
``src.evaluate.compute_alert_mask`` with the ``--persistence m/k`` rule
(default ``1/1``, i.e. ``score > threshold``). The mask is computed on the
whole split before ``--start``/``--end`` cut the window, so the first minutes
of a zoomed figure keep their persistence history, as in the evaluator.

CLI
---
    python -m src.visualize raw      --raw-csv RAW.csv --out-dir DIR [--incident E03 ...]
    python -m src.visualize timeline --scores S.csv --timeline T.csv --split validation
                                     (--threshold X | --calibration-scores C.csv)
                                     [--persistence m/k] --out F.png
    python -m src.visualize compare  --detector NAME VAL.csv CAL.csv [...] --timeline T.csv
                                     --split validation [--persistence m/k] --out F.png
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.audit import ANALOG_SENSORS, INCIDENTS, SENSOR_METADATA, load_raw_metropt  # noqa: E402
from src.evaluate import (  # noqa: E402
    DEFAULT_PERSISTENCE,
    align_split,
    compute_alert_mask,
    compute_quantile_threshold,
    load_scores,
    load_timeline,
    extract_alert_episodes_from_mask,
    parse_persistence,
    validate_aligned_df,
)

SENSOR_LABELS = {
    "TP2": "TP2 – compressor outlet",
    "TP3": "TP3 – pneumatic panel",
    "H1": "H1 – cyclonic separator",
    "DV_pressure": "DV pressure – air dryer",
    "Reservoirs": "Reservoirs – air tanks",
    "Oil_temperature": "Oil temperature",
    "Motor_current": "Motor current",
}
UNIT_LABELS = {"bar": "bar", "celsius": "°C", "ampere": "A"}

COLORS = {
    "signal": "#1f4e79",
    "threshold": "#d9480f",
    "alert": "#c92a2a",
    "incident": "#f4a3a3",
    "gap": "#adb5bd",
}
HATCH_COLOR = "#6c757d"
INCIDENT_ALPHA = 0.35
GAP_ALPHA = 0.35
DPI = 150


# --------------------------------------------------------------------------- #
# Interval helpers
# --------------------------------------------------------------------------- #
def runs(mask: np.ndarray, timestamps: pd.Series, step: pd.Timedelta) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Runs of ``True`` in ``mask`` as ``[start, end + step)`` intervals.

    Two rows belong to the same run only if both are ``True`` and their
    timestamps are exactly ``step`` apart, matching how
    ``src.evaluate.extract_alert_episodes`` joins alert minutes.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    ts = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
    contiguous = np.zeros(len(ts), dtype=bool)
    contiguous[1:] = mask[1:] & mask[:-1] & (ts.diff().iloc[1:] == step).to_numpy()
    continues_next = np.append(contiguous[1:], False)
    starts = np.flatnonzero(mask & ~contiguous)
    ends = np.flatnonzero(mask & ~continues_next)
    return [(ts[s], ts[e] + step) for s, e in zip(starts, ends)]


def event_intervals(timeline: pd.DataFrame) -> Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]:
    """Reported incident span per ``event_id`` on the timeline, as ``[first, last + 1 min)``.

    Uses the timeline rather than ``INCIDENTS`` so sample tables (``examples/``)
    with their own event ids render the same way.
    """
    out: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}
    labelled = timeline.loc[timeline["event_id"].astype(str) != ""]
    for eid, rows in labelled.groupby("event_id", sort=False):
        out[str(eid)] = (rows["timestamp"].min(), rows["timestamp"].max() + pd.Timedelta(minutes=1))
    return out


def sampling_gaps(timestamps: pd.Series, max_gap: pd.Timedelta) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Intervals between consecutive raw samples that are further apart than ``max_gap``."""
    ts = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
    if len(ts) < 2:
        return []
    delta = ts.diff()
    idx = np.flatnonzero((delta > max_gap).to_numpy())
    return [(ts[i - 1], ts[i]) for i in idx]


def break_at_gaps(frame: pd.DataFrame, gaps: List[Tuple[pd.Timestamp, pd.Timestamp]]) -> pd.DataFrame:
    """Insert one NaN row inside each gap so matplotlib does not join across it."""
    if not gaps:
        return frame
    filler = pd.DataFrame({"timestamp": [a + (b - a) / 2 for a, b in gaps]})
    return pd.concat([frame, filler], ignore_index=True).sort_values("timestamp", kind="stable")


def shade(ax, intervals, color: str, alpha: float, hatch: Optional[str] = None) -> None:
    # Hatching is drawn in the edge colour, so keep an edge colour but no outline.
    edge = HATCH_COLOR if hatch else "none"
    for start, end in intervals:
        ax.axvspan(start, end, facecolor=color, alpha=alpha, hatch=hatch, edgecolor=edge, lw=0, zorder=0)


def clip_window(frame: pd.DataFrame, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    if start:
        frame = frame.loc[frame["timestamp"] >= pd.Timestamp(start)]
    if end:
        frame = frame.loc[frame["timestamp"] < pd.Timestamp(end)]
    if frame.empty:
        raise ValueError(f"no rows between {start} and {end}")
    return frame


def format_time_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


# --------------------------------------------------------------------------- #
# Raw sensor EDA around incidents
# --------------------------------------------------------------------------- #
def raw_window(
    raw: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp, max_gap: pd.Timedelta
) -> Tuple[pd.DataFrame, List[Tuple[pd.Timestamp, pd.Timestamp]]]:
    """Raw samples in ``[lo, hi]`` sorted by time, and the gaps longer than ``max_gap``.

    ``load_raw_metropt`` keeps the CSV row order and coerces bad timestamps to
    NaT, so rows are cleaned and sorted before gaps are measured. Missing data
    at either edge of the window counts as a gap.
    """
    sub = raw.loc[(raw["timestamp"] >= lo) & (raw["timestamp"] <= hi), ["timestamp"] + ANALOG_SENSORS]
    sub = sub.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable").reset_index(drop=True)
    if sub.empty:
        return sub, []
    gaps = sampling_gaps(sub["timestamp"], max_gap)
    if sub["timestamp"].iloc[0] - lo > max_gap:
        gaps.insert(0, (lo, sub["timestamp"].iloc[0]))
    if hi - sub["timestamp"].iloc[-1] > max_gap:
        gaps.append((sub["timestamp"].iloc[-1], hi))
    return sub, gaps


def plot_raw_incident(
    raw: pd.DataFrame,
    incident_id: str,
    out: Path,
    pad: pd.Timedelta = pd.Timedelta(hours=6),
    max_gap: pd.Timedelta = pd.Timedelta(seconds=120),
) -> Path:
    """7 stacked sensor panels around one reported incident."""
    info = INCIDENTS[incident_id]
    inc_start, inc_end = pd.Timestamp(info["start"]), pd.Timestamp(info["end"])
    lo, hi = inc_start - pad, inc_end + pad
    sub, gaps = raw_window(raw, lo, hi, max_gap)
    if sub.empty:
        raise ValueError(f"{incident_id}: no raw samples between {lo} and {hi}")
    drawn = break_at_gaps(sub, gaps)

    fig, axes = plt.subplots(len(ANALOG_SENSORS), 1, figsize=(13, 13), sharex=True)
    for ax, sensor in zip(axes, ANALOG_SENSORS):
        unit = UNIT_LABELS[SENSOR_METADATA[sensor]["unit"]]
        shade(ax, [(inc_start, inc_end)], COLORS["incident"], INCIDENT_ALPHA)
        shade(ax, gaps, COLORS["gap"], GAP_ALPHA, hatch="//")
        ax.plot(drawn["timestamp"], drawn[sensor], color=COLORS["signal"], lw=0.6)
        ax.set_ylabel(unit)
        ax.set_title(SENSOR_LABELS[sensor], loc="left", fontsize=9)
        ax.grid(True, axis="y", ls=":", alpha=0.5)
        ax.set_xlim(lo, hi)
    format_time_axis(axes[-1])
    axes[-1].set_xlabel("Time (2020, local timestamps from the UCI CSV)")

    gap_minutes = sum((b - a).total_seconds() for a, b in gaps) / 60
    handles = [
        Patch(facecolor=COLORS["incident"], alpha=INCIDENT_ALPHA, label=f"{incident_id} reported interval"),
        Patch(facecolor=COLORS["gap"], edgecolor=HATCH_COLOR, lw=0, alpha=GAP_ALPHA, hatch="//", label=f"no samples > {int(max_gap.total_seconds())} s"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(
        f"{incident_id} {info['name']}: {info['start']} → {info['end']} "
        f"(±{pad / pd.Timedelta(hours=1):g} h, {len(sub):,} samples, {gap_minutes:,.0f} min without data)",
        x=0.01, ha="left", fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Score timelines
# --------------------------------------------------------------------------- #
def resolve_threshold(
    threshold: Optional[float], calibration_path: Optional[Path], quantile: float
) -> Tuple[float, str]:
    if threshold is not None:
        return float(threshold), f"threshold = {threshold:.6g}"
    if calibration_path is None:
        raise ValueError("give either a threshold or calibration scores")
    value = compute_quantile_threshold(load_scores(calibration_path), quantile)
    return value, f"calibration Q{quantile * 100:g} = {value:.6g}"


def score_panel(
    ax, aligned: pd.DataFrame, threshold: float, threshold_label: str, log: bool = False,
    alert_label: str = "alert minute (score > threshold)",
) -> Dict[str, int]:
    """Draw score, threshold, incidents, invalid minutes and the ``alert`` column on ``ax``."""
    one_min = pd.Timedelta(minutes=1)
    shade(ax, event_intervals(aligned).values(), COLORS["incident"], INCIDENT_ALPHA)
    invalid = aligned["is_valid"].to_numpy() == 0
    shade(ax, runs(invalid, aligned["timestamp"], one_min), COLORS["gap"], GAP_ALPHA, hatch="//")

    # NaN scores at invalid minutes break the line.
    ax.plot(aligned["timestamp"], aligned["score"], color=COLORS["signal"], lw=0.6, zorder=2)
    ax.axhline(threshold, color=COLORS["threshold"], ls="--", lw=1.1, zorder=3, label=threshold_label)
    alert = aligned["alert"].to_numpy(dtype=bool)
    ax.scatter(
        aligned.loc[alert, "timestamp"], aligned.loc[alert, "score"],
        s=4, color=COLORS["alert"], zorder=4, label=alert_label,
    )
    if log:
        ax.set_yscale("log")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    return {"alert_minutes": int(alert.sum()), "invalid_minutes": int(invalid.sum())}


def load_aligned(scores_path: Path, timeline: pd.DataFrame, split: str) -> pd.DataFrame:
    return align_split(load_scores(scores_path), timeline, split)


def alert_window(
    aligned: pd.DataFrame, threshold: float, persistence: Tuple[int, int], start, end,
) -> Tuple[pd.DataFrame, list]:
    """Add the evaluator's ``alert`` column on the whole split, then cut the window.

    Returns the window and its alert episodes (``src.evaluate`` grouping), so the
    counts in a figure title match ``python -m src.evaluate`` on the same rows.
    """
    full = validate_aligned_df(aligned)
    full["alert"] = compute_alert_mask(full, threshold, persistence)
    window = clip_window(full, start, end).reset_index(drop=True)
    episodes = extract_alert_episodes_from_mask(window, window["alert"].to_numpy(dtype=bool))
    return window, episodes


def alert_label(persistence: Tuple[int, int]) -> str:
    if tuple(persistence) == (1, 1):
        return "alert minute (score > threshold)"
    m, k = persistence
    return f"alert minute (score > threshold, ≥{m} of last {k} valid minutes)"


def legend_handles(ax) -> list:
    handles, _ = ax.get_legend_handles_labels()
    return handles + [
        Patch(facecolor=COLORS["incident"], alpha=INCIDENT_ALPHA, label="reported incident"),
        Patch(facecolor=COLORS["gap"], edgecolor=HATCH_COLOR, lw=0, alpha=GAP_ALPHA, hatch="//", label="is_valid = 0 (no score)"),
    ]


def plot_score_timeline(
    scores_path: Path,
    timeline_path: Path,
    split: str,
    out: Path,
    threshold: Optional[float] = None,
    calibration_path: Optional[Path] = None,
    quantile: float = 0.99,
    label: str = "Isolation Forest",
    start: Optional[str] = None,
    end: Optional[str] = None,
    log: bool = False,
    persistence: str | Tuple[int, int] = DEFAULT_PERSISTENCE,
) -> Path:
    rule = parse_persistence(persistence)
    timeline = load_timeline(timeline_path)
    value, value_label = resolve_threshold(threshold, calibration_path, quantile)
    aligned, episodes = alert_window(load_aligned(scores_path, timeline, split), value, rule, start, end)
    false_eps = sum(not e["overlaps_incident"] for e in episodes)

    fig, ax = plt.subplots(figsize=(13, 4.2))
    stats = score_panel(ax, aligned, value, value_label, log=log, alert_label=alert_label(rule))
    ax.set_ylabel("anomaly score (higher = more anomalous)")
    ax.set_xlabel("Time (2020), 1-minute scoring grid")
    ax.set_xlim(aligned["timestamp"].iloc[0], aligned["timestamp"].iloc[-1] + pd.Timedelta(minutes=1))
    format_time_axis(ax)
    ax.legend(handles=legend_handles(ax), loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
    ax.set_title(
        f"{label} · {split} · {rule[0]}/{rule[1]} · {stats['alert_minutes']:,} alert minutes in {len(episodes)} episodes "
        f"({false_eps} outside reported incidents) · {stats['invalid_minutes']:,} invalid minutes",
        loc="left", fontsize=10, fontweight="bold",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_comparison(
    detectors: Sequence[Tuple[str, Path, Optional[Path]]],
    timeline_path: Path,
    split: str,
    out: Path,
    quantile: float = 0.99,
    thresholds: Optional[Dict[str, float]] = None,
    log_scale: Sequence[str] = (),
    start: Optional[str] = None,
    end: Optional[str] = None,
    persistence: str | Tuple[int, int] = DEFAULT_PERSISTENCE,
) -> Path:
    """One score panel per detector plus a shared alert raster, all on one time axis."""
    rule = parse_persistence(persistence)
    if not detectors:
        raise ValueError("need at least one detector")
    thresholds = thresholds or {}
    names = [name for name, _, _ in detectors]
    if len(set(names)) != len(names):
        raise ValueError(f"detector names must be unique, got {names}")
    for option, given in (("threshold", thresholds), ("log-scale", log_scale)):
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise ValueError(f"--{option} names {unknown} do not match any --detector {names}")
    for name, _, cal_path in detectors:
        if cal_path is None and name not in thresholds:
            raise ValueError(f"{name}: calibration is '-' but no --threshold {name}=X was given")
    timeline = load_timeline(timeline_path)

    panels = []
    for name, scores_path, cal_path in detectors:
        value, value_label = resolve_threshold(thresholds.get(name), cal_path, quantile)
        aligned, episodes = alert_window(load_aligned(scores_path, timeline, split), value, rule, start, end)
        panels.append((name, aligned, value, value_label, episodes))
    reference = panels[0][1]["timestamp"]
    for name, aligned, *_ in panels[1:]:
        if not aligned["timestamp"].reset_index(drop=True).equals(reference.reset_index(drop=True)):
            raise ValueError(f"{name}: timestamps differ from {panels[0][0]} on the same split/window")

    n = len(panels)
    fig, axes = plt.subplots(
        n + 1, 1, figsize=(13, 2.4 * n + 1.6), sharex=True,
        gridspec_kw={"height_ratios": [3] * n + [0.45 * n + 0.4]},
    )
    for ax, (name, aligned, value, value_label, episodes) in zip(axes, panels):
        stats = score_panel(ax, aligned, value, value_label, log=name in log_scale, alert_label=alert_label(rule))
        false_eps = sum(not e["overlaps_incident"] for e in episodes)
        ax.set_ylabel("score" + (" (log)" if name in log_scale else ""))
        ax.set_title(
            f"{name} · {stats['alert_minutes']:,} alert minutes · {len(episodes)} episodes, "
            f"{false_eps} outside incidents",
            loc="left", fontsize=9, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=7, framealpha=0.9)

    raster = axes[-1]
    one_min = pd.Timedelta(minutes=1)
    shade(raster, event_intervals(panels[0][1]).values(), COLORS["incident"], INCIDENT_ALPHA)
    shade(raster, runs(panels[0][1]["is_valid"].to_numpy() == 0, reference, one_min),
          COLORS["gap"], GAP_ALPHA, hatch="//")
    for row, (name, aligned, *_) in enumerate(panels):
        alert = aligned["alert"].to_numpy(dtype=bool)
        raster.broken_barh(
            [(mdates.date2num(a), (b - a) / pd.Timedelta(days=1))
             for a, b in runs(alert, aligned["timestamp"], one_min)],
            (n - 1 - row + 0.15, 0.7), facecolors=COLORS["alert"],
        )
    raster.set_yticks([n - 1 - i + 0.5 for i in range(n)], [p[0] for p in panels], fontsize=8)
    raster.set_ylim(0, n)
    raster.set_title(f"alert minutes per detector ({rule[0]}/{rule[1]} persistence)", loc="left", fontsize=9)
    raster.set_xlabel("Time (2020), 1-minute scoring grid")
    raster.set_xlim(reference.iloc[0], reference.iloc[-1] + one_min)
    format_time_axis(raster)

    # Title on the first line, shared legend on its own line below it (heights in inches).
    height = fig.get_figheight()
    window = f"{reference.iloc[0]:%Y-%m-%d %H:%M} → {reference.iloc[-1] + one_min:%Y-%m-%d %H:%M}"
    source = f"calibration Q{quantile * 100:g}" if any(p[0] not in thresholds for p in panels) else "fixed"
    fig.suptitle(f"Detector comparison · {split} · {window} · thresholds: {source} · persistence {rule[0]}/{rule[1]}",
                 x=0.01, y=1 - 0.08 / height, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.legend(handles=legend_handles(axes[0])[-2:], loc="upper left", bbox_to_anchor=(0.005, 1 - 0.36 / height),
               ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / height))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_thresholds(items: Sequence[str]) -> Dict[str, float]:
    """Parse repeated ``NAME=VALUE`` options into ``{name: finite float}``."""
    out: Dict[str, float] = {}
    for item in items:
        name, sep, raw_value = item.partition("=")
        name, raw_value = name.strip(), raw_value.strip()
        if not sep or not name or not raw_value:
            raise ValueError(f"--threshold expects NAME=VALUE, got {item!r}")
        try:
            value = float(raw_value)
        except ValueError:
            raise ValueError(f"--threshold {item!r}: {raw_value!r} is not a number") from None
        if not np.isfinite(value):
            raise ValueError(f"--threshold {item!r}: value must be finite")
        if name in out:
            raise ValueError(f"--threshold given twice for {name!r}")
        out[name] = value
    return out


def _add_window(p: argparse.ArgumentParser) -> None:
    p.add_argument("--start", help="first timestamp to draw, e.g. 2020-06-05T00:00:00")
    p.add_argument("--end", help="draw up to (not including) this timestamp")


def _add_persistence(p: argparse.ArgumentParser) -> None:
    p.add_argument("--persistence", default="1/1", metavar="m/k",
                   help="alert rule of src.evaluate: alert at t if score > threshold and "
                        ">= m of the last k valid minutes exceed it (default: 1/1)")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.visualize", description="MetroPT-3 figures (#11)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("raw", help="7 raw sensors around reported incidents, one PNG per incident")
    p.add_argument("--raw-csv", type=Path, default=Path("data/raw/extracted/MetroPT3(AirCompressor).csv"))
    p.add_argument("--incident", action="append", choices=sorted(INCIDENTS), help="repeatable; default all")
    p.add_argument("--pad-hours", type=float, default=6.0)
    p.add_argument("--max-gap-seconds", type=float, default=120.0)
    p.add_argument("--out-dir", type=Path, required=True)

    p = sub.add_parser("timeline", help="one detector's score timeline")
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--split", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--threshold", type=float)
    group.add_argument("--calibration-scores", type=Path)
    p.add_argument("--quantile", type=float, default=0.99)
    p.add_argument("--label", default="Isolation Forest")
    p.add_argument("--log", action="store_true", help="log-scale score axis")
    _add_persistence(p)
    p.add_argument("--out", type=Path, required=True)
    _add_window(p)

    p = sub.add_parser("compare", help="several detectors on one time axis")
    p.add_argument("--detector", nargs=3, action="append", required=True,
                   metavar=("NAME", "SCORES", "CALIBRATION"),
                   help="repeatable; CALIBRATION may be '-' when --threshold NAME=X is given")
    p.add_argument("--threshold", action="append", default=[], metavar="NAME=X",
                   help="fixed threshold for one detector instead of the calibration quantile")
    p.add_argument("--log-scale", action="append", default=[], metavar="NAME")
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--quantile", type=float, default=0.99)
    _add_persistence(p)
    p.add_argument("--out", type=Path, required=True)
    _add_window(p)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command in ("timeline", "compare"):
        try:
            args.persistence = parse_persistence(args.persistence)
        except ValueError as exc:
            parser.error(f"--persistence: {exc}")

    if args.command == "raw":
        raw = load_raw_metropt(args.raw_csv)
        for eid in args.incident or sorted(INCIDENTS):
            out = plot_raw_incident(
                raw, eid, args.out_dir / f"raw_sensors_{eid}.png",
                pad=pd.Timedelta(hours=args.pad_hours),
                max_gap=pd.Timedelta(seconds=args.max_gap_seconds),
            )
            print(f"saved {out}")
    elif args.command == "timeline":
        out = plot_score_timeline(
            args.scores, args.timeline, args.split, args.out,
            threshold=args.threshold, calibration_path=args.calibration_scores,
            quantile=args.quantile, label=args.label, start=args.start, end=args.end, log=args.log,
            persistence=args.persistence,
        )
        print(f"saved {out}")
    else:
        try:
            thresholds = parse_thresholds(args.threshold)
        except ValueError as exc:
            parser.error(str(exc))
        detectors = [(n, Path(s), None if c == "-" else Path(c)) for n, s, c in args.detector]
        out = plot_comparison(
            detectors, args.timeline, args.split, args.out, quantile=args.quantile,
            thresholds=thresholds, log_scale=args.log_scale, start=args.start, end=args.end,
            persistence=args.persistence,
        )
        print(f"saved {out}")


if __name__ == "__main__":
    main()
