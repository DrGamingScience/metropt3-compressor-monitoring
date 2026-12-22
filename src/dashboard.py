"""Offline replay with the two locked MetroPT-3 folds. No dependency on Streamlit."""
import hashlib
import json
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.audit import ANALOG_SENSORS, INCIDENTS
from src.evaluate import compute_alert_mask
from src.features import FEATURE_COLUMNS, FeatureConfig, build_feature_table

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/issue9"
LOCK = json.loads((REPORT / "locked_config.json").read_text(encoding="utf-8"))
NAMES = {"mad": "MAD", "ecod": "ECOD", "isolation_forest": "Isolation Forest",
         "autoencoder": "Autoencoder"}
AUG = "fold2_aug_stability"
BOUNDS = {
    "fold1": ("2020-04-15", "2020-05-31 23:59"),
    "fold2": ("2020-06-01", "2020-07-31 23:59"),
    AUG: ("2020-08-01", "2020-09-01 04:00"),
}


def event_bounds(event):
    return tuple(pd.Timestamp(INCIDENTS[event][k]) for k in ("start", "end"))


def raw_path():
    standard = ROOT / "data/raw/extracted/MetroPT3(AirCompressor).csv"
    if standard.is_file():
        return standard
    return next((ROOT / "data").glob("uci*/extracted/MetroPT3(AirCompressor).csv"), standard)


def read_raw(path):
    return pd.read_csv(path, usecols=["timestamp", *ANALOG_SENSORS],
                       parse_dates=["timestamp"]).sort_values("timestamp")


def checked(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Sai mã kiểm tra SHA256 của {path.name}")
    return path


@lru_cache(maxsize=8)
def detector(fold, name):
    from src import autoencoder, ecod, isolation_forest, mad

    module = {"mad": mad, "ecod": ecod, "isolation_forest": isolation_forest,
              "autoencoder": autoencoder}[name]
    run = next(r for r in LOCK[fold]["runs"]
               if r["detector"] == name and r["seed"] in (None, 42))
    config = checked(ROOT / run["config"], run["config_sha256"])
    cal = run["score_files"]["calibration"]
    scores = pd.read_csv(checked(ROOT / cal["path"], cal["sha256"]))["score"]
    threshold = np.quantile(scores, LOCK["quantile"], method="linear")
    if not np.isclose(threshold, run["threshold"], rtol=1e-10):
        raise ValueError(f"Ngưỡng {name} khác cấu hình đã khóa.")
    return module, module.load(config.parent), float(threshold)


def extract(raw, protocol, start, end):
    low, high = map(pd.Timestamp, BOUNDS[protocol])
    if not low <= start <= end <= high:
        raise ValueError("Khoảng chọn phải nằm trong một tập đánh giá.")
    k = int(LOCK["persistence"].split("/")[1])
    first = max(low, start - pd.Timedelta(minutes=k - 1))
    # Enough context on either side for offline flatlines, including a 120s gap.
    left = first - pd.Timedelta(minutes=5 + 30 + 2)
    right = end + pd.Timedelta(minutes=30 + 2)
    ts = raw.timestamp
    frame = raw.iloc[ts.searchsorted(left):ts.searchsorted(right, side="right")]
    features, timeline, _ = build_feature_table(
        frame, FeatureConfig(protocol=protocol), grid_start=first, grid_end=end)
    timeline["timestamp"] = pd.to_datetime(timeline.timestamp)
    # Reproduce scripts/build_features.py exactly. ECOD's empirical ranks
    # depend on ties, so even a sub-micro change can alter a threshold crossing.
    csv = features.to_csv(index=False, float_format="%.6f")
    return pd.read_csv(StringIO(csv)), timeline


def predict(raw, protocol, start, end, names):
    features, timeline = extract(raw, protocol, start, end)
    valid = timeline.is_valid.eq(1)
    visible = timeline.timestamp.ge(start)
    if not (valid & visible).any():
        raise ValueError("Không có phút hợp lệ trong khoảng này. Hãy mở rộng khoảng chọn.")
    matrix = features[FEATURE_COLUMNS].to_numpy(dtype=float)
    fold = "fold2" if protocol == AUG else protocol
    frames = []
    for name in names:
        module, model, threshold = detector(fold, name)
        aligned = timeline.copy()
        aligned["score"] = np.nan
        aligned.loc[valid, "score"] = module.score(model, matrix)
        aligned["alert"] = compute_alert_mask(aligned, threshold, LOCK["persistence"])
        aligned["threshold"] = threshold
        aligned["model"] = NAMES[name]
        frames.append(aligned.loc[visible])
    return pd.concat(frames, ignore_index=True)


def summarize(result, event=None):
    rows = []
    for name, group in result.groupby("model", sort=False):
        hits = group.loc[group.alert]
        row = {"Mô hình": name, "Ngưỡng": group.threshold.iloc[0],
               "Phút cảnh báo": len(hits)}
        if event:
            start, end = event_bounds(event)
            inside = hits.loc[hits.timestamp.between(start, end)]
            first = inside.timestamp.min()
            row["Báo đầu trong sự cố"] = first.strftime("%d/%m %H:%M") if len(inside) else "Bỏ sót"
            row["Độ trễ (phút)"] = int((first-start).total_seconds()/60) if len(inside) else None
        else:
            row["Số đợt cảnh báo"] = int((group.alert & ~group.alert.shift(fill_value=False)).sum())
        rows.append(row)
    return pd.DataFrame(rows)
