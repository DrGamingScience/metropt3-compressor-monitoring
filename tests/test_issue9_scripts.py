"""Focused tests for Issue #9 Fold 2 helpers and cross-directory protocol lookup."""
import json

import pandas as pd

from scripts import issue9_fold2
from src import autoencoder, ecod, mad
from src.features import FEATURE_COLUMNS


def _write_synthetic_fold2(tmp_path):
    tl_dir = tmp_path / "fold2"
    tl_dir.mkdir()
    (tl_dir / "feature_summary.json").write_text(
        json.dumps({"protocol": "fold2", "config": {"window_minutes": 5, "stride_minutes": 1}}),
        encoding="utf-8",
    )
    tl_path = tl_dir / "timeline.csv"
    pd.DataFrame(
        {
            "timestamp": ["2020-06-01T00:00:00", "2020-06-01T00:01:00", "2020-06-01T00:02:00"],
            "split": ["test", "test", "test"],
            "is_valid": [1, 0, 1],
            "label": [0, 0, 0],
            "event_id": ["", "", ""],
        }
    ).to_csv(tl_path, index=False)

    feat_dir = tmp_path / "other_dir"
    feat_dir.mkdir()
    feat_path = feat_dir / "features.csv"
    rows = {"timestamp": ["2020-06-01T00:00:00", "2020-06-01T00:02:00"]}
    for idx, col in enumerate(FEATURE_COLUMNS):
        rows[col] = [float(idx), float(idx + 1)]
    pd.DataFrame(rows).to_csv(feat_path, index=False)
    return feat_path, tl_path


def test_build_test_features_filters_valid_test_rows(tmp_path):
    feat_path, tl_path = _write_synthetic_fold2(tmp_path)
    timeline = pd.read_csv(tl_path, parse_dates=["timestamp"])
    out_path = tmp_path / "test_features.csv"

    result = issue9_fold2.build_test_features(timeline, feat_path, out_path)
    assert list(result.columns) == ["timestamp"] + FEATURE_COLUMNS
    assert len(result) == 2
    written = pd.read_csv(out_path)
    assert list(written["timestamp"]) == ["2020-06-01T00:00:00", "2020-06-01T00:02:00"]


def test_detectors_read_protocol_from_timeline_directory(tmp_path):
    feat_path, tl_path = _write_synthetic_fold2(tmp_path)
    for module in (mad, ecod, autoencoder):
        feats, tl = module.read_tables(feat_path, tl_path)
        assert len(feats) == 2
        assert list(tl["split"]) == ["test", "test", "test"]
