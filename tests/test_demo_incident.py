"""Pure parts of scripts/demo_incident.py (no raw CSV or artifacts needed)."""

import numpy as np
import pandas as pd
import pytest

from scripts import demo_incident as demo
from src import mad
from src.audit import ANALOG_SENSORS
from src.features import FEATURE_COLUMNS


def _features(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(0.0, 1.0, (n, len(FEATURE_COLUMNS))) + shift, columns=FEATURE_COLUMNS)
    frame.insert(0, "timestamp", pd.date_range("2020-05-29 20:00", periods=n, freq="1min").strftime("%Y-%m-%dT%H:%M:%S"))
    return frame


def test_incident_window_uses_labelled_rows():
    timeline = pd.DataFrame({
        "timestamp": pd.date_range("2020-05-29 23:28", periods=6, freq="1min"),
        "event_id": ["", "", "E02", "E02", "E02", ""],
    })
    assert demo.incident_window(timeline, "E02") == (pd.Timestamp("2020-05-29 23:30"), pd.Timestamp("2020-05-29 23:32"))
    with pytest.raises(ValueError):
        demo.incident_window(timeline, "E03")


def test_feature_snapshot_reports_median_change():
    base, inc = _features(50), _features(50, shift=3.0, seed=1)
    snap = demo.feature_snapshot(base, inc)
    assert len(snap) == 2 * len(ANALOG_SENSORS)
    row = snap.set_index("feature").loc["TP2_mean"]
    assert row["change"] == pytest.approx(inc["TP2_mean"].median() - base["TP2_mean"].median())


def test_attribution_matches_mad_sensor_contributions():
    train, base, inc = _features(300), _features(40, seed=2), _features(40, shift=4.0, seed=3)
    bundle = mad.fit(train[FEATURE_COLUMNS].to_numpy())
    attr = demo.attribution(bundle, None, base, inc)
    assert list(attr["sensor"]) == ANALOG_SENSORS and set(attr["model"]) == {"MAD contribution"}
    expected = mad.sensor_contributions(bundle, inc[FEATURE_COLUMNS].to_numpy()).mean(axis=0)
    np.testing.assert_allclose(attr["incident"].to_numpy(), expected)
    # Shifted rows contribute more than the baseline, and the 7 sensors add up to the mean MAD score.
    assert (attr["incident"] > attr["baseline"]).all()
    assert attr["incident"].sum() == pytest.approx(mad.score(bundle, inc[FEATURE_COLUMNS].to_numpy()).mean())
