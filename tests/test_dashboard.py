"""Fast checks plus opt-in replay with the pinned releases and real MetroPT CSV."""
import os

import numpy as np
import pandas as pd
import pytest

from src import dashboard as demo


def test_warmup_and_invalid_minutes(monkeypatch):
    start, _ = demo.event_bounds("E04")
    ts = pd.date_range(start-pd.Timedelta(minutes=15), periods=22*6, freq="10s")
    raw = pd.DataFrame({"timestamp": ts, **{
        s: np.linspace(0.1, 0.2, len(ts)) for s in demo.ANALOG_SENSORS}})
    # Use plausible physical values and ensure the first selected minute can alert.
    raw["Oil_temperature"] += 50
    raw["Reservoirs"] += 8
    raw["TP3"] += 8

    class Constant:
        @staticmethod
        def score(model, x):
            assert x.shape[1] == 35
            return np.ones(len(x))

    monkeypatch.setattr(demo, "detector", lambda fold, name: (Constant, None, .5))
    out = demo.predict(raw, "fold2", start, start+pd.Timedelta(minutes=12), ["mad"])
    assert out.timestamp.min() == start
    assert out.alert.iloc[0]
    assert not out.alert.iloc[-1]
    assert pd.isna(out.score.iloc[-1])


def test_no_crossing_splits():
    with pytest.raises(ValueError):
        demo.extract(pd.DataFrame(), "fold2", pd.Timestamp("2020-07-31"), pd.Timestamp("2020-08-01"))


@pytest.mark.skipif(os.getenv("METRO_REPLAY") != "1", reason="Needs raw CSV and model releases")
def test_full_replay():
    raw = demo.read_raw(demo.raw_path())
    for protocol, file, events in [("fold1", "validation", ["E01", "E02"]),
                                   ("fold2", "fold2_test", ["E03", "E04"])]:
        expected = pd.read_csv(demo.REPORT / (file+".csv")).drop_duplicates("detector")
        for event in events:
            start, end = demo.event_bounds(event)
            result = demo.predict(raw, protocol, start, end, demo.NAMES)
            summary = demo.summarize(result, event)
            np.testing.assert_allclose(summary.iloc[:, -1].astype(float), expected[event+"_delay_min"])
            print(event, summary.iloc[:, -1].tolist())
    aug = demo.predict(raw, demo.AUG, *map(pd.Timestamp, demo.BOUNDS[demo.AUG]), demo.NAMES)
    assert demo.summarize(aug).iloc[:, -1].tolist() == [110, 8, 7, 61]
    assert aug.is_valid.sum() == 4*36450

    test = demo.predict(raw, "fold2", *map(pd.Timestamp, demo.BOUNDS["fold2"]), demo.NAMES)
    for name, label in demo.NAMES.items():
        scores = test.loc[(test.model == label) & test.is_valid.eq(1)]
        saved = pd.read_csv(demo.ROOT / "outputs/issue9" / name / "test_scores.csv",
                            parse_dates=["timestamp"])
        assert len(scores) == 67912
        np.testing.assert_array_equal(scores.timestamp, saved.timestamp)
        np.testing.assert_allclose(scores.score, saved.score, rtol=1e-8, atol=1e-10)


@pytest.mark.skipif(os.getenv("METRO_REPLAY") != "1", reason="Needs Streamlit and real data")
def test_dashboard_interactions():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(demo.ROOT / "streamlit_app.py"), default_timeout=100).run()
    assert len(app.tabs) == 4 and not app.exception
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.selectbox(key="dataset").options) == 2
    _, result, summary, csv = app.session_state.run
    assert len(result) == 87840 * 4
    expected = pd.read_csv(demo.REPORT / "fold2_test.csv")
    for col in ("Precision", "Recall", "F1", "AP"):
        np.testing.assert_allclose(summary[col], expected[col.lower()])
    np.testing.assert_allclose(summary["FA/ngày"], expected.false_alarm_episodes_per_day)
    assert summary["E04"].tolist() == ["Bỏ sót", "6 phút", "146 phút", "0 phút"]
    for i in [1, 2, 3]:
        app.radio(key="zoom").set_value(app.radio(key="zoom").options[i]).run()
        assert not app.exception and not app.error
        assert app.session_state.run[1] is result
        assert app.session_state.run[3] == csv
    app.multiselect[0].set_value(["ecod"]).run()
    assert not app.get("download_button")
    app.selectbox(key="dataset").set_value(demo.AUG).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.session_state.run[1]) == 44881
    assert app.session_state.run[2]["Đợt báo giả"].tolist() == [8]
    assert "F1" not in app.session_state.run[2]
    assert "E04" not in app.radio(key="zoom").options
