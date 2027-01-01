import numpy as np
import pandas as pd
import pytest

from src import risk_prediction as rp
from src.config import NO_DATA, RISK_LEVELS
from src.data_loader import load_rainfall
from src.feature_engineering import FEATURES, label_days, rolling_features


def scenario(values, city="Mumbai", end="2024-07-15"):
    return pd.DataFrame({"date": pd.date_range(end=end, periods=len(values)), "location": city, "rainfall_mm": values})


def test_rolling_features():
    f = rolling_features(scenario([0.0] * 27 + [10.0, 20.0, 30.0])).iloc[-1]
    assert (f["rain_1d"], f["rain_prev_1d"], f["rain_3d"], f["rain_7d"], f["rain_30d"], f["wet_spell_days"]) == (30, 20, 60, 60, 60, 3)


def test_features_never_use_the_future(daily):
    day = pd.Timestamp("2015-07-20")
    cols = [c for c in FEATURES if c in rolling_features(daily)]
    full = rolling_features(daily).set_index("date").loc[day, cols]
    cut = rolling_features(daily[daily["date"] <= day]).set_index("date").loc[day, cols]
    pd.testing.assert_series_equal(full, cut)


def test_gap_in_rainfall_gives_no_estimate():
    d = scenario([5.0] * 40).drop(index=30)
    assert rp.score_days(d).iloc[-1]["risk"] == NO_DATA


def test_short_history_and_unknown_city():
    assert rp.score_days(scenario([5.0] * 10)).iloc[-1]["risk"] == NO_DATA
    assert rp.score_days(scenario([5.0] * 40, city="Atlantis")).iloc[-1]["risk"] == NO_DATA


def test_more_rain_never_lowers_risk():
    p = [rp.score_days(scenario([8.0] * 29 + [x])).iloc[-1]["probability"] for x in (0, 10, 40, 80, 160, 300)]
    assert p == sorted(p) and p[-1] > p[0]


def test_bands_are_ordered():
    m = rp.load_model()
    assert 0 < m.moderate < m.high < 1
    assert [m.band(x) for x in (0.0, m.moderate, m.high, np.nan)] == [*RISK_LEVELS, NO_DATA]


def test_saved_metrics_match_the_saved_model():
    """Recompute the headline test result from the shipped files."""
    from sklearn.metrics import roc_auc_score

    from training.train_risk_model import build_frame

    x, y = build_frame()
    test = x["date"].dt.year > 2019
    s = rp.score_days(load_rainfall()).set_index(["location", "date"])["probability"]
    p = s.reindex(pd.MultiIndex.from_frame(x.loc[test, ["location", "date"]]))
    metrics = rp.load_metrics()
    assert roc_auc_score(y[test], p) == pytest.approx(metrics["test"]["roc_auc"], abs=1e-3)
    assert int(y[test].sum()) == metrics["test_event_days"]
    low, mid, high = (b["event_rate"] for b in metrics["test_bands"])
    assert low < mid < high


def test_vague_events_are_unknown_not_negative():
    days = pd.DataFrame({"location": "Pune", "date": pd.date_range("2020-07-01", periods=5)})
    ev = pd.DataFrame({"city": ["Pune", "Pune"], "start": pd.to_datetime(["2020-07-01", "2020-07-02"]),
                       "end": pd.to_datetime(["2020-07-03", "2020-07-02"]), "day_precise": [False, True]})
    y = label_days(days, ev).tolist()
    assert np.isnan(y[0]) and y[1] == 1 and np.isnan(y[2]) and y[3:] == [0, 0]


def test_explanation():
    e = rp.explain(rp.score_days(scenario([5.0] * 29 + [180.0])).iloc[-1])
    assert len(e) == 5 and e.set_index("factor").loc["Rain on the day", "effect"] > 0


@pytest.mark.parametrize("mm,name", [(0, "No rain"), (2.5, "Light"), (64.5, "Heavy"), (115.6, "Very heavy"), (204.5, "Extremely heavy"), (np.nan, NO_DATA)])
def test_imd_classes(mm, name):
    assert rp.intensity_class(mm) == name


def test_missing_model_file_is_explained(monkeypatch, tmp_path):
    rp.load_model.cache_clear()
    monkeypatch.setattr(rp, "MODEL_FILE", tmp_path / "none.joblib")
    with pytest.raises(rp.ModelUnavailable, match="train_risk_model"):
        rp.load_model()
    rp.load_model.cache_clear()
