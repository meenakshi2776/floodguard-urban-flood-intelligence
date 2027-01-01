import numpy as np
import pandas as pd
import pytest

from src import forecasting as fc


def test_monthly_totals_mark_patchy_months(daily):
    d = daily[~daily["date"].between("2015-03-01", "2015-03-10")]
    y = fc.monthly_totals(d)
    assert np.isnan(y["2015-03-01"])
    assert y["2015-07-01"] == pytest.approx(d[d["date"].dt.strftime("%Y-%m") == "2015-07"]["rainfall_mm"].sum())


def test_short_or_broken_series_is_refused(daily):
    with pytest.raises(fc.NotEnoughHistory):
        fc.make_forecast(fc.monthly_totals(daily[daily["date"] >= "2016"]))
    with pytest.raises(fc.NotEnoughHistory):
        fc.make_forecast(fc.monthly_totals(daily[daily["date"].dt.year != 2017]))


@pytest.mark.parametrize("method", list(fc.METHODS))
def test_every_method(daily, method):
    p = fc.METHODS[method](fc.monthly_totals(daily), 12)
    assert p.shape == (12,) and np.isfinite(p).all() and (p >= 0).all()


def test_forecast_shape_dates_and_range(daily):
    f = fc.make_forecast(fc.monthly_totals(daily), 6)
    assert f.table["month"].iloc[0] == pd.Timestamp("2020-01-01") and len(f.table) == 6
    assert (f.table["low"] <= f.table["high"]).all() and (f.table["low"] >= 0).all()
    assert f.scores["mae"] > 0


def test_backtest_uses_only_the_past(daily):
    y = fc.monthly_totals(daily)
    changed = y.copy()
    changed[changed.index.year >= 2018] = 9999
    a, b = (fc.backtest(s, "Monthly average (all years)", 2018, 2018)["forecast"] for s in (y, changed))
    pd.testing.assert_series_equal(a, b)


def test_scores():
    s = fc.regression_scores(np.array([1.0, 2, 3]), np.array([1.0, 2, 5]))
    assert s["mae"] == pytest.approx(2 / 3) and s["rmse"] == pytest.approx((4 / 3) ** 0.5) and s["r2"] == pytest.approx(-1)
