import numpy as np
import pandas as pd

from demand_forecasting_model import baselines as bl
from demand_forecasting_model.config import Config, origins
from demand_forecasting_model.data import week_start
from demand_forecasting_model.features import build_rows, forecast_pairs, training_pairs


def test_origins_do_not_overlap_test_weeks():
    cfg = Config()
    val, test = origins(104, cfg)
    assert len(test) == cfg.n_test_origins and len(val) == cfg.n_val_origins
    assert test[-1] + cfg.horizon - 1 == 103  # last test target is the last week
    assert val[-1] + cfg.horizon - 1 < test[0]  # validation never sees a test week


def test_training_pairs_stay_before_origin():
    pairs = training_pairs(origin=30, horizon=4, min_history=13)
    assert max(t for t, _ in pairs) == 29
    assert all(t - h >= 12 for t, h in pairs)
    assert forecast_pairs(30, 4) == [(30, 1), (31, 2), (32, 3), (33, 4)]


def test_features_do_not_read_the_target_week():
    rng = np.random.default_rng(0)
    y = rng.poisson(5, size=(3, 80)).astype(float)
    weeks = pd.date_range("2010-01-04", periods=80, freq="W-MON")
    price = np.ones_like(y)
    X1, _, _ = build_rows(y, price, weeks, [(70, 2)])
    y2 = y.copy()
    y2[:, 69:] = 999.0  # change the target week and the week between anchor and target
    X2, _, _ = build_rows(y2, price, weeks, [(70, 2)])
    pd.testing.assert_frame_equal(X1, X2)


def test_baselines_use_only_past_weeks():
    y = np.arange(60, dtype=float)[None, :]
    assert list(bl.naive(y, 56, 2)[0]) == [55.0, 55.0]
    assert list(bl.seasonal_naive(y, 56, 2)[0]) == [4.0, 5.0]
    assert list(bl.moving_average(y, 56, 1, window=4)[0]) == [53.5]


def test_week_start_is_monday():
    s = week_start(pd.Series(pd.to_datetime(["2009-12-01 07:45", "2011-12-04 23:00"])))
    assert list(s.dt.strftime("%Y-%m-%d")) == ["2009-11-30", "2011-11-28"]
