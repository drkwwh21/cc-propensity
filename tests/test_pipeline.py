"""Fast checks that guard the logic the results depend on.

    pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import config, data, models
from src.metrics import capture_at, holdout_size, profit_curve, psi


@pytest.fixture(scope="module")
def small():
    df = data.generate(customers=3000)
    df["log_income"] = np.log1p(df["income"])
    return df


def test_no_target_leakage(small):
    num, cat = data.feature_columns(small)
    assert config.TARGET not in num + cat
    assert config.ID_COL not in num + cat and config.TIME_COL not in num + cat


def test_panel_shape(small):
    per_customer = small.groupby(config.ID_COL).size()
    assert per_customer.max() > 1                                  # customers recur across months
    converted = small[small[config.TARGET] == 1]
    later = small.merge(converted[[config.ID_COL, config.TIME_COL]], on=config.ID_COL, suffixes=("", "_conv"))
    assert (later[config.TIME_COL] <= later[f"{config.TIME_COL}_conv"]).all()   # converters leave the pool


def test_out_of_time_split(small):
    train, test, month = data.out_of_time_split(small)
    assert (train[config.TIME_COL] < month).all() and (test[config.TIME_COL] == month).all()


def test_models_train(small):
    out = models.train_all(small, save=False)
    assert set(out["comparison"].model) == {"Logistic", "LightGBM", "XGBoost"}
    assert (out["comparison"].roc_auc > 0.6).all()                 # planted signal is recoverable


def test_metrics():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert capture_at(y, np.linspace(1, 0, 10), k=0.2) == 1.0
    a = pd.Series(np.random.default_rng(0).normal(0, 1, 5000))
    assert psi(a, a.sample(frac=1, random_state=1)) < 0.01 and psi(a, a + 1) > 0.25
    assert holdout_size(0.06, 0.10) > holdout_size(0.06, 0.30)     # smaller lifts need bigger tests
    curve = profit_curve(y, np.linspace(1, 0, 10), step=0.1)
    assert curve.signups.is_monotonic_increasing
