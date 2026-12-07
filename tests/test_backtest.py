import numpy as np

from retail_forecast.backtest import compute_bias, compute_wape


def test_wape_and_bias_exact_and_known_offset():
    y_true = np.array([100.0, 200.0, 300.0])
    assert compute_wape(y_true, y_true) == 0.0
    assert compute_bias(y_true, y_true) == 0.0

    y_pred = np.array([110.0, 220.0, 330.0])
    assert np.isclose(compute_wape(y_true, y_pred), 0.10)
    assert np.isclose(compute_bias(y_true, y_pred), 0.10)
