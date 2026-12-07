from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from retail_forecast.elasticity import fit_predict_loglog_by_category
from retail_forecast.models import GlobalLGBMForecaster, SeasonalNaiveForecaster


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def compute_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Forecast Bias: sum(y_hat - y) / sum(y). Positive indicates over-forecasting."""
    denom = float(np.sum(y_true))
    if denom == 0.0:
        return 0.0
    return float(np.sum(y_pred - y_true) / denom)


def run_rolling_origin_backtest(
    gold_df: pd.DataFrame,
    n_folds: int = 4,
    horizon_weeks: int = 8,
    seasonal_lag: int = 52,
    lgbm_params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Seasonal Naive, Log-Log OLS, and Global LightGBM across rolling cutoffs."""
    max_week = int(gold_df["week_num"].max())
    fold_rows: list[dict[str, object]] = []
    pred_frames: list[pd.DataFrame] = []

    for fold in range(1, n_folds + 1):
        test_end = max_week - (n_folds - fold) * horizon_weeks
        test_start = test_end - horizon_weeks + 1
        cutoff_week = test_start - 1

        train_df = gold_df[gold_df["week_num"] <= cutoff_week].copy()
        test_df = gold_df[
            (gold_df["week_num"] >= test_start) & (gold_df["week_num"] <= test_end)
        ].copy()

        y_true = test_df["units_sold"].to_numpy(dtype=float)

        # 1. Seasonal Naive
        sn_model = SeasonalNaiveForecaster(seasonal_lag=seasonal_lag).fit(train_df)
        sn_pred = sn_model.predict(test_df)

        # 2. Log-Log OLS by Category
        ols_pred = fit_predict_loglog_by_category(train_df, test_df)

        # 3. Global LightGBM
        lgbm_model = GlobalLGBMForecaster(params=lgbm_params).fit(train_df)
        lgbm_pred = lgbm_model.predict(test_df)

        for model_name, y_hat in [
            ("seasonal_naive", sn_pred),
            ("loglog_ols", ols_pred),
            ("global_lightgbm", lgbm_pred),
        ]:
            fold_rows.append(
                {
                    "fold": fold,
                    "cutoff_week": cutoff_week,
                    "test_start_week": test_start,
                    "test_end_week": test_end,
                    "model": model_name,
                    "wape": round(compute_wape(y_true, y_hat), 4),
                    "bias": round(compute_bias(y_true, y_hat), 4),
                }
            )

        fold_pred = test_df[["store_id", "upc_id", "week_num", "week_start", "category", "brand", "units_sold", "unit_price", "promo_flag"]].copy()
        fold_pred["fold"] = fold
        fold_pred["pred_seasonal_naive"] = np.round(sn_pred, 2)
        fold_pred["pred_loglog_ols"] = np.round(ols_pred, 2)
        fold_pred["pred_global_lightgbm"] = np.round(lgbm_pred, 2)
        pred_frames.append(fold_pred)

    fold_summary = pd.DataFrame(fold_rows)
    all_preds = pd.concat(pred_frames, ignore_index=True)
    return fold_summary, all_preds
