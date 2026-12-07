from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

NUMERIC_FEATURES = [
    "log_price",
    "price_rel_category",
    "price_pct_change",
    "promo_flag",
    "promo_lag_1",
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_52",
    "roll_mean_4",
    "roll_std_4",
    "roll_mean_12",
    "sin_annual",
    "cos_annual",
    "store_size_sqft",
    "size_oz",
]

CATEGORICAL_FEATURES = [
    "category",
    "brand",
    "city_tier",
    "price_zone",
]


class SeasonalNaiveForecaster:
    """Hand-written seasonal-naive baseline using lag_52 with fallback to most recent sales."""

    def __init__(self, seasonal_lag: int = 52) -> None:
        self.seasonal_lag = seasonal_lag
        self._history_map: dict[tuple[int, int], pd.Series] = {}

    def fit(self, train_df: pd.DataFrame) -> SeasonalNaiveForecaster:
        self._history_map.clear()
        for (store_id, upc_id), grp in train_df.groupby(["store_id", "upc_id"]):
            ordered = grp.sort_values("week_num")
            self._history_map[(int(store_id), int(upc_id))] = ordered.set_index("week_num")["units_sold"]
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        preds = np.zeros(len(test_df), dtype=float)
        for idx, row in enumerate(test_df.itertuples(index=False)):
            key = (int(row.store_id), int(row.upc_id))
            hist = self._history_map.get(key)
            if hist is None or hist.empty:
                preds[idx] = 0.0
                continue
            target_week = int(row.week_num) - self.seasonal_lag
            if target_week in hist.index:
                preds[idx] = float(hist.loc[target_week])
            else:
                preds[idx] = float(hist.iloc[-1])
        return np.clip(preds, 0.0, None)


class GlobalLGBMForecaster:
    """Global LightGBM demand forecaster across all category-store-SKU series."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        default_params = {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 15,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": 42,
            "verbosity": -1,
        }
        if params:
            default_params.update(params)
        self.model = LGBMRegressor(**default_params)
        self._cat_levels: dict[str, list[str]] = {}

    def _prepare_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
        for col in CATEGORICAL_FEATURES:
            vals = X[col].astype(str)
            if fit:
                self._cat_levels[col] = sorted(vals.unique().tolist())
            X[col] = pd.Categorical(vals, categories=self._cat_levels[col])
        return X

    def fit(self, train_df: pd.DataFrame) -> GlobalLGBMForecaster:
        valid = train_df.dropna(subset=["lag_1", "lag_52"]).copy()
        X = self._prepare_features(valid, fit=True)
        y = valid["units_sold"].to_numpy(dtype=float)
        self.model.fit(X, y)
        return self

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        X = self._prepare_features(test_df, fit=False)
        preds = self.model.predict(X)
        return np.clip(preds, 0.0, None)
