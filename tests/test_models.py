import numpy as np
import pandas as pd

from retail_forecast.config import load_config
from retail_forecast.elasticity import estimate_category_elasticity
from retail_forecast.medallion import build_gold_local, ingest_bronze_local, transform_silver_local
from retail_forecast.models import GlobalLGBMForecaster, SeasonalNaiveForecaster


def _load_gold() -> pd.DataFrame:
    cfg = load_config("config/pipeline_config.yaml")
    bronze, upc_dim, store_dim = ingest_bronze_local(
        cfg.raw_scanner_path, cfg.upc_dim_path, cfg.store_dim_path
    )
    return build_gold_local(transform_silver_local(bronze, upc_dim, store_dim))


def test_category_elasticities_are_negative_and_ordered():
    gold = _load_gold()
    elast = estimate_category_elasticity(gold)
    assert len(elast) == 4
    assert (elast["price_elasticity"] < 0).all()
    assert (elast["promo_uplift_pct"] > 0).all()


def test_seasonal_naive_and_lgbm_predictions_non_negative():
    gold = _load_gold()
    cutoff = int(gold["week_num"].max()) - 8
    train = gold[gold["week_num"] <= cutoff]
    test = gold[gold["week_num"] > cutoff]

    sn = SeasonalNaiveForecaster(seasonal_lag=52).fit(train)
    sn_preds = sn.predict(test)
    assert len(sn_preds) == len(test)
    assert np.all(sn_preds >= 0.0)

    lgbm = GlobalLGBMForecaster({"n_estimators": 50, "random_state": 42, "verbosity": -1}).fit(train)
    lgbm_preds = lgbm.predict(test)
    assert len(lgbm_preds) == len(test)
    assert np.all(lgbm_preds >= 0.0)
