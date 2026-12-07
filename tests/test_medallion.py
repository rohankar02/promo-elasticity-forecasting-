from retail_forecast.config import load_config
from retail_forecast.medallion import build_gold_local, ingest_bronze_local, transform_silver_local


def test_medallion_bronze_silver_gold_integrity():
    cfg = load_config("config/pipeline_config.yaml")
    bronze, upc_dim, store_dim = ingest_bronze_local(
        cfg.raw_scanner_path, cfg.upc_dim_path, cfg.store_dim_path
    )
    silver = transform_silver_local(bronze, upc_dim, store_dim)
    gold = build_gold_local(silver)

    assert len(gold) == len(silver)
    assert gold["unit_price"].gt(0).all()
    assert set(gold["promo_flag"].unique()).issubset({0, 1})
    expected_cols = {
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_52",
        "roll_mean_4",
        "roll_std_4",
        "roll_mean_12",
        "price_pct_change",
        "promo_lag_1",
        "sin_annual",
        "cos_annual",
    }
    assert expected_cols.issubset(set(gold.columns))
