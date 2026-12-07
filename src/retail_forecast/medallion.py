from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def ingest_bronze_local(
    scanner_path: str | Path,
    upc_dim_path: str | Path,
    store_dim_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw Dominick's scanner CSVs and dimension tables into Bronze DataFrames."""
    bronze_scanner = pd.read_csv(scanner_path)
    bronze_scanner = bronze_scanner.rename(
        columns={
            "store": "store_id",
            "upc": "upc_id",
            "week": "week_num",
            "move": "units_sold",
            "price": "shelf_price",
            "qty": "bundle_qty",
            "sale": "sale_code",
            "ok": "quality_ok",
        }
    )
    bronze_scanner["week_start"] = pd.to_datetime(bronze_scanner["week_start"])
    bronze_scanner["sale_code"] = bronze_scanner["sale_code"].fillna("N").astype(str).str.strip().str.upper()
    bronze_scanner["category"] = bronze_scanner["category"].astype(str).str.strip().str.lower()

    upc_dim = pd.read_csv(upc_dim_path).rename(columns={"upc": "upc_id"})
    store_dim = pd.read_csv(store_dim_path).rename(columns={"store": "store_id"})
    return bronze_scanner, upc_dim, store_dim


def transform_silver_local(
    bronze_scanner: pd.DataFrame,
    upc_dim: pd.DataFrame,
    store_dim: pd.DataFrame,
) -> pd.DataFrame:
    """Cleanse, normalize unit prices, compute promo flags, and join dimensions."""
    silver = bronze_scanner[
        (bronze_scanner["quality_ok"] == 1)
        & (bronze_scanner["units_sold"] > 0)
        & (bronze_scanner["shelf_price"] > 0)
    ].copy()

    silver["unit_price"] = silver["shelf_price"] / silver["bundle_qty"].clip(lower=1)
    silver["promo_flag"] = (silver["sale_code"] != "N").astype(int)
    silver["log_units"] = np.log(silver["units_sold"])
    silver["log_price"] = np.log(silver["unit_price"])

    cat_avg = (
        silver.groupby(["category", "week_num"], as_index=False)["unit_price"]
        .mean()
        .rename(columns={"unit_price": "cat_avg_price"})
    )
    silver = silver.merge(cat_avg, on=["category", "week_num"], how="inner")
    silver["price_rel_category"] = silver["unit_price"] / silver["cat_avg_price"]

    silver = silver.merge(
        store_dim[["store_id", "city_tier", "price_zone", "store_size_sqft"]],
        on="store_id",
        how="left",
    )
    silver = silver.merge(
        upc_dim[["upc_id", "size_oz", "base_price"]],
        on="upc_id",
        how="left",
    )
    return silver.sort_values(["store_id", "upc_id", "week_num"]).reset_index(drop=True)


def build_gold_local(silver: pd.DataFrame) -> pd.DataFrame:
    """Construct Gold modeling table with leak-free lag, rolling, price, and promo features."""
    gold = silver.sort_values(["store_id", "upc_id", "week_num"]).copy()
    grp = gold.groupby(["store_id", "upc_id"], sort=False)

    gold["lag_1"] = grp["units_sold"].shift(1)
    gold["lag_2"] = grp["units_sold"].shift(2)
    gold["lag_4"] = grp["units_sold"].shift(4)
    gold["lag_52"] = grp["units_sold"].shift(52)

    # Shift(1) before rolling ensures strictly causal historical features
    gold["roll_mean_4"] = grp["units_sold"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    gold["roll_std_4"] = grp["units_sold"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std()).fillna(0.0)
    gold["roll_mean_12"] = grp["units_sold"].transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean())

    prev_price = grp["unit_price"].shift(1)
    gold["price_pct_change"] = ((gold["unit_price"] - prev_price) / prev_price).fillna(0.0)
    gold["promo_lag_1"] = grp["promo_flag"].shift(1).fillna(0.0)

    angle = 2.0 * np.pi * gold["week_num"] / 52.0
    gold["sin_annual"] = np.sin(angle)
    gold["cos_annual"] = np.cos(angle)
    return gold.reset_index(drop=True)


def run_databricks_medallion(sql_path: str | Path = "sql/bronze_silver_gold.sql") -> None:
    """Execute the Unity Catalog Bronze-Silver-Gold SQL pipeline inside Databricks Spark."""
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    sql_text = Path(sql_path).read_text(encoding="utf-8")
    for statement in sql_text.split(";"):
        stmt = statement.strip()
        if stmt and not stmt.startswith("--"):
            spark.sql(stmt)
