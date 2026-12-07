-- Unity Catalog / Spark SQL Medallion Pipeline (Bronze -> Silver -> Gold)
-- Designed for Databricks Free Edition (Serverless SQL + Unity Catalog Volumes)

CREATE SCHEMA IF NOT EXISTS workspace.retail_mmm_dev;

-- 1. BRONZE: Raw ingestion from Unity Catalog Volume
CREATE OR REPLACE TABLE workspace.retail_mmm_dev.bronze_scanner_raw
USING DELTA
AS
SELECT
    CAST(store AS INT) AS store_id,
    CAST(upc AS BIGINT) AS upc_id,
    CAST(week AS INT) AS week_num,
    TO_DATE(week_start) AS week_start,
    CAST(move AS DOUBLE) AS units_sold,
    CAST(price AS DOUBLE) AS shelf_price,
    CAST(qty AS INT) AS bundle_qty,
    UPPER(TRIM(COALESCE(sale, 'N'))) AS sale_code,
    CAST(ok AS INT) AS quality_ok,
    LOWER(TRIM(category)) AS category,
    TRIM(brand) AS brand,
    CURRENT_TIMESTAMP() AS ingested_at
FROM read_files(
    '/Volumes/workspace/retail_mmm_dev/raw_scanner/dominicks_scanner_sample.csv',
    format => 'csv',
    header => true
);

-- 2. SILVER: Cleansed, unit-price normalized, and enriched with store & UPC dimensions
CREATE OR REPLACE TABLE workspace.retail_mmm_dev.silver_scanner_enriched
USING DELTA
AS
WITH valid_rows AS (
    SELECT
        b.*,
        b.shelf_price / GREATEST(b.bundle_qty, 1) AS unit_price,
        CASE WHEN b.sale_code <> 'N' THEN 1 ELSE 0 END AS promo_flag
    FROM workspace.retail_mmm_dev.bronze_scanner_raw AS b
    WHERE b.quality_ok = 1
      AND b.units_sold > 0
      AND b.shelf_price > 0
),
category_weekly_price AS (
    SELECT
        category,
        week_num,
        AVG(unit_price) AS cat_avg_price
    FROM valid_rows
    GROUP BY category, week_num
)
SELECT
    v.store_id,
    v.upc_id,
    v.week_num,
    v.week_start,
    v.category,
    v.brand,
    v.units_sold,
    v.unit_price,
    v.promo_flag,
    v.sale_code,
    LN(v.units_sold) AS log_units,
    LN(v.unit_price) AS log_price,
    v.unit_price / c.cat_avg_price AS price_rel_category,
    s.city_tier,
    s.price_zone,
    s.store_size_sqft,
    u.size_oz,
    u.base_price
FROM valid_rows AS v
INNER JOIN category_weekly_price AS c
    ON v.category = c.category AND v.week_num = c.week_num
LEFT JOIN workspace.retail_mmm_dev.bronze_store_dim AS s
    ON v.store_id = s.store_id
LEFT JOIN workspace.retail_mmm_dev.bronze_upc_dim AS u
    ON v.upc_id = u.upc_id;

-- 3. GOLD: Modeling feature table with lag, rolling, price, and promo features
CREATE OR REPLACE TABLE workspace.retail_mmm_dev.gold_demand_features
USING DELTA
AS
SELECT
    store_id,
    upc_id,
    week_num,
    week_start,
    category,
    brand,
    city_tier,
    price_zone,
    units_sold,
    unit_price,
    promo_flag,
    log_units,
    log_price,
    price_rel_category,
    LAG(units_sold, 1) OVER (PARTITION BY store_id, upc_id ORDER BY week_num) AS lag_1,
    LAG(units_sold, 2) OVER (PARTITION BY store_id, upc_id ORDER BY week_num) AS lag_2,
    LAG(units_sold, 4) OVER (PARTITION BY store_id, upc_id ORDER BY week_num) AS lag_4,
    LAG(units_sold, 52) OVER (PARTITION BY store_id, upc_id ORDER BY week_num) AS lag_52,
    AVG(units_sold) OVER (
        PARTITION BY store_id, upc_id ORDER BY week_num ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
    ) AS roll_mean_4,
    STDDEV(units_sold) OVER (
        PARTITION BY store_id, upc_id ORDER BY week_num ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
    ) AS roll_std_4,
    AVG(units_sold) OVER (
        PARTITION BY store_id, upc_id ORDER BY week_num ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
    ) AS roll_mean_12,
    (unit_price - LAG(unit_price, 1) OVER (PARTITION BY store_id, upc_id ORDER BY week_num))
        / NULLIF(LAG(unit_price, 1) OVER (PARTITION BY store_id, upc_id ORDER BY week_num), 0) AS price_pct_change,
    LAG(promo_flag, 1) OVER (PARTITION BY store_id, upc_id ORDER BY week_num) AS promo_lag_1,
    SIN(2.0 * PI() * week_num / 52.0) AS sin_annual,
    COS(2.0 * PI() * week_num / 52.0) AS cos_annual
FROM workspace.retail_mmm_dev.silver_scanner_enriched;
