-- Databricks AI/BI Dashboard Queries (Gold Layer & Forecast Outputs)

-- 1. Category Weekly Volume & Promo Mix
SELECT
    category,
    week_start,
    SUM(units_sold) AS total_units,
    AVG(unit_price) AS avg_unit_price,
    AVG(CAST(promo_flag AS DOUBLE)) AS promo_share
FROM workspace.retail_mmm_dev.gold_demand_features
GROUP BY category, week_start
ORDER BY category, week_start;

-- 2. Promo vs Non-Promo Average Velocity by Category
SELECT
    category,
    CASE WHEN promo_flag = 1 THEN 'Promoted' ELSE 'Non-Promoted' END AS promo_status,
    COUNT(*) AS store_upc_weeks,
    AVG(units_sold) AS avg_weekly_units,
    AVG(unit_price) AS avg_unit_price
FROM workspace.retail_mmm_dev.gold_demand_features
GROUP BY category, promo_status
ORDER BY category, promo_status;
