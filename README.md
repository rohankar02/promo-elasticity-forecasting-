# Promo & Price-Elasticity Forecasting

A retail scanner-data pipeline that estimates category-level price elasticity and promotional uplift, benchmarks forecasting models via rolling-origin backtesting (WAPE and bias), logs runs to MLflow, and exports BI-ready tables for Databricks AI/BI Dashboards or Tableau Public.

## Architecture (POC to Production)

- **POC (`notebooks/poc_elasticity_forecast.py`):** Initial single-script exploration on Dominick's Finer Foods schema data.
- **Production Package (`src/retail_forecast/`):** Refactored Bronze-Silver-Gold medallion pipeline with Unity Catalog / Spark SQL (`sql/bronze_silver_gold.sql`), local execution mode, `pytest` suite, `ruff` linting, GitHub Actions CI, and a Databricks Asset Bundle (`databricks.yml`).

## Project Structure

```text
├── .github/workflows/ci.yml           # Ruff + pytest CI workflow
├── config/pipeline_config.yaml        # Data, backtest, LightGBM, and MLflow config
├── databricks.yml                     # Databricks Asset Bundle for serverless job
├── docs/methodology_and_limitations.md
├── notebooks/
│   ├── poc_elasticity_forecast.py     # Initial POC script
│   └── run_medallion_pipeline.py      # Databricks job entrypoint
├── sql/
│   ├── bronze_silver_gold.sql         # Unity Catalog / Delta Lake SQL pipeline
│   └── dashboard_queries.sql          # Databricks AI/BI dashboard queries
├── src/retail_forecast/
│   ├── config.py                      # Config loader
│   ├── medallion.py                   # Bronze-Silver-Gold transforms (Spark & local)
│   ├── elasticity.py                  # Log-log OLS elasticity & promo uplift (HC3 SEs)
│   ├── models.py                      # Seasonal-naive baseline & global LightGBM
│   ├── backtest.py                    # Rolling-origin WAPE & bias evaluator
│   ├── tracking.py                    # MLflow experiment logger
│   └── pipeline.py                    # End-to-end CLI & BI exporter
└── tests/
    ├── test_backtest.py
    ├── test_medallion.py
    └── test_models.py
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Lint and test
ruff check src tests
pytest

# Run end-to-end pipeline
python -m retail_forecast.pipeline --config config/pipeline_config.yaml --out-dir outputs
```

## Databricks Free Edition Setup

1. Upload raw scanner CSVs to a Unity Catalog Volume: `/Volumes/workspace/retail_mmm_dev/raw_scanner/`.
2. Link this repository via Databricks Git Folders.
3. Run `sql/bronze_silver_gold.sql` or execute `notebooks/run_medallion_pipeline.py` on serverless compute.
4. Connect Databricks AI/BI Dashboards to `sql/dashboard_queries.sql` or import `outputs/bi_*.csv` into Tableau Public.
