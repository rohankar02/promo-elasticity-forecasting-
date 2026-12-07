"""Databricks job entrypoint for Unity Catalog Bronze-Silver-Gold + MLflow forecasting."""

from retail_forecast.medallion import run_databricks_medallion
from retail_forecast.pipeline import run_pipeline


def main() -> None:
    run_databricks_medallion(sql_path="sql/bronze_silver_gold.sql")
    run_pipeline(config_path="config/pipeline_config.yaml", out_dir="outputs", enable_mlflow=True)


if __name__ == "__main__":
    main()
