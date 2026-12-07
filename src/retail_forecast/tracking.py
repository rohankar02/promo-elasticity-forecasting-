from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import pandas as pd


def log_run_to_mlflow(
    experiment_name: str,
    tracking_uri: str,
    params: dict[str, Any],
    fold_summary: pd.DataFrame,
    elasticity_df: pd.DataFrame,
    artifact_paths: list[Path],
) -> str:
    """Log pipeline parameters, aggregate WAPE/Bias metrics, and BI artifacts to MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="medallion_elasticity_and_lgbm") as run:
        for k, v in params.items():
            mlflow.log_param(k, v)

        agg = fold_summary.groupby("model")[["wape", "bias"]].mean()
        for model_name, row in agg.iterrows():
            mlflow.log_metric(f"{model_name}_mean_wape", float(row["wape"]))
            mlflow.log_metric(f"{model_name}_mean_bias", float(row["bias"]))

        for _, row in elasticity_df.iterrows():
            cat = str(row["category"])
            mlflow.log_metric(f"elasticity_{cat}", float(row["price_elasticity"]))
            mlflow.log_metric(f"promo_uplift_pct_{cat}", float(row["promo_uplift_pct"]))

        for path in artifact_paths:
            if path.exists():
                mlflow.log_artifact(str(path))

        return str(run.info.run_id)
