from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_forecast.backtest import compute_bias, compute_wape, run_rolling_origin_backtest
from retail_forecast.config import load_config
from retail_forecast.elasticity import estimate_category_elasticity
from retail_forecast.medallion import build_gold_local, ingest_bronze_local, transform_silver_local
from retail_forecast.tracking import log_run_to_mlflow


def _save_plots(
    out_dir: Path,
    elasticity_df: pd.DataFrame,
    fold_summary: pd.DataFrame,
    all_preds: pd.DataFrame,
) -> None:
    # 1. Category Price Elasticity & Promo Uplift
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cats = elasticity_df["category"].str.upper()

    axes[0].barh(cats, elasticity_df["price_elasticity"], color="#2563eb")
    axes[0].axvline(0.0, color="#374151", linewidth=1.0)
    axes[0].set_title("Price Elasticity by Category (Log-Log OLS)")
    axes[0].set_xlabel("Price Elasticity")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(cats, elasticity_df["promo_uplift_pct"], color="#059669")
    axes[1].set_title("Promotional Volume Uplift (%) by Category")
    axes[1].set_xlabel("Promo Uplift (%)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "category_elasticity_and_promo.png", dpi=150)
    plt.close(fig)

    # 2. Rolling-Origin Backtest WAPE Comparison
    agg = fold_summary.groupby("model", as_index=False)["wape"].mean().sort_values("wape")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(agg["model"], agg["wape"] * 100.0, color=["#059669", "#2563eb", "#6b7280"])
    ax.set_ylabel("Mean WAPE (%)")
    ax.set_title("Rolling-Origin Backtest: Mean WAPE Across 4 Folds (8-Week Horizon)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "backtest_wape_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Category Weekly Demand Actual vs Global LightGBM (Latest Fold)
    latest_fold = int(all_preds["fold"].max())
    latest = (
        all_preds[all_preds["fold"] == latest_fold]
        .groupby(["week_start", "category"], as_index=False)[["units_sold", "pred_global_lightgbm"]]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    for cat, grp in latest.groupby("category"):
        ax.plot(grp["week_start"], grp["units_sold"], linewidth=1.8, label=f"{cat} actual")
        ax.plot(grp["week_start"], grp["pred_global_lightgbm"], linestyle="--", linewidth=1.4, label=f"{cat} LGBM")
    ax.set_title(f"Fold {latest_fold} Weekly Category Demand: Actual vs. Global LightGBM")
    ax.set_ylabel("Total Category Units")
    ax.legend(ncol=2, frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "latest_fold_category_forecast.png", dpi=150)
    plt.close(fig)


def run_pipeline(
    config_path: str | Path = "config/pipeline_config.yaml",
    out_dir: str | Path = "outputs",
    enable_mlflow: bool = True,
) -> dict[str, object]:
    cfg = load_config(config_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Bronze -> Silver -> Gold
    bronze_scanner, upc_dim, store_dim = ingest_bronze_local(
        cfg.raw_scanner_path, cfg.upc_dim_path, cfg.store_dim_path
    )
    silver_df = transform_silver_local(bronze_scanner, upc_dim, store_dim)
    gold_df = build_gold_local(silver_df)

    # 2. Category Price Elasticity & Promo Uplift
    elasticity_df = estimate_category_elasticity(gold_df)

    # 3. Rolling-Origin Backtest
    fold_summary, all_preds = run_rolling_origin_backtest(
        gold_df=gold_df,
        n_folds=cfg.n_folds,
        horizon_weeks=cfg.horizon_weeks,
        seasonal_lag=cfg.seasonal_lag,
        lgbm_params=cfg.lgbm_params,
    )

    # Category x Model WAPE & Bias breakdown for BI dashboards
    cat_model_rows = []
    for cat, grp in all_preds.groupby("category"):
        y_true = grp["units_sold"].to_numpy(dtype=float)
        for model_name, col in [
            ("seasonal_naive", "pred_seasonal_naive"),
            ("loglog_ols", "pred_loglog_ols"),
            ("global_lightgbm", "pred_global_lightgbm"),
        ]:
            y_hat = grp[col].to_numpy(dtype=float)
            cat_model_rows.append(
                {
                    "category": str(cat),
                    "model": model_name,
                    "wape": round(compute_wape(y_true, y_hat), 4),
                    "bias": round(compute_bias(y_true, y_hat), 4),
                }
            )
    cat_backtest_df = pd.DataFrame(cat_model_rows)

    # 4. Persist BI-ready exports (Tableau Public / Databricks AI-BI)
    elasticity_csv = out_path / "bi_category_elasticity_summary.csv"
    fold_csv = out_path / "bi_backtest_fold_metrics.csv"
    cat_bt_csv = out_path / "bi_category_backtest_metrics.csv"
    preds_csv = out_path / "bi_forecast_predictions.csv"

    elasticity_df.to_csv(elasticity_csv, index=False)
    fold_summary.to_csv(fold_csv, index=False)
    cat_backtest_df.to_csv(cat_bt_csv, index=False)
    all_preds.to_csv(preds_csv, index=False)

    _save_plots(out_path, elasticity_df, fold_summary, all_preds)

    run_id = None
    if enable_mlflow:
        run_id = log_run_to_mlflow(
            experiment_name=cfg.experiment_name,
            tracking_uri=cfg.tracking_uri,
            params={
                "n_folds": cfg.n_folds,
                "horizon_weeks": cfg.horizon_weeks,
                "seasonal_lag": cfg.seasonal_lag,
                **{f"lgbm_{k}": v for k, v in cfg.lgbm_params.items()},
            },
            fold_summary=fold_summary,
            elasticity_df=elasticity_df,
            artifact_paths=[elasticity_csv, fold_csv, cat_bt_csv],
        )

    agg_model = (
        fold_summary.groupby("model")[["wape", "bias"]]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )
    summary_payload = {
        "n_gold_rows": int(len(gold_df)),
        "n_categories": int(gold_df["category"].nunique()),
        "n_stores": int(gold_df["store_id"].nunique()),
        "n_upcs": int(gold_df["upc_id"].nunique()),
        "mlflow_run_id": run_id,
        "backtest_mean_metrics": agg_model,
    }
    (out_path / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retail promo & price-elasticity forecasting pipeline.")
    parser.add_argument("--config", default="config/pipeline_config.yaml")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    summary = run_pipeline(config_path=args.config, out_dir=args.out_dir, enable_mlflow=not args.no_mlflow)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
