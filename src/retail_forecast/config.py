from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    raw: dict[str, Any]
    backend: str
    raw_scanner_path: str
    upc_dim_path: str
    store_dim_path: str
    n_folds: int
    horizon_weeks: int
    seasonal_lag: int
    lgbm_params: dict[str, Any]
    experiment_name: str
    tracking_uri: str


def load_config(path: str | Path = "config/pipeline_config.yaml") -> PipelineConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return PipelineConfig(
        raw=raw,
        backend=str(raw["data"]["backend"]),
        raw_scanner_path=str(raw["data"]["raw_scanner_path"]),
        upc_dim_path=str(raw["data"]["upc_dim_path"]),
        store_dim_path=str(raw["data"]["store_dim_path"]),
        n_folds=int(raw["backtest"]["n_folds"]),
        horizon_weeks=int(raw["backtest"]["horizon_weeks"]),
        seasonal_lag=int(raw["backtest"]["seasonal_lag"]),
        lgbm_params=dict(raw["models"]["lightgbm"]),
        experiment_name=str(raw["tracking"]["experiment_name"]),
        tracking_uri=str(raw["tracking"]["tracking_uri"]),
    )
