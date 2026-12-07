"""Exploratory POC: Dominick's retail scanner price elasticity and demand forecast."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMRegressor


def load_scanner_data(path: str = "data/raw/dominicks_scanner_sample.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["promo_flag"] = (df["sale"].fillna("N") != "N").astype(int)
    df["unit_price"] = df["price"] / df["qty"].clip(lower=1)
    df["log_move"] = np.log(df["move"].clip(lower=1))
    df["log_price"] = np.log(df["unit_price"].clip(lower=0.01))
    return df


def run_poc() -> None:
    df = load_scanner_data()
    for cat, grp in df.groupby("category"):
        X = sm.add_constant(grp[["log_price", "promo_flag"]])
        res = sm.OLS(grp["log_move"], X).fit()
        print(
            f"[POC] {cat}: elasticity={res.params['log_price']:.3f}, "
            f"promo_lift={np.exp(res.params['promo_flag']) - 1:.1%}"
        )

    df = df.sort_values(["store", "upc", "week"]).reset_index(drop=True)
    df["lag_1"] = df.groupby(["store", "upc"])["move"].shift(1)
    df = df.dropna(subset=["lag_1"])

    split_week = df["week"].max() - 8
    train = df[df["week"] <= split_week]
    test = df[df["week"] > split_week]

    model = LGBMRegressor(n_estimators=100, random_state=42, verbosity=-1)
    model.fit(train[["log_price", "promo_flag", "lag_1"]], train["move"])
    preds = np.clip(model.predict(test[["log_price", "promo_flag", "lag_1"]]), 0, None)
    wape = np.sum(np.abs(test["move"] - preds)) / np.sum(np.abs(test["move"]))
    print(f"[POC] Global LightGBM 8-week WAPE: {wape:.3f}")


if __name__ == "__main__":
    run_poc()
