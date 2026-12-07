from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _build_ols_design(df: pd.DataFrame, reference_columns: list[str] | None = None) -> pd.DataFrame:
    base = df[["log_price", "promo_flag", "sin_annual", "cos_annual"]].astype(float).copy()
    store_dummies = pd.get_dummies(df["store_id"].astype(str), prefix="store", drop_first=True, dtype=float)
    upc_dummies = pd.get_dummies(df["upc_id"].astype(str), prefix="upc", drop_first=True, dtype=float)
    X = pd.concat([base, store_dummies, upc_dummies], axis=1)
    X = sm.add_constant(X, has_constant="add")
    if reference_columns is not None:
        X = X.reindex(columns=reference_columns, fill_value=0.0)
    return X


def estimate_category_elasticity(gold_df: pd.DataFrame) -> pd.DataFrame:
    """Estimate category-level price elasticity and promo uplift via log-log OLS with fixed effects."""
    rows = []
    for cat, grp in gold_df.groupby("category"):
        X = _build_ols_design(grp)
        y = grp["log_units"].to_numpy(dtype=float)
        model = sm.OLS(y, X).fit(cov_type="HC3")

        elast = float(model.params["log_price"])
        elast_se = float(model.bse["log_price"])
        elast_p = float(model.pvalues["log_price"])
        promo_coef = float(model.params["promo_flag"])
        promo_se = float(model.bse["promo_flag"])
        promo_uplift_pct = float((np.exp(promo_coef) - 1.0) * 100.0)

        rows.append(
            {
                "category": str(cat),
                "n_obs": int(len(grp)),
                "price_elasticity": round(elast, 4),
                "elasticity_se": round(elast_se, 4),
                "elasticity_p_value": round(elast_p, 6),
                "promo_log_coeff": round(promo_coef, 4),
                "promo_se": round(promo_se, 4),
                "promo_uplift_pct": round(promo_uplift_pct, 2),
                "r2": round(float(model.rsquared), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("category").reset_index(drop=True)


def fit_predict_loglog_by_category(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Fit separate log-log OLS models per category on train_df and predict unit demand on test_df."""
    preds = np.zeros(len(test_df), dtype=float)
    for cat, tr_grp in train_df.groupby("category"):
        mask = (test_df["category"] == cat).to_numpy()
        if not np.any(mask):
            continue
        X_tr = _build_ols_design(tr_grp)
        y_tr = tr_grp["log_units"].to_numpy(dtype=float)
        model = sm.OLS(y_tr, X_tr).fit()

        X_te = _build_ols_design(test_df.loc[mask], reference_columns=list(X_tr.columns))
        log_pred = model.predict(X_te).to_numpy(dtype=float)
        # Duan smearing correction for unbiased level back-transformation
        smearing = float(np.mean(np.exp(model.resid)))
        preds[mask] = np.clip(np.exp(log_pred) * smearing, 0.0, None)
    return preds
