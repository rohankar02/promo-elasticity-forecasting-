# Methodology, Validation & Limitations

## 1. POC-to-Product Architecture

This project began as an exploratory single-file script (`notebooks/poc_elasticity_forecast.py`) estimating pooled log-log OLS elasticities and a minimal LightGBM forecast (`WAPE = 19.4%`). In the production refactor (`src/retail_forecast/`), the pipeline was modularized into:

1. **Bronze-Silver-Gold Medallion Layer (`sql/bronze_silver_gold.sql`, `src/retail_forecast/medallion.py`):**
   - **Bronze:** Raw Dominick's Finer Foods schema scanner ingestion (`store`, `upc`, `week`, `move`, `price`, `qty`, `sale`, `ok`) from a Unity Catalog Volume (`/Volumes/workspace/retail_mmm_dev/raw_scanner/`).
   - **Silver:** Quality filtering (`ok = 1`, positive price/units), bundle-adjusted unit pricing (`price / qty`), binary promo flagging (`sale != 'N'`), category-relative price normalization, and store/UPC dimension joins.
   - **Gold:** Strictly causal lag (`lag_1`, `lag_2`, `lag_4`, `lag_52`), shifted rolling (`roll_mean_4`, `roll_std_4`, `roll_mean_12`), price-change, promo-lag, and annual Fourier seasonality features.

## 2. Models & Estimation

1. **Log-Log Regression (`statsmodels` OLS with `HC3` SEs):**
   $$\ln(\text{units}_{i,t}) = \alpha_s + \alpha_u + \beta \ln(\text{price}_{i,t}) + \gamma \text{promo}_{i,t} + \delta_1 \sin\!\left(\frac{2\pi t}{52}\right) + \delta_2 \cos\!\left(\frac{2\pi t}{52}\right) + \varepsilon_{i,t}$$
   Store ($\alpha_s$) and UPC ($\alpha_u$) fixed effects control for baseline velocity differences across stores and SKUs.
2. **Seasonal-Naive Baseline:** Hand-written 52-week seasonal lag forecaster ($\hat{y}_{i,t} = y_{i,t-52}$) with fallback to latest observed sales.
3. **Global LightGBM Forecaster:** Pooled gradient-boosted model across all 48 store-UPC series using lag, rolling, price, promo, and category/store metadata features.

## 3. Backtest Results (4 Folds x 8-Week Horizon)

| Model | Mean WAPE | Mean Bias |
| :--- | :---: | :---: |
| `loglog_ols` (with FE + Duan smearing) | 9.60% | +0.74% |
| `global_lightgbm` | 13.08% | +3.63% |
| `seasonal_naive` | 53.49% | -0.46% |

Category price elasticities recovered by the fixed-effects log-log model:
- `analgesics`: `-0.8615` (SE `0.0674`, promo uplift `+40.57%`)
- `beer`: `-1.7417` (SE `0.0674`, promo uplift `+86.97%`)
- `cereals`: `-1.3670` (SE `0.0699`, promo uplift `+60.86%`)
- `soft_drinks`: `-2.0767` (SE `0.0657`, promo uplift `+106.44%`)

## 4. Limitations & Platform Constraints

1. **Observational Price & Promo Confounding:** Price reductions in retail scanner data frequently coincide with in-store displays, end-cap placements, and weekly circular features (`sale` codes). Without randomized price experiments or explicit display/feature indicators for every promotional event, observational OLS and tree-based models can attribute part of the display/feature lift to price elasticity (or vice versa), biasing causal price-change simulations.
2. **Cross-SKU Cannibalization:** Category-level models do not explicitly include cross-price elasticities for competing UPCs within the same category.
3. **Databricks Free Edition Constraints:** Databricks Free Edition is serverless-only, does not support custom cluster configurations, and restricts outbound internet access to trusted domains. Raw scanner files must therefore be staged in a Unity Catalog Volume rather than downloaded dynamically inside notebooks. Databricks Asset Bundles (`databricks.yml`) are configured for serverless jobs, though scheduled job execution limits depend on Free Edition workspace quotas.
