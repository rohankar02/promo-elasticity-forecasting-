"""Generate a Dominick's Finer Foods schema-faithful retail scanner dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {
    "analgesics": {
        "elasticity": -0.85,
        "promo_lift": 0.35,
        "base_price": 5.49,
        "base_move": 42.0,
        "season_amp": 0.12,
        "brands": ["Tylenol", "Advil", "Bayer"],
    },
    "beer": {
        "elasticity": -1.75,
        "promo_lift": 0.62,
        "base_price": 9.99,
        "base_move": 85.0,
        "season_amp": 0.24,
        "brands": ["Miller", "Budweiser", "Coors"],
    },
    "cereals": {
        "elasticity": -1.35,
        "promo_lift": 0.48,
        "base_price": 3.79,
        "base_move": 68.0,
        "season_amp": 0.10,
        "brands": ["Cheerios", "FrostedFlakes", "SpecialK"],
    },
    "soft_drinks": {
        "elasticity": -2.10,
        "promo_lift": 0.72,
        "base_price": 2.99,
        "base_move": 120.0,
        "season_amp": 0.22,
        "brands": ["CocaCola", "Pepsi", "Sprite"],
    },
}


def generate_dominicks_data(out_dir: str | Path = "data/raw", seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    n_weeks = 116
    week_starts = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")

    stores = [
        {"store": 8, "city_tier": "urban", "store_size_sqft": 42000, "price_zone": "medium"},
        {"store": 12, "city_tier": "suburban", "store_size_sqft": 58000, "price_zone": "low"},
        {"store": 52, "city_tier": "urban", "store_size_sqft": 36000, "price_zone": "high"},
        {"store": 98, "city_tier": "suburban", "store_size_sqft": 64000, "price_zone": "medium"},
    ]
    store_df = pd.DataFrame(stores)

    upc_rows = []
    upc_counter = 10001
    for cat, spec in CATEGORIES.items():
        for idx, brand in enumerate(spec["brands"]):
            upc_rows.append(
                {
                    "upc": int(f"38000{upc_counter + idx}"),
                    "category": cat,
                    "brand": brand,
                    "size_oz": int(12 + idx * 4),
                    "base_price": round(spec["base_price"] * (0.9 + 0.1 * idx), 2),
                }
            )
        upc_counter += 100
    upc_df = pd.DataFrame(upc_rows)

    scanner_rows = []
    t = np.arange(n_weeks, dtype=float)
    annual_wave = np.sin(2.0 * np.pi * t / 52.0)

    for _, st in store_df.iterrows():
        store_scale = st["store_size_sqft"] / 50000.0
        zone_mult = {"low": 0.94, "medium": 1.00, "high": 1.07}[st["price_zone"]]

        for _, sku in upc_df.iterrows():
            cat_spec = CATEGORIES[sku["category"]]
            promo_flags = rng.choice(["N", "N", "N", "N", "B", "S", "C"], size=n_weeks)
            is_promo = (promo_flags != "N").astype(float)

            # Discounts coincide with promo flags (realistic confounding)
            discount = is_promo * rng.uniform(0.10, 0.25, size=n_weeks)
            price_noise = rng.normal(0.0, 0.03, size=n_weeks)
            unit_price = np.round(sku["base_price"] * zone_mult * (1.0 - discount + price_noise), 2)
            unit_price = np.clip(unit_price, 0.79, None)

            log_base = np.log(cat_spec["base_move"] * store_scale)
            season = cat_spec["season_amp"] * annual_wave
            price_term = cat_spec["elasticity"] * np.log(unit_price / (sku["base_price"] * zone_mult))
            promo_term = cat_spec["promo_lift"] * is_promo
            eps = rng.normal(0.0, 0.12, size=n_weeks)

            expected_move = np.exp(log_base + season + price_term + promo_term + eps)
            move = np.maximum(1, np.round(expected_move).astype(int))

            for w_idx in range(n_weeks):
                scanner_rows.append(
                    {
                        "store": int(st["store"]),
                        "upc": int(sku["upc"]),
                        "week": int(w_idx + 1),
                        "week_start": week_starts[w_idx].strftime("%Y-%m-%d"),
                        "move": int(move[w_idx]),
                        "price": float(unit_price[w_idx]),
                        "qty": 1,
                        "sale": str(promo_flags[w_idx]),
                        "ok": 1,
                        "category": str(sku["category"]),
                        "brand": str(sku["brand"]),
                    }
                )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scanner_rows).to_csv(out_path / "dominicks_scanner_sample.csv", index=False)
    upc_df.to_csv(out_path / "dominicks_upc_dim.csv", index=False)
    store_df.to_csv(out_path / "dominicks_store_dim.csv", index=False)


if __name__ == "__main__":
    generate_dominicks_data()
