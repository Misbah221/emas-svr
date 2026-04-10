"""
Script to generate sample_data.csv
Run once: python data/generate_sample.py
"""
import numpy as np
import pandas as pd

np.random.seed(42)

# Date range: Jan 2018 – Dec 2025 (daily, weekdays only ~2000 rows)
dates = pd.bdate_range(start="2018-01-01", end="2025-12-31")

n = len(dates)

# Simulate gold USD/oz with realistic trend + noise
t = np.arange(n)
gold_usd = (
    1300
    + 0.20 * t                         # long-term uptrend
    + 180 * np.sin(2 * np.pi * t / 1200)  # ~4-year cycle
    + np.cumsum(np.random.normal(0, 3, n))  # random walk component
)
gold_usd = np.clip(gold_usd, 1100, 2600)

# USD/IDR exchange rate
usd_idr = (
    14000
    + 0.5 * t
    + 1500 * np.sin(2 * np.pi * t / 1500)
    + np.cumsum(np.random.normal(0, 10, n))
)
usd_idr = np.clip(usd_idr, 13000, 16500)

# Inflation Indonesia (monthly, interpolated daily): 2–8%
inflation_base = np.interp(
    np.arange(n),
    np.linspace(0, n - 1, 12 * 8),
    np.clip(3 + np.random.normal(0, 1.5, 12 * 8).cumsum() * 0.1 + 3, 1.5, 8.5),
)
inflation_pct = np.round(inflation_base, 2)

# Oil price (Brent USD/barrel)
oil_price = (
    55
    + 0.03 * t
    + 25 * np.sin(2 * np.pi * t / 900)
    + np.cumsum(np.random.normal(0, 0.8, n))
)
oil_price = np.clip(oil_price, 20, 130)

# Gold price IDR/gram = (gold_usd / 31.1035) * usd_idr * markup
TROY_OZ_TO_GRAM = 31.1035
markup = 1.05  # jewellery / retail markup ~5%
gold_idr_gram = (gold_usd / TROY_OZ_TO_GRAM) * usd_idr * markup / 1000  # in IDR
gold_idr_gram = np.round(gold_idr_gram, -2)  # round to nearest 100 IDR

df = pd.DataFrame({
    "date"               : dates,
    "gold_price_idr_gram": gold_idr_gram.astype(int),
    "gold_usd_oz"        : np.round(gold_usd, 2),
    "usd_idr"            : np.round(usd_idr, 0).astype(int),
    "inflation_pct"      : inflation_pct,
    "oil_price_usd"      : np.round(oil_price, 2),
})

out = "data/sample_data.csv"
df.to_csv(out, index=False)
print(f"✅  Generated {len(df)} rows → {out}")
print(df.head())
