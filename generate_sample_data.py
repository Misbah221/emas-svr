"""
generate_sample_data.py
-----------------------
Generates a realistic synthetic gold price dataset for demonstration.
Run once to create data/sample_data.csv.

Usage:
    python generate_sample_data.py
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

# ── Config ─────────────────────────────────────────────────────────────────────
N_DAYS      = 730          # ~2 years of daily data
START_DATE  = "2022-01-03"
OUT_PATH    = os.path.join("data", "sample_data.csv")

# ── Simulate macro variables ────────────────────────────────────────────────────
dates = pd.bdate_range(start=START_DATE, periods=N_DAYS)   # business days

# USD/oz gold — random walk with drift
gold_usd = 1820.0
gold_usd_list = [gold_usd]
for _ in range(N_DAYS - 1):
    gold_usd += np.random.normal(0.3, 8.0)
    gold_usd  = max(1600, min(2400, gold_usd))
    gold_usd_list.append(gold_usd)
gold_usd_arr = np.array(gold_usd_list)

# USD/IDR — random walk with slight depreciation trend
usd_idr = 15000.0
usd_idr_list = [usd_idr]
for _ in range(N_DAYS - 1):
    usd_idr += np.random.normal(2.0, 60.0)
    usd_idr  = max(14000, min(16500, usd_idr))
    usd_idr_list.append(usd_idr)
usd_idr_arr = np.array(usd_idr_list)

# Oil price USD/barrel
oil = 80.0
oil_list = [oil]
for _ in range(N_DAYS - 1):
    oil += np.random.normal(0.0, 1.5)
    oil  = max(55, min(130, oil))
    oil_list.append(oil)
oil_arr = np.array(oil_list)

# Inflation (monthly, linearly interpolated to daily)
inf_monthly = np.random.normal(4.5, 0.8, N_DAYS // 22 + 2)
inf_arr = np.interp(
    np.arange(N_DAYS),
    np.arange(0, N_DAYS, 22)[:len(inf_monthly)],
    inf_monthly[:N_DAYS // 22 + 1],
)
inf_arr = np.clip(inf_arr, 2.0, 8.0)

# Gold IDR/gram  (core target)
GRAM_PER_OZ   = 31.1035
BASE_MARKUP   = 1.025          # jeweller markup ~2.5%
noise_pct     = 0.003          # 0.3% daily noise

gold_idr = (gold_usd_arr / GRAM_PER_OZ) * usd_idr_arr * BASE_MARKUP
gold_idr *= (1 + np.random.normal(0, noise_pct, N_DAYS))
gold_idr  = np.round(gold_idr, -2)   # round to nearest 100 IDR

# ── Build DataFrame ─────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "date"               : dates,
    "gold_price_idr_gram": gold_idr.astype(int),
    "gold_usd_oz"        : np.round(gold_usd_arr, 2),
    "usd_idr"            : np.round(usd_idr_arr, 2),
    "inflation_pct"      : np.round(inf_arr, 3),
    "oil_price_usd"      : np.round(oil_arr, 2),
})
df["date"] = df["date"].dt.strftime("%Y-%m-%d")

# ── Save ────────────────────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
df.to_csv(OUT_PATH, index=False)
print(f"[OK] Sample data saved to '{OUT_PATH}' - {len(df)} rows")
print(df.head())
print(df.describe())
