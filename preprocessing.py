"""
preprocessing.py
----------------
All data-preparation steps:
  • Parsing & sorting datetime (strict chronological, no shuffle)
  • Auto frequency detection + optional manual resample
  • Missing-value handling (interpolate / ffill / drop)
  • Duplicate removal
  • Outlier detection (IQR or Z-score) — informational, not auto-removed
  • Feature engineering: lag 1-2-3 + MA3 + MA5 (shift-based, NO leakage)
  • Chronological train/test split (no random_state, no shuffle)
  • MinMaxScaler fit ONLY on train, applied to both sets
  • Walk-forward (time-series) cross-validation
  • Naive baseline forecast
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import log, safe_mape, detect_frequency, freq_abbrev


# ── 1. Parse & validate ────────────────────────────────────────────────────────
def load_and_validate(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list,
) -> pd.DataFrame:
    """
    • Convert date_col to datetime
    • Sort ascending  (critical for time-series integrity)
    • Keep only needed columns
    • Coerce all numeric columns
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    log(f"Parsed '{date_col}' as datetime. Rows: {len(df)}")

    needed = [date_col, target_col] + [c for c in feature_cols if c != target_col]
    df = df[needed]

    for col in [target_col] + feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ── 2. Resample / frequency alignment ─────────────────────────────────────────
def resample_data(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list,
    freq: str,          # 'hourly' | 'daily' | 'weekly'
) -> pd.DataFrame:
    """
    Resample DataFrame to the chosen frequency using mean aggregation.
    date_col becomes the index during resample, then is restored as a column.
    """
    abbrev_map = {"hourly": "h", "daily": "D", "weekly": "W-MON"}
    rule = abbrev_map.get(freq, "D")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)

    numeric_cols = [target_col] + [c for c in feature_cols if c in df.columns]
    df_resampled = df[numeric_cols].resample(rule).mean()
    df_resampled = df_resampled.interpolate(method="time").ffill().bfill()
    df_resampled = df_resampled.reset_index()
    df_resampled.rename(columns={"index": date_col}, inplace=True)

    log(f"Resampled to '{freq}' ({rule}). Rows: {len(df_resampled)}")
    return df_resampled


# ── 3. Missing value handling ──────────────────────────────────────────────────
def handle_missing(df: pd.DataFrame, strategy: str = "interpolate") -> pd.DataFrame:
    """
    strategy: 'interpolate' (recommended for time-series) | 'ffill' | 'drop'
    """
    missing_before = df.isnull().sum().sum()
    if missing_before == 0:
        log("No missing values found.")
        return df

    if strategy == "interpolate":
        df = df.interpolate(method="linear").ffill().bfill()
    elif strategy == "ffill":
        df = df.ffill().bfill()
    elif strategy == "drop":
        df = df.dropna().reset_index(drop=True)

    missing_after = df.isnull().sum().sum()
    log(f"Missing values: {missing_before} → {missing_after} (strategy='{strategy}')")
    return df


# ── 4. Duplicate handling ──────────────────────────────────────────────────────
def handle_duplicates(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    n_before = len(df)
    df = df.drop_duplicates(subset=[date_col]).reset_index(drop=True)
    removed = n_before - len(df)
    if removed:
        log(f"Removed {removed} duplicate date rows.")
    else:
        log("No duplicate rows found.")
    return df


# ── 5. Outlier detection (informational only) ──────────────────────────────────
def detect_outliers(
    df: pd.DataFrame,
    target_col: str,
    method: str = "iqr",
    threshold: float = 3.0,
) -> pd.Series:
    """
    Returns a boolean mask (True = outlier) for the target column.
    Outliers are NOT removed automatically — shown as information.
    method: 'iqr' | 'zscore'
    """
    s = df[target_col]
    if method == "iqr":
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr    = q3 - q1
        mask   = (s < q1 - threshold * iqr) | (s > q3 + threshold * iqr)
    else:
        z    = (s - s.mean()) / (s.std() + 1e-9)
        mask = z.abs() > threshold

    n_out = mask.sum()
    log(
        f"Outlier detection ({method}, threshold={threshold}): "
        f"{n_out} outlier(s) found in '{target_col}'."
    )
    return mask


# ── 6. Feature engineering ─────────────────────────────────────────────────────
def engineer_features_by_freq(df, target_col, feature_cols, date_col, freq_key="D"):
    """
    Feature engineering adaptif berdasarkan frekuensi (Daily vs Hourly).
    """
    from utils import FREQ_CONFIG
    cfg = FREQ_CONFIG.get(freq_key, FREQ_CONFIG["D"])

    df = df.copy().set_index(date_col)

    # Lag features sesuai frekuensi
    for lag in cfg["lag_periods"]:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

    # MA features sesuai frekuensi
    for win in cfg["ma_windows"]:
        df[f"{target_col}_ma_{win}"] = df[target_col].shift(1).rolling(win).mean()

    # Untuk mode hourly: tambahkan time features
    if freq_key == "H":
        df["hour_of_day"]   = df.index.hour
        df["day_of_week"]   = df.index.dayofweek
        df["is_market_open"] = ((df.index.hour >= 9) & (df.index.hour <= 16)).astype(int)

    df = df.dropna().reset_index()
    log(f"Feature engineering ({freq_key}) done. Rows: {len(df)}")
    return df


# ── 7. Chronological train/test split ─────────────────────────────────────────
def chronological_split(df: pd.DataFrame, date_col: str, train_ratio: float = 0.8):
    """Strict time-order split — NO shuffling."""
    n     = len(df)
    split = int(n * train_ratio)
    train = df.iloc[:split].copy()
    test  = df.iloc[split:].copy()
    log(
        f"Split: train={len(train)} rows "
        f"({pd.to_datetime(train[date_col]).min().date()} → "
        f"{pd.to_datetime(train[date_col]).max().date()}) | "
        f"test={len(test)} rows "
        f"({pd.to_datetime(test[date_col]).min().date()} → "
        f"{pd.to_datetime(test[date_col]).max().date()})"
    )
    return train, test


# ── 8. Scaling (fit on train only) ────────────────────────────────────────────
def scale_data(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
):
    """
    MinMaxScaler fitted ONLY on training data.
    Returns scaled arrays + fitted scalers (needed for inverse_transform).
    """
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s  = scaler_X.transform(X_test)           # no fit here!

    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_s  = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    log("MinMaxScaler applied — fit on train only (no leakage).")
    return X_train_s, X_test_s, y_train_s, y_test_s, scaler_X, scaler_y


# ── 9. Walk-forward cross-validation ──────────────────────────────────────────
def walk_forward_cv(
    model_factory,        # callable() → unfitted model
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    scaler_y=None,
) -> dict:
    """
    Time-series walk-forward cross-validation.
    Each fold: train on [0:split_i], validate on [split_i:split_i+fold_size].
    Scaler is re-fit ONLY on training portion of each fold.

    Returns dict with per-fold and aggregate metrics.
    """
    n       = len(X)
    fold_sz = n // (n_splits + 1)
    maes, rmses, mapes = [], [], []

    for i in range(1, n_splits + 1):
        split  = i * fold_sz
        end    = min(split + fold_sz, n)

        Xtr, ytr = X[:split], y[:split]
        Xva, yva = X[split:end], y[split:end]

        # Re-scale inside each fold (train only)
        sx = MinMaxScaler()
        sy = MinMaxScaler()
        Xtr_s = sx.fit_transform(Xtr)
        Xva_s = sx.transform(Xva)
        ytr_s = sy.fit_transform(ytr.reshape(-1, 1)).ravel()

        mdl = model_factory()
        mdl.fit(Xtr_s, ytr_s)
        preds_s = mdl.predict(Xva_s)
        preds   = sy.inverse_transform(preds_s.reshape(-1, 1)).ravel()

        mae  = float(mean_absolute_error(yva, preds))
        rmse = float(np.sqrt(mean_squared_error(yva, preds)))
        mape = safe_mape(yva, preds)
        maes.append(mae); rmses.append(rmse); mapes.append(mape)
        log(f"WF fold {i}/{n_splits} — MAE={mae:,.0f} RMSE={rmse:,.0f} MAPE={mape:.2f}%")

    result = {
        "fold_mae"  : maes,
        "fold_rmse" : rmses,
        "fold_mape" : mapes,
        "mean_mae"  : float(np.mean(maes)),
        "mean_rmse" : float(np.mean(rmses)),
        "mean_mape" : float(np.mean(mapes)),
        "std_mae"   : float(np.std(maes)),
        "std_rmse"  : float(np.std(rmses)),
    }
    log(
        f"Walk-forward CV done — mean RMSE={result['mean_rmse']:,.0f} "
        f"± {result['std_rmse']:,.0f}"
    )
    return result


# ── 10. Naive baseline forecast ────────────────────────────────────────────────
def naive_forecast(y_true: np.ndarray, y_train: np.ndarray) -> dict:
    """
    Naive (last-value) baseline: prediction_t = actual_{t-1}.
    y_train is used to seed the first prediction.
    Returns metrics dict.
    """
    seed   = y_train[-1]
    preds  = np.concatenate([[seed], y_true[:-1]])
    mae    = float(mean_absolute_error(y_true, preds))
    rmse   = float(np.sqrt(mean_squared_error(y_true, preds)))
    mape   = safe_mape(y_true, preds)
    log(f"Naive baseline — MAE={mae:,.0f} RMSE={rmse:,.0f} MAPE={mape:.2f}%")
    return {"label": "Naive (Last-Value)", "MAE": mae, "RMSE": rmse, "MAPE (%)": mape}


# ── 11. Master pipeline ────────────────────────────────────────────────────────
def full_preprocessing_pipeline(
    raw_df: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list,
    missing_strategy: str  = "interpolate",
    outlier_method: str    = "none",
    outlier_threshold: float = 3.0,
    train_ratio: float     = 0.8,
    resample_freq: str     = "auto",   # 'auto' | 'hourly' | 'daily' | 'weekly'
) -> dict:
    """
    Run the complete preprocessing pipeline and return a dict with all
    arrays and dataframes needed by modeling.py.
    """
    df = load_and_validate(raw_df, date_col, target_col, feature_cols)
    df = handle_duplicates(df, date_col)
    df = handle_missing(df, strategy=missing_strategy)

    # Detect / apply frequency
    detected_freq = detect_frequency(df[date_col])
    freq = detected_freq if resample_freq == "auto" else resample_freq
    log(f"Data frequency: detected='{detected_freq}', used='{freq}'")

    if resample_freq != "auto":
        df = resample_data(df, date_col, target_col, feature_cols, freq)
        df = handle_missing(df, strategy=missing_strategy)

    # Outlier detection (informational)
    outlier_mask = None
    if outlier_method and outlier_method.lower() != "none":
        outlier_mask = detect_outliers(df, target_col, outlier_method, outlier_threshold)

    df = engineer_features_by_freq(df, target_col, feature_cols, date_col, freq)
    
    # All columns except date and target are features
    all_feature_cols = [c for c in df.columns if c not in [date_col, target_col]]

    train_df, test_df = chronological_split(df, date_col, train_ratio)

    X_train = train_df[all_feature_cols].values
    X_test  = test_df[all_feature_cols].values
    y_train = train_df[target_col].values
    y_test  = test_df[target_col].values

    X_train_s, X_test_s, y_train_s, y_test_s, scaler_X, scaler_y = scale_data(
        X_train, X_test, y_train, y_test
    )

    # Naive baseline
    naive_m = naive_forecast(y_test, y_train)

    log(
        f"Pipeline complete. Features ({len(all_feature_cols)}): "
        + ", ".join(all_feature_cols)
    )

    return {
        "processed_df"    : df,
        "train_df"        : train_df,
        "test_df"         : test_df,
        "X_train"         : X_train,
        "X_test"          : X_test,
        "y_train"         : y_train,
        "y_test"          : y_test,
        "X_train_scaled"  : X_train_s,
        "X_test_scaled"   : X_test_s,
        "y_train_scaled"  : y_train_s,
        "y_test_scaled"   : y_test_s,
        "scaler_X"        : scaler_X,
        "scaler_y"        : scaler_y,
        "all_feature_cols": all_feature_cols,
        "date_col"        : date_col,
        "target_col"      : target_col,
        "outlier_mask"    : outlier_mask,
        "data_freq"       : freq,
        "naive_metrics"   : naive_m,
    }
