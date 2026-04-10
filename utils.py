"""
utils.py
--------
Utility functions: logging, session-state init, shared constants,
build_prediction_dataframe(), frequency detection, and formatting helpers.
"""

import numpy as np
import pandas as pd
from datetime import datetime

# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_DATE_COL     = "date"
DEFAULT_TARGET_COL   = "gold_price_idr_gram"
ERROR_FLAG_THRESHOLD = 5.0    # % – flag rows where |%error| > this value
ROLLING_WINDOW       = 7      # window for rolling MAE / moving avg

FREQ_CONFIG = {
    "D": {   # Daily
        "label"    : "Harian",
        "abbrev"   : "hari",
        "horizon"  : 30,        # default recursive steps
        "max_horizon": 90,
        "lag_periods": [1, 2, 3, 5, 7],
        "ma_windows" : [3, 5, 7],
        "date_format": "%Y-%m-%d",
        "resample_rule": "D",
    },
    "H": {   # Hourly
        "label"    : "Per Jam",
        "abbrev"   : "jam",
        "horizon"  : 24,        # default 24 jam ke depan
        "max_horizon": 168,     # 7 hari x 24 jam
        "lag_periods": [1, 2, 3, 6, 12, 24],
        "ma_windows" : [6, 12, 24],
        "date_format": "%Y-%m-%d %H:%M",
        "resample_rule": "H",
    },
}


# ── Frequency detection ────────────────────────────────────────────────────────
# ── Frequency detection ────────────────────────────────────────────────────────
def detect_frequency(dates: pd.Series) -> str:
    """Infer the dominant data frequency from a datetime Series.
    Returns 'H' (Hourly) or 'D' (Daily).
    """
    dt = pd.to_datetime(dates).sort_values().reset_index(drop=True)
    if len(dt) < 2:
        return "D"
    diffs = dt.diff().dropna()
    median_diff = diffs.median()
    if median_diff <= pd.Timedelta(hours=2):
        return "H"
    else:
        return "D"


def freq_label(freq: str) -> str:
    """Human-readable label for a frequency code."""
    return FREQ_CONFIG.get(freq, {}).get("label", freq)


def freq_horizon(freq: str) -> int:
    """Default forecast horizon for a given frequency code."""
    return FREQ_CONFIG.get(freq, {}).get("horizon", 7)


def freq_abbrev(freq: str) -> str:
    """Pandas frequency alias (resample rule) for a frequency code."""
    return FREQ_CONFIG.get(freq, {}).get("resample_rule", freq)


# ── Session-state helpers ──────────────────────────────────────────────────────
def init_session_state():
    """Initialise all required session-state keys (idempotent)."""
    import streamlit as st
    defaults = {
        "raw_df"            : None,
        "processed_df"      : None,
        "train_df"          : None,
        "test_df"           : None,
        "X_train"           : None,
        "X_test"            : None,
        "y_train"           : None,
        "y_test"            : None,
        "X_train_scaled"    : None,
        "X_test_scaled"     : None,
        "y_train_scaled"    : None,
        "y_test_scaled"     : None,
        "scaler_X"          : None,
        "scaler_y"          : None,
        "svr_model"         : None,
        "rf_model"          : None,
        "svr_metrics"       : None,
        "rf_metrics"        : None,
        "svr_pred_df"       : None,
        "rf_pred_df"        : None,
        "svr_of"            : None,
        "rf_of"             : None,
        "svr_params"        : None,
        "rf_params"         : None,
        "best_model_name"   : None,
        "best_pred_df"      : None,
        "feature_cols"      : [],
        "all_feature_cols"  : [],
        "target_col"        : DEFAULT_TARGET_COL,
        "date_col"          : DEFAULT_DATE_COL,
        "log_messages"      : [],
        "training_done"     : False,
        "outlier_mask"      : None,
        "data_freq"         : "daily",
        "dark_mode"         : True,
        "wf_scores"         : None,
        "naive_metrics"     : None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Logging ────────────────────────────────────────────────────────────────────
def log(msg: str, level: str = "INFO"):
    """Append a timestamped log entry to session state (fallback: print)."""
    ts    = datetime.now().strftime("%H:%M:%S")
    entry = f"[{ts}] [{level}] {msg}"
    try:
        import streamlit as st
        if "log_messages" not in st.session_state:
            st.session_state["log_messages"] = []
        st.session_state["log_messages"].append(entry)
    except Exception:
        print(entry)


def get_logs() -> str:
    try:
        import streamlit as st
        return "\n".join(st.session_state.get("log_messages", []))
    except Exception:
        return ""


def clear_logs():
    try:
        import streamlit as st
        st.session_state["log_messages"] = []
    except Exception:
        pass


# ── MAPE helper ────────────────────────────────────────────────────────────────
def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE (%) avoiding division-by-zero."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


# ── Core output dataframe ──────────────────────────────────────────────────────
def build_prediction_dataframe(
    dates,
    actuals: np.ndarray,
    predictions: np.ndarray,
    rolling_window: int = ROLLING_WINDOW,
    flag_threshold: float = ERROR_FLAG_THRESHOLD,
) -> pd.DataFrame:
    """
    Build the canonical time-indexed prediction result dataframe.

    Columns:
        actual               – true target value
        prediction           – model output (inverse-scaled to IDR)
        error                – actual − prediction
        abs_error            – |error|
        percentage_error     – (error / actual) × 100
        rolling_mae          – rolling mean of abs_error
        moving_avg_prediction – rolling mean of prediction
        flag_error           – True if |percentage_error| > flag_threshold
        prediction_trend     – 'up' / 'down' / 'flat'
        error_category       – 'excellent' / 'good' / 'acceptable' / 'poor'
        prediction_direction – 'bullish' / 'bearish' / 'sideways'
        anomaly_flag         – True if abs_error > 3× rolling_mae
        confidence_note      – text hint

    Index: DatetimeIndex ascending, name='datetime'
    """
    dates       = pd.DatetimeIndex(dates)
    actuals     = np.asarray(actuals,     dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    df = pd.DataFrame(
        {"actual": actuals, "prediction": predictions},
        index=dates,
    )
    df.index.name = "datetime"
    df = df.sort_index()

    df["error"]            = df["actual"] - df["prediction"]
    df["abs_error"]        = df["error"].abs()
    df["percentage_error"] = np.where(
        df["actual"] != 0,
        (df["error"] / df["actual"]) * 100,
        np.nan,
    )
    df["rolling_mae"] = (
        df["abs_error"].rolling(rolling_window, min_periods=1).mean()
    )
    df["moving_avg_prediction"] = (
        df["prediction"].rolling(rolling_window, min_periods=1).mean()
    )
    df["flag_error"] = df["percentage_error"].abs() > flag_threshold

    # ── Extended columns ──────────────────────────────────────────────────────
    pred_diff = df["prediction"].diff()
    df["prediction_trend"] = pd.cut(
        pred_diff,
        bins=[-np.inf, -1e-3, 1e-3, np.inf],
        labels=["down", "flat", "up"],
    ).astype(str)
    df.loc[df.index[0], "prediction_trend"] = "flat"

    pct_abs = df["percentage_error"].abs()
    df["error_category"] = pd.cut(
        pct_abs,
        bins=[-np.inf, 1.0, 3.0, 5.0, np.inf],
        labels=["excellent", "good", "acceptable", "poor"],
    ).astype(str)

    # Prediction direction vs previous actual
    actual_diff = df["actual"].diff()
    df["prediction_direction"] = pd.cut(
        actual_diff,
        bins=[-np.inf, -1e-3, 1e-3, np.inf],
        labels=["bearish", "sideways", "bullish"],
    ).astype(str)
    df.loc[df.index[0], "prediction_direction"] = "sideways"

    # Anomaly: abs_error > 3 × rolling_mae
    df["anomaly_flag"] = df["abs_error"] > (3 * df["rolling_mae"])

    # Confidence note
    def _conf(row):
        if row["error_category"] == "excellent":
            return "high confidence"
        elif row["error_category"] == "good":
            return "good confidence"
        elif row["error_category"] == "acceptable":
            return "moderate confidence"
        else:
            return "low confidence"

    df["confidence_note"] = df.apply(_conf, axis=1)

    return df


# ── Formatting helpers ─────────────────────────────────────────────────────────
def fmt_idr(val: float) -> str:
    """Format a number as Indonesian Rupiah string."""
    return f"Rp {val:,.0f}"


def metric_card(label: str, value, delta=None):
    """Render a single st.metric card."""
    import streamlit as st
    st.metric(label=label, value=value, delta=delta)
