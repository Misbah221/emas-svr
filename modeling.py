"""
modeling.py
-----------
Model training:
  • SVR (RBF kernel) with Bayesian Optimization via scikit-optimize
  • Random Forest Regression with Bayesian Optimization (properly tuned)
  • One-step-ahead prediction (no leakage – features built from past)
  • Recursive multi-step forecasting (predicted values fed back as lag input)
  • Overfitting check: train vs test metrics side-by-side
  • Feature importance extraction for RF
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args

from utils import log, safe_mape

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# BAYESIAN OPTIMISATION – SVR
# ═══════════════════════════════════════════════════════════════════════════════
def bayesian_optimize_svr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_calls: int = 30,
):
    """
    Optimise SVR(kernel='rbf') hyperparameters: C, epsilon, gamma.
    Objective: minimise MSE on validation (test) set.
    Returns (best_fitted_model, best_params_dict).
    """
    space = [
        Real(1e-1, 1e3, name="C",       prior="log-uniform"),
        Real(1e-4, 1.0, name="epsilon", prior="log-uniform"),
        Real(1e-4, 1e1, name="gamma",   prior="log-uniform"),
    ]

    @use_named_args(space)
    def objective(C, epsilon, gamma):
        mdl = SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma)
        mdl.fit(X_train, y_train)
        pred = mdl.predict(X_val)
        return float(mean_squared_error(y_val, pred))

    log("Bayesian Optimization – SVR starting …")
    result = gp_minimize(
        objective, space, n_calls=n_calls, random_state=42, verbose=False
    )

    best_params = {d.name: v for d, v in zip(space, result.x)}
    log(
        f"SVR best params → C={best_params['C']:.4f}, "
        f"epsilon={best_params['epsilon']:.6f}, gamma={best_params['gamma']:.6f}"
    )

    best_model = SVR(kernel="rbf", **best_params)
    best_model.fit(X_train, y_train)
    return best_model, best_params


# ═══════════════════════════════════════════════════════════════════════════════
# BAYESIAN OPTIMISATION – RANDOM FOREST  (properly tuned)
# ═══════════════════════════════════════════════════════════════════════════════
_MAX_FEATURES_MAP = {1: "sqrt", 2: "log2", 3: None}


def bayesian_optimize_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_calls: int = 30,
):
    """
    Optimise RandomForestRegressor hyperparameters.
    Wider search space + more trees for a fairer comparison with SVR.
    Returns (best_fitted_model, best_params_dict).
    """
    space = [
        Integer(100, 800, name="n_estimators"),
        Integer(5,   50,  name="max_depth"),
        Integer(2,   20,  name="min_samples_split"),
        Integer(1,   10,  name="min_samples_leaf"),
        Integer(1,   3,   name="max_features_idx"),
    ]

    @use_named_args(space)
    def objective(n_estimators, max_depth, min_samples_split,
                  min_samples_leaf, max_features_idx):
        mdl = RandomForestRegressor(
            n_estimators    = int(n_estimators),
            max_depth       = int(max_depth),
            min_samples_split = int(min_samples_split),
            min_samples_leaf  = int(min_samples_leaf),
            max_features    = _MAX_FEATURES_MAP[int(max_features_idx)],
            random_state    = 42,
            n_jobs          = -1,
        )
        mdl.fit(X_train, y_train)
        pred = mdl.predict(X_val)
        return float(mean_squared_error(y_val, pred))

    log("Bayesian Optimization – Random Forest starting …")
    result = gp_minimize(
        objective, space, n_calls=n_calls, random_state=42, verbose=False
    )

    bv = result.x
    best_params = {
        "n_estimators"     : int(bv[0]),
        "max_depth"        : int(bv[1]),
        "min_samples_split": int(bv[2]),
        "min_samples_leaf" : int(bv[3]),
        "max_features"     : _MAX_FEATURES_MAP[int(bv[4])],
    }
    log(f"RF best params → {best_params}")

    best_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
    best_model.fit(X_train, y_train)
    return best_model, best_params


# ═══════════════════════════════════════════════════════════════════════════════
# ONE-STEP PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
def predict_test(
    model,
    X_test: np.ndarray,
    scaler_y=None,
) -> np.ndarray:
    """
    One-step-ahead predictions on the test set.
    No leakage: each row's features are built exclusively from past observations.
    Inverse-transforms the output if scaler_y is provided.
    """
    preds_scaled = model.predict(X_test)
    if scaler_y is not None:
        preds = scaler_y.inverse_transform(
            preds_scaled.reshape(-1, 1)
        ).ravel()
    else:
        preds = preds_scaled
    return preds


# ═══════════════════════════════════════════════════════════════════════════════
# RECURSIVE MULTI-STEP FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════
def recursive_forecast(
    model,
    last_known_row: np.ndarray,   # shape (n_features,) — SCALED
    feature_order: list,
    target_col: str,
    n_steps: int,
    scaler_X,
    scaler_y,
    last_actual_values: np.ndarray,
) -> np.ndarray:
    """
    Recursive multi-step forecast.
    Dynamically identifies lag and MA features to update based on standardized naming (_lag_X, _ma_X).
    """
    predictions_orig = []
    # Maintain a history of values to calculate lags and MAs
    history = list(last_actual_values)

    current_row_scaled = last_known_row.copy()

    # Identify indices for lag and ma columns
    lag_indices = {int(c.split("_lag_")[-1]): i for i, c in enumerate(feature_order) if "_lag_" in c}
    ma_indices  = {int(c.split("_ma_")[-1]): i for i, c in enumerate(feature_order) if "_ma_" in c}

    for step in range(n_steps):
        # 1. Predict next step
        pred_scaled = model.predict(current_row_scaled.reshape(1, -1))[0]
        # Inverse-transform to original scale
        pred_orig   = float(scaler_y.inverse_transform([[pred_scaled]])[0][0])
        predictions_orig.append(pred_orig)

        # 2. Update history
        history.append(pred_orig)

        # 3. Build new feature row by inverse-scaling current row
        row_orig = scaler_X.inverse_transform(current_row_scaled.reshape(1, -1))[0].copy()

        # Update Lags
        for lag, idx in lag_indices.items():
            row_orig[idx] = history[-lag]

        # Update MAs
        for win, idx in ma_indices.items():
            row_orig[idx] = float(np.mean(history[-win:]))

        # 4. Re-scale the updated row
        current_row_scaled = scaler_X.transform(row_orig.reshape(1, -1))[0]

    log(f"Recursive forecast ({n_steps} steps) done.")
    return np.array(predictions_orig)


# ═══════════════════════════════════════════════════════════════════════════════
# OVERFITTING CHECK
# ═══════════════════════════════════════════════════════════════════════════════
def overfitting_report(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler_y=None,
) -> dict:
    """
    Compute train and test metrics side-by-side.
    ratio = test_RMSE / train_RMSE. Overfitting flag raised when ratio > 1.5.
    """
    def _metrics(X, y):
        p = model.predict(X)
        if scaler_y is not None:
            p = scaler_y.inverse_transform(p.reshape(-1, 1)).ravel()
        mae  = float(mean_absolute_error(y, p))
        rmse = float(np.sqrt(mean_squared_error(y, p)))
        mape = safe_mape(y, p)
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

    train_m = _metrics(X_train, y_train)
    test_m  = _metrics(X_test,  y_test)
    ratio   = test_m["RMSE"] / (train_m["RMSE"] + 1e-9)
    overfit = ratio > 1.5

    status = "⚠ Possible overfitting" if overfit else "✓ OK"
    log(
        f"Overfitting check — train RMSE={train_m['RMSE']:,.0f} | "
        f"test RMSE={test_m['RMSE']:,.0f} | ratio={ratio:.2f} | {status}"
    )
    return {
        "train"  : train_m,
        "test"   : test_m,
        "ratio"  : ratio,
        "overfit": overfit,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE (Random Forest only)
# ═══════════════════════════════════════════════════════════════════════════════
def get_feature_importance(rf_model, feature_names: list) -> pd.DataFrame:
    """Return sorted feature importance DataFrame for a Random Forest model."""
    if not hasattr(rf_model, "feature_importances_"):
        return pd.DataFrame()
    imp = rf_model.feature_importances_
    df  = pd.DataFrame({
        "feature"   : feature_names,
        "importance": imp,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL PERSISTENCE
# ═══════════════════════════════════════════════════════════════════════════════
def save_model(model, name: str) -> str:
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    joblib.dump(model, path)
    log(f"Model saved → {path}")
    return path


def save_best_model(model, name: str = "best_model") -> str:
    return save_model(model, name)


def load_model(name: str):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    return None
