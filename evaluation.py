"""
evaluation.py
-------------
Model evaluation: MAE / RMSE / MAPE, model comparison,
overfitting summary, automatic insight generation,
residual analysis, and error distribution statistics.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats as scipy_stats
from utils import safe_mape, log


# ── Core metrics ───────────────────────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "Model",
) -> dict:
    """Return dict with MAE, RMSE, MAPE for a single model."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = safe_mape(y_true, y_pred)

    log(f"{label} → MAE={mae:,.0f} | RMSE={rmse:,.0f} | MAPE={mape:.4f}%")
    return {"label": label, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape}


# ── Extended error statistics ──────────────────────────────────────────────────
def compute_error_stats(pred_df: pd.DataFrame) -> dict:
    """
    Compute extended error distribution statistics from a prediction dataframe.
    Returns a dict suitable for display.
    """
    errors = pred_df["error"].dropna()
    pct_e  = pred_df["percentage_error"].dropna()

    skewness = float(scipy_stats.skew(errors))
    kurtosis = float(scipy_stats.kurtosis(errors))
    _, sw_pval = scipy_stats.shapiro(errors[:5000])   # Shapiro-Wilk (max 5000)

    return {
        "mean_error"      : float(errors.mean()),
        "std_error"       : float(errors.std()),
        "median_error"    : float(errors.median()),
        "min_error"       : float(errors.min()),
        "max_error"       : float(errors.max()),
        "skewness"        : skewness,
        "kurtosis"        : kurtosis,
        "shapiro_pval"    : float(sw_pval),
        "normal_residuals": sw_pval > 0.05,
        "mean_pct_error"  : float(pct_e.mean()),
        "std_pct_error"   : float(pct_e.std()),
        "q25_pct_error"   : float(pct_e.quantile(0.25)),
        "q75_pct_error"   : float(pct_e.quantile(0.75)),
    }


# ── Comparison table ───────────────────────────────────────────────────────────
def compare_models(svr_metrics: dict, rf_metrics: dict,
                   naive_metrics: dict = None) -> pd.DataFrame:
    """
    Return a tidy DataFrame comparing both models (+ optional naive baseline).
    A '✓' marker is added for whichever model wins each metric.
    """
    rows = [svr_metrics, rf_metrics]
    if naive_metrics:
        rows.append(naive_metrics)
    df  = pd.DataFrame(rows).set_index("label")
    df["Best"] = ""
    for col in ["MAE", "RMSE", "MAPE (%)"]:
        winner = df[col].idxmin()
        df.loc[winner, "Best"] += f"✓{col} "
    return df.round(2)


# ── Best-model selector ────────────────────────────────────────────────────────
def select_best_model(svr_metrics: dict, rf_metrics: dict) -> str:
    """
    Primary criterion : lowest RMSE on test set.
    Tiebreak          : lowest MAPE.
    Returns 'SVR' or 'Random Forest'.
    """
    svr_rmse = svr_metrics["RMSE"]
    rf_rmse  = rf_metrics["RMSE"]
    if svr_rmse < rf_rmse:
        return "SVR"
    elif rf_rmse < svr_rmse:
        return "Random Forest"
    else:
        return "SVR" if svr_metrics["MAPE (%)"] <= rf_metrics["MAPE (%)"] \
               else "Random Forest"


# ── Automatic insights ─────────────────────────────────────────────────────────
def generate_insights(
    pred_df: pd.DataFrame,
    model_name: str,
    mape_threshold: float = 5.0,
) -> list:
    """
    Return a list of human-readable Markdown insight strings
    derived from the prediction result dataframe.
    """
    insights = []

    # 1. Bias direction (over- vs under-estimate)
    mean_err = float(pred_df["error"].mean())
    if mean_err > 0:
        insights.append(
            f" **{model_name}** cenderung **underestimate** "
            f"(rata-rata error = +Rp {mean_err:,.0f} — aktual lebih tinggi dari prediksi)."
        )
    else:
        insights.append(
            f" **{model_name}** cenderung **overestimate** "
            f"(rata-rata error = Rp {mean_err:,.0f} — prediksi lebih tinggi dari aktual)."
        )

    # 2. Trend-following ability
    corr = float(pred_df["actual"].corr(pred_df["prediction"]))
    if corr > 0.95:
        insights.append(
            f"✅ Prediksi mengikuti **tren aktual dengan sangat baik** "
            f"(korelasi Pearson = {corr:.4f})."
        )
    elif corr > 0.80:
        insights.append(
            f" Prediksi mengikuti tren aktual dengan **cukup baik** "
            f"(korelasi = {corr:.4f})."
        )
    else:
        insights.append(
            f"⚠️ Prediksi **kurang mengikuti** tren aktual (korelasi = {corr:.4f}). "
            "Pertimbangkan penambahan fitur atau pengaturan ulang hyperparameter."
        )

    # 3. MAPE vs threshold
    mape_val = float(pred_df["percentage_error"].abs().mean())
    if mape_val < mape_threshold:
        insights.append(
            f" MAPE rata-rata = **{mape_val:.2f}%** — error masih dalam batas wajar "
            f"(< {mape_threshold}%)."
        )
    else:
        insights.append(
            f"⚠️ MAPE rata-rata = **{mape_val:.2f}%** — error cukup besar "
            f"(> {mape_threshold}%). Pertimbangkan fitur tambahan atau fine-tuning."
        )

    # 4. Flag count
    n_flags   = int(pred_df["flag_error"].sum())
    pct_flags = n_flags / len(pred_df) * 100
    insights.append(
        f" Terdapat **{n_flags} baris** ({pct_flags:.1f}%) dengan |error %| "
        f"melebihi threshold {mape_threshold}%."
    )

    # 5. Max error date
    if not pred_df.empty:
        max_err_idx = pred_df["abs_error"].idxmax()
        max_err_val = pred_df.loc[max_err_idx, "abs_error"]
        insights.append(
            f" Error absolut terbesar terjadi pada "
            f"**{max_err_idx.strftime('%d %b %Y')}** "
            f"(Rp {max_err_val:,.0f})."
        )

    # 6. Anomaly count
    if "anomaly_flag" in pred_df.columns:
        n_anom = int(pred_df["anomaly_flag"].sum())
        if n_anom > 0:
            insights.append(
                f"🔴 Ditemukan **{n_anom} anomali** (abs_error > 3× rolling MAE) "
                "yang perlu diperiksa lebih lanjut."
            )
        else:
            insights.append(" Tidak ada anomali ekstrem terdeteksi.")

    # 7. Confidence distribution
    if "error_category" in pred_df.columns:
        cat_counts = pred_df["error_category"].value_counts()
        excellent  = cat_counts.get("excellent", 0)
        pct_exc    = excellent / len(pred_df) * 100
        insights.append(
            f" **{excellent} baris** ({pct_exc:.1f}%) memiliki error kategori "
            f"*excellent* (MAPE < 1%)."
        )

    return insights


# ── RF performance gap analysis ────────────────────────────────────────────────
def rf_vs_svr_analysis(svr_metrics: dict, rf_metrics: dict) -> list:
    """
    Scientific explanation of why RF may underperform SVR on this dataset.
    Returns list of Markdown strings.
    """
    lines = []
    svr_rmse = svr_metrics["RMSE"]
    rf_rmse  = rf_metrics["RMSE"]
    ratio    = rf_rmse / (svr_rmse + 1e-9)

    if ratio > 1.2:
        lines.append(
            "### 🔬 Analisis Ilmiah: Mengapa Random Forest Lebih Buruk dari SVR?"
        )
        lines.append(
            "**1. Karakteristik Data Time Series Kontinu →** "
            "SVR dengan kernel RBF lebih baik dalam menangkap hubungan non-linear "
            "pada data kontinu seperti harga emas, karena margin optimization "
            "meminimalkan sensitivitas terhadap outlier."
        )
        lines.append(
            "**2. Sedikit Data (Curse of Dimensionality) →** "
            "RF membutuhkan banyak sampel untuk membentuk ensemble yang stabil. "
            "Dengan data terbatas, pohon-pohon RF cenderung overfit pada pola noise."
        )
        lines.append(
            "**3. Fitur Lag Sangat Berkorelasi →** "
            "Fitur lag1, lag2, lag3 sangat berkorelasi satu sama lain. "
            "RF menggunakan feature sampling random sehingga bisa kehilangan "
            "sinyal lag yang paling informatif, sedangkan SVR menggunakan semua "
            "fitur melalui kernel mapping."
        )
        lines.append(
            "**4. Rekomendasi Perbaikan RF →** "
            "(a) Gunakan feature selection sebelum RF, "
            "(b) Coba gradient boosting (XGBoost/LightGBM) sebagai alternatif, "
            "(c) Tambah regularisasi (min_samples_leaf lebih besar)."
        )
    else:
        lines.append(
            "✅ Performa SVR dan Random Forest **sebanding** "
            f"(ratio RMSE RF/SVR = {ratio:.2f})."
        )
    return lines
