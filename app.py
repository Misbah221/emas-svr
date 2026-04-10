"""
app.py
------
Main Streamlit application entry point.
Run with:  streamlit run app.py

Pages:
  1. Upload Dataset
  2. Preprocessing
  3. EDA / Visualisasi
  4. Modeling
  5. Prediction Result
  6. Evaluation
  7. Download Report
"""

import io
import os
import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Page config  (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Gold Price Predictor | SVR & RF",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local modules ──────────────────────────────────────────────────────────────
from utils import (
    init_session_state, log, get_logs, clear_logs,
    build_prediction_dataframe, fmt_idr,
    DEFAULT_DATE_COL, DEFAULT_TARGET_COL,
    detect_frequency, freq_label, freq_horizon, freq_abbrev,
    ERROR_FLAG_THRESHOLD,
)
from preprocessing import (
    full_preprocessing_pipeline, detect_outliers,
    walk_forward_cv, naive_forecast,
)
from modeling import (
    bayesian_optimize_svr, bayesian_optimize_rf,
    predict_test, recursive_forecast, overfitting_report,
    save_best_model, save_model, get_feature_importance,
)
from evaluation import (
    compute_metrics, compare_models, select_best_model,
    generate_insights, compute_error_stats, rf_vs_svr_analysis,
)
from visualization import (
    plot_timeseries, plot_correlation_heatmap, plot_distribution,
    plot_temporal_aggregation,
    plot_actual_vs_pred, plot_residuals, plot_percentage_error,
    plot_scatter_actual_vs_pred, plot_error_distribution,
    plot_model_comparison, plot_recursive_forecast, plot_overfitting,
    plot_walk_forward_cv, plot_feature_importance,
)
from ui_components import (
    inject_css, page_banner, section_header, spacer, glow_sep,
    model_badge, alert, tooltip_metric, log_panel,
    kpi_row, sidebar_nav, info_card, status_row, stat_pills,
)

# ── Bootstrap ──────────────────────────────────────────────────────────────────
init_session_state()

# ── Sidebar + theme ────────────────────────────────────────────────────────────
page, dark_mode = sidebar_nav()
inject_css(dark_mode)

dm = dark_mode   # shorthand


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: UPLOAD DATASET
# ══════════════════════════════════════════════════════════════════════════════
if page == "Upload Dataset":
    page_banner(
        "Upload Dataset",
        "Muat file CSV dataset time series harga emas multivariat — mendukung format CSV, XLSX.",
        icon_char="STEP 01",
    )

    col_upload, col_info = st.columns([3, 2], gap="large")
    with col_upload:
        uploaded = st.file_uploader(
            "Pilih file CSV atau Excel",
            type=["csv", "xlsx", "xls"],
            help="Format: kolom tanggal + target + fitur numerik",
        )
    with col_info:
        spacer("sm")
        info_card(
            "Format Kolom yang Diharapkan",
            [
                "date — kolom tanggal atau waktu",
                "gold_price_idr_gram — target prediksi",
                "gold_usd_oz — harga emas USD per oz",
                "usd_idr — kurs USD ke IDR",
                "inflation_pct — inflasi (%)",
                "oil_price_usd — harga minyak dunia",
            ],
        )

    use_sample = st.checkbox(
        "✅ Gunakan dataset default (gold_dataset_up_to_2026-04-07.csv)",
        value=(uploaded is None),
        help="Dataset harga emas historis harian s.d. 7 April 2026 — 3.015 baris",
    )

    df = None
    if use_sample and uploaded is None:
        sample_path = os.path.join("data", "gold_dataset_up_to_2026-04-07.csv")
        if os.path.exists(sample_path):
            df = pd.read_csv(sample_path)
            alert(f"✅ Dataset dimuat: <b>{len(df):,} baris</b> | <b>{len(df.columns)} kolom</b> — gold_dataset_up_to_2026-04-07.csv", "success")
        else:
            alert("❌ Dataset tidak ditemukan di <code>data/gold_dataset_up_to_2026-04-07.csv</code>. Silakan upload file secara manual.", "error")
            st.stop()
    elif uploaded:
        df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") \
             else pd.read_excel(uploaded)
        alert(f"File <b>'{uploaded.name}'</b> berhasil dimuat: <b>{len(df)} baris</b>", "success")
    else:
        alert("Silakan upload file atau centang 'Gunakan sample data bawaan'.", "warning")
        st.stop()

    st.session_state["raw_df"] = df

    # ── Auto freq detect preview ───────────────────────────────────────────────
    cols_list = df.columns.tolist()
    c1, c2, c3 = st.columns(3)
    with c1:
        date_col = st.selectbox(
            "Kolom Tanggal",
            cols_list,
            index=cols_list.index(DEFAULT_DATE_COL) if DEFAULT_DATE_COL in cols_list else 0,
        )
    with c2:
        target_col = st.selectbox(
            "Kolom Target (harga emas IDR/gram)",
            cols_list,
            index=cols_list.index(DEFAULT_TARGET_COL) if DEFAULT_TARGET_COL in cols_list else 1,
        )
    with c3:
        LAG_MA_PATTERNS = ('_lag_', '_lag1', '_lag2', '_lag3', '_ma_', '_ma3', '_ma5')
        remaining = [c for c in cols_list 
                     if c not in [date_col, target_col]
                     and not any(p in c for p in LAG_MA_PATTERNS)]
        feature_cols = st.multiselect("Kolom Fitur", remaining, default=remaining)

    excluded = [c for c in cols_list if any(p in c for p in LAG_MA_PATTERNS)]
    if excluded:
        alert(f"<b>{len(excluded)} kolom lag/MA</b> terdeteksi di dataset dan dikecualikan "
              f"dari pemilihan fitur (akan diregenerasi otomatis).", "info")

    if not feature_cols:
        alert("Pilih minimal satu kolom fitur.", "warning")
        st.stop()

    st.session_state["date_col"]     = date_col
    st.session_state["target_col"]   = target_col
    st.session_state["feature_cols"] = feature_cols

    # ── Bagian 2B: Selector Frekuensi di Upload ────────────────────────────────
    glow_sep()
    with st.expander("⚙️ Konfigurasi Frekuensi Data", expanded=True):
        col_freq, col_info = st.columns([1, 2])
        with col_freq:
            freq_mode = st.radio(
                "Frekuensi Data",
                ["Harian (Daily)", "Per Jam (Hourly)", "Deteksi Otomatis"],
                index=2,
                help="Pilih sesuai resolusi waktu dataset Anda"
            )
        with col_info:
            if freq_mode == "Harian (Daily)":
                st.info("📅 Mode Harian: Lag 1-7 hari, MA 3/5/7 hari, Recursive max 90 hari")
            elif freq_mode == "Per Jam (Hourly)":
                st.info("🕐 Mode Per Jam: Lag 1-24 jam, MA 6/12/24 jam, Recursive max 168 jam (7 hari)")
            else:
                detected = detect_frequency(df[date_col])
                st.info(f"🔍 Terdeteksi otomatis: **{freq_label(detected)}**")

    # Simpan ke session_state
    st.session_state["freq_mode"] = freq_mode
    st.session_state["data_freq"] = "H" if "Jam" in freq_mode else ("D" if "Harian" in freq_mode else detect_frequency(df[date_col]))

    # ── Data preview ───────────────────────────────────────────────────────────
    section_header("Preview Data (10 baris pertama)")
    st.dataframe(df.head(10), use_container_width=True)

    # ── Stats ──────────────────────────────────────────────────────────────────
    section_header("Statistik Dasar")
    st.dataframe(
        df[[target_col] + feature_cols].describe().round(2),
        use_container_width=True,
    )

    # ── KPI strip ──────────────────────────────────────────────────────────────
    glow_sep()
    kpi_row([
        {"label": "Total Baris",   "value": f"{len(df):,}"},
        {"label": "Jumlah Kolom",  "value": f"{len(df.columns)}"},
        {"label": "Frekuensi",     "value": st.session_state.get("data_freq", "—")},
        {"label": "Rentang Waktu", "value": (
            f"{pd.to_datetime(df[date_col]).min().date()} →"
        )},
        {"label": "Hingga",        "value": (
            f"{pd.to_datetime(df[date_col]).max().date()}"
        )},
    ])

    # ── KPI old block removed above, now missing/alert remain ─────
    missing = df[[target_col] + feature_cols].isnull().sum()
    if missing.sum() > 0:
        alert(f"⚠ Ditemukan missing value: {missing[missing > 0].to_dict()}", "warning")
    else:
        alert("✓ Tidak ada missing value pada kolom yang dipilih.", "success")

    glow_sep()
    alert("Dataset siap diproses. Lanjut ke halaman <b>Preprocessing</b> →", "info")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Preprocessing":
    page_banner(
        "Preprocessing",
        "Cleaning, outlier detection, feature engineering, scaling, dan split data.",
        icon_char="STEP 02",
    )

    if st.session_state["raw_df"] is None:
        alert("Upload dataset terlebih dahulu.", "warning"); st.stop()

    raw_df       = st.session_state["raw_df"]
    date_col     = st.session_state["date_col"]
    target_col   = st.session_state["target_col"]
    feature_cols = st.session_state["feature_cols"]

    section_header("Opsi Preprocessing")
    c1, c2, c3 = st.columns(3)
    with c1:
        missing_strategy = st.selectbox(
            "Strategi Missing Value",
            ["interpolate", "ffill", "drop"],
            help="interpolate — direkomendasikan untuk time series",
        )
        train_ratio = st.slider("Rasio Data Train", 0.6, 0.9, 0.8, 0.05)
    with c2:
        outlier_method = st.selectbox(
            "Deteksi Outlier",
            ["none", "iqr", "zscore"],
            help="Informatif saja — outlier tidak dihapus otomatis",
        )
        outlier_thr = st.number_input(
            "Threshold Outlier", min_value=1.0, max_value=5.0, value=3.0, step=0.5,
        )
    with c3:
        resample_opts = ["auto", "D", "H"]
        detected_freq = st.session_state.get("data_freq", "D")
        resample_freq = st.selectbox(
            "Resample / Override Frekuensi",
            resample_opts,
            index=0,
            help=f"'auto' → mengikuti pilihan di Upload ({freq_label(detected_freq)})",
        )
        spacer("sm")
        info_card(
            "Fitur yang Dibuat Otomatis",
            [
                "Lag 1, 2, 3 — target shift (no leakage)",
                "MA3, MA5 — moving average shift-1 (no leakage)",
                "Scaler: MinMaxScaler fit on train only",
            ],
        )

    if st.button("🚀 Jalankan Preprocessing", type="primary"):
        clear_logs()
        with st.spinner("Memproses data …"):
            result = full_preprocessing_pipeline(
                raw_df, date_col, target_col, feature_cols,
                missing_strategy  = missing_strategy,
                outlier_method    = outlier_method,
                outlier_threshold = outlier_thr,
                train_ratio       = train_ratio,
                resample_freq     = resample_freq,
            )

        st.session_state.update({
            "processed_df"    : result["processed_df"],
            "train_df"        : result["train_df"],
            "test_df"         : result["test_df"],
            "X_train"         : result["X_train"],
            "X_test"          : result["X_test"],
            "y_train"         : result["y_train"],
            "y_test"          : result["y_test"],
            "X_train_scaled"  : result["X_train_scaled"],
            "X_test_scaled"   : result["X_test_scaled"],
            "y_train_scaled"  : result["y_train_scaled"],
            "y_test_scaled"   : result["y_test_scaled"],
            "scaler_X"        : result["scaler_X"],
            "scaler_y"        : result["scaler_y"],
            "all_feature_cols": result["all_feature_cols"],
            "outlier_mask"    : result["outlier_mask"],
            "data_freq"       : result["data_freq"],
            "naive_metrics"   : result["naive_metrics"],
        })
        glow_sep()
        alert("✅ Preprocessing selesai! Data siap untuk EDA dan Modeling.", "success")

    if st.session_state["processed_df"] is not None:
        proc_df  = st.session_state["processed_df"]
        train_df = st.session_state["train_df"]
        test_df  = st.session_state["test_df"]
        freq     = st.session_state.get("data_freq", "daily")

        glow_sep()
        kpi_row([
            {"label": "Total Baris (clean)",   "value": f"{len(proc_df):,}"},
            {"label": "Data Train",             "value": f"{len(train_df):,}", "sub": "baris"},
            {"label": "Data Test",              "value": f"{len(test_df):,}",  "sub": "baris"},
            {"label": "Jumlah Fitur",          "value": f"{len(st.session_state['all_feature_cols'])}", "sub": "kolom"},
            {"label": "Frekuensi",             "value": freq},
        ])

        section_header("📊 Preview Data Terproses (10 baris pertama)")
        st.dataframe(proc_df.head(10), use_container_width=True)

        section_header("📋 Daftar Semua Fitur")
        feat_list = st.session_state["all_feature_cols"]
        st.code(", ".join(feat_list))
        stat_pills([f"{len(feat_list)} fitur total", f"Train: {len(train_df):,} baris", f"Test: {len(test_df):,} baris"])

        omask = st.session_state["outlier_mask"]
        if omask is not None and omask.sum() > 0:
            glow_sep()
            alert(
                f"⚠ Ditemukan <b>{int(omask.sum())} outlier</b> pada kolom target "
                f"(metode: {outlier_method}, threshold={outlier_thr}). "
                "Outlier ditampilkan sebagai informasi — tidak dihapus otomatis.",
                "warning",
            )

        naive_m = st.session_state.get("naive_metrics")
        if naive_m:
            glow_sep()
            section_header("📊 Naive Baseline (Last-Value Forecast)")
            kpi_row([
                {"label": "Naive MAE",     "value": fmt_idr(naive_m["MAE"])},
                {"label": "Naive RMSE",    "value": fmt_idr(naive_m["RMSE"])},
                {"label": "Naive MAPE",    "value": f"{naive_m['MAPE (%)']:.2f}%"},
            ])
            alert(
                "💡 Model yang baik <b>harus mengalahkan baseline</b> ini. "
                "Jika tidak, pertimbangkan penambahan fitur atau tuning ulang.",
                "info",
            )

        log_panel(get_logs())


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: EDA / VISUALISASI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "EDA / Visualisasi":
    page_banner(
        "EDA / Visualisasi",
        "Eksplorasi korelasi, tren, distribusi, dan outlier sebelum proses modeling.",
        icon_char="STEP 03",
    )

    if st.session_state["processed_df"] is None:
        alert("Jalankan Preprocessing terlebih dahulu.", "warning"); st.stop()

    proc_df      = st.session_state["processed_df"]
    date_col     = st.session_state["date_col"]
    target_col   = st.session_state["target_col"]
    feature_cols = st.session_state["feature_cols"]

    # Date range filter
    section_header("Filter Rentang Tanggal")
    dates_all = pd.to_datetime(proc_df[date_col])
    min_d, max_d = dates_all.min().date(), dates_all.max().date()
    date_range = st.date_input(
        "Pilih rentang tanggal", value=[min_d, max_d],
        min_value=min_d, max_value=max_d,
    )
    if len(date_range) == 2:
        d1, d2  = date_range
        mask    = (dates_all.dt.date >= d1) & (dates_all.dt.date <= d2)
        view_df = proc_df[mask]
    else:
        view_df = proc_df

    st.caption(f"Menampilkan {len(view_df):,} dari {len(proc_df):,} baris")

    tab_labels = ["Time-Series", "Agregasi Temporal", "Korelasi", "Distribusi", "Outlier"]
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        col_ts1, col_ts2 = st.columns([3, 1])
        with col_ts2:
            show_eng = st.checkbox("Tampilkan kolom lag/MA", value=False,
                                   help="Default hanya tampil variabel utama + target")

        st.plotly_chart(
            plot_timeseries(view_df, date_col, target_col, feature_cols, dm, show_engineered=show_eng),
            use_container_width=True,
        )

    with tabs[1]:
        st.plotly_chart(
            plot_temporal_aggregation(view_df, date_col, target_col, dm),
            use_container_width=True,
        )

    with tabs[2]:
        num_cols = [target_col] + feature_cols
        st.plotly_chart(
            plot_correlation_heatmap(view_df, num_cols, dm),
            use_container_width=True,
        )
        # Ranked correlation with target
        if len(num_cols) > 1:
            corr_with_target = (
                view_df[num_cols].corr()[target_col]
                .drop(target_col)
                .sort_values(key=abs, ascending=False)
                .reset_index()
                .rename(columns={"index": "Fitur", target_col: "Korelasi"})
            )
            section_header(f"Korelasi Fitur → {target_col}")
            st.dataframe(corr_with_target, use_container_width=True)

    with tabs[3]:
        sel_col = st.selectbox("Pilih kolom untuk distribusi",
                               [target_col] + feature_cols)
        st.plotly_chart(plot_distribution(view_df, sel_col, dm),
                        use_container_width=True)

    with tabs[4]:
        omask = st.session_state.get("outlier_mask")
        if omask is not None:
            q1  = proc_df[target_col].quantile(0.25)
            q3  = proc_df[target_col].quantile(0.75)
            iqr = q3 - q1
            out_rows = proc_df[
                (proc_df[target_col] < q1 - 3 * iqr) |
                (proc_df[target_col] > q3 + 3 * iqr)
            ]
            if not out_rows.empty:
                alert(f"Ditemukan <b>{len(out_rows)} outlier</b> pada kolom target.", "warning")
                st.dataframe(
                    out_rows[[date_col, target_col]].reset_index(drop=True),
                    use_container_width=True,
                )
            else:
                alert("Tidak ada outlier terdeteksi pada data terproses.", "success")
        else:
            alert("Jalankan preprocessing dengan metode deteksi outlier untuk melihat outlier.", "info")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: MODELING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Modeling":
    page_banner(
        "Modeling",
        "Training SVR (RBF Kernel) dan Random Forest dengan Bayesian Hyperparameter Optimization.",
        icon_char="STEP 04",
    )

    if st.session_state["processed_df"] is None:
        alert("Jalankan Preprocessing terlebih dahulu.", "warning"); st.stop()

    freq = st.session_state.get("data_freq", "daily")

    section_header("Konfigurasi Training")
    col_cfg, col_info = st.columns([2, 1], gap="large")
    with col_cfg:
        n_calls          = st.slider(
            "Iterasi Bayesian Optimization", 5, 60, 15,
            help="⚡ 5-15 = cepat (~10-30s) | 🎯 20-40 = lebih optimal (~1-3 menit) | 50+ = maksimal (lama)",
        )
        sub1, sub2 = st.columns(2)
        with sub1:
            train_model_svr  = st.checkbox("Latih SVR (RBF kernel)", value=True)
            run_wf_cv        = st.checkbox(
                "Walk-Forward CV",
                value=False,
                help="Evaluasi lebih robust — time-series aware (lebih lama)",
            )
        with sub2:
            train_model_rf   = st.checkbox("Latih Random Forest", value=True)
            n_wf_splits      = st.slider("Jumlah fold CV", 3, 10, 5,
                                         disabled=not run_wf_cv)
    with col_info:
        spacer("sm")
        info_card(
            "Detail Konfigurasi",
            [
                f"Frekuensi: {freq} | Horizon: {freq_horizon(freq)} {freq_label(freq)}",
                "SVR: C, epsilon, gamma (log-uniform)",
                "RF: n_estimators, max_depth, min_samples",
                "Scaling: MinMaxScaler — no leakage",
            ],
        )

    if not (train_model_svr or train_model_rf):
        alert("Pilih minimal satu model.", "warning"); st.stop()

    # Bagian 3: Estimasi Waktu Training
    with st.expander("🕒 Estimasi Waktu Training", expanded=True):
        st.markdown("""
        Waktu training bergantung pada jumlah data dan parameter optimasi:
        - **SVR (Support Vector Regression)**: ~5-15 detik (O(n²) complexity, sensitif terhadap jumlah baris)
        - **Random Forest**: ~10-30 detik (Diproses paralel menggunakan semua core CPU)
        """)

    if st.button("🚀 Mulai Training & Optimasi", type="primary"):
        X_tr_s   = st.session_state["X_train_scaled"]
        X_te_s   = st.session_state["X_test_scaled"]
        y_tr_s   = st.session_state["y_train_scaled"]
        y_te_s   = st.session_state["y_test_scaled"]
        y_tr     = st.session_state["y_train"]
        y_te     = st.session_state["y_test"]
        scaler_y = st.session_state["scaler_y"]
        test_df  = st.session_state["test_df"]
        train_df = st.session_state["train_df"]
        date_col = st.session_state["date_col"]
        all_feat = st.session_state["all_feature_cols"]

        progress = st.progress(0, text="Inisialisasi …")

        # ── SVR ───────────────────────────────────────────────────────────────
        if train_model_svr:
            progress.progress(5, "Training SVR (Bayesian Opt) …")
            svr_model, svr_params = bayesian_optimize_svr(
                X_tr_s, y_tr_s, X_te_s, y_te_s, n_calls=n_calls
            )
            progress.progress(30, "Evaluasi SVR …")
            svr_preds   = predict_test(svr_model, X_te_s, scaler_y)
            svr_metrics = compute_metrics(y_te, svr_preds, "SVR")
            svr_of      = overfitting_report(svr_model, X_tr_s, y_tr,
                                              X_te_s, y_te, scaler_y)
            test_dates  = pd.to_datetime(test_df[date_col])
            svr_pred_df = build_prediction_dataframe(test_dates, y_te, svr_preds)

            wf_svr = None
            if run_wf_cv:
                progress.progress(35, "Walk-Forward CV — SVR …")
                from sklearn.svm import SVR as _SVR
                p = svr_params
                wf_svr = walk_forward_cv(
                    lambda: _SVR(kernel="rbf", C=p["C"],
                                 epsilon=p["epsilon"], gamma=p["gamma"]),
                    st.session_state["X_train"],
                    y_tr, n_splits=n_wf_splits, scaler_y=scaler_y,
                )

            st.session_state.update({
                "svr_model"   : svr_model,
                "svr_metrics" : svr_metrics,
                "svr_pred_df" : svr_pred_df,
                "svr_of"      : svr_of,
                "svr_params"  : svr_params,
                "wf_svr"      : wf_svr,
            })
            save_model(svr_model, "svr_model")

        # ── Random Forest ─────────────────────────────────────────────────────
        if train_model_rf:
            progress.progress(45, "Training Random Forest (Bayesian Opt) …")
            rf_model, rf_params = bayesian_optimize_rf(
                X_tr_s, y_tr_s, X_te_s, y_te_s, n_calls=n_calls
            )
            progress.progress(75, "Evaluasi Random Forest …")
            rf_preds   = predict_test(rf_model, X_te_s, scaler_y)
            rf_metrics = compute_metrics(y_te, rf_preds, "Random Forest")
            rf_of      = overfitting_report(rf_model, X_tr_s, y_tr,
                                             X_te_s, y_te, scaler_y)
            test_dates = pd.to_datetime(test_df[date_col])
            rf_pred_df = build_prediction_dataframe(test_dates, y_te, rf_preds)
            rf_imp     = get_feature_importance(rf_model, all_feat)

            wf_rf = None
            if run_wf_cv:
                progress.progress(80, "Walk-Forward CV — Random Forest …")
                from sklearn.ensemble import RandomForestRegressor as _RF
                p2 = rf_params
                wf_rf = walk_forward_cv(
                    lambda: _RF(**{k: v for k, v in p2.items()},
                                random_state=42, n_jobs=-1),
                    st.session_state["X_train"],
                    y_tr, n_splits=n_wf_splits, scaler_y=scaler_y,
                )

            st.session_state.update({
                "rf_model"   : rf_model,
                "rf_metrics" : rf_metrics,
                "rf_pred_df" : rf_pred_df,
                "rf_of"      : rf_of,
                "rf_params"  : rf_params,
                "rf_imp"     : rf_imp,
                "wf_rf"      : wf_rf,
            })
            save_model(rf_model, "rf_model")

        # ── Select best ────────────────────────────────────────────────────────
        progress.progress(92, "Memilih model terbaik …")
        if train_model_svr and train_model_rf:
            best_name = select_best_model(
                st.session_state["svr_metrics"],
                st.session_state["rf_metrics"],
            )
        elif train_model_svr:
            best_name = "SVR"
        else:
            best_name = "Random Forest"

        best_model   = (st.session_state["svr_model"]   if best_name == "SVR"
                        else st.session_state["rf_model"])
        best_pred_df = (st.session_state["svr_pred_df"] if best_name == "SVR"
                        else st.session_state["rf_pred_df"])

        st.session_state["best_model_name"] = best_name
        st.session_state["best_pred_df"]    = best_pred_df
        save_best_model(best_model)

        progress.progress(100, "Training selesai!")
        st.session_state["training_done"] = True
        alert(f"Training selesai! Model terbaik: <b>{best_name}</b>", "success")

    # ── Show results after training ────────────────────────────────────────────
    if st.session_state["training_done"]:
        section_header("Hasil Training")

        if st.session_state.get("svr_params"):
            with st.expander("🔧 Best Params — SVR"):
                p = st.session_state["svr_params"]
                st.json({k: float(f"{v:.6f}") for k, v in p.items()})

        if st.session_state.get("rf_params"):
            with st.expander("🔧 Best Params — Random Forest"):
                st.json({k: str(v) for k, v in st.session_state["rf_params"].items()})

        # Feature importance
        rf_imp = st.session_state.get("rf_imp")
        if rf_imp is not None and not rf_imp.empty:
            with st.expander("🌲 Feature Importance — Random Forest"):
                st.plotly_chart(
                    plot_feature_importance(rf_imp, dm),
                    use_container_width=True,
                )
                st.dataframe(rf_imp, use_container_width=True)

        # Walk-forward CV plots
        for wf_key, label in [("wf_svr", "SVR"), ("wf_rf", "Random Forest")]:
            wf = st.session_state.get(wf_key)
            if wf:
                section_header(f"Walk-Forward CV — {label}")
                st.plotly_chart(plot_walk_forward_cv(wf, label, dm),
                                use_container_width=True)
                kpi_row([
                    {"label": "Mean RMSE",  "value": fmt_idr(wf["mean_rmse"]), "sub": "±" + fmt_idr(wf["std_rmse"])},
                    {"label": "Mean MAE",   "value": fmt_idr(wf["mean_mae"])},
                    {"label": "Mean MAPE",  "value": f"{wf['mean_mape']:.2f}%"},
                ])

        # Overfitting charts
        for mdl_key, of_key, label in [
            ("svr_model", "svr_of", "SVR"),
            ("rf_model",  "rf_of",  "Random Forest"),
        ]:
            if st.session_state.get(of_key):
                section_header(f"Overfitting Check — {label}")
                st.plotly_chart(
                    plot_overfitting(st.session_state[of_key], label, dm),
                    use_container_width=True,
                )
                rpt = st.session_state[of_key]
                if rpt["overfit"]:
                    alert(
                        f"Possible overfitting pada <b>{label}</b> "
                        f"(ratio test/train RMSE = {rpt['ratio']:.2f} > 1.5).",
                        "warning",
                    )
                else:
                    alert(
                        f"<b>{label}</b> tidak overfitting "
                        f"(ratio = {rpt['ratio']:.2f}).",
                        "success",
                    )

        log_panel(get_logs())


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: PREDICTION RESULT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Prediction Result":
    page_banner(
        "Prediction Result",
        "Hasil prediksi detail time-indexed, analisis error mendalam, dan recursive multi-step forecast.",
        icon_char="STEP 05",
    )

    if not st.session_state["training_done"]:
        alert("Jalankan Training terlebih dahulu.", "warning"); st.stop()

    available = []
    if st.session_state["svr_model"]: available.append("SVR")
    if st.session_state["rf_model"]:  available.append("Random Forest")
    if not available:
        alert("Tidak ada model yang dilatih.", "error"); st.stop()

    best_default = st.session_state.get("best_model_name", available[0])
    col_sel, col_badge = st.columns([2, 1])
    with col_sel:
        sel_model = st.selectbox(
            "Pilih Model",
            available,
            index=available.index(best_default) if best_default in available else 0,
        )
    with col_badge:
        if sel_model == best_default:
            model_badge(sel_model)

    pred_df = (st.session_state["svr_pred_df"]  if sel_model == "SVR"
               else st.session_state["rf_pred_df"])
    metrics = (st.session_state["svr_metrics"]  if sel_model == "SVR"
               else st.session_state["rf_metrics"])

    if pred_df is None or metrics is None:
        alert("Model belum dilatih.", "warning"); st.stop()

    freq = st.session_state.get("data_freq", "daily")

    # ── KPI strip ─────────────────────────────────────────────────────────────
    section_header("Metrik Evaluasi")
    naive_m = st.session_state.get("naive_metrics")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tooltip_metric("MAE",  fmt_idr(metrics["MAE"]),
                       help_text="Mean Absolute Error — rata-rata selisih absolut antara aktual dan prediksi (IDR/gram)")
    with c2:
        tooltip_metric("RMSE", fmt_idr(metrics["RMSE"]),
                       help_text="Root Mean Squared Error — lebih sensitif terhadap error besar (IDR/gram)")
    with c3:
        tooltip_metric("MAPE", f"{metrics['MAPE (%)']:.4f}%",
                       help_text="Mean Absolute Percentage Error — < 5% = sangat baik, 5-10% = baik, > 10% = perlu perbaikan")
    with c4:
        tooltip_metric("Data Test", f"{len(pred_df)} {freq_label(freq)}")

    if naive_m:
        improvement_mae  = ((naive_m["MAE"]  - metrics["MAE"])  / naive_m["MAE"])  * 100
        improvement_rmse = ((naive_m["RMSE"] - metrics["RMSE"]) / naive_m["RMSE"]) * 100
        if improvement_rmse > 0:
            alert(
                f"Model <b>{sel_model}</b> mengalahkan naive baseline: "
                f"RMSE lebih baik <b>{improvement_rmse:.1f}%</b> | "
                f"MAE lebih baik <b>{improvement_mae:.1f}%</b>.",
                "success",
            )
        else:
            alert(
                f"Model <b>{sel_model}</b> tidak mengalahkan naive baseline "
                f"(RMSE {abs(improvement_rmse):.1f}% lebih buruk). "
                "Pertimbangkan fine-tuning.",
                "warning",
            )

    # ── Charts tabs ───────────────────────────────────────────────────────────
    train_df   = st.session_state["train_df"]
    date_col   = st.session_state["date_col"]
    target_col = st.session_state["target_col"]

    # ── Bagian 5: Prediction Result Tabs ────────────────────────────────────────
    section_header(f"Hasil Prediksi — {sel_model}")
    
    tab1, tab2, tab3 = st.tabs([
        " One-Step Prediction", 
        " Recursive Forecaster", 
        " Statistik & Insight"
    ])

    with tab1:
        # One-step predictions (Test Set)
        st.plotly_chart(
            plot_actual_vs_pred(
                pred_df, sel_model,
                train_actual=train_df[target_col].values,
                train_dates=pd.to_datetime(train_df[date_col]),
                dark_mode=dm,
            ),
            use_container_width=True,
        )
        
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_residuals(pred_df, sel_model, dm), use_container_width=True)
        with c2:
            st.plotly_chart(plot_scatter_actual_vs_pred(pred_df, sel_model, dm), use_container_width=True)

    with tab2:
        # Recursive Multi-Step Forecast logic
        col_ctrl, col_info = st.columns([1, 2])
        default_horizon = freq_horizon(freq)
        
        with col_ctrl:
            n_steps = st.slider(
                f"Langkah ke depan ({freq_label(freq)})",
                1, max(default_horizon * 4, 30),
                default_horizon,
            )
            run_fc = st.button(" Jalankan Recursive Forecast", type="secondary", use_container_width=True)
        
        with col_info:
            alert(
                "Recursive forecast menggunakan hasil prediksi sebelumnya sebagai input lag "
                "(no data leakage). Ideal untuk estimasi jangka menengah.", 
                "info"
            )

        if run_fc or st.session_state.get(f"last_fc_{sel_model}"):
            model_obj = (st.session_state["svr_model"] if sel_model == "SVR"
                         else st.session_state["rf_model"])
            scaler_X  = st.session_state["scaler_X"]
            scaler_y  = st.session_state["scaler_y"]
            all_feats = st.session_state["all_feature_cols"]
            X_te_s    = st.session_state["X_test_scaled"]
            y_train_  = st.session_state["y_train"]
            y_test_   = st.session_state["y_test"]

            # Generate forecast dates (moved outside to ensure availability)
            f_dates = pd.date_range(
                start=pred_df.index[-1], periods=n_steps + 1, 
                freq=freq_abbrev(freq)
            )[1:]

            if run_fc:
                with st.spinner("Calculating..."):
                    forecast = recursive_forecast(
                        model_obj, X_te_s[-1], all_feats, target_col,
                        n_steps, scaler_X, scaler_y, np.concatenate([y_train_[-5:], y_test_])
                    )
                    st.session_state[f"last_fc_{sel_model}"] = forecast
            
            # Display forecast from session state
            forecast = st.session_state.get(f"last_fc_{sel_model}")
            if forecast is not None:
                st.plotly_chart(
                    plot_recursive_forecast(forecast, f_dates[:len(forecast)], pred_df.tail(30), sel_model, dm),
                    use_container_width=True
                )
                
                # Key metrics for forecast
                trend = "NAIK " if forecast[-1] > forecast[0] else "TURUN 📉"
                change = ((forecast[-1] - forecast[0]) / forecast[0]) * 100
                st.info(f" **Forecast Trend**: Prediksi menunjukkan trend **{trend}** sebesar **{abs(change):.2f}%** ({n_steps} {freq_label(freq)}).")

                #  Data Table & Download (Moved from Tab 3)
                with st.expander("Lihat Detail Tabel Forecast", expanded=False):
                    date_fmt = "%Y-%m-%d %H:%M" if freq == "H" else "%Y-%m-%d"
                    rec_df = pd.DataFrame({
                        "date"              : f_dates.strftime(date_fmt),
                        "step"              : range(1, len(forecast) + 1),
                        "prediction_idr"    : forecast.round(0).astype(int),
                        "prediction_format" : [f"Rp {v:,.0f}" for v in forecast],
                    })
                    st.dataframe(rec_df, use_container_width=True)

                    csv_rec = rec_df[["date", "step", "prediction_idr"]].to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Forestcast CSV",
                        csv_rec, f"forecast_{sel_model}_{freq}.csv", "text/csv",
                        use_container_width=True
                    )

    with tab3:
        # Comprehensive stats and anomalies
        col_err, col_dist = st.columns(2)
        with col_err:
            st.plotly_chart(plot_percentage_error(pred_df, sel_model, dm), use_container_width=True)
        with col_dist:
            st.plotly_chart(plot_error_distribution(pred_df, sel_model, dm), use_container_width=True)
        
        err_stats = compute_error_stats(pred_df)
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Avg Prediction", fmt_idr(pred_df["prediction"].mean()))
            st.metric("Mean Error", fmt_idr(err_stats["mean_error"]))
        with col_m2:
            st.metric("Volatility (Std)", fmt_idr(pred_df["prediction"].std()))
            st.metric("Shapiro p-val", f"{err_stats['shapiro_pval']:.4f}")
        with col_m3:
            st.metric("Max Error", fmt_idr(pred_df["abs_error"].max()))
            st.metric("MAE", fmt_idr(mean_absolute_error(pred_df["actual"], pred_df["prediction"])))

        # High Error Alerts
        high_err = pred_df[pred_df["percentage_error"].abs() > ERROR_FLAG_THRESHOLD]
        if not high_err.empty:
            alert(f"⚠️ Terdeteksi **{len(high_err)} anomali** dengan error > {ERROR_FLAG_THRESHOLD}%", "warning")
            st.dataframe(high_err[["actual", "prediction", "percentage_error"]]
                         .style.format({"percentage_error": "{:.2f}%", "actual": "Rp {:,.0f}", "prediction": "Rp {:,.0f}"}))
        else:
            st.success("Analisis valid: Tidak terdeteksi anomali error tinggi.")



# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6: EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Evaluation":
    page_banner(
        "Evaluation",
        "Perbandingan performa SVR vs Random Forest, deteksi overfitting, dan interpretasi ilmiah.",
        icon_char="STEP 06",
    )

    if not st.session_state["training_done"]:
        alert("Jalankan Training terlebih dahulu.", "warning"); st.stop()

    svr_m     = st.session_state.get("svr_metrics")
    rf_m      = st.session_state.get("rf_metrics")
    naive_m   = st.session_state.get("naive_metrics")

    # ── Model comparison table ─────────────────────────────────────────────────
    if svr_m or rf_m:
        section_header("Tabel Perbandingan Model")
        comp_df = None
        if svr_m and rf_m:
            comp_df = compare_models(svr_m, rf_m, naive_m)
        elif svr_m:
            comp_df = compare_models(svr_m, svr_m, naive_m)
        else:
            comp_df = compare_models(rf_m, rf_m, naive_m)

        st.dataframe(
            comp_df.style.highlight_min(
                subset=["MAE", "RMSE", "MAPE (%)"], color="#064E3B"
            ).highlight_max(
                subset=["MAE", "RMSE", "MAPE (%)"], color="#7F1D1D"
            ),
            use_container_width=True,
        )

        if svr_m and rf_m:
            st.plotly_chart(
                plot_model_comparison(svr_m, rf_m, naive_m, dm),
                use_container_width=True,
            )
            best = st.session_state["best_model_name"]
            model_badge(best)
            st.markdown(f"\n**Kriteria pemilihan:** RMSE terkecil pada data test.")

        # ── RF vs SVR scientific analysis ──────────────────────────────────────
        if svr_m and rf_m:
            analysis_lines = rf_vs_svr_analysis(svr_m, rf_m)
            if analysis_lines:
                with st.expander("🔬 Analisis Ilmiah: SVR vs Random Forest"):
                    for line in analysis_lines:
                        st.markdown(line)

    # ── Metric legend ──────────────────────────────────────────────────────────
    section_header("Interpretasi Metrik")
    st.markdown("""
| Metrik | Keterangan | Satuan | Rule of Thumb |
|--------|------------|--------|----------------|
| **MAE** | Rata-rata selisih absolut antara aktual dan prediksi | IDR/gram | Lebih kecil lebih baik |
| **RMSE** | Akar rata-rata kuadrat error — lebih sensitif terhadap error besar | IDR/gram | Lebih kecil lebih baik |
| **MAPE** | Error persentase rata-rata terhadap nilai aktual | % | < 5% = sangat baik · 5–10% = baik · > 10% = perlu perbaikan |

> **Catatan:** Model dianggap valid untuk skripsi jika MAPE < 10% dan mengalahkan naive baseline.
""")

    # ── Overfitting detail ─────────────────────────────────────────────────────
    section_header("Deteksi Overfitting")
    for of_key, label in [("svr_of", "SVR"), ("rf_of", "Random Forest")]:
        rpt = st.session_state.get(of_key)
        if rpt:
            with st.expander(f"Detail Overfitting — {label} (ratio={rpt['ratio']:.2f})"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Train Metrics**")
                    st.json({k: round(v, 2) for k, v in rpt["train"].items()})
                with col_b:
                    st.markdown("**Test Metrics**")
                    st.json({k: round(v, 2) for k, v in rpt["test"].items()})
                if rpt["overfit"]:
                    alert(
                        f"Overfitting terdeteksi (ratio={rpt['ratio']:.2f} > 1.5). "
                        "Model terlalu 'hafal' data training. "
                        "Pertimbangkan regularisasi lebih kuat atau lebih banyak data.",
                        "warning",
                    )
                else:
                    alert(
                        f"Tidak ada indikasi overfitting (ratio={rpt['ratio']:.2f}).",
                        "success",
                    )

    # ── Walk-forward CV summary ────────────────────────────────────────────────
    for wf_key, label in [("wf_svr", "SVR"), ("wf_rf", "Random Forest")]:
        wf = st.session_state.get(wf_key)
        if wf:
            section_header(f"Walk-Forward CV Summary — {label}")
            kpi_row([
                {"label": "Mean RMSE",  "value": fmt_idr(wf["mean_rmse"]),
                 "sub": f"± {fmt_idr(wf['std_rmse'])}"},
                {"label": "Mean MAE",   "value": fmt_idr(wf["mean_mae"])},
                {"label": "Mean MAPE",  "value": f"{wf['mean_mape']:.2f}%"},
                {"label": "Fold RMSE",  "value": " | ".join(
                    [f"{v:,.0f}" for v in wf["fold_rmse"]])},
            ])
            st.plotly_chart(plot_walk_forward_cv(wf, label, dm),
                            use_container_width=True)

    log_panel(get_logs())


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7: DOWNLOAD REPORT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Download Report":
    page_banner(
        "Download Report",
        "Ekspor hasil prediksi CSV, laporan evaluasi HTML, dan file model terlatih.",
        icon_char="STEP 07",
    )

    if not st.session_state["training_done"]:
        alert("Jalankan Training terlebih dahulu.", "warning"); st.stop()

    best_name   = st.session_state.get("best_model_name", "—")
    best_pred   = st.session_state.get("best_pred_df")
    svr_metrics = st.session_state.get("svr_metrics", {})
    rf_metrics  = st.session_state.get("rf_metrics",  {})
    naive_m     = st.session_state.get("naive_metrics", {})
    freq        = st.session_state.get("data_freq", "daily")

    # ── Download prediction CSV ────────────────────────────────────────────────
    section_header("Download Hasil Prediksi (CSV)")
    if best_pred is not None:
        os.makedirs("outputs", exist_ok=True)
        out_path = "outputs/prediction.csv"
        best_pred.reset_index().to_csv(out_path, index=False)

        csv_bytes = best_pred.reset_index().to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download prediction.csv",
            csv_bytes, "prediction.csv", "text/csv",
            key="dl_pred",
        )
        st.caption(f"File juga disimpan ke `{out_path}`")

        col1, col2 = st.columns([1, 1])
        with col1:
            section_header("Preview (5 baris pertama)")
            st.dataframe(best_pred.head(5), use_container_width=True)
        with col2:
            err_stats = compute_error_stats(best_pred)
            kpi_row([
                {"label": "Mean Error",    "value": fmt_idr(err_stats["mean_error"])},
                {"label": "Std Error",     "value": fmt_idr(err_stats["std_error"])},
                {"label": "Anomaly Rows",  "value": str(int(best_pred.get("anomaly_flag", pd.Series([False])).sum()))},
            ])

    # ── Download report HTML ───────────────────────────────────────────────────
    section_header("Download Laporan HTML")

    def _build_html() -> str:
        ts   = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rows = ""
        for m_name, m in [("SVR", svr_metrics), ("Random Forest", rf_metrics), ("Naive Baseline", naive_m)]:
            if m:
                best_marker = " " if m_name == best_name else ""
                rows += (
                    f"<tr>"
                    f"<td>{best_marker}{m_name}</td>"
                    f"<td>{m.get('MAE', 0):,.0f}</td>"
                    f"<td>{m.get('RMSE', 0):,.0f}</td>"
                    f"<td>{m.get('MAPE (%)', 0):.4f}%</td>"
                    f"</tr>"
                )

        preview_rows = ""
        if best_pred is not None:
            for idx, row in best_pred.head(30).iterrows():
                flag      = "" if row.get("flag_error") else ""
                row_class = 'class="highlight"' if row.get("flag_error") else ""
                preview_rows += (
                    f"<tr {row_class}>"
                    f"<td>{idx.strftime('%Y-%m-%d')}</td>"
                    f"<td>Rp {row['actual']:,.0f}</td>"
                    f"<td>Rp {row['prediction']:,.0f}</td>"
                    f"<td>Rp {row['error']:,.0f}</td>"
                    f"<td>{row.get('percentage_error', 0):.2f}%</td>"
                    f"<td>{row.get('error_category', '—')}</td>"
                    f"<td>{flag}</td>"
                    f"</tr>"
                )

        insights_html = ""
        if best_pred is not None:
            for ins in generate_insights(best_pred, best_name):
                insights_html += f"<li>{ins}</li>"

        log_html = get_logs().replace("\n", "<br>")

        return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gold Price Prediction Report — {ts}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
  *{{box-sizing:border-box;margin:0;padding:0;}}
  body{{font-family:Inter,sans-serif;background:#0F172A;color:#E2E8F0;padding:40px;line-height:1.6;}}
  h1{{color:#F59E0B;font-size:28px;font-weight:800;margin-bottom:6px;}}
  h2{{color:#F59E0B;font-size:18px;font-weight:700;margin:32px 0 12px;
      border-bottom:1px solid rgba(245,158,11,0.3);padding-bottom:6px;}}
  p{{color:#94A3B8;margin-bottom:16px;}}
  .badge{{display:inline-block;background:linear-gradient(135deg,#F59E0B,#B45309);
          color:#0F172A;border-radius:999px;padding:4px 16px;
          font-weight:800;font-size:13px;}}
  table{{border-collapse:collapse;width:100%;margin-bottom:24px;border-radius:10px;overflow:hidden;}}
  th{{background:#1E293B;color:#F59E0B;padding:10px 14px;text-align:left;font-size:13px;}}
  td{{padding:8px 14px;border-bottom:1px solid rgba(255,255,255,0.06);font-size:13px;}}
  tr:hover td{{background:rgba(245,158,11,0.05);}}
  .highlight td{{background:rgba(251,146,60,0.12) !important;}}
  ul{{padding-left:20px;margin-bottom:16px;}}
  li{{margin-bottom:6px;font-size:14px;}}
  pre{{background:#070D1A;color:#86EFAC;padding:16px;border-radius:10px;
       font-size:11px;overflow-x:auto;white-space:pre-wrap;border:1px solid rgba(255,255,255,0.08);}}
  .header-bar{{background:linear-gradient(135deg,#1E293B,#0F172A);
               border:1px solid rgba(245,158,11,0.2);border-radius:14px;
               padding:22px 28px;margin-bottom:32px;}}
  .meta{{color:#64748B;font-size:13px;margin-top:8px;}}
</style>
</head>
<body>
<div class="header-bar">
  <h1>Gold Price Prediction Report</h1>
  <div class="meta">Generated: <b>{ts}</b> &nbsp;|&nbsp; Frequency: <b>{freq}</b> &nbsp;|&nbsp;
  Best Model: <span class="badge">{best_name}</span></div>
</div>

<h2> Evaluasi Model</h2>
<table>
  <tr><th>Model</th><th>MAE (IDR/gram)</th><th>RMSE (IDR/gram)</th><th>MAPE (%)</th></tr>
  {rows}
</table>

<h2> Preview Prediksi (30 baris)</h2>
<table>
  <tr><th>Tanggal</th><th>Aktual</th><th>Prediksi</th>
      <th>Error</th><th>% Error</th><th>Kategori</th><th>Flag</th></tr>
  {preview_rows}
</table>

<h2> Insight Otomatis</h2>
<ul>{insights_html}</ul>

<h2> Log Proses</h2>
<pre>{log_html}</pre>

</body></html>"""

    html_str = _build_html()
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/report.html", "w", encoding="utf-8") as f:
        f.write(html_str)

    st.download_button(
        " Download report.html",
        html_str.encode("utf-8"), "report.html", "text/html",
        key="dl_report",
    )
    st.caption("File juga disimpan ke `outputs/report.html`")

    # ── Evaluation CSV export ──────────────────────────────────────────────────
    section_header("Export Evaluasi CSV")
    rows_eval = []
    for m_name, m in [("SVR", svr_metrics), ("Random Forest", rf_metrics), ("Naive", naive_m)]:
        if m:
            rows_eval.append({
                "Model"   : m_name,
                "MAE"     : m.get("MAE", 0),
                "RMSE"    : m.get("RMSE", 0),
                "MAPE (%)" : m.get("MAPE (%)", 0),
            })
    if rows_eval:
        eval_csv = pd.DataFrame(rows_eval).to_csv(index=False).encode("utf-8")
        st.download_button(
            " Download evaluation_metrics.csv",
            eval_csv, "evaluation_metrics.csv", "text/csv",
            key="dl_eval",
        )

    # ── Model files ────────────────────────────────────────────────────────────
    section_header("Model Tersimpan")
    for fname in ["best_model.joblib", "svr_model.joblib", "rf_model.joblib"]:
        fpath = os.path.join("models", fname)
        if os.path.exists(fpath):
            size_kb = os.path.getsize(fpath) / 1024
            alert(f"<code>{fpath}</code> — {size_kb:.1f} KB", "success")
        else:
            alert(f"<code>{fpath}</code> — belum tersedia", "info")
