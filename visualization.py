"""
visualization.py
----------------
All Plotly chart builders used across the dashboard pages.
Every function returns a go.Figure ready for st.plotly_chart().
Supports dark_mode flag for consistent theming.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from theme import get_token


# ── Brand colours ──────────────────────────────────────────────────────────────
# Colors are now fetched dynamically from theme.py tokens


def _get_layout(dark_mode: bool = True, height: int = 450, title: str = "") -> dict:
    bg      = get_token("bg")
    surface = get_token("surface")
    text    = get_token("text")
    border  = get_token("border")
    gold    = get_token("gold")

    return dict(
        template    = "plotly_dark" if dark_mode else "plotly_white",
        height      = height,
        title       = dict(text=title, font=dict(size=16, color=gold, 
                           family="DM Sans, sans-serif"), x=0.02),
        font        = dict(family="DM Sans, sans-serif", size=12, color=text),
        paper_bgcolor = bg,
        plot_bgcolor  = surface,
        legend      = dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        margin      = dict(l=60, r=20, t=100, b=50),
        hovermode   = "x unified",
        xaxis       = dict(gridcolor=border, showgrid=True, zeroline=False),
        yaxis       = dict(gridcolor=border, showgrid=True, zeroline=False),
    )


def _dynamic_height(n_panels: int, base: int = 300, per_panel: int = 200) -> int:
    """Hitung height total chart multipanel."""
    return base + (n_panels - 1) * per_panel


# ── EDA charts ─────────────────────────────────────────────────────────────────
def plot_timeseries(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list,
    dark_mode: bool = True,
    show_engineered: bool = False,
) -> go.Figure:
    """
    Multi-panel time-series overview.
    By default (show_engineered=False), filters out lag and moving average features.
    """
    if not show_engineered:
        # Filter features that are NOT lag or MA
        display_features = [c for c in feature_cols
                           if not any(x in c for x in ['_lag_', '_ma_', '_lag1', '_ma3'])]
    else:
        display_features = feature_cols

    all_cols = [target_col] + display_features
    n_panels = len(all_cols)

    fig = make_subplots(
        rows=n_panels, cols=1,
        shared_xaxes=True,
        subplot_titles=all_cols,
        vertical_spacing=0.06 if n_panels <= 4 else 0.04,
    )

    PALETTE = ["#F59E0B","#6366F1","#10B981","#EF4444","#06B6D4","#8B5CF6"]

    for i, col in enumerate(all_cols, start=1):
        color = PALETTE[(i-1) % len(PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=df[date_col], y=df[col],
                name=col, mode="lines",
                line=dict(color=color, width=1.8),
                showlegend=False,   # legend sudah jelas dari subplot title
                hovertemplate=(f"<b>{col}</b>: Rp %{{y:,.0f}}<extra></extra>" 
                               if col == target_col else 
                               f"<b>{col}</b>: %{{y:,.2f}}<extra></extra>"),
            ),
            row=i, col=1,
        )

    layout = _get_layout(dark_mode, height=220 * n_panels,
                         title="Time-Series Overview — Variabel Utama")
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout, showlegend=False)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, cols: list, dark_mode: bool = True
) -> go.Figure:
    corr = df[cols].corr().round(3)
    fig  = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr.values,
        texttemplate="%{text:.2f}",
        showscale=True,
        hovertemplate="<b>%{y} × %{x}</b>: %{z:.3f}<extra></extra>",
    ))
    layout = _get_layout(dark_mode, height=420, title="Matriks Korelasi Antar Variabel")
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout)
    return fig


def plot_distribution(
    df: pd.DataFrame, col: str, dark_mode: bool = True
) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[f"Histogram — {col}", f"Box Plot — {col}"],
    )
    fig.add_trace(
        go.Histogram(
            x=df[col], name=col,
            marker_color=get_token("gold"), opacity=0.8,
            hovertemplate="Count: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Box(
            y=df[col], name=col,
            marker_color=get_token("gold"),
            line_color=get_token("gold_dim"),
            boxmean="sd",
        ),
        row=1, col=2,
    )
    layout = _get_layout(dark_mode, height=380,
                         title=f"Distribusi — {col}")
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout, showlegend=False)
    return fig


# ── Aggregation charts ─────────────────────────────────────────────────────────
def plot_temporal_aggregation(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    dark_mode: bool = True
) -> go.Figure:
    """Compare daily, weekly, and monthly averages."""
    df_plot = df.copy()
    df_plot[date_col] = pd.to_datetime(df_plot[date_col])
    
    # Aggregations
    daily   = df_plot.resample('D', on=date_col)[target_col].mean()
    weekly  = df_plot.resample('W', on=date_col)[target_col].mean()
    monthly = df_plot.resample('ME', on=date_col)[target_col].mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily, name="Harian",
                             opacity=0.4,
                             line=dict(color=get_token("chart_actual"), width=1)))
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly, name="Mingguan",
                             line=dict(color=get_token("gold"), width=3)))
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly, name="Bulanan",
                             line=dict(color=get_token("chart_ma"), width=5)))

    layout = _get_layout(dark_mode, height=450, title="Agregasi Temporal (Harian vs Mingguan vs Bulanan)")
    fig.update_layout(**layout)
    return fig


# ── Prediction charts ──────────────────────────────────────────────────────────
def plot_actual_vs_pred(
    pred_df: pd.DataFrame,
    model_name: str,
    train_actual=None,
    train_dates=None,
    dark_mode: bool = True,
) -> go.Figure:
    """Line chart: actuals (train + test) vs prediction on test set."""
    fig = go.Figure()

    if train_actual is not None and train_dates is not None:
        fig.add_trace(go.Scatter(
            x=train_dates, y=train_actual,
            name="Aktual (Train)", mode="lines",
            line=dict(color=get_token("text_dim"), width=1.2, dash="dot"),
            opacity=0.50,
            hovertemplate="Train: Rp %{y:,.0f}<extra></extra>",
        ))

    fig.add_trace(go.Scatter(
        x=pred_df.index, y=pred_df["actual"],
        name="Aktual (Test)", mode="lines",
        line=dict(color=get_token("chart_actual"), width=2.5),
        hovertemplate="Aktual: Rp %{y:,.0f}<extra></extra>",
    ))

    pred_color = get_token("chart_pred_svr") if "SVR" in model_name else get_token("chart_pred_rf")
    fig.add_trace(go.Scatter(
        x=pred_df.index, y=pred_df["prediction"],
        name=f"Prediksi ({model_name})", mode="lines",
        line=dict(color=pred_color, width=2.5),
        hovertemplate="Prediksi: Rp %{y:,.0f}<extra></extra>",
    ))

    if "moving_avg_prediction" in pred_df.columns:
        fig.add_trace(go.Scatter(
            x=pred_df.index, y=pred_df["moving_avg_prediction"],
            name="Moving Avg Prediksi", mode="lines",
            line=dict(color=get_token("chart_ma"), width=1.5, dash="dash"),
            hovertemplate="MA Prediksi: Rp %{y:,.0f}<extra></extra>",
        ))

    flagged = pred_df[pred_df["flag_error"]]
    if not flagged.empty:
        fig.add_trace(go.Scatter(
            x=flagged.index, y=flagged["actual"],
            mode="markers", name="Error Tinggi",
            marker=dict(color=get_token("chart_flag"), size=10,
                        symbol="x", line=dict(width=2)),
            hovertemplate="⚠ Error Tinggi: Rp %{y:,.0f}<extra></extra>",
        ))

    layout = _get_layout(dark_mode, height=480,
                         title=f"Aktual vs Prediksi — {model_name}")
    layout["yaxis"]["title"] = "Harga Emas (IDR/gram)"
    layout["margin"]["t"] = 80
    fig.update_layout(**layout)
    return fig


def plot_residuals(
    pred_df: pd.DataFrame, model_name: str, dark_mode: bool = True
) -> go.Figure:
    """Three-panel: residual bars + rolling MAE + error over time."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Residual (Error = Aktual − Prediksi)",
            "Rolling MAE",
            "Absolute Error over Time",
        ],
        vertical_spacing=0.08,
        row_heights=[0.4, 0.3, 0.3],
    )

    bar_colors = [
        get_token("chart_actual") if e >= 0 else get_token("chart_error")
        for e in pred_df["error"]
    ]
    fig.add_trace(
        go.Bar(
            x=pred_df.index, y=pred_df["error"],
            name="Residual", marker_color=bar_colors,
            hovertemplate="Residual: Rp %{y:,.0f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="white" if dark_mode else "black",
                  opacity=0.4, row=1, col=1)

    rolling_col = "rolling_mae" if "rolling_mae" in pred_df.columns else "rolling_error"
    fig.add_trace(
        go.Scatter(
            x=pred_df.index, y=pred_df[rolling_col],
            name="Rolling MAE", mode="lines",
            line=dict(color=get_token("chart_ma"), width=2),
            hovertemplate="Rolling MAE: Rp %{y:,.0f}<extra></extra>",
        ),
        row=2, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=pred_df.index, y=pred_df["abs_error"],
            name="Abs Error", mode="lines",
            line=dict(color=get_token("chart_flag"), width=1.5),
            fill="tozeroy",
            fillcolor="rgba(251,146,60,0.15)",
            hovertemplate="Abs Error: Rp %{y:,.0f}<extra></extra>",
        ),
        row=3, col=1,
    )

    layout = _get_layout(dark_mode, height=580,
                         title=f"Residual & Rolling MAE — {model_name}")
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout)
    fig.update_yaxes(title_text="Error (IDR)", row=1, col=1)
    fig.update_yaxes(title_text="Rolling MAE", row=2, col=1)
    fig.update_yaxes(title_text="|Error| (IDR)", row=3, col=1)
    return fig


def plot_percentage_error(
    pred_df: pd.DataFrame, model_name: str, dark_mode: bool = True
) -> go.Figure:
    """Percentage error over time with ±5% threshold bands."""
    fig = go.Figure()

    # Shaded bands
    fig.add_hrect(y0=-5, y1=5,
                  fillcolor="rgba(52,211,153,0.08)",
                  line_width=0,
                  annotation_text="±5% acceptable zone",
                  annotation_position="top left")

    fig.add_trace(go.Scatter(
        x=pred_df.index, y=pred_df["percentage_error"],
        mode="lines+markers", name="% Error",
        line=dict(color=get_token("chart_error"), width=1.5),
        marker=dict(size=4, color=get_token("chart_flag")),
        hovertemplate="% Error: %{y:.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0,   line_dash="dash", line_color="white" if dark_mode else "black",
                  opacity=0.5)
    fig.add_hline(y=5,   line_dash="dot",  line_color=get_token("chart_flag"), opacity=0.7)
    fig.add_hline(y=-5,  line_dash="dot",  line_color=get_token("chart_flag"), opacity=0.7)

    layout = _get_layout(dark_mode, height=380,
                         title=f"Percentage Error (%) — {model_name}")
    layout["yaxis"]["title"] = "Error (%)"
    fig.update_layout(**layout)
    return fig


def plot_scatter_actual_vs_pred(
    pred_df: pd.DataFrame, model_name: str, dark_mode: bool = True
) -> go.Figure:
    """Scatter plot: actual vs predicted with perfect-fit diagonal."""
    fig = go.Figure()

    pred_color = get_token("chart_pred_svr") if "SVR" in model_name else get_token("chart_pred_rf")

    fig.add_trace(go.Scatter(
        x=pred_df["actual"], y=pred_df["prediction"],
        mode="markers", name="Actual vs Pred",
        marker=dict(
            color=pred_df["percentage_error"].abs(),
            colorscale="YlOrRd",
            size=7,
            showscale=True,
            colorbar=dict(title="% Error"),
            line=dict(width=0.5, color="white" if dark_mode else "black"),
            opacity=0.85,
        ),
        hovertemplate=(
            "Aktual: Rp %{x:,.0f}<br>"
            "Prediksi: Rp %{y:,.0f}<extra></extra>"
        ),
    ))

    mn = min(pred_df["actual"].min(), pred_df["prediction"].min())
    mx = max(pred_df["actual"].max(), pred_df["prediction"].max())
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode="lines", name="Perfect Fit",
        line=dict(color=get_token("gold"), dash="dash", width=1.5),
    ))

    layout = _get_layout(dark_mode, height=420,
                         title=f"Scatter Aktual vs Prediksi — {model_name}")
    layout["xaxis"]["title"] = "Aktual (IDR/gram)"
    layout["yaxis"]["title"] = "Prediksi (IDR/gram)"
    fig.update_layout(**layout)
    return fig


def plot_error_distribution(
    pred_df: pd.DataFrame, model_name: str, dark_mode: bool = True
) -> go.Figure:
    """Histogram + KDE of residuals to check normality."""
    errors = pred_df["error"].dropna()
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Distribusi Residual", "Q-Q Plot (Normal)"],
    )

    fig.add_trace(
        go.Histogram(
            x=errors, name="Residual",
            marker_color=get_token("chart_actual"), opacity=0.75,
            hovertemplate="Error: %{x:,.0f} — Count: %{y}<extra></extra>",
        ),
        row=1, col=1,
    )

    # Q-Q approx with quantiles
    from scipy import stats as sp
    (osm, osr), (slope, intercept, r) = sp.probplot(errors, dist="norm")
    fig.add_trace(
        go.Scatter(
            x=list(osm), y=list(osr),
            mode="markers", name="Q-Q",
            marker=dict(color=get_token("gold"), size=5),
        ),
        row=1, col=2,
    )
    qqx = [min(osm), max(osm)]
    qqy = [slope * v + intercept for v in qqx]
    fig.add_trace(
        go.Scatter(x=qqx, y=qqy, mode="lines", name="Normal Line",
                   line=dict(color=get_token("chart_error"), dash="dash")),
        row=1, col=2,
    )

    layout = _get_layout(dark_mode, height=380,
                         title=f"Distribusi Error — {model_name}")
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout, showlegend=False)
    return fig


def plot_model_comparison(
    svr_metrics: dict, rf_metrics: dict,
    naive_metrics: dict = None,
    dark_mode: bool = True,
) -> go.Figure:
    """Grouped bar chart: SVR vs RF (± naive) across MAE / RMSE / MAPE."""
    metrics  = ["MAE", "RMSE", "MAPE (%)"]
    traces   = [
        go.Bar(name="SVR", x=metrics,
               y=[svr_metrics[m] for m in metrics],
               marker_color=get_token("chart_pred_svr"),
               text=[f"{svr_metrics[m]:,.0f}" for m in metrics],
               textposition="outside"),
        go.Bar(name="Random Forest", x=metrics,
               y=[rf_metrics[m] for m in metrics],
               marker_color=get_token("chart_pred_rf"),
               text=[f"{rf_metrics[m]:,.0f}" for m in metrics],
               textposition="outside"),
    ]
    if naive_metrics:
        traces.append(go.Bar(
            name="Naive Baseline", x=metrics,
            y=[naive_metrics.get(m, 0) for m in metrics],
            marker_color=get_token("text_dim"),
            text=[f"{naive_metrics.get(m,0):,.0f}" for m in metrics],
            textposition="outside",
        ))

    fig = go.Figure(data=traces)
    layout = _get_layout(dark_mode, height=400,
                         title="Perbandingan Metrik Evaluasi")
    layout["yaxis"]["title"] = "Nilai"
    fig.update_layout(**layout, barmode="group")
    return fig


def plot_walk_forward_cv(
    wf_scores: dict, model_name: str, dark_mode: bool = True
) -> go.Figure:
    """Line chart showing per-fold RMSE from walk-forward cross-validation."""
    folds = list(range(1, len(wf_scores["fold_rmse"]) + 1))
    fig   = go.Figure()

    fig.add_trace(go.Scatter(
        x=folds, y=wf_scores["fold_rmse"],
        mode="lines+markers", name=f"{model_name} RMSE/Fold",
        line=dict(color=get_token("gold"), width=2),
        marker=dict(size=9, color=get_token("gold"),
                    line=dict(width=1.5, color="white")),
        hovertemplate="Fold %{x}: RMSE = %{y:,.0f}<extra></extra>",
    ))
    mean_rmse = wf_scores["mean_rmse"]
    fig.add_hline(
        y=mean_rmse, line_dash="dash",
        line_color=get_token("chart_flag"), opacity=0.8,
        annotation_text=f"Mean RMSE = {mean_rmse:,.0f}",
        annotation_position="top right",
    )

    layout = _get_layout(dark_mode, height=360,
                         title=f"Walk-Forward CV — {model_name}")
    layout["xaxis"]["title"] = "Fold"
    layout["yaxis"]["title"] = "RMSE (IDR)"
    fig.update_layout(**layout)
    return fig


def plot_feature_importance(
    imp_df: pd.DataFrame, dark_mode: bool = True
) -> go.Figure:
    """Horizontal bar chart of Random Forest feature importances."""
    fig = go.Figure(go.Bar(
        x=imp_df["importance"],
        y=imp_df["feature"],
        orientation="h",
        marker=dict(
            color=imp_df["importance"],
            colorscale="YlOrRd",
            showscale=False,
        ),
        hovertemplate="<b>%{y}</b>: %{x:.4f}<extra></extra>",
    ))
    layout = _get_layout(dark_mode, height=max(300, 40 * len(imp_df)),
                         title="Feature Importance — Random Forest")
    layout.pop("xaxis", None); layout.pop("yaxis", None)
    fig.update_layout(**layout)
    fig.update_xaxes(title_text="Importance")
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_recursive_forecast(
    forecast: np.ndarray,
    dates: pd.DatetimeIndex,
    history_df: pd.DataFrame,
    model_name: str,
    dark_mode: bool = True,
) -> go.Figure:
    """Historical actuals + recursive multi-step forecast ribbon."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=history_df.index, y=history_df["actual"],
        name="Aktual (Historis)", mode="lines",
        line=dict(color=get_token("chart_actual"), width=2.5),
        hovertemplate="Aktual: Rp %{y:,.0f}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=dates, y=forecast,
        name=f"Recursive Forecast ({model_name})",
        mode="lines+markers",
        line=dict(color=get_token("accent"), width=2.5, dash="dot"),
        marker=dict(size=8, color=get_token("accent"),
                    line=dict(width=1.5, color="white")),
        hovertemplate="Forecast: Rp %{y:,.0f}<extra></extra>",
    ))

    # Confidence band ±5% (visual only)
    fig.add_trace(go.Scatter(
        x=list(dates) + list(dates[::-1]),
        y=list(forecast * 1.05) + list(forecast[::-1] * 0.95),
        fill="toself",
        fillcolor="rgba(167,139,250,0.12)",
        line=dict(width=0),
        showlegend=True,
        name="±5% Confidence Band",
        hoverinfo="skip",
    ))

    fig.add_vrect(
        x0=str(dates[0]), x1=str(dates[-1]),
        fillcolor="rgba(167,139,250,0.04)",
        line_width=0,
        annotation_text="Zona Prediksi",
        annotation_position="top left",
    )

    layout = _get_layout(dark_mode, height=480,
                         title=f"Recursive Multi-Step Forecast — {model_name}")
    layout["yaxis"]["title"] = "Harga Emas (IDR/gram)"
    fig.update_layout(**layout)
    return fig


def plot_overfitting(
    report: dict, model_name: str, dark_mode: bool = True
) -> go.Figure:
    """Bar chart: train vs test metrics for overfitting diagnosis."""
    metrics    = ["MAE", "RMSE", "MAPE"]
    train_vals = [report["train"][m] for m in metrics]
    test_vals  = [report["test"][m]  for m in metrics]

    fig = go.Figure([
        go.Bar(name="Train", x=metrics, y=train_vals,
               marker_color=get_token("text_dim"),
               text=[f"{v:,.0f}" for v in train_vals],
               textposition="outside"),
        go.Bar(name="Test",  x=metrics, y=test_vals,
               marker_color=get_token("chart_error"),
               text=[f"{v:,.0f}" for v in test_vals],
               textposition="outside"),
    ])
    layout = _get_layout(dark_mode, height=380,
                         title=(f"Train vs Test — {model_name} "
                                f"(ratio={report['ratio']:.2f})"))
    layout["yaxis"]["title"] = "Nilai"
    fig.update_layout(**layout, barmode="group")
    return fig
