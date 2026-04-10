"""
ui_components.py
----------------
Komponen UI reusable untuk Gold Price Predictor — Premium Edition.
Semua warna dirujuk via CSS variable dari theme.py.
"""

import streamlit as st
from theme import build_css, get_tokens


# ── Inject CSS ──────────────────────────────────────────────────────────────────
def inject_css(dark_mode: bool = True):
    t   = get_tokens(dark_mode)
    css = build_css(t)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ── Page Banner ─────────────────────────────────────────────────────────────────
def page_banner(title: str, subtitle: str = "", icon_char: str = ""):
    icon_html = (
        f'<span class="banner-icon">— {icon_char} —</span>' if icon_char else ""
    )
    st.markdown(
        f'<div class="page-banner">'
        f'{icon_html}'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Section Divider ─────────────────────────────────────────────────────────────
def section_header(title: str, margin_top: str = "28px"):
    st.markdown(
        f'<div class="section-divider" style="margin-top:{margin_top}">'
        f'<div class="section-divider-line"></div>'
        f'<div class="section-divider-label">{title}</div>'
        f'<div class="section-divider-line"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Glow Separator ──────────────────────────────────────────────────────────────
def glow_sep():
    st.markdown('<div class="glow-sep"></div>', unsafe_allow_html=True)


# ── Spacer ──────────────────────────────────────────────────────────────────────
def spacer(size: str = "md"):
    """size: 'sm' | 'md' | 'lg'"""
    st.markdown(f'<div class="spacer-{size}"></div>', unsafe_allow_html=True)


# ── Alert ───────────────────────────────────────────────────────────────────────
_ALERT_ICONS = {
    "info":    "ℹ",
    "success": "✓",
    "warning": "⚠",
    "error":   "✕",
}

def alert(msg: str, kind: str = "info"):
    icon = _ALERT_ICONS.get(kind, "ℹ")
    st.markdown(
        f'<div class="custom-alert {kind}">'
        f'<span class="alert-icon">{icon}</span>'
        f'<span>{msg}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── KPI Strip ───────────────────────────────────────────────────────────────────
def kpi_row(items: list):
    """items: list of dict — keys: label, value, sub (optional)"""
    cards = ""
    for item in items:
        sub = (
            f'<div class="kpi-sub">{item["sub"]}</div>'
            if item.get("sub") else ""
        )
        cards += (
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{item["label"]}</div>'
            f'<div class="kpi-value">{item["value"]}</div>'
            f'{sub}'
            f'</div>'
        )
    st.markdown(
        f'<div class="kpi-strip">{cards}</div>',
        unsafe_allow_html=True,
    )


# ── Metric with Tooltip ─────────────────────────────────────────────────────────
def tooltip_metric(label: str, value, delta=None, help_text: str = ""):
    st.metric(label=label, value=value, delta=delta, help=help_text or None)


# ── Model Badge ─────────────────────────────────────────────────────────────────
def model_badge(name: str):
    st.markdown(
        f'<span class="best-badge">&nbsp;Best: {name}</span>',
        unsafe_allow_html=True,
    )


# ── Info Card ───────────────────────────────────────────────────────────────────
def info_card(title: str, items: list):
    """items: list of str"""
    items_html = "".join(f"<li>{i}</li>" for i in items)
    st.markdown(
        f'<div class="info-card">'
        f'<h4>{title}</h4>'
        f'<ul>{items_html}</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Stat Pills Row ───────────────────────────────────────────────────────────────
def stat_pills(items: list):
    """items: list of str — small inline stat chips"""
    pills = "".join(
        f'<span class="stat-pill">{i}</span>' for i in items
    )
    st.markdown(
        f'<div style="display:flex;gap:8px;flex-wrap:wrap;margin:8px 0">'
        f'{pills}</div>',
        unsafe_allow_html=True,
    )


# ── Log Panel ───────────────────────────────────────────────────────────────────
def log_panel(logs: str, label: str = "Log Proses"):
    with st.expander(label, expanded=False):
        st.code(logs or "(kosong)", language="text")


# ── Status Row (Sidebar) ────────────────────────────────────────────────────────
def status_row(items: list):
    """items: list of dict — keys: label, active (bool)"""
    rows = ""
    for item in items:
        state = "active" if item["active"] else "inactive"
        label_style = "color:var(--success);font-weight:600" if item["active"] else ""
        rows += (
            f'<div class="status-item">'
            f'<div class="status-dot {state}"></div>'
            f'<span style="{label_style}">{item["label"]}</span>'
            f'</div>'
        )
    st.markdown(
        f'<div class="status-row">{rows}</div>',
        unsafe_allow_html=True,
    )


# ── Sidebar Nav ─────────────────────────────────────────────────────────────────
PAGES = [
    "Upload Dataset",
    "Preprocessing",
    "EDA / Visualisasi",
    "Modeling",
    "Prediction Result",
    "Evaluation",
    "Download Report",
]

PAGE_ICONS = {
    "Upload Dataset":    "",
    "Preprocessing":     "",
    "EDA / Visualisasi": "",
    "Modeling":          "",
    "Prediction Result": "",
    "Evaluation":        "",
    "Download Report":   "",
}

def sidebar_nav() -> tuple:
    """Render sidebar dan return (selected_page, dark_mode_bool)."""
    with st.sidebar:
        # ── Brand / Logo ─────────────────────────────────────────────────────
        st.markdown(
            f'''
            <div class="sidebar-brand">
                <div class="brand-name">GOLD PREDICTOR <span style="color:{get_tokens(st.session_state.get("dark_mode", True))["gold"]}">v2.0</span></div>
                <div class="brand-sub">Advanced SVR & Random Forest Pipeline</div>
            </div>
            ''',
            unsafe_allow_html=True,
        )

        spacer("sm")

        # ── Dark mode toggle ──────────────────────────────────────────────────
        dark_mode = st.toggle(
            "Dark Mode",
            value=st.session_state.get("dark_mode", True),
        )
        st.session_state["dark_mode"] = dark_mode

        glow_sep()

        # ── Nav label ────────────────────────────────────────────────────────
        st.markdown(
            '<div class="nav-section-label">NAVIGASI UTAMA</div>',
            unsafe_allow_html=True,
        )

        page = st.radio(
            "nav",
            PAGES,
            format_func=lambda x: f"{PAGE_ICONS.get(x, '')}  {x}",
            label_visibility="collapsed",
        )

        glow_sep()

        # ── Pipeline status ───────────────────────────────────────────────────
        trained = st.session_state.get("training_done", False)
        prepped = st.session_state.get("processed_df") is not None
        loaded  = st.session_state.get("raw_df") is not None

        st.markdown(
            '<div class="nav-section-label">PIPELINE PROGRESS</div>',
            unsafe_allow_html=True,
        )
        
        # Simple progress indicator
        progress_val = 33 if loaded else 0
        progress_val += 33 if prepped else 0
        progress_val += 34 if trained else 0
        st.progress(progress_val / 100)

        status_row([
            {"label": "Data Ingestion", "active": loaded},
            {"label": "Preprocessing",  "active": prepped},
            {"label": "Model Training", "active": trained},
        ])

        if trained:
            best = st.session_state.get("best_model_name", "—")
            spacer("sm")
            st.markdown(f"""
            <div style="background:var(--gold_glow2); border:1px solid var(--gold_dim); 
                        padding:10px; border-radius:var(--radius_sm); text-align:center;">
                <div style="font-size:10px; color:var(--text_muted); text-transform:uppercase;">Model Terbaik</div>
                <div style="font-size:16px; font-weight:700; color:var(--gold);">{best}</div>
            </div>
            """, unsafe_allow_html=True)

        glow_sep()

        # ── Footer ────────────────────────────────────────────────────────────
    return page, dark_mode
