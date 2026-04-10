# theme.py
# Token warna dan CSS builder untuk dark/light mode — Premium Edition

TOKENS = {
    "dark": {
        "bg":         "#080E1A",
        "surface":    "#0F1929",
        "surface2":   "#162035",
        "surface3":   "#1E2D47",
        "border":     "rgba(245,158,11,0.12)",
        "border2":    "rgba(255,255,255,0.06)",
        "text":       "#F1F5F9",
        "text_dim":   "#94A3B8",
        "text_muted": "#475569",
        "gold":       "#F59E0B",
        "gold2":      "#FBBF24",
        "gold_dim":   "#B45309",
        "gold_glow":  "rgba(245,158,11,0.20)",
        "gold_glow2": "rgba(245,158,11,0.08)",
        "accent":     "#6366F1",
        "accent2":    "#818CF8",
        "success":    "#10B981",
        "success_bg": "rgba(16,185,129,0.10)",
        "danger":     "#EF4444",
        "danger_bg":  "rgba(239,68,68,0.10)",
        "warn":       "#F59E0B",
        "warn_bg":    "rgba(245,158,11,0.10)",
        "info":       "#818CF8",
        "info_bg":    "rgba(99,102,241,0.12)",
        "radius":     "14px",
        "radius_sm":  "8px",
        "shadow":     "0 8px 32px rgba(0,0,0,0.55)",
        "shadow_sm":  "0 2px 12px rgba(0,0,0,0.35)",
        "shadow_gold":"0 4px 24px rgba(245,158,11,0.18)",
        # Chart Colors
        "chart_actual"    : "#60A5FA",
        "chart_pred_svr"  : "#FBBF24",
        "chart_pred_rf"   : "#34D399",
        "chart_error"     : "#F87171",
        "chart_ma"        : "#A78BFA",
        "chart_forecast"  : "#FB923C",
        "chart_flag"      : "#F43F5E",
        "chart_train_bg"  : "rgba(99,102,241,0.05)",
    },
    "light": {
        "bg":         "#F0F4FF",
        "surface":    "#FFFFFF",
        "surface2":   "#F8FAFF",
        "surface3":   "#EEF2FF",
        "border":     "rgba(99,102,241,0.15)",
        "border2":    "rgba(0,0,0,0.06)",
        "text":       "#0F172A",
        "text_dim":   "#475569",
        "text_muted": "#94A3B8",
        "gold":       "#D97706",
        "gold2":      "#F59E0B",
        "gold_dim":   "#92400E",
        "gold_glow":  "rgba(217,119,6,0.15)",
        "gold_glow2": "rgba(217,119,6,0.06)",
        "accent":     "#4F46E5",
        "accent2":    "#6366F1",
        "success":    "#059669",
        "success_bg": "rgba(5,150,105,0.08)",
        "danger":     "#DC2626",
        "danger_bg":  "rgba(220,38,38,0.08)",
        "warn":       "#D97706",
        "warn_bg":    "rgba(217,119,6,0.10)",
        "info":       "#4F46E5",
        "info_bg":    "rgba(79,70,229,0.08)",
        "radius":     "14px",
        "radius_sm":  "8px",
        "shadow":     "0 8px 32px rgba(79,70,229,0.10)",
        "shadow_sm":  "0 2px 12px rgba(0,0,0,0.06)",
        "shadow_gold":"0 4px 24px rgba(217,119,6,0.14)",
        # Chart Colors
        "chart_actual"    : "#2563EB",
        "chart_pred_svr"  : "#D97706",
        "chart_pred_rf"   : "#059669",
        "chart_error"     : "#DC2626",
        "chart_ma"        : "#7C3AED",
        "chart_forecast"  : "#EA580C",
        "chart_flag"      : "#E11D48",
        "chart_train_bg"  : "rgba(79,70,229,0.05)",
    },
}


def get_tokens(dark_mode: bool) -> dict:
    return TOKENS["dark"] if dark_mode else TOKENS["light"]


def get_token(key: str, dark_mode: bool = None) -> str:
    """Return a single token value.

    If dark_mode is not provided, it will be read from
    ``st.session_state["dark_mode"]`` (defaults to True if not set).
    """
    if dark_mode is None:
        try:
            import streamlit as st
            dark_mode = st.session_state.get("dark_mode", True)
        except Exception:
            dark_mode = True
    return TOKENS["dark" if dark_mode else "light"].get(key, "")


def build_css(t: dict) -> str:
    return f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ══════════════════════════════════════════════
   ROOT VARIABLES
══════════════════════════════════════════════ */
:root {{
  --bg:          {t['bg']};
  --surface:     {t['surface']};
  --surface2:    {t['surface2']};
  --surface3:    {t['surface3']};
  --border:      {t['border']};
  --border2:     {t['border2']};
  --text:        {t['text']};
  --text-dim:    {t['text_dim']};
  --text-muted:  {t['text_muted']};
  --gold:        {t['gold']};
  --gold2:       {t['gold2']};
  --gold-dim:    {t['gold_dim']};
  --gold-glow:   {t['gold_glow']};
  --gold-glow2:  {t['gold_glow2']};
  --accent:      {t['accent']};
  --accent2:     {t['accent2']};
  --success:     {t['success']};
  --success-bg:  {t['success_bg']};
  --danger:      {t['danger']};
  --danger-bg:   {t['danger_bg']};
  --warn:        {t['warn']};
  --warn-bg:     {t['warn_bg']};
  --info:        {t['info']};
  --info-bg:     {t['info_bg']};
  --radius:      {t['radius']};
  --radius-sm:   {t['radius_sm']};
  --shadow:      {t['shadow']};
  --shadow-sm:   {t['shadow_sm']};
  --shadow-gold: {t['shadow_gold']};
}}

/* ══════════════════════════════════════════════
   ANIMATIONS
══════════════════════════════════════════════ */
@keyframes fadeInUp {{
  from {{ opacity:0; transform: translateY(16px); }}
  to   {{ opacity:1; transform: translateY(0); }}
}}
@keyframes shimmer {{
  0%   {{ background-position: -200% center; }}
  100% {{ background-position: 200% center; }}
}}
@keyframes pulse-gold {{
  0%, 100% {{ box-shadow: 0 0 0 0 var(--gold-glow); }}
  50%       {{ box-shadow: 0 0 0 6px rgba(245,158,11,0); }}
}}
@keyframes spin {{
  to {{ transform: rotate(360deg); }}
}}

/* ══════════════════════════════════════════════
   BASE APP
══════════════════════════════════════════════ */
html, body, .stApp, .main {{
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Inter', system-ui, sans-serif !important;
}}
.block-container {{
  padding: 1.8rem 2.5rem 3rem !important;
  max-width: 1440px;
  animation: fadeInUp 0.45s ease both;
}}

/* ══════════════════════════════════════════════
   SIDEBAR — Premium Glass
══════════════════════════════════════════════ */
section[data-testid="stSidebar"] {{
  background: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
  backdrop-filter: blur(20px);
}}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {{
  color: var(--text) !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
  padding-top: 0 !important;
}}

/* ══════════════════════════════════════════════
   TYPOGRAPHY
══════════════════════════════════════════════ */
h1, h2, h3, h4, h5 {{
  color: var(--text) !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: -0.025em;
  line-height: 1.25;
}}

/* ══════════════════════════════════════════════
   METRIC CARDS
══════════════════════════════════════════════ */
[data-testid="metric-container"] {{
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  padding: 18px 22px !important;
  box-shadow: var(--shadow-sm) !important;
  transition: transform 0.22s cubic-bezier(.34,1.56,.64,1),
              box-shadow 0.22s ease;
  position: relative;
  overflow: hidden;
}}
[data-testid="metric-container"]::after {{
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--gold), var(--accent));
  opacity: 0;
  transition: opacity 0.2s;
}}
[data-testid="metric-container"]:hover {{
  transform: translateY(-3px);
  box-shadow: var(--shadow-gold) !important;
}}
[data-testid="metric-container"]:hover::after {{ opacity: 1; }}
[data-testid="stMetricLabel"] {{
  color: var(--text-dim) !important;
  font-size: 11px !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: 600;
}}
[data-testid="stMetricValue"] {{
  color: var(--gold) !important;
  font-size: 24px !important;
  font-weight: 800 !important;
  font-family: 'Inter', sans-serif !important;
}}
[data-testid="stMetricDelta"] {{ font-size: 12px !important; }}

/* ══════════════════════════════════════════════
   BUTTONS
══════════════════════════════════════════════ */
button[kind="primary"] {{
  background: linear-gradient(135deg, {t['gold']} 0%, {t['gold_dim']} 100%) !important;
  color: #080E1A !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 700 !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: 0.01em;
  transition: filter 0.2s ease, transform 0.15s ease,
              box-shadow 0.2s ease;
  box-shadow: 0 4px 16px rgba(245,158,11,0.25) !important;
}}
button[kind="primary"]:hover {{
  filter: brightness(1.10);
  transform: translateY(-2px);
  box-shadow: 0 8px 24px rgba(245,158,11,0.40) !important;
}}
button[kind="primary"]:active {{ transform: translateY(0); }}
button[kind="secondary"] {{
  background: var(--surface2) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 600 !important;
  font-family: 'Inter', sans-serif !important;
  transition: all 0.18s ease;
}}
button[kind="secondary"]:hover {{
  background: var(--surface3) !important;
  border-color: var(--gold) !important;
  color: var(--gold) !important;
}}

/* ══════════════════════════════════════════════
   INPUTS & SELECTS
══════════════════════════════════════════════ */
.stTextInput input, .stNumberInput input {{
  background: var(--surface2) !important;
  color: var(--text) !important;
  border: 1px solid var(--border2) !important;
  border-radius: var(--radius-sm) !important;
  font-family: 'Inter', sans-serif !important;
  transition: border-color 0.2s;
}}
.stTextInput input:focus, .stNumberInput input:focus {{
  border-color: var(--gold) !important;
  box-shadow: 0 0 0 3px var(--gold-glow2) !important;
}}
.stSelectbox > div > div,
.stMultiSelect > div > div {{
  background: var(--surface2) !important;
  border: 1px solid var(--border2) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text) !important;
  transition: border-color 0.2s;
}}
.stSelectbox > div > div:hover,
.stMultiSelect > div > div:hover {{
  border-color: var(--gold) !important;
}}

/* ══════════════════════════════════════════════
   SLIDERS
══════════════════════════════════════════════ */
[data-testid="stSlider"] > div > div > div {{
  background: linear-gradient(90deg, var(--gold), var(--accent)) !important;
}}
[data-testid="stSlider"] [role="slider"] {{
  background: var(--gold) !important;
  border: 2px solid var(--bg) !important;
  box-shadow: 0 0 0 3px var(--gold-glow) !important;
}}

/* ══════════════════════════════════════════════
   DATAFRAMES
══════════════════════════════════════════════ */
[data-testid="stDataFrame"] {{
  border: 1px solid var(--border2) !important;
  border-radius: var(--radius) !important;
  overflow: hidden;
  box-shadow: var(--shadow-sm);
}}
[data-testid="stDataFrame"] table th {{
  background: var(--surface2) !important;
  color: var(--gold) !important;
  font-size: 11px !important;
  font-weight: 700 !important;
  text-transform: uppercase;
  letter-spacing: 0.07em;
}}
[data-testid="stDataFrame"] table td {{
  font-size: 13px !important;
  border-bottom: 1px solid var(--border2) !important;
}}
[data-testid="stDataFrame"] table tr:hover td {{
  background: var(--gold-glow2) !important;
}}

/* ══════════════════════════════════════════════
   TABS
══════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {{
  background: var(--surface2) !important;
  border-radius: 12px;
  padding: 5px 6px;
  gap: 3px;
  border: 1px solid var(--border2);
}}
.stTabs [data-baseweb="tab"] {{
  background: transparent !important;
  border-radius: 9px !important;
  color: var(--text-dim) !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  padding: 7px 16px !important;
  transition: all 0.2s ease;
  font-family: 'Inter', sans-serif !important;
}}
.stTabs [data-baseweb="tab"]:hover {{
  color: var(--gold) !important;
  background: var(--gold-glow2) !important;
}}
.stTabs [aria-selected="true"] {{
  background: linear-gradient(135deg, var(--gold), var(--gold-dim)) !important;
  color: #080E1A !important;
  box-shadow: 0 2px 10px rgba(245,158,11,0.30) !important;
  font-weight: 700 !important;
}}

/* ══════════════════════════════════════════════
   EXPANDERS
══════════════════════════════════════════════ */
[data-testid="stExpander"] {{
  background: var(--surface) !important;
  border: 1px solid var(--border2) !important;
  border-radius: var(--radius) !important;
  overflow: hidden;
  box-shadow: var(--shadow-sm);
  transition: border-color 0.2s;
}}
[data-testid="stExpander"]:hover {{
  border-color: var(--border) !important;
}}
[data-testid="stExpander"] summary {{
  color: var(--text) !important;
  font-weight: 600;
  font-size: 14px;
  font-family: 'Inter', sans-serif !important;
}}

/* ══════════════════════════════════════════════
   PROGRESS BAR
══════════════════════════════════════════════ */
[data-testid="stProgress"] > div > div {{
  background: linear-gradient(
    90deg, var(--gold), var(--gold2), var(--accent)
  ) !important;
  background-size: 200% 100% !important;
  animation: shimmer 2s linear infinite;
}}

/* ══════════════════════════════════════════════
   CODE BLOCKS
══════════════════════════════════════════════ */
code, pre {{
  background: var(--surface2) !important;
  color: #86EFAC !important;
  border-radius: var(--radius-sm) !important;
  font-size: 12px !important;
  border: 1px solid var(--border2) !important;
  font-family: 'JetBrains Mono', monospace !important;
}}

/* ══════════════════════════════════════════════
   DIVIDER
══════════════════════════════════════════════ */
hr {{
  border: none !important;
  border-top: 1px solid var(--border2) !important;
  margin: 28px 0 !important;
}}

/* ══════════════════════════════════════════════
   CHECKBOX & TOGGLE
══════════════════════════════════════════════ */
.stCheckbox label, .stToggle label {{
  color: var(--text) !important;
  font-size: 14px !important;
  font-family: 'Inter', sans-serif !important;
}}

/* ══════════════════════════════════════════════
   CAPTION / SMALL
══════════════════════════════════════════════ */
.stCaption, small {{
  color: var(--text-muted) !important;
  font-family: 'Inter', sans-serif !important;
}}

/* ══════════════════════════════════════════════
   SCROLLBAR
══════════════════════════════════════════════ */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: var(--bg); }}
::-webkit-scrollbar-thumb {{
  background: var(--surface3);
  border-radius: 3px;
}}
::-webkit-scrollbar-thumb:hover {{ background: var(--gold-dim); }}

/* ══════════════════════════════════════════════
   FILE UPLOADER
══════════════════════════════════════════════ */
[data-testid="stFileUploader"] {{
  background: var(--surface2) !important;
  border: 2px dashed var(--border) !important;
  border-radius: var(--radius) !important;
  transition: border-color 0.2s, background 0.2s;
}}
[data-testid="stFileUploader"]:hover {{
  border-color: var(--gold) !important;
  background: var(--gold-glow2) !important;
}}

/* ══════════════════════════════════════════════
   RADIO (nav)
══════════════════════════════════════════════ */
.stRadio label {{
  color: var(--text-dim) !important;
  font-size: 13px !important;
  font-family: 'Inter', sans-serif !important;
  transition: color 0.15s;
}}
.stRadio [data-checked="true"] label,
.stRadio label:has(input:checked) {{
  color: var(--gold) !important;
  font-weight: 600 !important;
}}

/* ══════════════════════════════════════════════
   TOAST/SPINNER
══════════════════════════════════════════════ */
[data-testid="stStatusWidget"] {{ color: var(--gold) !important; }}

/* ══════════════════════════════════════════════
   CUSTOM COMPONENTS
══════════════════════════════════════════════ */

/* ── Hero Banner ── */
.page-banner {{
  background: linear-gradient(135deg,
    var(--surface) 0%,
    var(--surface2) 50%,
    var(--bg) 100%);
  border: 1px solid var(--border);
  border-left: 4px solid var(--gold);
  border-radius: var(--radius);
  padding: 28px 32px;
  margin-bottom: 28px;
  box-shadow: var(--shadow-sm);
  position: relative;
  overflow: hidden;
  animation: fadeInUp 0.4s ease both;
}}
.page-banner::before {{
  content: '';
  position: absolute;
  top: -40%; right: -5%;
  width: 200px; height: 200px;
  background: radial-gradient(circle, var(--gold-glow) 0%, transparent 70%);
  pointer-events: none;
}}
.page-banner h1 {{
  color: var(--text) !important;
  font-size: 26px !important;
  font-weight: 800 !important;
  margin: 0 0 6px !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: -0.03em;
}}
.page-banner .banner-icon {{
  color: var(--gold);
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 8px;
  display: block;
  opacity: 0.7;
}}
.page-banner p {{
  color: var(--text-dim);
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
}}

/* ── Section Divider ── */
.section-divider {{
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 32px 0 18px;
}}
.section-divider-line {{
  flex: 1;
  height: 1px;
  background: linear-gradient(90deg, var(--border), transparent);
}}
.section-divider-line:last-child {{
  background: linear-gradient(270deg, var(--border), transparent);
}}
.section-divider-label {{
  color: var(--text-dim);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.10em;
  white-space: nowrap;
  padding: 4px 12px;
  background: var(--surface2);
  border-radius: 999px;
  border: 1px solid var(--border2);
}}

/* ── KPI Strip ── */
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 14px;
  margin-bottom: 24px;
}}
.kpi-card {{
  background: var(--surface);
  border: 1px solid var(--border2);
  border-radius: var(--radius);
  padding: 18px 20px;
  transition: transform 0.22s cubic-bezier(.34,1.56,.64,1),
              box-shadow 0.22s ease,
              border-color 0.2s;
  position: relative;
  overflow: hidden;
  animation: fadeInUp 0.4s ease both;
}}
.kpi-card::before {{
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(135deg, var(--gold-glow2) 0%, transparent 60%);
  opacity: 0;
  transition: opacity 0.2s;
}}
.kpi-card:hover {{
  transform: translateY(-4px);
  box-shadow: var(--shadow-gold);
  border-color: var(--border);
}}
.kpi-card:hover::before {{ opacity: 1; }}
.kpi-label {{
  color: var(--text-muted);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.10em;
  margin-bottom: 8px;
}}
.kpi-value {{
  color: var(--gold);
  font-size: 22px;
  font-weight: 800;
  font-family: 'Inter', sans-serif;
  line-height: 1.15;
  letter-spacing: -0.02em;
}}
.kpi-sub {{
  color: var(--text-muted);
  font-size: 11px;
  margin-top: 5px;
}}

/* ── Alert Boxes ── */
.custom-alert {{
  display: flex;
  align-items: flex-start;
  gap: 11px;
  border-radius: 10px;
  padding: 13px 17px;
  margin: 10px 0;
  font-size: 13.5px;
  line-height: 1.55;
  border-left: 3px solid;
  animation: fadeInUp 0.3s ease both;
}}
.custom-alert.info    {{ background: var(--info-bg);    border-color: var(--info);    color: var(--text); }}
.custom-alert.success {{ background: var(--success-bg); border-color: var(--success); color: var(--text); }}
.custom-alert.warning {{ background: var(--warn-bg);    border-color: var(--warn);    color: var(--text); }}
.custom-alert.error   {{ background: var(--danger-bg);  border-color: var(--danger);  color: var(--text); }}
.alert-icon           {{ flex-shrink: 0; font-size: 15px; margin-top: 1px; opacity: 0.85; }}

/* ── Best Model Badge ── */
.best-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: linear-gradient(135deg, var(--gold) 0%, var(--gold-dim) 100%);
  color: #080E1A;
  font-weight: 800;
  font-size: 12px;
  padding: 5px 16px;
  border-radius: 999px;
  box-shadow: var(--shadow-gold);
  white-space: nowrap;
  font-family: 'Inter', sans-serif;
  animation: pulse-gold 2.5s ease-in-out infinite;
}}

/* ── Status Dot ── */
.status-row {{
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 0;
}}
.status-item {{
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 13px;
  color: var(--text-dim);
  font-family: 'Inter', sans-serif;
}}
.status-dot {{
  width: 8px; height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
  transition: background 0.3s;
}}
.status-dot.active   {{
  background: var(--success);
  box-shadow: 0 0 0 3px rgba(16,185,129,0.20);
  animation: pulse-gold 2s ease-in-out infinite;
}}
.status-dot.inactive {{ background: var(--surface3); }}

/* ── Sidebar Brand ── */
.sidebar-brand {{
  padding: 22px 18px 18px;
  border-bottom: 1px solid var(--border2);
  margin-bottom: 4px;
  position: relative;
  overflow: hidden;
}}
.sidebar-brand::before {{
  content: '';
  position: absolute;
  right: 16px; top: 18px;
  font-size: 28px;
  opacity: 0.12;
}}
.sidebar-brand .brand-name {{
  color: var(--gold) !important;
  font-size: 20px !important;
  font-weight: 900 !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: -0.03em;
  margin: 0 0 3px !important;
  line-height: 1;
}}
.sidebar-brand .brand-sub {{
  color: var(--text-muted);
  font-size: 11px;
  font-family: 'Inter', sans-serif;
  letter-spacing: 0.02em;
}}

/* ── Nav Section Label ── */
.nav-section-label {{
  color: var(--text-muted);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  padding: 14px 0 6px;
  font-family: 'Inter', sans-serif;
}}

/* ── Info Card ── */
.info-card {{
  background: var(--surface);
  border: 1px solid var(--border2);
  border-radius: var(--radius);
  padding: 16px 20px;
  margin: 12px 0;
  transition: border-color 0.2s;
}}
.info-card:hover {{ border-color: var(--border); }}
.info-card h4 {{
  color: var(--text) !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  margin: 0 0 10px !important;
  font-family: 'Inter', sans-serif !important;
  letter-spacing: -0.01em;
}}
.info-card ul {{
  margin: 0; padding-left: 16px;
  color: var(--text-dim);
  font-size: 13px;
  line-height: 1.75;
  font-family: 'Inter', sans-serif;
}}
.info-card li::marker {{ color: var(--gold); }}

/* ── Prediction Table ── */
.pred-table-wrap {{
  border: 1px solid var(--border2);
  border-radius: var(--radius);
  overflow: hidden;
  margin: 12px 0;
  box-shadow: var(--shadow-sm);
}}

/* ── Spacers ── */
.spacer-sm {{ height: 12px; }}
.spacer-md {{ height: 24px; }}
.spacer-lg {{ height: 42px; }}

/* ── Stats Pill ── */
.stat-pill {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 999px;
  background: var(--surface2);
  border: 1px solid var(--border2);
  font-size: 12px;
  color: var(--text-dim);
  font-family: 'Inter', sans-serif;
}}

/* ── Glow Separator ── */
.glow-sep {{
  height: 1px;
  background: linear-gradient(90deg,
    transparent 0%,
    var(--gold-glow) 30%,
    var(--gold-glow) 70%,
    transparent 100%);
  margin: 24px 0;
}}
"""


def get_css(dark_mode: bool) -> str:
    return build_css(get_tokens(dark_mode))
