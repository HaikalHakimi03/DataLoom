import streamlit as st
import pandas as pd
import ollama
import plotly.express as px
import re
import hashlib
import sqlite3
import io
import sqlglot
from sqlglot import exp

# ==========================================
# CONFIGURATION  (change the name here)
# ==========================================

APP_NAME = "DataLoom"
APP_TAGLINE = ""
MODEL = "qwen2.5:3b"

st.set_page_config(
    page_title=APP_NAME,
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# name, icon, page title, page description
PAGES = [
    ("Overview", ":material/space_dashboard:",
     "Overview",
     ""),
    ("Data quality", ":material/fact_check:",
     "Data quality",
     ""),
    ("Cleaning", ":material/cleaning_services:",
     "Cleaning",
     ""),
    ("SQL assistant", ":material/database:",
     "SQL assistant",
     ""),
    ("Visualization", ":material/bar_chart:",
     "Visualization",
     ""),
    ("Export", ":material/download:",
     "Export",
     "")
]

# ==========================================
# DESIGN SYSTEM
# ==========================================

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = [
    "#8B5CF6",
    "#2DD4BF",
    "#F59E0B",
    "#EC4899",
    "#60A5FA",
    "#A3E635",
    "#F87171"
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #0B0B10;
    --surface: #13121A;
    --surface-2: #191822;
    --border: #2A2733;
    --text: #ECECF1;
    --muted: #9A98A6;
    --accent: #8B5CF6;
    --accent-strong: #7C3AED;
    --accent-soft: rgba(139, 92, 246, 0.14);
    --ok: #34D399;
    --warn: #FBBF24;
    --bad: #F87171;
}

/* ---------- Base ---------- */
.stApp { background: var(--bg); color: var(--text); }

.stApp, .stApp p, .stApp label, .stApp li, .stApp input,
.stApp textarea, .stApp button, .stApp th, .stApp td {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

.stApp p, .stApp li, .stApp label { color: #D4D3DC; }

#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }

.block-container {
    max-width: none !important;
    width: 100% !important;
    padding: 1.1rem 1.6rem 2.5rem;
}

hr { border-color: var(--border) !important; }
a { color: #A78BFA !important; }

button:focus-visible, input:focus-visible, textarea:focus-visible {
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px;
}

/* ---------- No sidebar ---------- */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }

/* ---------- Top bar ---------- */
.topbar {
    display: flex;
    align-items: center;
    gap: 22px;
    flex-wrap: wrap;
    padding: 4px 0;
}

.brand { display: flex; align-items: center; gap: 12px; }

.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: var(--accent-strong);
    color: #fff;
    font-size: 20px;
    line-height: 1;
}

.brand-name {
    color: #fff;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.1;
}

.brand-sub { color: var(--muted); font-size: 0.76rem; margin-top: 3px; }

/* ---------- Clickable sticky top navigation ---------- */
.st-key-topnav_bar {
    /* Sticky stays in Streamlit's normal layout, preserving button clicks. */
    position: sticky !important;
    position: -webkit-sticky !important;
    top: 0 !important;
    z-index: 1000 !important;
    width: 100% !important;
    align-self: stretch !important;
    background: rgba(11, 11, 16, 0.98) !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: none !important;
    margin: 0 0 18px 0 !important;
    padding: 8px 0 4px !important;
    box-sizing: border-box !important;
    pointer-events: auto !important;
}

.st-key-topnav_bar,
.st-key-topnav_bar * {
    pointer-events: auto !important;
}

.st-key-topnav_bar .stButton,
.st-key-topnav_bar .stButton button {
    position: relative !important;
    z-index: 1001 !important;
    pointer-events: auto !important;
}

[class*="st-key-nav"] .stButton > button {
    justify-content: center;
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    color: var(--muted);
    min-height: 46px;
    font-weight: 500;
    margin-bottom: -1px;
}

[class*="st-key-nav"] .stButton > button:hover {
    background: transparent;
    color: #fff;
    border-bottom-color: #4A4757;
}

[class*="st-key-navon_"] .stButton > button {
    color: #fff;
    border-bottom-color: var(--accent);
}

/* ---------- Dataset panel ---------- */
.side-note {
    color: var(--muted);
    font-size: 0.78rem;
    line-height: 1.5;
    margin-top: 10px;
}

/* ---------- Page header ---------- */
.page-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 26px;
}

.page-title {
    color: #fff;
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.15;
}

.page-desc { color: var(--muted); font-size: 0.93rem; margin-top: 5px; }

.topbar-meta { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

.pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 500;
}

.pill .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--muted);
    display: inline-block;
}

.pill-ok { color: #A7F3D0; border-color: rgba(52, 211, 153, 0.35); }
.pill-ok .dot { background: var(--ok); }
.pill-idle .dot { background: var(--warn); }

/* ---------- Hero ---------- */
.hero { position: relative; padding: 40px 0 30px; }

.hero::before {
    content: "";
    position: absolute;
    inset: -30px -40px auto -40px;
    height: 320px;
    background: radial-gradient(60% 100% at 18% 0%, rgba(139, 92, 246, 0.24), transparent 70%);
    pointer-events: none;
}

.hero > * { position: relative; }

.hero h1 {
    color: #fff !important;
    font-size: clamp(2rem, 4vw, 3.2rem) !important;
    font-weight: 700 !important;
    letter-spacing: -0.035em !important;
    line-height: 1.08 !important;
    max-width: 20ch;
    margin: 0 0 16px !important;
    padding: 0 !important;
}

.hero p {
    color: var(--muted) !important;
    font-size: 1.02rem;
    line-height: 1.6;
    max-width: 58ch;
    margin: 0;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 28px;
    margin: 8px 0 30px;
}

.feature { border-top: 1px solid var(--border); padding-top: 16px; position: relative; }

.feature::before {
    content: "";
    position: absolute;
    top: -1px;
    left: 0;
    width: 36px;
    height: 2px;
    background: var(--accent);
}

.feature h4 { color: #fff; font-size: 0.98rem; font-weight: 600; margin: 0 0 6px; padding: 0; }
.feature p { color: var(--muted); font-size: 0.88rem; line-height: 1.55; margin: 0; }

@media (max-width: 900px) {
    .feature-grid { grid-template-columns: repeat(2, 1fr); }
    .block-container { padding: 1rem 1rem 2rem; }
}

@media (max-width: 560px) {
    .feature-grid { grid-template-columns: 1fr; }
}

/* ---------- Section headers and cards ---------- */
.sec-head { margin: 4px 0 12px; }

.sec-title {
    color: #fff;
    font-size: 1.08rem;
    font-weight: 650;
    letter-spacing: -0.02em;
}

.sec-desc { color: var(--muted); font-size: 0.88rem; margin-top: 3px; max-width: 75ch; }

div[class*="st-key-card_"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 18px 20px;
}

/* ---------- Metrics ---------- */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
}

[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 0.82rem;
    font-weight: 500;
}

[data-testid="stMetricValue"] {
    color: #fff !important;
    font-weight: 650;
    letter-spacing: -0.02em;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-weight: 550;
    min-height: 40px;
    transition: border-color 0.15s ease, background 0.15s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--accent);
    color: #fff;
    background: var(--surface-2);
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"],
.stDownloadButton > button[data-testid="stBaseButton-primary"] {
    background: var(--accent-strong);
    border-color: var(--accent);
    color: #fff;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #6D28D9;
    border-color: #A78BFA;
}

/* ---------- Inputs ---------- */
.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
}

.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div {
    background: var(--surface-2);
    border-color: var(--border);
    border-radius: 8px;
}

.st-key-sql_editor textarea {
    font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace !important;
    font-size: 13px;
    line-height: 1.55;
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--surface-2);
    border: 1px dashed #5B4A86;
    border-radius: 10px;
}

/* ---------- Data, expanders, alerts ---------- */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stExpander"] details {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
}

[data-testid="stAlert"] { border-radius: 10px; border: 1px solid var(--border); }

.site-footer {
    border-top: 1px solid var(--border);
    margin-top: 48px;
    padding-top: 18px;
    color: var(--muted);
    font-size: 0.8rem;
}
/* ---------- Full-width, borderless workspace ---------- */
.block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding-left: clamp(14px, 2vw, 30px) !important;
    padding-right: clamp(14px, 2vw, 30px) !important;
}

/* Remove decorative outlines from panels, metrics, tables and controls. */
[data-testid="stMetric"],
[data-testid="stDataFrame"],
[data-testid="stExpander"] details,
[data-testid="stAlert"],
[data-testid="stFileUploaderDropzone"],
div[class*="st-key-card_"] {
    border: none !important;
    box-shadow: none !important;
}

.stTextInput input, .stTextArea textarea, .stNumberInput input,
.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div,
.stButton > button, .stDownloadButton > button {
    border: none !important;
    box-shadow: none !important;
}

/* Keep the active navigation indicator and brand mark, but remove separators. */
.st-key-topnav_bar { border: none !important; }
.page-head, .site-footer { border: none !important; }
.feature { border-top: none !important; }
.feature::before { display: none !important; }

/* Full-width workspace menu: every tab fills an equal share of the row. */
div[data-testid="stTabs"] > div[data-testid="stTabBar"] {
    width: 100% !important;
    display: flex !important;
    gap: 0 !important;
    background: #15131D !important;
    border: 0 !important;
    border-radius: 12px !important;
    padding: 5px !important;
    box-shadow: none !important;
}
div[data-testid="stTabs"] button[role="tab"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    justify-content: center !important;
    text-align: center !important;
    white-space: normal !important;
    border: 0 !important;
    border-radius: 8px !important;
    background: transparent !important;
    color: #AAA6B8 !important;
    padding: 11px 8px !important;
    font-weight: 600 !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #8B5CF6, #6D28D9) !important;
    color: #FFFFFF !important;
    box-shadow: none !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
    background: rgba(139, 92, 246, 0.18) !important;
    color: #FFFFFF !important;
}
div[data-testid="stTabs"] [data-testid="stTabHighlight"],
div[data-testid="stTabs"] [data-testid="stTabBorder"] {
    display: none !important;
}
@media (max-width: 760px) {
    div[data-testid="stTabs"] > div[data-testid="stTabBar"] { flex-wrap: wrap !important; }
    div[data-testid="stTabs"] button[role="tab"] { flex: 1 1 30% !important; }
}

.brand-mark {
    border: none !important;
    border-radius: 12px;
    background: linear-gradient(135deg, #8B5CF6, #6D28D9);
}

@media (min-width: 1500px) {
    .block-container { padding-left: 32px !important; padding-right: 32px !important; }
}


/* ---------- Compact single-screen workspace ---------- */
.block-container { padding-top: 0.45rem !important; padding-bottom: 0.6rem !important; }
div[data-testid="stVerticalBlock"] { gap: 0.55rem !important; }
div[data-testid="stHorizontalBlock"] { gap: 0.65rem !important; }
div[data-testid="stTabs"] [data-testid="stTabPanel"] { padding-top: 0.55rem !important; }
.topbar { padding: 0 !important; min-height: 38px; }
.brand-mark { width: 32px !important; height: 32px !important; }
[data-testid="stMetric"] { padding: 8px 11px !important; }
[data-testid="stMetricLabel"] p { font-size: 0.72rem !important; }
[data-testid="stMetricValue"] { font-size: 1.25rem !important; }
.stButton > button, .stDownloadButton > button { min-height: 34px !important; padding-top: 0.25rem !important; padding-bottom: 0.25rem !important; }
[data-testid="stExpander"] details summary { min-height: 34px !important; }
/* Remove explanatory copy that consumes vertical space. */
.page-desc, .brand-sub, .sec-desc { display: none !important; }
@media (max-height: 900px) {
  [data-testid="stDataFrame"] { max-height: 300px !important; }
}
@media (max-width: 900px) {
  .block-container { padding-left: 0.65rem !important; padding-right: 0.65rem !important; }
}


/* ---------- Compact viewport workspace ---------- */
.block-container { padding-top: .45rem !important; padding-bottom: .45rem !important; }
.st-key-topnav_bar { margin-bottom: 8px !important; padding: 2px 0 !important; }
.st-key-topnav_bar [data-testid="stHorizontalBlock"] { gap: .35rem !important; }
.st-key-topnav_bar button { min-height: 36px !important; padding: .25rem .35rem !important; font-size: .82rem !important; }
.page-head { padding-bottom: 5px !important; margin-bottom: 8px !important; }
.page-title { font-size: 1.18rem !important; }
.page-desc, .sec-desc { display: none !important; }
.sec-head { margin: 0 0 5px !important; }
.sec-title { font-size: .96rem !important; }
[data-testid="stMetric"] { padding: 7px 10px !important; }
[data-testid="stMetricLabel"] p { font-size: .72rem !important; }
[data-testid="stMetricValue"] { font-size: 1.25rem !important; }
[data-testid="stVerticalBlock"] { gap: .45rem !important; }
[data-testid="stDataFrame"] { font-size: .78rem !important; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: .25rem !important; }
[data-testid="stTabs"] button[role="tab"] { padding: .35rem .65rem !important; font-size: .82rem !important; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding: .45rem 0 0 !important; max-height: calc(100vh - 170px); overflow-y: auto; overflow-x: hidden; }
.st-key-card_shared_ai_insights_quality, .st-key-card_shared_ai_insights_visualization { padding: 8px !important; }
.st-key-card_shared_ai_insights_quality [data-testid="stVerticalBlock"],
.st-key-card_shared_ai_insights_visualization [data-testid="stVerticalBlock"] { gap: .3rem !important; }
@media (min-height: 700px) {
  [data-testid="stTabs"] [data-baseweb="tab-panel"] { min-height: 0 !important; }
}
@media (max-width: 900px) {
  .block-container { padding-left: .65rem !important; padding-right: .65rem !important; }
  .st-key-topnav_bar button { font-size: .7rem !important; }
}


/* Draggable chart viewing area */
.st-key-chart_drag_frame {
    resize: vertical !important;
    overflow: auto !important;
    min-height: 300px;
    max-height: 1100px;
    padding: 2px;
}
.st-key-chart_drag_frame [data-testid="stPlotlyChart"] {
    width: 100% !important;
}
.st-key-chart_drag_frame {
    scrollbar-color: #6D28D9 #17151F;
}
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#C9C7D3"),
        title=dict(font=dict(size=16, color="#FFFFFF")),
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(
        gridcolor="#24222D", zerolinecolor="#24222D", linecolor="#2A2733"
    )
    fig.update_yaxes(
        gridcolor="#24222D", zerolinecolor="#24222D", linecolor="#2A2733"
    )

    if height:
        fig.update_layout(height=height)

    return fig


def show_resizable_table(data, key, default_height=260, hide_index=False, column_config=None):
    """Render a table with a compact per-table height control."""
    control_col, _ = st.columns([1, 5])
    with control_col:
        with st.popover("↕ Adjust table view", use_container_width=True):
            table_height = st.slider(
                "Table height",
                min_value=120,
                max_value=900,
                value=default_height,
                step=20,
                key=f"table_height_{key}",
                help="Increase the height to see more rows at once."
            )
    st.dataframe(
        data,
        width="stretch",
        height=table_height,
        hide_index=hide_index,
        column_config=column_config
    )


def section_header(title, description=""):
    desc = (
        f'<div class="sec-desc">{description}</div>'
        if description else ""
    )
    st.html(
        f'<div class="sec-head">'
        f'<div class="sec-title">{title}</div>{desc}</div>'
    )


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "page": "Overview",
    "original_df": None,
    "cleaned_df": None,
    "file_hash": None,
    "file_name": "",
    "ai_status": "Not connected",
    "ai_message": "",
    "ai_explanation": "",
    "cleaning_history": [],
    "sql_editor": "",
    "sql_results": None,
    "sql_question": "",
    "visualization_insights": "",
    "visual_chat_messages": [],
    "insight_chat_messages": [],
    "flash": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def keep_widget_state():
    """Streamlit drops widget state for widgets that are not on the
    current page. Re-assigning the value keeps it alive."""
    for key in list(st.session_state.keys()):
        if (
            key.startswith(("approve_", "visual_"))
            or key in ("sql_question", "sql_editor")
        ):
            st.session_state[key] = st.session_state[key]


keep_widget_state()


# ==========================================
# AI FUNCTIONS
# ==========================================

def check_ai():
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Reply: AI connected successfully!"
                }
            ]
        )
        return True, response["message"]["content"]

    except Exception as e:
        return False, str(e)


def test_connection():
    """Button callback for the connection test."""
    success, message = check_ai()
    st.session_state.ai_status = (
        "Connected" if success else "Not connected"
    )
    st.session_state.ai_message = "" if success else message


def auto_connect():
    """Check once per browser session that Ollama is running and that
    the model is installed. The Test button can still be used to retry."""
    if st.session_state.get("ai_checked"):
        return

    st.session_state.ai_checked = True

    try:
        response = ollama.list()
        items = (
            response["models"] if isinstance(response, dict)
            else response.models
        )

        names = []
        for m in items:
            name = getattr(m, "model", None) or getattr(m, "name", None)

            if name is None and isinstance(m, dict):
                name = m.get("model") or m.get("name")

            names.append(name or "")

        if MODEL in names or f"{MODEL}:latest" in names:
            st.session_state.ai_status = "Connected"
            st.session_state.ai_message = ""
        else:
            st.session_state.ai_status = "Not connected"
            st.session_state.ai_message = (
                f"Ollama is running, but {MODEL} is not installed. "
                f"Run: ollama pull {MODEL}"
            )

    except Exception:
        st.session_state.ai_status = "Not connected"
        st.session_state.ai_message = (
            "Ollama is not running. Start the Ollama app "
            "or run: ollama serve"
        )


def explain_issues(issues):
    prompt = f"""
You are a professional data quality analyst.

Analyse the following detected data quality issues:

{issues}

For each issue:
1. Explain the problem.
2. Explain why it matters.
3. Recommend a cleaning method.
4. Explain the risks of changing the data.

Do not invent missing information.
Do not assume suspicious values are incorrect.
Do not modify the dataset.
Require human approval before corrections.
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


# ==========================================
# DATA QUALITY DETECTION
# ==========================================

def detect_issues(df):
    issues = []

    for col in df.columns:
        count = int(df[col].isna().sum())

        if count:
            issues.append({
                "Issue": "Missing Values",
                "Column": col,
                "Count": count,
                "Severity": "Medium"
            })

    duplicates = int(df.duplicated().sum())

    if duplicates:
        issues.append({
            "Issue": "Duplicate Records",
            "Column": "All Columns",
            "Count": duplicates,
            "Severity": "High"
        })

    if "gender" in df.columns:
        values = set(
            str(x).strip().lower()
            for x in df["gender"].dropna()
        )

        unusual = values - {"male", "female"}

        if unusual:
            issues.append({
                "Issue": "Inconsistent Gender",
                "Column": "gender",
                "Count": len(unusual),
                "Severity": "Medium"
            })

    if "email" in df.columns:
        emails = df["email"].dropna().astype(str)

        invalid = emails.apply(
            lambda x: not bool(
                re.match(
                    r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
                    x.strip()
                )
            )
        ).sum()

        if invalid:
            issues.append({
                "Issue": "Invalid Email",
                "Column": "email",
                "Count": int(invalid),
                "Severity": "High"
            })

    if "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")
        count = int(((age < 0) | (age > 120)).sum())

        if count:
            issues.append({
                "Issue": "Unusual Age",
                "Column": "age",
                "Count": count,
                "Severity": "High"
            })

    if "monthly_income_myr" in df.columns:
        income = pd.to_numeric(
            df["monthly_income_myr"],
            errors="coerce"
        )

        count = int((income < 0).sum())

        if count:
            issues.append({
                "Issue": "Negative Income",
                "Column": "monthly_income_myr",
                "Count": count,
                "Severity": "High"
            })

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    space_count = sum(
        int(
            df[col].dropna().astype(str).apply(
                lambda x: x != x.strip()
            ).sum()
        )
        for col in text_columns
    )

    if space_count:
        issues.append({
            "Issue": "Extra Spaces",
            "Column": "Text Columns",
            "Count": space_count,
            "Severity": "Low"
        })

    return pd.DataFrame(issues)


def column_profile(df):
    total = len(df)

    return pd.DataFrame({
        "Column": df.columns,
        "Type": [str(t) for t in df.dtypes],
        "Complete": [
            round(100 * df[c].notna().sum() / total, 1) if total else 0
            for c in df.columns
        ],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Unique": [int(df[c].nunique()) for c in df.columns]
    })


# ==========================================
# CLEANING ACTIONS
# ==========================================

def get_actions(df):
    actions = []

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    has_spaces = any(
        df[col].dropna().astype(str).apply(
            lambda x: x != x.strip()
        ).any()
        for col in text_columns
    )

    if has_spaces:
        actions.append("Trim unnecessary spaces")

    if "gender" in df.columns:
        mapping = {
            "m": "Male",
            "male": "Male",
            "f": "Female",
            "female": "Female"
        }

        needs_standardizing = any(
            isinstance(x, str)
            and x.strip().lower() in mapping
            and x != mapping[x.strip().lower()]
            for x in df["gender"].dropna()
        )

        if needs_standardizing:
            actions.append("Standardize gender values")

    if df.duplicated().any():
        actions.append("Remove exact duplicate rows")

    if "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")

        if ((age < 0) | (age > 120)).any():
            actions.append("Flag invalid ages as missing")

    if "monthly_income_myr" in df.columns:
        income = pd.to_numeric(
            df["monthly_income_myr"],
            errors="coerce"
        )

        if (income < 0).any():
            actions.append("Flag negative income as missing")

    return actions


def clean_dataset(df, action):
    result = df.copy()

    if action == "Trim unnecessary spaces":
        for col in result.select_dtypes(
            include=["object", "string"]
        ).columns:
            result[col] = result[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )

    elif action == "Standardize gender values":
        mapping = {
            "m": "Male",
            "male": "Male",
            "f": "Female",
            "female": "Female"
        }

        result["gender"] = result["gender"].apply(
            lambda x: mapping.get(
                x.strip().lower(), x
            ) if isinstance(x, str) else x
        )

    elif action == "Remove exact duplicate rows":
        result = result.drop_duplicates()

    elif action == "Flag invalid ages as missing":
        age = pd.to_numeric(result["age"], errors="coerce")
        result.loc[(age < 0) | (age > 120), "age"] = pd.NA

    elif action == "Flag negative income as missing":
        income = pd.to_numeric(
            result["monthly_income_myr"],
            errors="coerce"
        )
        result.loc[income < 0, "monthly_income_myr"] = pd.NA

    return result


def apply_approved_actions(actions):
    """Button callback: apply every action the user ticked."""
    selected = [
        action for i, action in enumerate(actions)
        if st.session_state.get(f"approve_{i}_{action}")
    ]

    if not selected:
        st.session_state.flash = (
            "warning",
            "Approve at least one action before applying."
        )
        return

    result = st.session_state.cleaned_df.copy()

    for action in selected:
        result = clean_dataset(result, action)

        st.session_state.cleaning_history.append({
            "Action": action,
            "Status": "Approved and Applied"
        })

    st.session_state.cleaned_df = result

    for i, action in enumerate(actions):
        st.session_state.pop(f"approve_{i}_{action}", None)

    st.session_state.flash = (
        "success",
        f"Applied {len(selected)} approved action(s)."
    )


def reject_pending_actions(actions):
    """Button callback: clear every pending approval."""
    for i, action in enumerate(actions):
        st.session_state.pop(f"approve_{i}_{action}", None)

    st.session_state.flash = (
        "info",
        "All pending suggestions were rejected."
    )


def show_flash():
    flash = st.session_state.flash

    if flash:
        kind, message = flash
        getattr(st, kind)(message)
        st.session_state.flash = None


# ==========================================
# SQL
# ==========================================

def suggest_questions(df):
    schema = "\n".join(
        f"- {col}: {dtype}"
        for col, dtype in list(df.dtypes.items())[:40]
    )

    sample = df.head(3).to_string()[:1500]

    prompt = f"""
You are a data analyst helping a beginner explore a dataset.

The dataset has these columns and data types:
{schema}

Sample rows:
{sample}

Suggest 6 useful questions a person could ask about this data.

Rules:
1. Use plain English, one question per line.
2. Each question must be answerable with a single SQL SELECT query.
3. Mention only the column names listed above.
4. Mix simple counts, averages, rankings and filters.
5. Return only the questions. No numbering, no introduction.
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    questions = []

    for line in response["message"]["content"].splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line)
        line = line.strip().strip('"').strip()

        if len(line) < 10 or line.endswith(":"):
            continue

        if line not in questions:
            questions.append(line)

    return questions[:6]


def use_suggestion(question):
    """Button callback: put a suggested question in the question box."""
    st.session_state.sql_question = question


def refresh_suggestions():
    """Button callback: ask the model for a new set of questions."""
    st.session_state.suggested_questions = None
    st.session_state.suggestions_error = ""


def render_suggested_questions(df):
    # New dataset: forget the old suggestions
    if st.session_state.get("suggested_for") != st.session_state.file_hash:
        st.session_state.suggested_questions = None
        st.session_state.suggestions_error = ""
        st.session_state.suggested_for = st.session_state.file_hash

    connected = st.session_state.ai_status == "Connected"
    questions = st.session_state.get("suggested_questions")
    error = st.session_state.get("suggestions_error", "")

    st.markdown("**Suggested questions**")

    if questions is None and connected and not error:
        with st.spinner("Qwen is reading your columns..."):
            try:
                st.session_state.suggested_questions = suggest_questions(df)
            except Exception as e:
                st.session_state.suggested_questions = []
                st.session_state.suggestions_error = str(e)

        questions = st.session_state.suggested_questions
        error = st.session_state.suggestions_error

    if not connected:
        st.caption(
            "Connect the AI engine to get questions written "
            "for your dataset."
        )
        return

    if error:
        st.error(f"Could not generate suggestions: {error}")
    elif questions:
        st.caption("Click a question to use it.")

        for i, question in enumerate(questions):
            st.button(
                question,
                key=f"suggest_{i}",
                width="stretch",
                on_click=use_suggestion,
                args=(question,)
            )
    else:
        st.caption("No suggestions were generated. Try refreshing.")

    st.button(
        "Refresh suggestions",
        key="refresh_suggestions",
        icon=":material/refresh:",
        on_click=refresh_suggestions
    )


def quote_columns(sql, columns):
    """Wrap column names that contain spaces or symbols in double quotes
    (outside string literals), because SQLite needs "Customer Name"."""
    parts = re.split(r"('(?:[^']|'')*')", sql)

    for col in sorted((str(c) for c in columns), key=len, reverse=True):
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", col):
            continue

        pattern = r'(?<!["\w])' + re.escape(col) + r'(?!["\w])'

        for i in range(0, len(parts), 2):
            parts[i] = re.sub(pattern, lambda m: f'"{col}"', parts[i])

    return "".join(parts)


def generate_sql(question, df):
    schema = "\n".join(
        f'- "{col}": {dtype}'
        for col, dtype in df.dtypes.items()
    )

    prompt = f"""
You are an expert SQLite SQL developer.

The available table is named dataset.

Available columns and data types:
{schema}

User request:
{question}

Generate one valid SQLite SELECT query.

Rules:
1. Use only the dataset table.
2. Use only the provided column names.
3. Do not invent column names.
4. Do not generate INSERT, UPDATE, DELETE,
   DROP, ALTER, CREATE or other write operations.
5. Generate one SQL query only.
6. Return SQL without Markdown code fences.
7. Wrap every column name in double quotes exactly as listed,
   for example "Customer Name". Never remove spaces.
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    sql = response["message"]["content"].strip()

    sql = re.sub(
        r"^```(?:sql)?\s*",
        "",
        sql,
        flags=re.IGNORECASE
    )

    sql = re.sub(r"\s*```$", "", sql)

    return quote_columns(sql.strip(), df.columns)


def validate_sql(sql):
    try:
        statements = sqlglot.parse(sql, read="sqlite")

        if len(statements) != 1 or statements[0] is None:
            return False, "Only one SQL statement is allowed."

        expression = statements[0]

        allowed_types = (
            exp.Select,
            exp.Union,
            exp.Intersect,
            exp.Except
        )

        if not isinstance(expression, allowed_types):
            return False, "Only SELECT queries are allowed."

        tables = list(expression.find_all(exp.Table))

        if not tables:
            return False, "Query must reference the dataset table."

        for table in tables:
            if table.name.lower() != "dataset":
                return False, "Only the dataset table is allowed."

            if table.db or table.catalog:
                return False, "Database-qualified tables are not allowed."

        return True, "SQL validation successful."

    except Exception as e:
        return False, f"Invalid SQL: {e}"


def execute_sql(sql, df):
    valid, message = validate_sql(sql)

    if not valid:
        raise ValueError(message)

    connection = sqlite3.connect(":memory:", timeout=10)

    try:
        df.to_sql(
            "dataset",
            connection,
            index=False,
            if_exists="replace"
        )

        connection.execute("PRAGMA query_only = ON")

        connection.set_progress_handler(
            lambda: 1,
            100000
        )

        result = pd.read_sql_query(sql, connection)
        return result

    finally:
        connection.close()


# ==========================================
# AI VISUALIZATION INSIGHTS
# ==========================================

def generate_visualization_insights(df):
    numeric = df.select_dtypes(include="number")

    categorical = df.select_dtypes(
        include=["object", "category", "string"]
    )

    numeric_summary = (
        numeric.describe().round(2).to_string()
        if not numeric.empty
        else "No numeric columns."
    )

    categorical_summary = (
        categorical.describe().to_string()
        if not categorical.empty
        else "No categorical columns."
    )

    prompt = f"""
You are a professional data analyst.

Analyse this dataset summary.

Rows: {len(df)}
Columns: {len(df.columns)}

Column names and types:
{df.dtypes.to_string()}

Missing values:
{df.isna().sum().to_string()}

Numeric summary:
{numeric_summary}

Categorical summary:
{categorical_summary}

Provide:
1. Important observations.
2. Interesting patterns.
3. Possible relationships.
4. Recommended visualizations using actual column names.
5. Data quality concerns.
6. Practical business insights.

Do not invent statistics.
Do not claim correlation proves causation.
Distinguish facts from hypotheses.
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


# ==========================================
# DATASET LOADING
# ==========================================

def reset_dataset():
    st.session_state.original_df = None
    st.session_state.cleaned_df = None
    st.session_state.file_hash = None
    st.session_state.file_name = ""
    st.session_state.cleaning_history = []
    st.session_state.ai_explanation = ""
    st.session_state.sql_editor = ""
    st.session_state.sql_results = None
    st.session_state.visualization_insights = ""
    st.session_state.visual_chat_messages = []
    st.session_state.insight_chat_messages = []


def load_dataset(uploaded_file):
    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    if file_hash == st.session_state.file_hash:
        return

    if uploaded_file.name.lower().endswith(".csv"):
        original = pd.read_csv(uploaded_file)
    else:
        original = pd.read_excel(uploaded_file)

    reset_dataset()

    st.session_state.original_df = original.copy()
    st.session_state.cleaned_df = original.copy()
    st.session_state.file_hash = file_hash
    st.session_state.file_name = uploaded_file.name


# ==========================================
# SHELL: SIDEBAR AND PAGE HEADER
# ==========================================

def set_page(name):
    st.session_state.page = name


def render_topbar():
    connected = st.session_state.ai_status == "Connected"
    state = "ok" if connected else "idle"
    label = "AI connected" if connected else "AI not connected"

    left, right = st.columns([5, 1], vertical_alignment="center")

    with left:
        st.html(f"""
<div class="topbar">
  <div class="brand">
    <span class="brand-mark">✦</span>
    <div>
      <div class="brand-name">{APP_NAME}</div>
    </div>
  </div>
</div>
""")

    with right:
        with st.popover(
            "Settings",
            icon=":material/settings:",
            width="stretch"
        ):
            st.caption(f"Model: {MODEL}")

            if st.session_state.ai_status == "Connected":
                st.success("Ollama connected")
            elif st.session_state.ai_message:
                st.error(st.session_state.ai_message)
            else:
                st.warning("Connection not tested")

            st.button(
                "Test AI connection",
                width="stretch",
                on_click=test_connection
            )

            st.html(
                '<div class="side-note">Your data stays on this machine. '
                'Queries and AI prompts run locally.</div>'
            )


def render_nav():
    with st.container(key="topnav_bar"):
        cols = st.columns([1] * len(PAGES) + [2])

        for i, (name, icon, _, _) in enumerate(PAGES):
            active = st.session_state.page == name

            with cols[i]:
                st.button(
                    name,
                    icon=icon,
                    key=f"{'navon' if active else 'nav'}_{i}",
                    width="stretch",
                    on_click=set_page,
                    args=(name,)
                )


def render_dataset_panel():
    loaded = st.session_state.original_df is not None

    if loaded:
        df = st.session_state.cleaned_df
        label = (
            f"Dataset: {st.session_state.file_name} "
            f"({len(df):,} rows, {len(df.columns):,} columns)"
        )
    else:
        label = "Upload a dataset"

    with st.expander(
        label,
        expanded=not loaded,
        icon=":material/upload_file:"
    ):
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx"],
            label_visibility="collapsed",
            key="dataset_file"
        )

        if uploaded_file is None:
            if st.session_state.original_df is not None:
                reset_dataset()
            st.caption(
                "CSV or Excel. The file is read in memory on this machine."
            )
        else:
            load_dataset(uploaded_file)


def render_page_header():
    page = st.session_state.page
    title, description = next(
        (t, d) for n, _, t, d in PAGES if n == page
    )

    st.html(f"""
<div class="page-head">
  <div>
    <div class="page-title">{title}</div>
    <div class="page-desc">{description}</div>
  </div>
</div>
""")


def require_data():
    if st.session_state.cleaned_df is None:
        st.info(
            "No dataset loaded. Upload a CSV or Excel file "
            "in the dataset panel above to use this page."
        )
        return False

    return True


# ==========================================
# PAGE: OVERVIEW
# ==========================================

def render_hero():
    st.html(f"""
<div class="hero">
  <h1>Clean, query and chart your data. Privately.</h1>
  <p>
    {APP_NAME} runs a local AI model on your computer. Upload a CSV or
    Excel file above to find quality problems, write SQL from
    plain English and explore charts. Nothing leaves this machine.
  </p>
</div>
<div class="feature-grid">
  <div class="feature">
    <h4>Find quality issues</h4>
    <p>Missing values, duplicates, invalid emails and out-of-range numbers are detected automatically.</p>
  </div>
  <div class="feature">
    <h4>Approve every fix</h4>
    <p>Preview each cleaning action and apply only the ones you approve.</p>
  </div>
  <div class="feature">
    <h4>Ask in plain English</h4>
    <p>Describe what you need and get a validated, read-only SQL query.</p>
  </div>
  <div class="feature">
    <h4>Explore with charts</h4>
    <p>Build interactive charts and get AI-written insights from your data.</p>
  </div>
</div>
""")


def page_overview():
    if st.session_state.cleaned_df is None:
        st.markdown("### Upload a dataset to get started")
        st.caption("Use the upload control above to load a CSV or Excel file.")
        return

    cleaned = st.session_state.cleaned_df
    issues = detect_issues(cleaned)

    st.caption(f"File: {st.session_state.file_name}")

    k1, k2, k3, k4, k5 = st.columns(5)

    k1.metric("Total records", f"{len(cleaned):,}")
    k2.metric("Total columns", f"{len(cleaned.columns):,}")
    k3.metric("Missing values", f"{int(cleaned.isna().sum().sum()):,}")
    k4.metric("Duplicate rows", f"{int(cleaned.duplicated().sum()):,}")
    k5.metric("Quality issues", f"{len(issues):,}")

    st.write("")

    main, side = st.columns([3, 2], gap="large")

    with main:
        section_header(
            "Dataset explorer",
            "Browse, sort and search the current (cleaned) dataset."
        )
        show_resizable_table(cleaned, "overview_dataset", default_height=260)

    with side:
        section_header(
            "Column profile",
            "Data type, completeness and distinct values."
        )
        show_resizable_table(
            column_profile(cleaned),
            "overview_profile",
            default_height=260,
            hide_index=True,
            column_config={
                "Complete": st.column_config.ProgressColumn(
                    "Complete",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%"
                )
            }
        )

    render_insight_chat(cleaned, page_context="Overview and dataset exploration.", instance_id="overview")


# ==========================================
# SHARED AI INSIGHTS CHAT
# ==========================================

def render_insight_chat(df, page_context="", instance_id="default"):
    """Compact shared dataset chat, available inside each workspace tab."""
    with st.container(border=True, key=f"card_shared_ai_insights_{instance_id}"):
        head, clear_col = st.columns([5, 1], gap="small")
        with head:
            st.markdown("**✦ Data assistant**")
        with clear_col:
            if st.button("Clear", key=f"clear_shared_insight_chat_{instance_id}", width="stretch"):
                st.session_state.insight_chat_messages = []
                st.rerun()

        if st.session_state.ai_status != "Connected":
            st.caption("Ollama is not connected. Start Ollama to use the assistant.")

        chat_area = st.container(height=135, border=False)
        with chat_area:
            messages = st.session_state.insight_chat_messages
            if not messages:
                st.caption("Ask about data quality, cleaning, SQL, charts, patterns or findings.")
            for message in messages[-8:]:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        with st.form(f"insight_chat_form_{instance_id}", clear_on_submit=True):
            prompt_col, send_col = st.columns([6, 1], gap="small")
            with prompt_col:
                question = st.text_input(
                    "Message", placeholder="Ask about your dataset...",
                    label_visibility="collapsed", key=f"insight_chat_input_{instance_id}",
                    disabled=st.session_state.ai_status != "Connected"
                )
            with send_col:
                submitted = st.form_submit_button("Send", use_container_width=True,
                    disabled=st.session_state.ai_status != "Connected")

        if submitted and question.strip():
            messages = st.session_state.insight_chat_messages
            messages.append({"role": "user", "content": question.strip()})

            numeric = df.select_dtypes(include="number")
            categorical = df.select_dtypes(include=["object", "category", "string"])
            numeric_summary = numeric.describe().round(2).to_string() if not numeric.empty else "No numeric columns."
            categorical_summary = categorical.describe().to_string() if not categorical.empty else "No categorical columns."
            sample = df.head(5).to_string(index=False)[:4000]

            context = f"""You are DataLoom, a helpful data analysis assistant.
Answer using the current dataset and page context. Be clear and practical.
Use actual column names. Do not invent statistics or imply correlation proves causation.
If the dataset cannot answer a question, explain why. Distinguish observed facts from hypotheses.

Current workspace: {page_context}
Dataset: {len(df)} rows and {len(df.columns)} columns
Column types:
{df.dtypes.to_string()}
Missing values:
{df.isna().sum().to_string()}
Numeric summary:
{numeric_summary}
Categorical summary:
{categorical_summary}
Sample rows:
{sample}
"""
            ollama_messages = [{"role": "system", "content": context}]
            ollama_messages.extend(messages[-10:])

            with st.spinner("Thinking..."):
                try:
                    response = ollama.chat(model=MODEL, messages=ollama_messages)
                    answer = response["message"]["content"]
                except Exception as e:
                    answer = f"I couldn't generate a response: {e}"

            messages.append({"role": "assistant", "content": answer})
            st.rerun()


# ==========================================
# PAGE: DATA QUALITY
# ==========================================

def page_quality():
    if not require_data():
        return

    cleaned = st.session_state.cleaned_df
    issues = detect_issues(cleaned)

    def severity_count(level):
        return (
            int((issues["Severity"] == level).sum())
            if not issues.empty else 0
        )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Total issues", len(issues))
    m2.metric("High severity", severity_count("High"))
    m3.metric("Medium severity", severity_count("Medium"))
    m4.metric("Low severity", severity_count("Low"))

    st.write("")

    main, side = st.columns([3, 2], gap="large")

    with main:
        section_header(
            "Detected issues",
            "Checks for missing values, duplicates, gender, email, "
            "age, income and extra spaces."
        )

        if issues.empty:
            st.success("No supported issues detected.")
        else:
            show_resizable_table(issues, "quality_issues", default_height=220, hide_index=True)

            fig = px.bar(
                issues,
                x="Issue",
                y="Count",
                color="Severity",
                title="Issues by type",
                color_discrete_map={
                    "High": "#F87171",
                    "Medium": "#FBBF24",
                    "Low": "#A78BFA"
                }
            )

            st.plotly_chart(
                style_fig(fig, height=230),
                width="stretch"
            )

    with side:
        section_header(
            "AI data quality assistant",
            "Ask questions about detected issues and get explanations or next steps."
        )
        if not issues.empty and st.button(
            "Generate issue summary",
            key="generate_quality_summary",
            type="primary",
            width="stretch"
        ):
            if st.session_state.ai_status != "Connected":
                st.warning("Connect Ollama using the AI engine control at the top first.")
            else:
                with st.spinner("Qwen is analysing data quality..."):
                    try:
                        st.session_state.ai_explanation = explain_issues(
                            issues.to_string(index=False)
                        )
                    except Exception as e:
                        st.error(str(e))

        if st.session_state.ai_explanation:
            with st.expander("Generated issue summary", expanded=True):
                st.markdown(st.session_state.ai_explanation)

        render_insight_chat(
            cleaned,
            page_context=(
                "Data quality. Detected issues:\n" +
                (issues.to_string(index=False) if not issues.empty else "No supported issues detected.")
            ),
            instance_id="quality"
        )


# ==========================================
# PAGE: CLEANING
# ==========================================

def page_cleaning():
    if not require_data():
        return

    original = st.session_state.original_df
    cleaned = st.session_state.cleaned_df

    show_flash()

    main, side = st.columns([3, 2], gap="large")

    with main:
        section_header(
            "Cleaning approval centre",
            "Review each proposed action, preview its effect and "
            "approve only the ones you want applied."
        )

        actions = get_actions(cleaned)

        if actions:
            for i, action in enumerate(actions):
                with st.expander(f"Review: {action}", expanded=False):
                    proposed = clean_dataset(cleaned, action)

                    st.write("Preview of the proposed result:")

                    if action == "Remove exact duplicate rows":
                        show_resizable_table(
                            cleaned[cleaned.duplicated(keep=False)].head(8),
                            f"clean_duplicates_{i}",
                            default_height=200
                        )

                        st.info(
                            f"Proposed removal: "
                            f"{len(cleaned) - len(proposed)} rows."
                        )
                    else:
                        comparison = cleaned.compare(
                            proposed,
                            keep_equal=False
                        )

                        if not comparison.empty:
                            show_resizable_table(
                                comparison.head(8),
                                f"clean_comparison_{i}",
                                default_height=200
                            )
                        else:
                            st.info("No differences found.")

                    st.checkbox(
                        f"I approve this action: {action}",
                        key=f"approve_{i}_{action}"
                    )

            st.write("")

            b1, b2 = st.columns(2)

            with b1:
                st.button(
                    "Apply approved actions",
                    type="primary",
                    width="stretch",
                    on_click=apply_approved_actions,
                    args=(actions,)
                )

            with b2:
                st.button(
                    "Reject all",
                    width="stretch",
                    on_click=reject_pending_actions,
                    args=(actions,)
                )
        else:
            st.success("No available cleaning actions.")

    with side:
        with st.container(border=True, key="card_history"):
            section_header(
                "Cleaning history",
                "Actions applied during this session."
            )

            if st.session_state.cleaning_history:
                show_resizable_table(
                    pd.DataFrame(st.session_state.cleaning_history),
                    "cleaning_history",
                    default_height=220,
                    hide_index=True
                )
            else:
                st.info("No cleaning actions applied yet.")

            r1, r2 = st.columns(2)
            r1.metric("Original rows", f"{len(original):,}")
            r2.metric("Cleaned rows", f"{len(cleaned):,}")

    with st.expander("Before and after preview"):
        col1, col2 = st.columns(2, gap="small")
        with col1:
            st.caption("Original")
            show_resizable_table(original.head(6), "before_preview", default_height=200)
        with col2:
            st.caption("Cleaned")
            show_resizable_table(cleaned.head(6), "after_preview", default_height=200)

    render_insight_chat(cleaned, page_context="Cleaning and approval workspace.", instance_id="cleaning")


# ==========================================
# PAGE: SQL ASSISTANT
# ==========================================

def page_sql():
    if not require_data():
        return

    cleaned = st.session_state.cleaned_df

    suggestions_col, question_col, editor_col = st.columns(
        [1.25, 1.15, 2.25], gap="small"
    )

    with suggestions_col:
        with st.container(border=True, key="card_sql_suggestions_side"):
            st.markdown("**Suggestions**")
            render_suggested_questions(cleaned)

    with question_col:
        with st.container(border=True, key="card_sql_question"):
            section_header(
                "Ask in plain English",
                "The model writes a query using your column names."
            )

            sql_question = st.text_area(
                "Your question",
                placeholder=(
                    "Example: Find customers earning more than "
                    "RM3000 and sort by highest income."
                ),
                height=105,
                key="sql_question",
                label_visibility="collapsed"
            )

            if st.button(
                "Generate SQL",
                type="primary",
                width="stretch"
            ):
                if not sql_question.strip():
                    st.warning("Enter a question first.")

                elif st.session_state.ai_status != "Connected":
                    st.warning(
                        "Open the AI engine menu at the top and test the connection first."
                    )

                else:
                    with st.spinner(
                        "Qwen is generating your SQL query..."
                    ):
                        try:
                            generated_sql = generate_sql(
                                sql_question,
                                cleaned
                            )

                            valid, message = validate_sql(
                                generated_sql
                            )

                            if valid:
                                st.session_state.sql_editor = (
                                    generated_sql
                                )
                                st.session_state.sql_results = None
                                st.success("SQL generated and validated.")
                            else:
                                st.error(message)
                                st.code(generated_sql, language="sql")

                        except Exception as e:
                            st.error(f"SQL generation failed: {e}")


    with editor_col:
        with st.container(border=True, key="card_sql_editor"):
            section_header(
                "SQL editor",
                "Review or edit the query before running it."
            )

            sql_query = st.text_area(
                "SQL query",
                height=105,
                key="sql_editor",
                label_visibility="collapsed"
            )

            if st.button(
                "Run query",
                width="stretch"
            ):
                if not sql_query.strip():
                    st.warning("Generate or enter a SQL query first.")
                else:
                    valid, message = validate_sql(sql_query)

                    if not valid:
                        st.error(message)
                    else:
                        try:
                            with st.spinner("Running query locally..."):
                                result = execute_sql(
                                    sql_query,
                                    cleaned
                                )

                            st.session_state.sql_results = result
                            st.success("Query executed successfully.")

                        except Exception as e:
                            st.session_state.sql_results = None
                            st.error(f"Query execution failed: {e}")

    if st.session_state.sql_results is not None:
        result = st.session_state.sql_results

        st.divider()

        section_header("Query results")

        m1, m2, _ = st.columns([1, 1, 3])

        m1.metric("Records returned", f"{len(result):,}")
        m2.metric("Result columns", len(result.columns))

        show_resizable_table(result, "sql_results", default_height=280)

        st.download_button(
            "Download results (CSV)",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="sql_query_results.csv",
            mime="text/csv"
        )

    render_insight_chat(cleaned, page_context="SQL query workspace.", instance_id="sql")


# ==========================================
# PAGE: VISUALIZATION
# ==========================================

def page_visuals():
    if not require_data():
        return

    df = st.session_state.cleaned_df.copy()
    all_columns = df.columns.tolist()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in all_columns if c not in numeric_cols]

    if not all_columns:
        st.warning("The dataset has no columns to visualize.")
        return

    section_header(
        "Chart builder",
        "A compact workspace for building, customizing and understanding charts."
    )

    chart_types = [
        "Bar Chart", "Line Chart", "Scatter Plot", "Histogram",
        "Box Plot", "Pie Chart", "Correlation Heatmap"
    ]

    controls, preview, chatcol = st.columns([1.12, 1.85, 1.15], gap="small")
    fig = None
    chart_error = None
    filtered_df = df.copy()
    summary = None
    corr_data = None
    heatmap_cols = []
    x_col = y_col = color_col = None
    group_col = None
    measure = None

    with controls:
        with st.container(border=True, key="card_chart_controls_compact"):
            st.markdown("**Chart settings**")
            chart_type = st.selectbox(
                "Chart type", chart_types, key="visual_chart_type"
            )

            tab_data, tab_fields, tab_style = st.tabs(["Data", "Fields", "Style"])

            with tab_data:
                filter_col = st.selectbox(
                    "Category filter", ["(No filter)"] + categorical_cols,
                    key="visual_filter_column"
                )
                if filter_col != "(No filter)":
                    filter_values = sorted(
                        filtered_df[filter_col].fillna("(Missing)").astype(str).unique().tolist(),
                        key=str
                    )
                    selected_values = st.multiselect(
                        "Include values", filter_values, default=filter_values,
                        key="visual_filter_values"
                    )
                    series = filtered_df[filter_col].fillna("(Missing)").astype(str)
                    filtered_df = filtered_df[series.isin(selected_values)]

                numeric_filter_col = st.selectbox(
                    "Numeric filter", ["(No numeric filter)"] + numeric_cols,
                    key="visual_numeric_filter_column"
                )
                if numeric_filter_col != "(No numeric filter)" and not filtered_df.empty:
                    values = pd.to_numeric(filtered_df[numeric_filter_col], errors="coerce").dropna()
                    if not values.empty and float(values.min()) < float(values.max()):
                        selected_range = st.slider(
                            "Value range", float(values.min()), float(values.max()),
                            (float(values.min()), float(values.max())),
                            key="visual_numeric_filter_range"
                        )
                        numeric_values = pd.to_numeric(filtered_df[numeric_filter_col], errors="coerce")
                        filtered_df = filtered_df[numeric_values.between(*selected_range)]

                st.caption(f"Using {len(filtered_df):,} of {len(df):,} rows")

            with tab_fields:
                if chart_type == "Correlation Heatmap":
                    heatmap_cols = st.multiselect(
                        "Numeric columns", numeric_cols,
                        default=numeric_cols[:12], key="visual_heatmap_columns"
                    )
                else:
                    if chart_type in ["Histogram", "Scatter Plot"]:
                        x_options = numeric_cols
                    elif chart_type == "Pie Chart":
                        x_options = categorical_cols or all_columns
                    else:
                        x_options = all_columns

                    if not x_options:
                        st.info("No suitable columns for this chart type.")
                    else:
                        old_x = st.session_state.get("visual_x_column")
                        x_index = x_options.index(old_x) if old_x in x_options else 0
                        x_col = st.selectbox(
                            "X-axis / Category", x_options, index=x_index,
                            key="visual_x_column"
                        )
                        if chart_type == "Histogram":
                            y_options = ["(Frequency)"]
                        elif chart_type in ["Bar Chart", "Pie Chart"]:
                            y_options = ["(Count)"] + numeric_cols
                        else:
                            y_options = numeric_cols

                        old_y = st.session_state.get("visual_y_column")
                        y_index = y_options.index(old_y) if old_y in y_options else 0
                        y_col = st.selectbox(
                            "Y-axis / Measure", y_options, index=y_index,
                            key="visual_y_column"
                        ) if y_options else None

                        color_options = ["None"] + [c for c in categorical_cols if c != x_col]
                        old_color = st.session_state.get("visual_color_column", "None")
                        color_index = color_options.index(old_color) if old_color in color_options else 0
                        color_col = st.selectbox(
                            "Colour / Group", color_options, index=color_index,
                            key="visual_color_column"
                        )

                aggregation = st.selectbox(
                    "Aggregation", ["Sum", "Average", "Median", "Minimum", "Maximum", "Count"],
                    key="visual_aggregation"
                )
                sort_order = st.selectbox(
                    "Sort", ["Original order", "Value: highest to lowest", "Value: lowest to highest", "Category: A to Z"],
                    key="visual_sort_order"
                )
                top_n = st.number_input(
                    "Max categories (0 = all)", min_value=0, max_value=500,
                    value=20, step=1, key="visual_top_n"
                )

            with tab_style:
                custom_title = st.text_input(
                    "Chart title", placeholder="My chart title",
                    key="visual_custom_title"
                )
                style_col1, style_col2 = st.columns(2, gap="small")
                with style_col1:
                    x_axis_label = st.text_input(
                        "X-axis label", placeholder="Auto", key="visual_x_axis_label"
                    )
                    show_legend = st.checkbox("Legend", value=True, key="visual_show_legend")
                    show_labels = st.checkbox("Data labels", value=False, key="visual_show_labels")
                with style_col2:
                    y_axis_label = st.text_input(
                        "Y-axis label", placeholder="Auto", key="visual_y_axis_label"
                    )
                    color_theme = st.selectbox(
                        "Palette", ["Purple", "Teal", "Sunset", "Pastel", "Monochrome"],
                        key="visual_color_theme"
                    )

    with preview:
        with st.container(border=True, key="card_chart_compact_preview"):
            st.markdown("**Live preview**")
            chart_height = 420
            try:
                if filtered_df.empty:
                    st.info("No records match the selected filters.")
                elif chart_type == "Correlation Heatmap":
                    if len(heatmap_cols) < 2:
                        st.info("Select at least two numeric columns.")
                    else:
                        corr_data = filtered_df[heatmap_cols].corr()
                        fig = px.imshow(
                            corr_data, text_auto=".2f", aspect="auto",
                            title=custom_title.strip() or "Correlation heatmap",
                            color_continuous_scale="Purples"
                        )
                elif chart_type == "Histogram":
                    fig = px.histogram(
                        filtered_df, x=x_col,
                        color=None if color_col == "None" else color_col,
                        marginal="box",
                        title=custom_title.strip() or f"Distribution of {x_col}"
                    )
                elif chart_type == "Scatter Plot":
                    if not y_col or y_col not in numeric_cols:
                        st.warning("A scatter plot requires numeric X and Y columns.")
                    else:
                        fig = px.scatter(
                            filtered_df, x=x_col, y=y_col,
                            color=None if color_col == "None" else color_col,
                            title=custom_title.strip() or f"{y_col} vs {x_col}"
                        )
                elif chart_type == "Box Plot":
                    if not y_col:
                        st.warning("A box plot requires a numeric measure.")
                    else:
                        fig = px.box(
                            filtered_df, x=x_col if x_col != y_col else None,
                            y=y_col, color=None if color_col == "None" else color_col,
                            title=custom_title.strip() or f"Distribution of {y_col}"
                        )
                elif chart_type in ["Bar Chart", "Line Chart", "Pie Chart"]:
                    measure = y_col if y_col not in ["(Count)", "(Frequency)", None] else None
                    work = filtered_df.copy()
                    work[x_col] = work[x_col].fillna("(Missing)").astype(str)
                    group_col = color_col if color_col != "None" and chart_type != "Pie Chart" else None
                    group_keys = [x_col, group_col] if group_col else [x_col]

                    if measure is None or aggregation == "Count":
                        summary = work.groupby(group_keys, dropna=False).size().reset_index(name="Chart value")
                    else:
                        work[measure] = pd.to_numeric(work[measure], errors="coerce")
                        grouped = work.groupby(group_keys, dropna=False)[measure]
                        agg_map = {
                            "Sum": "sum", "Average": "mean", "Median": "median",
                            "Minimum": "min", "Maximum": "max", "Count": "count"
                        }
                        summary = grouped.agg(agg_map[aggregation]).reset_index()
                        summary = summary.rename(columns={measure: "Chart value"})

                    if sort_order == "Value: highest to lowest":
                        summary = summary.sort_values("Chart value", ascending=False)
                    elif sort_order == "Value: lowest to highest":
                        summary = summary.sort_values("Chart value", ascending=True)
                    elif sort_order == "Category: A to Z":
                        summary = summary.sort_values(x_col, ascending=True)
                    if top_n > 0:
                        summary = summary.head(int(top_n))

                    measure_label = (
                        "Record count" if measure is None or aggregation == "Count"
                        else f"{aggregation} of {measure}"
                    )
                    title = custom_title.strip() or f"{measure_label} by {x_col}"
                    if chart_type == "Bar Chart":
                        fig = px.bar(
                            summary, x=x_col, y="Chart value", color=group_col,
                            title=title, text_auto=".3s" if show_labels else False
                        )
                    elif chart_type == "Line Chart":
                        fig = px.line(
                            summary, x=x_col, y="Chart value", markers=True,
                            color=group_col, title=title
                        )
                        if show_labels:
                            fig.update_traces(
                                mode="lines+markers+text",
                                text=summary["Chart value"].round(2),
                                textposition="top center"
                            )
                    else:
                        fig = px.pie(
                            summary, names=x_col, values="Chart value",
                            title=title, hole=0.35
                        )

                if fig is not None:
                    palettes = {
                        "Purple": ["#8B5CF6", "#A78BFA", "#C4B5FD", "#6D28D9", "#DDD6FE"],
                        "Teal": ["#14B8A6", "#2DD4BF", "#99F6E4", "#0F766E", "#5EEAD4"],
                        "Sunset": ["#F97316", "#EC4899", "#F59E0B", "#EF4444", "#A855F7"],
                        "Pastel": ["#C4B5FD", "#99F6E4", "#FBCFE8", "#FDE68A", "#BFDBFE"],
                        "Monochrome": ["#E5E7EB", "#A1A1AA", "#71717A", "#52525B", "#27272A"]
                    }
                    fig.update_layout(
                        colorway=palettes[color_theme], height=chart_height,
                        title=custom_title.strip() or fig.layout.title.text,
                        xaxis_title=x_axis_label.strip() or (x_col or ""),
                        yaxis_title=y_axis_label.strip() or (
                            "Frequency" if chart_type == "Histogram"
                            else (y_col if y_col not in [None, "(Count)", "(Frequency)"] else "Count")
                        ),
                        showlegend=show_legend
                    )
                    style_fig(fig, height=chart_height)
                    with st.container(key="chart_drag_frame"):
                        st.plotly_chart(
                            fig, width="stretch",
                            config={"displayModeBar": True, "responsive": True}
                        )
                    st.caption("Drag the bottom-right edge of the chart area to adjust its viewing height.")
                    st.download_button(
                        "Download chart (HTML)",
                        data=fig.to_html(full_html=True, include_plotlyjs=True),
                        file_name="customized_data_visualization.html",
                        mime="text/html", width="stretch"
                    )
                    with st.expander("View chart data"):
                        display_data = (
                            filtered_df if chart_type in ["Scatter Plot", "Histogram", "Box Plot"]
                            else (summary if chart_type in ["Bar Chart", "Line Chart", "Pie Chart"] else corr_data)
                        )
                        if display_data is not None:
                            show_resizable_table(display_data, "chart_data", default_height=260, hide_index=True)
            except Exception as e:
                st.error(f"Could not build this chart: {e}")
                st.caption("Check that the selected columns contain suitable data types.")

    with chatcol:
        render_insight_chat(
            df,
            page_context=(
                f"Visualization. Current chart type: {chart_type}. "
                f"Selected columns: {all_columns}. "
                f"Active record filter: {filter_col}."
            ),
            instance_id="visualization"
        )


# ==========================================
# PAGE: EXPORT
# ==========================================

def page_export():
    if not require_data():
        return

    cleaned = st.session_state.cleaned_df

    st.caption(
        f"{len(cleaned):,} rows and {len(cleaned.columns):,} columns, "
        f"including {len(st.session_state.cleaning_history)} "
        f"applied cleaning action(s)."
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True, key="card_export_csv"):
            st.markdown("**CSV file**")
            st.caption("Plain text. Opens in any tool.")

            st.download_button(
                "Download cleaned CSV",
                data=cleaned.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
                type="primary",
                width="stretch"
            )

    with col2:
        with st.container(border=True, key="card_export_xlsx"):
            st.markdown("**Excel workbook**")
            st.caption("Best for sharing with non-technical readers.")

            try:
                excel_buffer = io.BytesIO()
                cleaned.to_excel(excel_buffer, index=False)

                st.download_button(
                    "Download cleaned Excel",
                    data=excel_buffer.getvalue(),
                    file_name="cleaned_dataset.xlsx",
                    mime=(
                        "application/vnd.openxmlformats-"
                        "officedocument.spreadsheetml.sheet"
                    ),
                    type="primary",
                    width="stretch"
                )
            except Exception as e:
                st.error(
                    f"Excel export needs the openpyxl package: {e}"
                )

    render_insight_chat(cleaned, page_context="Export workspace.", instance_id="export")


# ==========================================
# SINGLE-PAGE WORKSPACE
# ==========================================

auto_connect()
render_topbar()
render_dataset_panel()

tab_overview, tab_quality, tab_cleaning, tab_sql, tab_visuals, tab_export = st.tabs([
    "Overview",
    "Data quality",
    "Cleaning",
    "SQL",
    "Charts",
    "Export"
])

with tab_overview:
    page_overview()

with tab_quality:
    page_quality()

with tab_cleaning:
    page_cleaning()

with tab_sql:
    page_sql()

with tab_visuals:
    page_visuals()

with tab_export:
    page_export()


