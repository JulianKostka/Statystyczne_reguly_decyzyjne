"""Lokalna aplikacja dashboardowa Streamlit — analiza płynności finansowej (ECB CES).

Styl wizualny: „Frankfurt Editorial” (inspirowany raportami makroekonomicznymi EBC
oraz dziennikarstwem danych Financial Times / The Economist).
Aplikacja działa w 100% offline na lekkich artefaktach z `artifacts/` (Parquet, Joblib, JSON).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# ------------------------------------------------------------------------------
# Konfiguracja strony i paleta „Frankfurt Editorial”
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="ECB CES — Raport płynności gospodarstw domowych",
    page_icon="💶",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAPER_BG = "#F6F2EB"
IVORY_CARD = "#FFFDF9"
RULE_COLOR = "#DCD3C2"
GRID_COLOR = "#E7DFD2"
INK_NAVY = "#0B1F3A"
SLATE_BLUE = "#2E5A88"
CRIMSON_RISK = "#B83227"
SAGE_SAFE = "#1F6F54"
AMBER_ACCENT = "#A66D1F"
INK_TEXT = "#141413"
MUTED_TEXT = "#5C5852"

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Krytyczne mapowanie kodów EBC na ISO-3 (Grecja: EL -> GRC) oraz polskie nazwy krajów
COUNTRY_ISO3 = {
    "AT": "AUT",
    "BE": "BEL",
    "DE": "DEU",
    "EL": "GRC",
    "ES": "ESP",
    "FI": "FIN",
    "FR": "FRA",
    "IE": "IRL",
    "IT": "ITA",
    "NL": "NLD",
    "PT": "PRT",
}

COUNTRY_NAMES_PL = {
    "AT": "Austria",
    "BE": "Belgia",
    "DE": "Niemcy",
    "EL": "Grecja",
    "ES": "Hiszpania",
    "FI": "Finlandia",
    "FR": "Francja",
    "IE": "Irlandia",
    "IT": "Włochy",
    "NL": "Holandia",
    "PT": "Portugalia",
}

AGE_LABELS = {
    1: "18–34 lata",
    2: "35–54 lata",
    3: "55–70 lat",
    4: "71+ lat",
}

QUINTILE_LABELS = {
    1: "Q1 (najniższy dochód)",
    2: "Q2 (niższy średni)",
    3: "Q3 (średni)",
    4: "Q4 (wyższy średni)",
    5: "Q5 (najwyższy dochód)",
}

EMP_LABELS = {
    1: "Pracujący",
    2: "Bezrobotny",
    3: "Emeryt",
    4: "Inny status",
}

FIN_LABELS = {
    1: "1 — Znacznie gorsza",
    2: "2 — Nieco gorsza",
    3: "3 — Bez zmian",
    4: "4 — Nieco lepsza",
    5: "5 — Znacznie lepsza",
}

CHANGE5_LABELS = {
    -2: "-2 — Znaczny spadek",
    -1: "-1 — Nieznaczny spadek",
    0: "0 — Bez zmian",
    1: "+1 — Nieznaczny wzrost",
    2: "+2 — Znaczny wzrost",
}

ECON_LABELS = {
    -1: "-1 — Spadek gospodarczy",
    0: "0 — Bez zmian / stagnacja",
    1: "+1 — Wzrost gospodarczy",
}

FEATURE_DICTIONARY = [
    ("a0020", "Kraj respondenta (11 państw strefy euro)", "Nominalna (One-Hot)"),
    ("a1010_age_prec", "Grupa wiekowa respondenta (1: 18–34 ... 4: 71+)", "Porządkowa (skalowana)"),
    ("b7040_quintile", "Kwintyl dochodu do dyspozycji (1: Q1 ... 5: Q5)", "Porządkowa (skalowana)"),
    ("emp_status", "Status zatrudnienia (pracujący, bezrobotny, emeryt, inny)", "Nominalna (One-Hot)"),
    ("c3010", "Ocena zmiany sytuacji finansowej w ost. 12 mies. (1–5)", "Porządkowa (skalowana)"),
    ("c3110", "Oczekiwana sytuacja finansowa w kol. 12 mies. (1–5)", "Porządkowa (skalowana)"),
    ("c3210", "Oczekiwana zmiana dochodu netto — skala 5-stopniowa (-2..+2)*", "Jakościowa (przekod. + One-Hot)"),
    ("c1010", "Postrzegana zmiana cen w ost. 12 mies. — jakościowa (-2..+2)", "Jakościowa (przekod. + One-Hot)"),
    ("c1020", "Postrzegana zmiana cen w ost. 12 mies. — ilościowa (%)", "Ilościowa ciągła (Z-score + skal.)"),
    ("c1110", "Oczekiwana zmiana cen w kol. 12 mies. — jakościowa (-2..+2)", "Jakościowa (przekod. + One-Hot)"),
    ("c1120", "Oczekiwana zmiana cen w kol. 12 mies. — ilościowa (%)", "Ilościowa ciągła (Z-score + skal.)"),
    ("c6010", "Dotychczasowe zmiany wydatków gospodarstwa (-2..+2)", "Jakościowa (przekod. + One-Hot)"),
    ("c6110", "Oczekiwane zmiany wydatków gospodarstwa (-2..+2)", "Jakościowa (przekod. + One-Hot)"),
    ("c4010", "Oczekiwania dot. sytuacji gospodarczej w kol. 12 mies. (-1..+1)", "Jakościowa (przekod. + One-Hot)"),
]

SIM_PRESETS = {
    "safe_nl": {
        "sim_country": "NL",
        "sim_age": 4,
        "sim_quintile": 5,
        "sim_emp": 3,
        "sim_c3010": 4,
        "sim_c3110": 4,
        "sim_c3210": 1,
        "sim_c4010": 1,
        "sim_c1010": 1,
        "sim_c1020": 2.0,
        "sim_c1110": 1,
        "sim_c1120": 2.0,
        "sim_c6010": 1,
        "sim_c6110": 1,
    },
    "mid_de": {
        "sim_country": "DE",
        "sim_age": 2,
        "sim_quintile": 3,
        "sim_emp": 1,
        "sim_c3010": 3,
        "sim_c3110": 3,
        "sim_c3210": 1,
        "sim_c4010": 0,
        "sim_c1010": 1,
        "sim_c1020": 3.5,
        "sim_c1110": 1,
        "sim_c1120": 3.0,
        "sim_c6010": 1,
        "sim_c6110": 1,
    },
    "risk_el": {
        "sim_country": "EL",
        "sim_age": 1,
        "sim_quintile": 1,
        "sim_emp": 2,
        "sim_c3010": 1,
        "sim_c3110": 1,
        "sim_c3210": -2,
        "sim_c4010": -1,
        "sim_c1010": 2,
        "sim_c1020": 25.0,
        "sim_c1110": 2,
        "sim_c1120": 20.0,
        "sim_c6010": 2,
        "sim_c6110": 2,
    },
}

# ------------------------------------------------------------------------------
# System stylistyczny CSS „Frankfurt Editorial” (Google Fonts + mikroanimacje)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {
        --paper: #F6F2EB;
        --ivory: #FFFDF9;
        --rule: #DCD3C2;
        --ink: #0B1F3A;
        --slate: #2E5A88;
        --crimson: #B83227;
        --sage: #1F6F54;
        --text: #141413;
        --muted: #5C5852;
    }

    @keyframes editorialFadeUp {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes calmPulse {
        0%, 100% { opacity: 1; }
        50%      { opacity: 0.35; }
    }

    /* Ukrycie zbędnego chromu Streamlit przy zachowaniu przycisku zwijania panelu bocznego */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    div[data-testid="stAppDeployButton"] { display: none; }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 2.75rem;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text);
        font-variant-numeric: tabular-nums;
    }

    .stApp {
        background-color: var(--paper);
    }

    .block-container {
        max-width: 1260px;
        padding-top: 3.35rem !important;
        padding-bottom: 3rem;
        animation: editorialFadeUp 0.42s cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* Panel boczny (Sidebar) w stylu Frankfurt Editorial */
    section[data-testid="stSidebar"] {
        background-color: #EFE9DE !important;
        border-right: 1px solid var(--rule);
    }

    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .ed-side-brand {
        border-top: 3px solid var(--ink);
        border-bottom: 1px solid var(--rule);
        padding: 0.75rem 0 0.85rem 0;
        margin-bottom: 1.1rem;
    }

    .ed-side-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--crimson);
        font-weight: 600;
        margin-bottom: 0.25rem;
    }

    .ed-side-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.32rem;
        font-weight: 600;
        line-height: 1.18;
        color: var(--ink);
    }

    .ed-side-sub {
        font-family: 'Newsreader', Georgia, serif;
        font-style: italic;
        font-size: 0.86rem;
        color: var(--muted);
        margin-top: 0.25rem;
    }

    .ed-side-section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--muted);
        margin: 0.4rem 0 0.55rem 0.2rem;
    }

    /* Zakładki nawigacyjne w panelu bocznym */
    section[data-testid="stSidebar"] .stButton {
        margin-bottom: 0.32rem;
    }

    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.68rem 0.85rem !important;
        border-radius: 3px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em;
        transition: all 0.18s ease !important;
    }

    section[data-testid="stSidebar"] .stButton > button p {
        text-align: left !important;
        width: 100%;
    }

    /* Nieaktywna zakładka w sidebarze */
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent !important;
        color: #3D3A35 !important;
        border: 1px solid transparent !important;
        border-left: 3px solid transparent !important;
        box-shadow: none !important;
    }

    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: rgba(255, 253, 249, 0.72) !important;
        color: var(--ink) !important;
        border-color: var(--rule) !important;
        border-left: 3px solid #9A8F7E !important;
        transform: translateX(2px);
    }

    /* Aktywna zakładka w sidebarze */
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: var(--ivory) !important;
        color: var(--ink) !important;
        font-weight: 700 !important;
        border: 1px solid var(--rule) !important;
        border-left: 4px solid var(--crimson) !important;
        box-shadow: 0 2px 6px rgba(11, 31, 58, 0.06) !important;
    }

    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background-color: var(--ivory) !important;
        color: var(--ink) !important;
        border-left: 4px solid var(--crimson) !important;
        transform: none;
    }

    .ed-side-meta {
        margin-top: 1.35rem;
        padding: 0.85rem 0.9rem;
        background: var(--ivory);
        border: 1px solid var(--rule);
        border-top: 2px solid var(--ink);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        line-height: 1.65;
        color: var(--muted);
    }

    .ed-side-meta strong {
        color: var(--ink);
    }

    /* Nagłówki szeryfowe (Newsreader) */
    h1, h2, h3, .ed-serif {
        font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.015em;
    }

    /* Winieta redakcyjna (Masthead) */
    .ed-masthead {
        border-top: 3px solid var(--ink);
        border-bottom: 1px solid var(--rule);
        padding: 0.6rem 0;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--muted);
    }

    .ed-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        color: var(--ink);
        font-weight: 600;
    }

    .ed-status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: var(--sage);
        display: inline-block;
        animation: calmPulse 2.4s ease-in-out infinite;
    }

    .ed-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: clamp(1.9rem, 3vw, 2.65rem);
        font-weight: 600;
        line-height: 1.12;
        color: var(--ink);
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }

    .ed-deck {
        font-family: 'Newsreader', Georgia, serif;
        font-style: italic;
        font-size: 1.12rem;
        line-height: 1.45;
        color: var(--muted);
        margin: 0 0 1.35rem 0;
        max-width: 920px;
    }

    /* Asymetryczny pas KPI w stylu Financial Times */
    .ed-kpi-strip {
        background: var(--ivory);
        border: 1px solid var(--rule);
        border-top: 2px solid var(--ink);
        display: grid;
        grid-template-columns: 1.45fr 1fr 1fr 1.1fr;
        margin-bottom: 1.65rem;
        animation: editorialFadeUp 0.48s cubic-bezier(0.22, 1, 0.36, 1);
    }

    @media (max-width: 960px) {
        .ed-kpi-strip {
            grid-template-columns: 1fr 1fr;
        }
    }

    .ed-kpi-cell {
        padding: 1.05rem 1.25rem;
        border-right: 1px solid var(--rule);
        transition: background-color 0.2s ease;
    }

    .ed-kpi-cell:last-child {
        border-right: none;
    }

    .ed-kpi-cell:hover {
        background-color: #FBF8F1;
    }

    .ed-kpi-lead {
        background: linear-gradient(135deg, #FFFDF9 0%, #FBF5EC 100%);
    }

    .ed-kpi-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
        margin-bottom: 0.35rem;
    }

    .ed-kpi-value {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.05rem;
        font-weight: 600;
        line-height: 1.08;
        color: var(--ink);
        margin-bottom: 0.3rem;
    }

    .ed-kpi-lead .ed-kpi-value {
        font-size: 2.35rem;
        color: var(--crimson);
    }

    .ed-kpi-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: var(--muted);
    }

    .ed-kpi-sub strong {
        color: var(--ink);
        font-weight: 600;
    }

    .ed-kpi-sub.pos {
        color: var(--sage);
        font-weight: 500;
    }

    /* Minimalistyczna belka zakładek z animowanym dolnym podkreśleniem */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.2rem;
        border-bottom: 1px solid var(--rule);
        padding-bottom: 0;
        margin-bottom: 1.25rem;
        background: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.84rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        color: var(--muted);
        padding: 0.65rem 1.05rem 0.72rem 1.05rem;
        background: transparent;
        border-radius: 0;
        transition: color 0.2s ease, background-color 0.2s ease;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: var(--ink);
        background-color: rgba(11, 31, 58, 0.04);
    }

    .stTabs [aria-selected="true"] {
        color: var(--ink) !important;
        background-color: transparent !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        background-color: var(--crimson) !important;
        height: 2.5px !important;
    }

    .stTabs [data-baseweb="tab-panel"] {
        animation: editorialFadeUp 0.32s cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* Karty kontenerów Streamlit w estetyce hairline ivory */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--ivory);
        border: 1px solid var(--rule) !important;
        border-radius: 3px !important;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #B9AD98 !important;
    }

    /* Metryki natywne wewnątrz zakładek */
    div[data-testid="stMetricLabel"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--muted) !important;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'Newsreader', Georgia, serif !important;
        font-size: 1.75rem !important;
        font-weight: 600 !important;
        color: var(--ink) !important;
    }

    /* Bloki redakcyjne (Callout) */
    .ed-callout {
        background: var(--ivory);
        border: 1px solid var(--rule);
        border-left: 3.5px solid var(--ink);
        padding: 0.95rem 1.15rem;
        margin: 0.75rem 0 1.15rem 0;
        font-size: 0.92rem;
        line-height: 1.55;
        color: var(--text);
    }

    .ed-callout.risk {
        border-left-color: var(--crimson);
        background: #FDF7F6;
    }

    .ed-callout.safe {
        border-left-color: var(--sage);
        background: #F4FAF7;
    }

    .ed-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: var(--crimson);
        font-weight: 600;
        margin-bottom: 0.2rem;
    }

    .ed-section-head {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--ink);
        margin: 0 0 0.35rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid var(--rule);
    }

    .ed-subhead {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.18rem;
        font-weight: 600;
        color: var(--ink);
        margin: 0.5rem 0 0.4rem 0;
    }

    .ed-note-card {
        background: var(--ivory);
        border: 1px solid var(--rule);
        border-top: 2px solid var(--ink);
        padding: 0.95rem 1.05rem;
        height: 100%;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .ed-note-card:hover {
        transform: translateY(-2px);
        border-color: var(--ink);
    }

    .ed-note-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: var(--crimson);
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }

    .ed-note-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--ink);
        margin-bottom: 0.35rem;
    }

    .ed-note-body {
        font-size: 0.87rem;
        line-height: 1.5;
        color: var(--muted);
    }

    /* Przyciski presetów (CTA w stylu redakcyjnym — tylko w głównej kolumnie) */
    section[data-testid="stMain"] .stButton > button {
        background-color: var(--ivory);
        color: var(--ink);
        border: 1px solid var(--ink);
        border-radius: 2px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 0.5rem 0.9rem;
        transition: all 0.18s ease;
        width: 100%;
    }

    section[data-testid="stMain"] .stButton > button:hover {
        background-color: var(--ink);
        color: var(--ivory);
        border-color: var(--ink);
        transform: translateY(-1px);
    }

    /* Wymuszenie czytelnych kolorów tekstu i widgetów (odporność na Dark Mode przeglądarki) */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] label p,
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li {
        color: var(--text) !important;
    }

    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
    }

    /* Jasne, redakcyjne pola Selectbox / Multiselect (niezależnie od trybu ciemnego systemu) */
    div[data-baseweb="select"] > div {
        background-color: var(--ivory) !important;
        border: 1px solid var(--rule) !important;
        color: var(--text) !important;
    }

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input {
        color: var(--text) !important;
    }

    div[data-baseweb="select"] svg {
        fill: var(--ink) !important;
    }

    /* Eleganckie pigułki krajów w multiselect (granat EBC zamiast jaskrawej czerwieni) */
    span[data-baseweb="tag"] {
        background-color: var(--ink) !important;
        color: var(--ivory) !important;
        border-radius: 2px !important;
    }

    span[data-baseweb="tag"] span,
    span[data-baseweb="tag"] svg {
        color: var(--ivory) !important;
        fill: var(--ivory) !important;
    }

    /* Menu rozwijane selectboxa */
    ul[data-baseweb="menu"],
    div[data-baseweb="popover"] > div {
        background-color: var(--ivory) !important;
        color: var(--text) !important;
        border: 1px solid var(--rule) !important;
    }

    ul[data-baseweb="menu"] li {
        color: var(--text) !important;
    }

    ul[data-baseweb="menu"] li:hover {
        background-color: #EFE9DE !important;
    }

    /* Wartości suwaków */
    div[data-testid="stSlider"] [data-testid="stTickBarMin"],
    div[data-testid="stSlider"] [data-testid="stTickBarMax"],
    div[data-testid="stSliderThumbValue"] {
        color: var(--ink) !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Expander w estetyce papierowej */
    details[data-testid="stExpander"] {
        background: var(--ivory);
        border: 1px solid var(--rule);
        border-radius: 3px;
        color: var(--text) !important;
    }

    details[data-testid="stExpander"] summary,
    details[data-testid="stExpander"] summary p {
        color: var(--ink) !important;
        font-weight: 600;
    }

    hr {
        border-color: var(--rule) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Funkcje pomocnicze i ładowanie artefaktów z cache
# ------------------------------------------------------------------------------
def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100:.{decimals}f}%".replace(".", ",")


def fmt_num(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def style_plotly(fig: go.Figure, height: int | None = None, top_margin: int = 66) -> go.Figure:
    """Spójny, redakcyjny styl wykresów Plotly (w pełni odporny na Dark Mode)."""
    fig.update_layout(
        template="plotly_white",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK_TEXT, size=12),
        title=dict(
            font=dict(family="Newsreader, Georgia, serif", size=17, color=INK_NAVY),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        legend=dict(
            font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=INK_TEXT),
        ),
        margin=dict(l=14, r=32, t=top_margin, b=28),
        hoverlabel=dict(
            bgcolor=IVORY_CARD,
            bordercolor=INK_NAVY,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=INK_TEXT),
        ),
    )
    fig.update_xaxes(
        tickfont=dict(color=INK_TEXT, size=11),
        title_font=dict(color=INK_TEXT, size=12),
    )
    fig.update_yaxes(
        tickfont=dict(color=INK_TEXT, size=11),
        title_font=dict(color=INK_TEXT, size=12),
    )
    if height is not None:
        fig.update_layout(height=height)
    return fig


def pretty_feature_name(raw_name: str) -> str:
    """Zamienia techniczną nazwę cechy z ColumnTransformer na opisową etykietę po polsku."""
    direct = {
        "b7040_quintile": "Kwintyl dochodu (b7040_quintile)",
        "c3010": "Sytuacja fin. ost. 12 mies. (c3010)",
        "c3110": "Oczekiwana sytuacja fin. (c3110)",
        "a1010_age_prec": "Grupa wiekowa (a1010_age_prec)",
        "c1020": "Postrzegana inflacja % (c1020)",
        "c1120": "Oczekiwana inflacja % (c1120)",
    }
    if raw_name in direct:
        return direct[raw_name]

    if raw_name.startswith("a0020_"):
        code = raw_name.split("_", 1)[1]
        return f"Kraj: {COUNTRY_NAMES_PL.get(code, code)} ({raw_name})"
    if raw_name.startswith("emp_status_"):
        code = int(raw_name.split("_")[-1])
        return f"Status: {EMP_LABELS.get(code, code)} ({raw_name})"

    prefixes = {
        "c1010_": ("Postrz. ceny", CHANGE5_LABELS),
        "c1110_": ("Oczek. ceny", CHANGE5_LABELS),
        "c3210_": ("Oczek. dochód", CHANGE5_LABELS),
        "c6010_": ("Wydatki ost. 12m", CHANGE5_LABELS),
        "c6110_": ("Wydatki kol. 12m", CHANGE5_LABELS),
        "c4010_": ("Gospodarka", ECON_LABELS),
    }
    for pref, (label, mapping) in prefixes.items():
        if raw_name.startswith(pref):
            code = int(raw_name[len(pref):])
            short_desc = mapping.get(code, str(code)).split("—")[-1].strip()
            return f"{label}: {short_desc} ({raw_name})"

    return raw_name


def apply_sim_preset(preset_key: str) -> None:
    """Callback ustawiający w session_state jeden z gotowych profili symulatora."""
    for state_key, val in SIM_PRESETS[preset_key].items():
        st.session_state[state_key] = val


@st.cache_data(show_spinner=False)
def load_clean_data() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "ces_clean.parquet")


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "test_predictions.parquet")


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_xgb_model():
    return joblib.load(ARTIFACTS_DIR / "best_xgb.joblib")


@st.cache_resource(show_spinner=False)
def load_kmeans_pipeline():
    return joblib.load(ARTIFACTS_DIR / "kmeans_pipeline.joblib")


# Weryfikacja artefaktów
required_files = [
    "ces_clean.parquet",
    "test_predictions.parquet",
    "metrics.json",
    "best_xgb.joblib",
    "kmeans_pipeline.joblib",
]
missing_files = [f for f in required_files if not (ARTIFACTS_DIR / f).exists()]
if missing_files:
    st.error(
        "Brak wygenerowanych artefaktów w katalogu `artifacts/`: "
        + ", ".join(missing_files)
        + ". Sprawdź kompletność plików w katalogu `artifacts/`."
    )
    st.stop()

df_clean = load_clean_data()
preds_df = load_test_predictions()
metrics = load_metrics()
best_xgb = load_xgb_model()
kmeans_pipe = load_kmeans_pipeline()

meta = metrics["dataset_meta"]
models_summary = metrics["models_summary"]
winner_name = metrics["winner_model"]
winner_row = next(m for m in models_summary if m["model"] == winner_name)
clusters_meta = metrics["clusters"]
schema = metrics["feature_schema"]

# Inicjalizacja domyślnego stanu formularza symulatora (profil referencyjny Niemcy Q3)
for k_init, v_init in SIM_PRESETS["mid_de"].items():
    if k_init not in st.session_state:
        st.session_state[k_init] = v_init

# ------------------------------------------------------------------------------
# Winieta redakcyjna (Masthead) i asymetryczny pas 4 wskaźników KPI
# ------------------------------------------------------------------------------
diff_auc = winner_row["test_auc"] - winner_row["cv_auc_mean"]
st.markdown(
    f"""
    <div class="ed-masthead">
        <span>EUROPEJSKI BANK CENTRALNY · CONSUMER EXPECTATIONS SURVEY · {meta['round_label'].upper()} (A0030 = {meta['round_code']})</span>
        <span class="ed-status-pill"><span class="ed-status-dot"></span>ARTEFAKTY OFFLINE · STATYSTYCZNE REGUŁY DECYZYJNE</span>
    </div>
    <h1 class="ed-title">Odporność płynnościowa gospodarstw domowych w strefie euro</h1>
    <p class="ed-deck">
        Analiza przekrojowa i modele predykcyjne wykrywające gospodarstwa bez bufora finansowego
        na pokrycie nieoczekiwanego wydatku — na podstawie mikrodanych z 11 państw strefy euro.
    </p>
    <div class="ed-kpi-strip">
        <div class="ed-kpi-cell ed-kpi-lead">
            <div class="ed-kpi-label">Brak bufora płynności (klasa 1)</div>
            <div class="ed-kpi-value">{fmt_pct(meta['illiquid_rate_clean'], 2)}</div>
            <div class="ed-kpi-sub"><strong>{fmt_int(meta['illiquid_count_clean'])}</strong> z {fmt_int(meta['clean_rows'])} gospodarstw</div>
        </div>
        <div class="ed-kpi-cell">
            <div class="ed-kpi-label">Próba po czyszczeniu</div>
            <div class="ed-kpi-value">{fmt_int(meta['clean_rows'])}</div>
            <div class="ed-kpi-sub">-{fmt_int(meta['rows_removed_outliers'])} outlierów Z-score ({str(meta['outliers_pct']).replace('.', ',')}%)</div>
        </div>
        <div class="ed-kpi-cell">
            <div class="ed-kpi-label">Zasięg geograficzny</div>
            <div class="ed-kpi-value">{meta['n_countries']} krajów</div>
            <div class="ed-kpi-sub">Strefa euro · 14 cech predykcyjnych</div>
        </div>
        <div class="ed-kpi-cell">
            <div class="ed-kpi-label">Najlepszy model ({winner_name})</div>
            <div class="ed-kpi-value">AUC {fmt_num(winner_row['test_auc'], 4)}</div>
            <div class="ed-kpi-sub pos">{diff_auc:+.4f} vs 5-fold CV ({fmt_num(winner_row['cv_auc_mean'], 4)})</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# Panel boczny (Sidebar) — nawigacja sekcji w stylu Frankfurt Editorial
# ------------------------------------------------------------------------------
NAV_SECTIONS = [
    ("overview", "01 · Przegląd i Dane"),
    ("eda", "02 · Eksploracja (EDA)"),
    ("clusters", "03 · Segmentacja (K-Means)"),
    ("models", "04 · Modele i Ewaluacja"),
    ("sim", "05 · Symulator ryzyka"),
]

if "active_section" not in st.session_state:
    st.session_state["active_section"] = "overview"


def _set_section(sec_key: str) -> None:
    st.session_state["active_section"] = sec_key


with st.sidebar:
    st.markdown(
        f"""
        <div class="ed-side-brand">
            <div class="ed-side-kicker">ECB CES · {meta['round_label']}</div>
            <div class="ed-side-title">Raport płynności gospodarstw</div>
            <div class="ed-side-sub">Statystyczne reguły decyzyjne</div>
        </div>
        <div class="ed-side-section-label">Spis sekcji</div>
        """,
        unsafe_allow_html=True,
    )

    for sec_key, sec_label in NAV_SECTIONS:
        is_active = st.session_state["active_section"] == sec_key
        st.button(
            sec_label,
            key=f"nav_{sec_key}",
            type="primary" if is_active else "secondary",
            on_click=_set_section,
            args=(sec_key,),
            width="stretch",
        )

    st.markdown(
        f"""
        <div class="ed-side-meta">
            <div><strong>PRÓBA:</strong> {fmt_int(meta['clean_rows'])} obs.</div>
            <div><strong>ZASIĘG:</strong> {meta['n_countries']} krajów strefy euro</div>
            <div><strong>KLASA 1:</strong> {fmt_pct(meta['illiquid_rate_clean'], 2)}</div>
            <div><strong>MODEL:</strong> {winner_name} (AUC {fmt_num(winner_row['test_auc'], 4)})</div>
            <div style="margin-top:0.35rem; color:{SAGE_SAFE};">● TRYB OFFLINE (PARQUET/JOBLIB)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

active_section = st.session_state["active_section"]

# ==============================================================================
# ZAKŁADKA 01: PRZEGLĄD I DANE
# ==============================================================================
if active_section == "overview":
    st.markdown('<div class="ed-kicker">Sekcja 01 · Kontekst badania i mapa geograficzna</div>', unsafe_allow_html=True)
    st.markdown('<div class="ed-section-head">Geografia wrażliwości płynnościowej w strefie euro</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="ed-callout">
            <strong>Pytanie badawcze:</strong> <em>Czy na podstawie cech społeczno-ekonomicznych respondentów,
            oceny sytuacji finansowej ich gospodarstw domowych oraz oczekiwań ekonomicznych można skutecznie
            przewidzieć deklarowany brak zdolności do pokrycia nieoczekiwanego wydatku?</em><br><br>
            <strong>Konstrukcja zmiennej celu (<code>c7010</code> → <code>brak_plynnosci</code>):</strong>
            W surowym pliku ECB CES wartość <code>1</code> oznacza posiadanie płynności, a <code>0</code> jej brak.
            W projekcie odwrócono kodowanie tak, aby klasą pozytywną (<code>1</code>) był <strong>brak możliwości
            pokrycia nieoczekiwanego wydatku</strong> (25,35% oczyszczonej próby). Umożliwia to bezpośrednią ocenę
            czułości (<em>Recall</em>), precyzji i pola pod krzywą ROC w identyfikacji gospodarstw zagrożonych.
        </div>
        """,
        unsafe_allow_html=True,
    )

    country_stats = (
        df_clean.groupby("a0020")["brak_plynnosci"]
        .agg(odsetek="mean", n="size")
        .reset_index()
    )
    country_stats["iso3"] = country_stats["a0020"].map(COUNTRY_ISO3)
    country_stats["kraj_pl"] = country_stats["a0020"].map(COUNTRY_NAMES_PL)
    country_stats["odsetek_pct"] = (country_stats["odsetek"] * 100).round(1)
    country_stats["etykieta"] = (
        country_stats["kraj_pl"]
        + " ("
        + country_stats["a0020"]
        + ", n="
        + country_stats["n"].astype(str)
        + ")"
    )

    col_map, col_rank = st.columns([1.3, 1.0], gap="large")

    with col_map:
        with st.container(border=True):
            fig_map = px.choropleth(
                country_stats,
                locations="iso3",
                locationmode="ISO-3",
                color="odsetek_pct",
                scope="europe",
                color_continuous_scale=["#EFE8DC", "#7AA0C4", INK_NAVY, CRIMSON_RISK],
                range_color=[14, 54],
                custom_data=["kraj_pl", "a0020", "odsetek_pct", "n"],
                labels={"odsetek_pct": "Brak płynności (%)"},
                title="Mapa odsetka braku płynności (11 krajów strefy euro)",
            )
            fig_map.update_traces(
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    "Brak płynności: <b>%{customdata[2]:.1f}%</b><br>"
                    "Respondenci: %{customdata[3]:,}<extra></extra>"
                ),
                marker_line_color=IVORY_CARD,
                marker_line_width=1.2,
            )
            fig_map.update_geos(
                scope="europe",
                showframe=False,
                showcoastlines=True,
                coastlinecolor="#C9BEA9",
                landcolor="#EBE4D7",
                bgcolor="rgba(0,0,0,0)",
                lonaxis_range=[-11, 31],
                lataxis_range=[34.5, 70.5],
            )
            fig_map.update_coloraxes(
                colorbar=dict(
                    title=dict(text="Odsetek (%)", font=dict(color=INK_TEXT)),
                    tickfont=dict(color=INK_TEXT),
                    thickness=12,
                    len=0.72,
                    outlinewidth=0,
                )
            )
            st.plotly_chart(style_plotly(fig_map, height=460), width="stretch", theme=None)

    with col_rank:
        with st.container(border=True):
            country_sorted = country_stats.sort_values("odsetek_pct", ascending=True)
            mean_pct = meta["illiquid_rate_clean"] * 100
            bar_colors = [
                CRIMSON_RISK if v >= mean_pct else INK_NAVY
                for v in country_sorted["odsetek_pct"]
            ]
            fig_rank = go.Figure(
                go.Bar(
                    x=country_sorted["odsetek_pct"],
                    y=country_sorted["etykieta"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:.1f}%".replace(".", ",") for v in country_sorted["odsetek_pct"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11),
                    customdata=country_sorted[["kraj_pl", "a0020", "n"]],
                    hovertemplate=(
                        "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                        "Brak płynności: <b>%{x:.1f}%</b><br>"
                        "Liczebność: %{customdata[2]:,}<extra></extra>"
                    ),
                )
            )
            fig_rank.add_vline(
                x=mean_pct,
                line_dash="dot",
                line_color=CRIMSON_RISK,
                line_width=2,
            )
            fig_rank.add_annotation(
                x=mean_pct,
                y=1.06,
                yref="paper",
                text=f"Średnia: {mean_pct:.1f}%".replace(".", ","),
                showarrow=False,
                xanchor="left",
                xshift=4,
                font=dict(family="JetBrains Mono, monospace", size=11, color=CRIMSON_RISK),
            )
            fig_rank.update_layout(
                title="Ranking krajów — odsetek braku płynności",
                xaxis_title="Odsetek braku płynności (%)",
                yaxis_title="",
                xaxis=dict(range=[0, 64], showgrid=True, gridcolor=GRID_COLOR, zeroline=False),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(style_plotly(fig_rank, height=460, top_margin=72), width="stretch", theme=None)

    with st.expander("Proces czyszczenia danych, filtracja Z-score i słownik 14 cech", expanded=False):
        c1, c2 = st.columns([1.15, 1.0], gap="large")
        with c1:
            st.markdown(
                f"""
                **Kluczowe etapy przygotowania danych:**
                * **Filtracja przekrojowa:** z pełnego pliku za 2025 r. ({fmt_int(meta['raw_rows_2025'])} wierszy,
                  {meta['raw_cols_2025']} kolumn) wybrano rundę grudniową (`a0030 == 72`,
                  **{fmt_int(meta['dec_rows_before_zscore'])}** unikalnych respondentów, 0 duplikatów).
                * **Braki i kody specjalne:** potwierdzono 0 braków `NaN` oraz 0 kodów specjalnych (`-999`, `-777`);
                  `SimpleImputer` zachowano w potoku ML jako zabezpieczenie produkcyjne.
                * **Weryfikacja typów i korekta skal:** wykryto, że `c3210` w surowym CSV jest zmienną jakościową
                  (5 kodów), a 6 zmiennych kierunkowych (`c1010`, `c1110`, `c3210`, `c6010`, `c6110`, `c4010`)
                  ma zaburzoną numerację kodów — przekodowano je na logiczną skalę ekonomiczną (`-2..+2` / `-1..+1`)
                  oraz zakodowano przez **One-Hot** w `ColumnTransformer`.
                * **Wartości odstające (Z-score `|z| <= {meta['z_threshold']}`):** dla zmiennych ciągłych `c1020`
                  i `c1120` odfiltrowano **{fmt_int(meta['rows_removed_outliers'])}** skrajnych obserwacji
                  (**{str(meta['outliers_pct']).replace('.', ',')}%** próby).
                """
            )
        with c2:
            st.markdown("**Wpływ filtracji Z-score na zmienne ilościowe (`c1020`, `c1120`):**")
            z_rows = []
            for col_name in ["c1020", "c1120"]:
                b = meta["before_zscore_stats"][col_name]
                a = meta["after_zscore_stats"][col_name]
                z_rows.append(
                    {
                        "Zmienna": col_name,
                        "Min (przed → po)": f"{b['min']} → {a['min']}",
                        "Max (przed → po)": f"{b['max']} → {a['max']}",
                        "Średnia (przed → po)": f"{b['mean']} → {a['mean']}",
                        "Std (przed → po)": f"{b['std']} → {a['std']}",
                    }
                )
            st.dataframe(pd.DataFrame(z_rows), width="stretch", hide_index=True)

        st.markdown("**Słownik 14 zmiennych objaśniających:**")
        dict_df = pd.DataFrame(
            FEATURE_DICTIONARY, columns=["Zmienna", "Znaczenie merytoryczne", "Typ i przetwarzanie"]
        )
        st.dataframe(dict_df, width="stretch", hide_index=True)

        st.markdown("**Podgląd oczyszczonego zbioru (`ces_clean.parquet`):**")
        country_filter_prev = st.selectbox(
            "Filtruj podgląd według kraju:",
            options=["Wszystkie kraje"] + meta["countries"],
            format_func=lambda c: c if c == "Wszystkie kraje" else f"{COUNTRY_NAMES_PL[c]} ({c})",
            key="overview_country_preview",
        )
        prev_df = (
            df_clean
            if country_filter_prev == "Wszystkie kraje"
            else df_clean.loc[df_clean["a0020"] == country_filter_prev]
        )
        st.dataframe(prev_df.head(100), width="stretch", hide_index=True)


# ==============================================================================
# ZAKŁADKA 02: EKSPLORACJA (EDA)
# ==============================================================================
elif active_section == "eda":
    st.markdown('<div class="ed-kicker">Sekcja 02 · Analiza eksploracyjna</div>', unsafe_allow_html=True)
    st.markdown('<div class="ed-section-head">Determinanty braku bufora płynności w przekroju cech</div>', unsafe_allow_html=True)

    all_countries = meta["countries"]
    selected_countries = st.multiselect(
        "Zakres geograficzny analizy (wszystkie wykresy poniżej aktualizują się na żywo):",
        options=all_countries,
        default=all_countries,
        format_func=lambda c: f"{COUNTRY_NAMES_PL[c]} ({c})",
    )

    if not selected_countries:
        st.warning("Wybierz co najmniej jeden kraj powyżej, aby wyświetlić analizę eksploracyjną.")
    else:
        eda_sub = df_clean.loc[df_clean["a0020"].isin(selected_countries)].copy()
        sub_n = len(eda_sub)
        sub_mean = float(eda_sub["brak_plynnosci"].mean())

        st.markdown(
            f"""
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:{MUTED_TEXT};
                        margin-bottom:0.85rem; padding-bottom:0.5rem; border-bottom:1px dashed {RULE_COLOR};">
                AKTYWNA PODPRÓBA: <strong style="color:{INK_NAVY};">{fmt_int(sub_n)}</strong> RESPONDENTÓW
                · KRAJE: <strong style="color:{INK_NAVY};">{len(selected_countries)}/11</strong>
                · ŚREDNI BRAK PŁYNNOŚCI: <strong style="color:{CRIMSON_RISK};">{fmt_pct(sub_mean, 2)}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        eda_feature_options = {
            "Kwintyl dochodu (b7040_quintile)": ("b7040_quintile", QUINTILE_LABELS, [1, 2, 3, 4, 5]),
            "Status zatrudnienia (emp_status)": ("emp_status", EMP_LABELS, None),
            "Grupa wiekowa (a1010_age_prec)": ("a1010_age_prec", AGE_LABELS, [1, 2, 3, 4]),
            "Ocena sytuacji fin. — ost. 12 mies. (c3010)": ("c3010", FIN_LABELS, [1, 2, 3, 4, 5]),
            "Oczekiwana sytuacja fin. — kol. 12 mies. (c3110)": ("c3110", FIN_LABELS, [1, 2, 3, 4, 5]),
            "Oczekiwana zmiana dochodu netto (c3210)": ("c3210", CHANGE5_LABELS, [-2, -1, 0, 1, 2]),
            "Dotychczasowe zmiany wydatków (c6010)": ("c6010", CHANGE5_LABELS, [-2, -1, 0, 1, 2]),
            "Oczekiwane zmiany wydatków (c6110)": ("c6110", CHANGE5_LABELS, [-2, -1, 0, 1, 2]),
            "Oczekiwania gospodarcze (c4010)": ("c4010", ECON_LABELS, [-1, 0, 1]),
        }

        col_eda_left, col_eda_right = st.columns([1.15, 1.0], gap="large")

        with col_eda_left:
            with st.container(border=True):
                chosen_label = st.selectbox(
                    "Zmienna jakościowa / porządkowa:",
                    options=list(eda_feature_options.keys()),
                    index=0,
                )
                col_key, lbl_map, fixed_order = eda_feature_options[chosen_label]

                grp = eda_sub.groupby(col_key)["brak_plynnosci"].agg(odsetek="mean", n="size").reset_index()
                if fixed_order is not None:
                    order_rank = {v: i for i, v in enumerate(fixed_order)}
                    grp["sort_idx"] = grp[col_key].map(order_rank)
                    grp = grp.sort_values("sort_idx", ascending=True)
                else:
                    grp = grp.sort_values("odsetek", ascending=True)

                grp["odsetek_pct"] = (grp["odsetek"] * 100).round(1)
                grp["kat_full"] = grp[col_key].map(lbl_map)
                grp["kat_lbl"] = (
                    grp["kat_full"] + "<br><span style='font-size:10px;color:#5C5852;'>(n="
                    + grp["n"].apply(fmt_int) + ")</span>"
                )

                bar_cols = [
                    CRIMSON_RISK if v >= sub_mean * 100 else INK_NAVY for v in grp["odsetek_pct"]
                ]
                fig_cat = go.Figure(
                    go.Bar(
                        x=grp["odsetek_pct"],
                        y=grp["kat_lbl"],
                        orientation="h",
                        marker_color=bar_cols,
                        text=[f"{v:.1f}%".replace(".", ",") for v in grp["odsetek_pct"]],
                        textposition="outside",
                        textfont=dict(family="JetBrains Mono, monospace", size=11),
                        customdata=grp[["kat_full", "n"]],
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>Brak płynności: <b>%{x:.1f}%</b><br>"
                            "Liczebność: %{customdata[1]:,}<extra></extra>"
                        ),
                    )
                )
                fig_cat.add_vline(
                    x=sub_mean * 100,
                    line_dash="dot",
                    line_color=CRIMSON_RISK,
                    line_width=2,
                )
                fig_cat.add_annotation(
                    x=sub_mean * 100,
                    y=1.06,
                    yref="paper",
                    text=f"Średnia podpróby: {sub_mean * 100:.1f}%".replace(".", ","),
                    showarrow=False,
                    xanchor="left",
                    xshift=4,
                    font=dict(family="JetBrains Mono, monospace", size=11, color=CRIMSON_RISK),
                )
                fig_cat.update_layout(
                    title=f"Ryzyko według kategorii — {chosen_label}",
                    xaxis_title="Odsetek braku płynności (%)",
                    yaxis_title="",
                    xaxis=dict(
                        range=[0, max(65, float(grp["odsetek_pct"].max()) + 14)],
                        showgrid=True,
                        gridcolor=GRID_COLOR,
                        zeroline=False,
                    ),
                    yaxis=dict(showgrid=False),
                )
                st.plotly_chart(style_plotly(fig_cat, height=440, top_margin=72), width="stretch", theme=None)

        with col_eda_right:
            with st.container(border=True):
                infl_choice = st.radio(
                    "Zmienna inflacyjna (ilościowa):",
                    options=["Postrzegana inflacja (c1020)", "Oczekiwana inflacja (c1120)"],
                    horizontal=True,
                )
                infl_col = "c1020" if "c1020" in infl_choice else "c1120"

                hist_df = eda_sub[[infl_col, "brak_plynnosci"]].copy()
                hist_df["Klasa"] = hist_df["brak_plynnosci"].map(
                    {0: "0: Płynność", 1: "1: Brak płynności"}
                )

                fig_hist = px.histogram(
                    hist_df,
                    x=infl_col,
                    color="Klasa",
                    category_orders={"Klasa": ["0: Płynność", "1: Brak płynności"]},
                    color_discrete_map={"0: Płynność": SLATE_BLUE, "1: Brak płynności": CRIMSON_RISK},
                    nbins=40,
                    histnorm="probability density",
                    barmode="overlay",
                    opacity=0.55,
                    title=f"Rozkład gęstości — {infl_choice}",
                    labels={infl_col: "Zmiana cen (%)", "Klasa": "Status"},
                )
                fig_hist.update_layout(
                    yaxis_title="Gęstość prawdopodobieństwa",
                    xaxis=dict(showgrid=False, zeroline=True, zerolinecolor=RULE_COLOR),
                    yaxis=dict(showgrid=True, gridcolor=GRID_COLOR, zeroline=False),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.01,
                        xanchor="left",
                        x=0.0,
                        title_text="",
                    ),
                )
                st.plotly_chart(style_plotly(fig_hist, height=355, top_margin=82), width="stretch", theme=None)

                stats_tbl = (
                    hist_df.groupby("Klasa")[infl_col]
                    .agg(Mediana="median", Średnia="mean", Odch_std="std", Liczebność="size")
                    .round(2)
                    .reset_index()
                    .rename(columns={"Odch_std": "Odch. std."})
                )
                st.dataframe(stats_tbl, width="stretch", hide_index=True)

        st.markdown('<div class="ed-subhead" style="margin-top:1.1rem;">Kluczowe obserwacje z analizy eksploracyjnej</div>', unsafe_allow_html=True)
        ins_cols = st.columns(3, gap="medium")
        notes = [
            (
                "Obserwacja 01",
                "Gradient dochodowy i szok finansowy",
                "Ryzyko braku płynności spada ponad czterokrotnie między najniższym kwintylem dochodu (Q1: 46,1%) "
                "a najwyższym (Q5: 10,8%). Znaczne pogorszenie sytuacji w ostatnich 12 mies. podnosi ryzyko do 58,4%.",
            ),
            (
                "Obserwacja 02",
                "Rynek pracy i cykl życia",
                "Ponad połowa bezrobotnych (50,2%) nie dysponuje buforem płynności wobec 17,6% emerytów. "
                "Wrażliwość spada monotonicznie z wiekiem — od 32,0% (18–34) do 16,1% (71+).",
            ),
            (
                "Obserwacja 03",
                "Percepcja inflacji i efekt U-kształtny",
                "Gospodarstwa bez płynności raportują wyższą medianę postrzeganej (5,0% vs 3,0%) i oczekiwanej "
                "inflacji (3,55% vs 2,50%). Skrajne zmiany wydatków w obu kierunkach (-2 oraz +2) sygnalizują napięcia.",
            ),
        ]
        for box, (num, title, body) in zip(ins_cols, notes):
            with box:
                st.markdown(
                    f"""
                    <div class="ed-note-card">
                        <div class="ed-note-num">{num}</div>
                        <div class="ed-note-title">{title}</div>
                        <div class="ed-note-body">{body}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ==============================================================================
# ZAKŁADKA 03: SEGMENTACJA (K-MEANS)
# ==============================================================================
elif active_section == "clusters":
    st.markdown('<div class="ed-kicker">Sekcja 03 · Uczenie nienadzorowane</div>', unsafe_allow_html=True)
    st.markdown('<div class="ed-section-head">Cztery profile finansowe konsumentów (K-Means, k = 4)</div>', unsafe_allow_html=True)
    st.caption(
        "Segmentacja została wykonana wyłącznie na 12 cechach liczbowych i porządkowych — bez zmiennej celu "
        "oraz bez kodów krajów. Mimo to klastry wyraźnie segregują ryzyko braku płynności (od 14,5% do 47,4%)."
    )

    ordered_clusters = sorted(clusters_meta.values(), key=lambda c: c["illiquid_pct"])

    card_cols = st.columns(4, gap="medium")
    for col_box, cl in zip(card_cols, ordered_clusters):
        accent = (
            SAGE_SAFE
            if cl["illiquid_pct"] < 20
            else (CRIMSON_RISK if cl["illiquid_pct"] >= 40 else INK_NAVY)
        )
        with col_box:
            st.markdown(
                f"""
                <div class="ed-note-card" style="border-top: 3px solid {accent};">
                    <div class="ed-note-num" style="color:{accent};">Klaster {cl['cluster_id']} · {str(cl['share_pct']).replace('.', ',')}% próby (n={fmt_int(cl['count'])})</div>
                    <div class="ed-note-title">{cl['name']}</div>
                    <div style="font-family:'Newsreader',Georgia,serif; font-size:1.85rem; font-weight:600; color:{accent}; margin:0.2rem 0 0.4rem 0;">
                        {str(cl['illiquid_pct']).replace('.', ',')}%
                        <span style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:{MUTED_TEXT}; font-weight:400;">brak płynności</span>
                    </div>
                    <div class="ed-note-body">{cl['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    col_cl_risk, col_elbow = st.columns([1.15, 1.0], gap="large")

    with col_cl_risk:
        with st.container(border=True):
            short_cluster_names = {
                "Zamożni i stabilni optymiści": "Zamożni optymiści",
                "Młodsi oszczędzający o niskiej percepcji inflacji": "Młodsi oszczędzający",
                "Pesymiści finansowi i gospodarczy": "Pesymiści finansowi",
                "Gospodarstwa pod silną presją inflacyjną": "Presja inflacyjna",
            }
            cl_df = pd.DataFrame(ordered_clusters)
            cl_df["short_name"] = cl_df["name"].map(lambda s: short_cluster_names.get(s, s))
            cl_df["etykieta"] = (
                "<b>Klaster "
                + cl_df["cluster_id"].astype(str)
                + "</b><br>"
                + cl_df["short_name"]
                + " <span style='font-size:10px;color:#5C5852;'>(n="
                + cl_df["count"].apply(fmt_int)
                + ")</span>"
            )
            cl_colors = [
                SAGE_SAFE if v < 20 else (CRIMSON_RISK if v >= 40 else SLATE_BLUE)
                for v in cl_df["illiquid_pct"]
            ]
            fig_cl = go.Figure(
                go.Bar(
                    x=cl_df["illiquid_pct"],
                    y=cl_df["etykieta"],
                    orientation="h",
                    marker_color=cl_colors,
                    text=[f"{v:.1f}%".replace(".", ",") for v in cl_df["illiquid_pct"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11),
                    customdata=cl_df[["cluster_id", "name", "count"]],
                    hovertemplate=(
                        "<b>Klaster %{customdata[0]}: %{customdata[1]}</b><br>"
                        "Brak płynności: <b>%{x:.1f}%</b><br>"
                        "Liczebność: %{customdata[2]:,}<extra></extra>"
                    ),
                )
            )
            overall_pct = meta["illiquid_rate_clean"] * 100
            fig_cl.add_vline(
                x=overall_pct,
                line_dash="dot",
                line_color=CRIMSON_RISK,
                line_width=2,
            )
            fig_cl.add_annotation(
                x=overall_pct,
                y=1.07,
                yref="paper",
                text=f"Średnia próby: {overall_pct:.1f}%".replace(".", ","),
                showarrow=False,
                xanchor="left",
                xshift=4,
                font=dict(family="JetBrains Mono, monospace", size=11, color=CRIMSON_RISK),
            )
            fig_cl.update_layout(
                title="Odsetek braku płynności w segmentach K-Means",
                xaxis_title="Odsetek braku płynności (%)",
                yaxis_title="",
                xaxis=dict(range=[0, 62], showgrid=True, gridcolor=GRID_COLOR, zeroline=False),
                yaxis=dict(showgrid=False),
                bargap=0.32,
            )
            st.plotly_chart(style_plotly(fig_cl, height=405, top_margin=76), width="stretch", theme=None)

    with col_elbow:
        with st.container(border=True):
            elbow = metrics["elbow"]
            fig_elbow = go.Figure()
            fig_elbow.add_trace(
                go.Scatter(
                    x=elbow["k_values"],
                    y=elbow["inertias"],
                    mode="lines+markers",
                    line=dict(color=INK_NAVY, width=2.4),
                    marker=dict(size=8, color=INK_NAVY),
                    name="Inercja",
                    hovertemplate="k = %{x}<br>Inercja: <b>%{y:,.1f}</b><extra></extra>",
                )
            )
            sel_idx = elbow["k_values"].index(elbow["selected_k"])
            fig_elbow.add_trace(
                go.Scatter(
                    x=[elbow["selected_k"]],
                    y=[elbow["inertias"][sel_idx]],
                    mode="markers",
                    marker=dict(size=13, color=CRIMSON_RISK, symbol="diamond"),
                    name=f"Wybrane k = {elbow['selected_k']}",
                    hovertemplate="Wybrane k = %{x}<br>Inercja: <b>%{y:,.1f}</b><extra></extra>",
                )
            )
            fig_elbow.add_vline(
                x=elbow["selected_k"],
                line_dash="dot",
                line_color=CRIMSON_RISK,
                line_width=1.8,
            )
            fig_elbow.update_layout(
                title="Metoda łokcia — wybór liczby klastrów (k = 2..8)",
                xaxis_title="Liczba klastrów (k)",
                yaxis_title="Inercja (suma kwadratów odległości)",
                xaxis=dict(dtick=1, showgrid=False),
                yaxis=dict(showgrid=True, gridcolor=GRID_COLOR, zeroline=False),
                legend=dict(
                    x=0.98,
                    y=0.96,
                    xanchor="right",
                    yanchor="top",
                    bgcolor="rgba(255,253,249,0.92)",
                    bordercolor=RULE_COLOR,
                    borderwidth=1,
                ),
            )
            st.plotly_chart(style_plotly(fig_elbow, height=405, top_margin=70), width="stretch", theme=None)

    st.markdown('<div class="ed-subhead" style="margin-top:0.8rem;">Tabela profili klastrów (średnie wartości 12 cech)</div>', unsafe_allow_html=True)
    prof_rows = []
    for cl in ordered_clusters:
        row = {
            "Klaster": f"Klaster {cl['cluster_id']}",
            "Segment": cl["name"],
            "Liczebność": cl["count"],
            "Udział (%)": cl["share_pct"],
            "Brak płynności (%)": cl["illiquid_pct"],
        }
        row.update(cl["means"])
        prof_rows.append(row)
    prof_df = pd.DataFrame(prof_rows)
    st.dataframe(
        prof_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Brak płynności (%)": st.column_config.ProgressColumn(
                "Brak płynności (%)",
                min_value=0.0,
                max_value=60.0,
                format="%.1f%%",
            ),
            "Udział (%)": st.column_config.NumberColumn("Udział (%)", format="%.1f%%"),
            "c1020": st.column_config.NumberColumn("c1020 (%)", format="%.2f"),
            "c1120": st.column_config.NumberColumn("c1120 (%)", format="%.2f"),
        },
    )


# ==============================================================================
# ZAKŁADKA 04: MODELE I EWALUACJA
# ==============================================================================
elif active_section == "models":
    st.markdown('<div class="ed-kicker">Sekcja 04 · Ocena modeli na zbiorze testowym (n = 4 022)</div>', unsafe_allow_html=True)
    st.markdown('<div class="ed-section-head">Porównanie klasyfikatorów, próg odcięcia i ważność cech</div>', unsafe_allow_html=True)

    col_roc, col_tbl = st.columns([1.05, 1.15], gap="large")

    with col_roc:
        with st.container(border=True):
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(color="#9A9286", dash="dash", width=1.5),
                    name="Klasyfikator losowy (AUC = 0,5000)",
                )
            )
            model_colors = {
                "Regresja Logistyczna": SLATE_BLUE,
                "Las Losowy": AMBER_ACCENT,
                "XGBoost": INK_NAVY,
            }
            y_true_test = preds_df["y_test"].to_numpy()
            for m in models_summary:
                fpr, tpr, _ = roc_curve(y_true_test, preds_df[m["proba_col"]].to_numpy())
                auc_val = roc_auc_score(y_true_test, preds_df[m["proba_col"]].to_numpy())
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        line=dict(
                            color=model_colors.get(m["model"], INK_NAVY),
                            width=3.0 if m["model"] == winner_name else 2.0,
                        ),
                        name=f"{m['model']} (AUC = {fmt_num(auc_val, 4)})",
                        hovertemplate="FPR: %{x:.3f}<br>TPR (Recall): %{y:.3f}<extra></extra>",
                    )
                )
            fig_roc.update_layout(
                title="Krzywe ROC — zbiór testowy",
                xaxis_title="Odsetek fałszywie pozytywnych (FPR)",
                yaxis_title="Odsetek prawdziwie pozytywnych (TPR / Recall)",
                xaxis=dict(range=[0, 1], showgrid=True, gridcolor=GRID_COLOR, zeroline=False),
                yaxis=dict(range=[0, 1.02], showgrid=True, gridcolor=GRID_COLOR, zeroline=False),
                legend=dict(
                    x=0.38,
                    y=0.04,
                    bgcolor="rgba(255,253,249,0.92)",
                    bordercolor=RULE_COLOR,
                    borderwidth=1,
                ),
            )
            st.plotly_chart(style_plotly(fig_roc, height=430), width="stretch", theme=None)

    with col_tbl:
        with st.container(border=True):
            st.markdown('<div class="ed-subhead" style="margin-top:0;">Tabela porównawcza (próg domyślny 0,50)</div>', unsafe_allow_html=True)
            comp_rows = []
            for m in models_summary:
                comp_rows.append(
                    {
                        "Model": f"★ {m['model']}" if m["model"] == winner_name else m["model"],
                        "CV AUC (mean ± std)": f"{m['cv_auc_mean']:.4f} ± {m['cv_auc_std']:.4f}",
                        "Test AUC": m["test_auc"],
                        "Accuracy": m["accuracy"],
                        "Precision (kl. 1)": m["precision"],
                        "Recall (kl. 1)": m["recall"],
                        "F1-score (kl. 1)": m["f1"],
                    }
                )
            st.dataframe(
                pd.DataFrame(comp_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Test AUC": st.column_config.NumberColumn(format="%.4f"),
                    "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                    "Precision (kl. 1)": st.column_config.NumberColumn(format="%.4f"),
                    "Recall (kl. 1)": st.column_config.NumberColumn(format="%.4f"),
                    "F1-score (kl. 1)": st.column_config.NumberColumn(format="%.4f"),
                },
            )

            with st.expander("Szczegóły strojenia hiperparametrów i heatmapa Lasu Losowego", expanded=False):
                for m in models_summary:
                    params_str = ", ".join(f"`{k}={v}`" for k, v in m["best_params"].items())
                    st.markdown(
                        f"* **{m['model']}** (5-fold CV AUC = `{m['cv_auc_mean']:.4f} ± {m['cv_auc_std']:.4f}`): {params_str}"
                    )

                rf_hm = metrics["rf_heatmap"]
                z_mat = rf_hm["z_matrix"]
                fig_hm = go.Figure(
                    data=go.Heatmap(
                        z=z_mat,
                        x=rf_hm["max_features_labels"],
                        y=rf_hm["max_depth_labels"],
                        colorscale=[[0.0, "#EFE8DC"], [0.5, "#6C8EAD"], [1.0, INK_NAVY]],
                        text=[[f"{val:.4f}" for val in r] for r in z_mat],
                        texttemplate="%{text}",
                        textfont=dict(family="JetBrains Mono, monospace", size=12),
                        hovertemplate="max_depth=%{y}<br>max_features=%{x}<br>5-fold CV AUC: <b>%{z:.4f}</b><extra></extra>",
                    )
                )
                fig_hm.update_layout(
                    title=f"Las Losowy — 5-fold CV AUC (n_estimators={rf_hm['best_n_estimators']})",
                    xaxis_title="max_features",
                    yaxis_title="max_depth",
                )
                st.plotly_chart(style_plotly(fig_hm, height=290), width="stretch", theme=None)

    st.divider()
    st.markdown('<div class="ed-kicker">Analiza decyzyjna · Kalibracja progu odcięcia</div>', unsafe_allow_html=True)
    st.markdown('<div class="ed-subhead">Interaktywny kompromis między czułością (Recall) a precyzją (Precision)</div>', unsafe_allow_html=True)

    ctrl_col1, ctrl_col2 = st.columns([1.0, 1.6], gap="large")
    model_names = [m["model"] for m in models_summary]
    default_model_idx = model_names.index(winner_name)

    with ctrl_col1:
        selected_eval_model = st.selectbox(
            "Model do szczegółowej oceny (próg, macierz pomyłek i ważność cech):",
            options=model_names,
            index=default_model_idx,
        )
    with ctrl_col2:
        cutoff = st.slider(
            "Próg odcięcia prawdopodobieństwa (domyślnie 0,30 — porównaj z klasycznym 0,50):",
            min_value=0.10,
            max_value=0.80,
            value=0.30,
            step=0.01,
        )

    sel_m_info = next(m for m in models_summary if m["model"] == selected_eval_model)
    y_prob_sel = preds_df[sel_m_info["proba_col"]].to_numpy()
    y_pred_cut = (y_prob_sel >= cutoff).astype(int)
    y_pred_base = (y_prob_sel >= 0.50).astype(int)

    acc_cut = float(accuracy_score(y_true_test, y_pred_cut))
    prec_cut = float(precision_score(y_true_test, y_pred_cut, zero_division=0))
    rec_cut = float(recall_score(y_true_test, y_pred_cut, zero_division=0))
    f1_cut = float(f1_score(y_true_test, y_pred_cut, zero_division=0))

    acc_base = float(accuracy_score(y_true_test, y_pred_base))
    prec_base = float(precision_score(y_true_test, y_pred_base, zero_division=0))
    rec_base = float(recall_score(y_true_test, y_pred_base, zero_division=0))
    f1_base = float(f1_score(y_true_test, y_pred_base, zero_division=0))

    cm = confusion_matrix(y_true_test, y_pred_cut, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    total_pos = tp + fn

    m_cols = st.columns(4, gap="medium")
    metric_specs = [
        ("Accuracy", acc_cut, acc_cut - acc_base),
        ("Precision (klasa 1)", prec_cut, prec_cut - prec_base),
        ("Recall (klasa 1)", rec_cut, rec_cut - rec_base),
        ("F1-score (klasa 1)", f1_cut, f1_cut - f1_base),
    ]
    for box, (lbl, val, delta) in zip(m_cols, metric_specs):
        with box:
            with st.container(border=True):
                st.metric(
                    label=lbl,
                    value=fmt_pct(val, 2),
                    delta=f"{delta * 100:+.2f} pkt proc. vs 0,50".replace(".", ","),
                )

    col_cm, col_cm_text = st.columns([1.15, 1.0], gap="large")
    with col_cm:
        with st.container(border=True):
            cm_labels = [
                [f"TN = {fmt_int(tn)}<br>({tn / len(y_true_test) * 100:.1f}%)", f"FP = {fmt_int(fp)}<br>({fp / len(y_true_test) * 100:.1f}%)"],
                [f"FN = {fmt_int(fn)}<br>({fn / len(y_true_test) * 100:.1f}%)", f"TP = {fmt_int(tp)}<br>({tp / len(y_true_test) * 100:.1f}%)"],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Przew. 0 (Płynność)", "Przew. 1 (Brak płynności)"],
                    y=["Rzecz. 0 (Płynność)", "Rzecz. 1 (Brak płynności)"],
                    colorscale=[[0.0, "#FBF8F2"], [0.45, "#B9CBD9"], [1.0, INK_NAVY]],
                    showscale=False,
                    text=cm_labels,
                    texttemplate="%{text}",
                    textfont=dict(family="JetBrains Mono, monospace", size=13),
                    hovertemplate="%{y}<br>%{x}<br>Liczba obserwacji: <b>%{z:,}</b><extra></extra>",
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            fig_cm.update_layout(
                title=f"{selected_eval_model} — macierz pomyłek (próg = {cutoff:.2f})".replace(".", ","),
                xaxis_title="Klasa przewidywana",
                yaxis_title="Klasa rzeczywista",
            )
            st.plotly_chart(style_plotly(fig_cm, height=340), width="stretch", theme=None)

    with col_cm_text:
        cutoff_str = f"{cutoff:.2f}".replace(".", ",")
        st.markdown(
            f"""
            <div class="ed-callout" style="margin-top:0;">
                <div class="ed-kicker">Interpretacja decyzji dla progu {cutoff_str}</div>
                Przy progu <strong>{cutoff_str}</strong> model <strong>{selected_eval_model}</strong>
                wykrywa <strong>{fmt_int(tp)} z {fmt_int(total_pos)}</strong> gospodarstw zagrożonych brakiem płynności
                (<strong>{fmt_pct(rec_cut, 1)}</strong> czułości), generując <strong>{fmt_int(fp)}</strong>
                fałszywych alarmów oraz <strong>{fmt_int(fn)}</strong> pominiętych przypadków.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            * **Konserwatywny próg (`0,50`):** wysoka precyzja i mniej fałszywych alarmów, ale model pomija większość
              gospodarstw faktycznie pozbawionych bufora płynności.
            * **Próg ostrzegawczy (`0,30`):** skokowa poprawa czułości (*Recall*) oraz wyraźnie wyższy *F1-score*,
              co lepiej odpowiada zadaniu wczesnego wykrywania wrażliwości finansowej.
            """
        )

    st.divider()
    imp_by_model = metrics.get("feature_importances_by_model", {})
    imp_spec = imp_by_model.get(selected_eval_model)
    if imp_spec is None:
        imp_spec = {
            "metric_label": "Średni zysk (gain)",
            "signed": False,
            "items": metrics["feature_importances"],
        }
        imp_model_label = metrics["best_tree_model"]
    else:
        imp_model_label = selected_eval_model

    st.markdown(
        f'<div class="ed-kicker">Interpretowalność · {imp_model_label}</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        imp_df = pd.DataFrame(imp_spec["items"])
        imp_df["etykieta"] = imp_df["feature"].apply(pretty_feature_name)

        if imp_spec.get("signed", False):
            imp_df["abs_val"] = imp_df["importance"].abs()
            imp_df = imp_df.sort_values("abs_val", ascending=True)
            imp_colors = [
                CRIMSON_RISK if v > 0 else SAGE_SAFE for v in imp_df["importance"]
            ]
            max_abs = float(imp_df["abs_val"].max())
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_df["importance"],
                    y=imp_df["etykieta"],
                    orientation="h",
                    marker_color=imp_colors,
                    text=[f"{v:+.4f}" for v in imp_df["importance"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        f"{imp_spec['metric_label']}: <b>%{{x:+.4f}}</b><extra></extra>"
                    ),
                )
            )
            fig_imp.add_vline(x=0, line_color=INK_NAVY, line_width=1.4)
            fig_imp.update_layout(
                title=f"Top 15 najsilniejszych cech — {imp_model_label} (współczynniki β)",
                xaxis_title=imp_spec["metric_label"],
                yaxis_title="",
                xaxis=dict(
                    range=[-max_abs * 1.24, max_abs * 1.24],
                    showgrid=True,
                    gridcolor=GRID_COLOR,
                    zeroline=False,
                ),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(style_plotly(fig_imp, height=500), width="stretch", theme=None)
            st.caption(
                "Czerwone słupki (β > 0) zwiększają szanse braku płynności; "
                "zielone słupki (β < 0) działają ochronnie i obniżają ryzyko braku płynności."
            )
        else:
            imp_df = imp_df.sort_values("importance", ascending=True)
            imp_colors = [
                CRIMSON_RISK if i >= len(imp_df) - 2 else INK_NAVY for i in range(len(imp_df))
            ]
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_df["importance"],
                    y=imp_df["etykieta"],
                    orientation="h",
                    marker_color=imp_colors,
                    text=[f"{v:.4f}" for v in imp_df["importance"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        f"{imp_spec['metric_label']}: <b>%{{x:.4f}}</b><extra></extra>"
                    ),
                )
            )
            fig_imp.update_layout(
                title=f"Top 15 najważniejszych cech — {imp_model_label} ({imp_spec['metric_label']})",
                xaxis_title=imp_spec["metric_label"],
                yaxis_title="",
                xaxis=dict(
                    range=[0, float(imp_df["importance"].max()) * 1.18],
                    showgrid=True,
                    gridcolor=GRID_COLOR,
                    zeroline=False,
                ),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(style_plotly(fig_imp, height=490), width="stretch", theme=None)

    with st.expander("Podsumowanie i wnioski z projektu", expanded=False):
        st.markdown(
            f"""
            * **Wybór modelu:** Finalnym klasyfikatorem jest **{winner_name}** (Test AUC = **{fmt_num(winner_row['test_auc'], 4)}**,
              5-fold CV AUC = **{fmt_num(winner_row['cv_auc_mean'], 4)} ± {fmt_num(winner_row['cv_auc_std'], 4)}**),
              łączący najwyższą zdolność dyskryminacyjną z najniższą wariancją między foldami.
            * **Dominujące czynniki ryzyka:** kwintyl dochodu (`b7040_quintile`) oraz ocena zmiany sytuacji finansowej
              w ostatnich 12 mies. (`c3010`) wyraźnie przewyższają pozostałe zmienne; istotną rolę odgrywają także kraj
              (`EL`, `FI`), status na rynku pracy (`emp_status`) oraz oczekiwania inflacyjne i wydatkowe.
            * **Ograniczenia i dalszy rozwój:** analiza obejmuje przekrojowo jeden miesiąc (grudzień 2025 r.) i pomija
              wagi ankietowe `wgt` w uczeniu. Wartościowym rozwinięciem byłoby modelowanie panelowe za lata 2020–2026
              oraz dołączenie ilościowych zmiennych dochodowych (`c3220`) i kredytowych.
            """
        )


# ==============================================================================
# ZAKŁADKA 05: SYMULATOR RYZYKA
# ==============================================================================
elif active_section == "sim":
    st.markdown('<div class="ed-kicker">Sekcja 05 · Scoring na żywo (XGBoost + K-Means)</div>', unsafe_allow_html=True)
    st.markdown('<div class="ed-section-head">Symulator ryzyka braku bufora płynności</div>', unsafe_allow_html=True)
    st.markdown(
        "Skonfiguruj profil hipotetycznego gospodarstwa domowego lub wybierz jeden z 3 gotowych scenariuszy "
        "referencyjnych poniżej. Wytrenowany pipeline **XGBoost** obliczy prawdopodobieństwo braku płynności, "
        "a **K-Means** przypisze profil do najbliższego segmentu konsumentów."
    )

    # 3 przyciski szybkich scenariuszy (CTA presets)
    p_col1, p_col2, p_col3 = st.columns(3, gap="medium")
    with p_col1:
        st.button(
            "Scenariusz A · Holandia, emeryt Q5 (niskie ryzyko)",
            on_click=apply_sim_preset,
            args=("safe_nl",),
            key="btn_preset_nl",
        )
    with p_col2:
        st.button(
            "Scenariusz B · Niemcy, pracujący Q3 (profil bazowy)",
            on_click=apply_sim_preset,
            args=("mid_de",),
            key="btn_preset_de",
        )
    with p_col3:
        st.button(
            "Scenariusz C · Grecja, bezrobotny Q1, inflacja 25%",
            on_click=apply_sim_preset,
            args=("risk_el",),
            key="btn_preset_el",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    sim_c1, sim_c2, sim_c3 = st.columns(3, gap="medium")

    with sim_c1:
        with st.container(border=True):
            st.markdown('<div class="ed-kicker">01 · Demografia i dochód</div>', unsafe_allow_html=True)
            in_country = st.selectbox(
                "Kraj zamieszkania (a0020)",
                options=meta["countries"],
                format_func=lambda c: f"{COUNTRY_NAMES_PL[c]} ({c})",
                key="sim_country",
            )
            in_age = st.selectbox(
                "Grupa wiekowa (a1010_age_prec)",
                options=[1, 2, 3, 4],
                format_func=lambda v: AGE_LABELS[v],
                key="sim_age",
            )
            in_quintile = st.selectbox(
                "Kwintyl dochodu do dyspozycji (b7040_quintile)",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: QUINTILE_LABELS[v],
                key="sim_quintile",
            )
            in_emp = st.selectbox(
                "Status zatrudnienia (emp_status)",
                options=[1, 2, 3, 4],
                format_func=lambda v: EMP_LABELS[v],
                key="sim_emp",
            )

    with sim_c2:
        with st.container(border=True):
            st.markdown('<div class="ed-kicker">02 · Sytuacja finansowa i gospodarka</div>', unsafe_allow_html=True)
            in_c3010 = st.selectbox(
                "Sytuacja fin. w ost. 12 mies. (c3010)",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: FIN_LABELS[v],
                key="sim_c3010",
            )
            in_c3110 = st.selectbox(
                "Oczekiwana sytuacja fin. w kol. 12 mies. (c3110)",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: FIN_LABELS[v],
                key="sim_c3110",
            )
            in_c3210 = st.selectbox(
                "Oczekiwana zmiana dochodu netto (c3210)",
                options=[-2, -1, 0, 1, 2],
                format_func=lambda v: CHANGE5_LABELS[v],
                key="sim_c3210",
            )
            in_c4010 = st.selectbox(
                "Oczekiwania gospodarcze — kol. 12 mies. (c4010)",
                options=[-1, 0, 1],
                format_func=lambda v: ECON_LABELS[v],
                key="sim_c4010",
            )

    with sim_c3:
        with st.container(border=True):
            st.markdown('<div class="ed-kicker">03 · Inflacja i wydatki</div>', unsafe_allow_html=True)
            in_c1010 = st.selectbox(
                "Postrzegana zmiana cen — jakościowa (c1010)",
                options=[-2, -1, 0, 1, 2],
                format_func=lambda v: CHANGE5_LABELS[v],
                key="sim_c1010",
            )
            in_c1020 = st.slider(
                "Postrzegana inflacja w ost. 12 mies. (c1020, %)",
                min_value=-20.0,
                max_value=50.0,
                step=0.5,
                key="sim_c1020",
            )
            in_c1110 = st.selectbox(
                "Oczekiwana zmiana cen — jakościowa (c1110)",
                options=[-2, -1, 0, 1, 2],
                format_func=lambda v: CHANGE5_LABELS[v],
                key="sim_c1110",
            )
            in_c1120 = st.slider(
                "Oczekiwana inflacja w kol. 12 mies. (c1120, %)",
                min_value=-20.0,
                max_value=50.0,
                step=0.5,
                key="sim_c1120",
            )
            in_c6010 = st.selectbox(
                "Dotychczasowe zmiany wydatków (c6010)",
                options=[-2, -1, 0, 1, 2],
                format_func=lambda v: CHANGE5_LABELS[v],
                key="sim_c6010",
            )
            in_c6110 = st.selectbox(
                "Oczekiwane zmiany wydatków (c6110)",
                options=[-2, -1, 0, 1, 2],
                format_func=lambda v: CHANGE5_LABELS[v],
                key="sim_c6110",
            )

    # Przygotowanie 1-wierszowego DataFrame z dokładnymi typami identycznymi jak w treningu
    raw_input = {
        "a0020": str(in_country),
        "a1010_age_prec": int(in_age),
        "b7040_quintile": int(in_quintile),
        "emp_status": str(int(in_emp)),
        "c3010": int(in_c3010),
        "c3110": int(in_c3110),
        "c3210": str(int(in_c3210)),
        "c1010": str(int(in_c1010)),
        "c1020": float(in_c1020),
        "c1110": str(int(in_c1110)),
        "c1120": float(in_c1120),
        "c6010": str(int(in_c6010)),
        "c6110": str(int(in_c6110)),
        "c4010": str(int(in_c4010)),
    }
    X_sim = pd.DataFrame([raw_input])[schema["features"]]

    cluster_input = {
        "a1010_age_prec": int(in_age),
        "b7040_quintile": int(in_quintile),
        "c3010": int(in_c3010),
        "c3110": int(in_c3110),
        "c3210": int(in_c3210),
        "c1010": int(in_c1010),
        "c1020": float(in_c1020),
        "c1110": int(in_c1110),
        "c1120": float(in_c1120),
        "c6010": int(in_c6010),
        "c6110": int(in_c6110),
        "c4010": int(in_c4010),
    }
    X_sim_cluster = pd.DataFrame([cluster_input])[schema["cluster_cols"]]

    prob_illiquid = float(best_xgb.predict_proba(X_sim)[0, 1])
    pred_cluster_id = str(int(kmeans_pipe.predict(X_sim_cluster)[0]))
    assigned_cluster = clusters_meta[pred_cluster_id]

    country_mean_rate = float(
        df_clean.loc[df_clean["a0020"] == in_country, "brak_plynnosci"].mean()
    )
    euro_mean_rate = float(meta["illiquid_rate_clean"])

    st.divider()
    sim_threshold = st.slider(
        "Próg decyzyjny karty oceny ryzyka (klasyfikacja ostrzegawcza):",
        min_value=0.10,
        max_value=0.80,
        value=0.30,
        step=0.05,
    )

    res_col_gauge, res_col_info = st.columns([1.05, 1.15], gap="large")

    with res_col_gauge:
        with st.container(border=True):
            gauge_color = CRIMSON_RISK if prob_illiquid >= sim_threshold else SAGE_SAFE
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob_illiquid * 100, 1),
                    number={
                        "suffix": "%",
                        "font": {"family": "Newsreader, Georgia, serif", "size": 44, "color": gauge_color},
                    },
                    title={
                        "text": "Oszacowane prawdopodobieństwo braku płynności",
                        "font": {"family": "Newsreader, Georgia, serif", "size": 16, "color": INK_NAVY},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "ticksuffix": "%",
                            "tickfont": {"family": "JetBrains Mono, monospace", "size": 10},
                        },
                        "bar": {"color": gauge_color, "thickness": 0.65},
                        "bgcolor": IVORY_CARD,
                        "borderwidth": 1,
                        "bordercolor": RULE_COLOR,
                        "steps": [
                            {"range": [0, sim_threshold * 100], "color": "#E5F2EC"},
                            {"range": [sim_threshold * 100, 100], "color": "#F9E6E4"},
                        ],
                        "threshold": {
                            "line": {"color": INK_NAVY, "width": 3.5},
                            "thickness": 0.85,
                            "value": sim_threshold * 100,
                        },
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_gauge, height=320), width="stretch", theme=None)

    with res_col_info:
        is_risk = prob_illiquid >= sim_threshold
        callout_cls = "risk" if is_risk else "safe"
        status_title = (
            "PODWYŻSZONE RYZYKO BRAKU PŁYNNOŚCI" if is_risk else "STABILNY BUFOR PŁYNNOŚCI"
        )
        status_body = (
            f"Oszacowane prawdopodobieństwo <strong>{fmt_pct(prob_illiquid, 1)}</strong> przekracza "
            f"przyjęty próg ostrzegawczy <strong>{fmt_pct(sim_threshold, 0)}</strong>."
            if is_risk
            else f"Oszacowane prawdopodobieństwo <strong>{fmt_pct(prob_illiquid, 1)}</strong> pozostaje "
            f"poniżej przyjętego progu ostrzegawczego <strong>{fmt_pct(sim_threshold, 0)}</strong>."
        )
        st.markdown(
            f"""
            <div class="ed-callout {callout_cls}" style="margin-top:0;">
                <div class="ed-kicker" style="color:{CRIMSON_RISK if is_risk else SAGE_SAFE};">{status_title}</div>
                {status_body}
            </div>
            """,
            unsafe_allow_html=True,
        )

        cmp_c1, cmp_c2 = st.columns(2, gap="medium")
        with cmp_c1:
            with st.container(border=True):
                diff_country = (prob_illiquid - country_mean_rate) * 100
                st.metric(
                    label=f"Średnia: {COUNTRY_NAMES_PL[in_country]} ({in_country})",
                    value=fmt_pct(country_mean_rate, 1),
                    delta=f"{diff_country:+.1f} pkt proc. dla profilu".replace(".", ","),
                    delta_color="inverse",
                )
        with cmp_c2:
            with st.container(border=True):
                diff_euro = (prob_illiquid - euro_mean_rate) * 100
                st.metric(
                    label="Średnia: Strefa euro (11 krajów)",
                    value=fmt_pct(euro_mean_rate, 1),
                    delta=f"{diff_euro:+.1f} pkt proc. dla profilu".replace(".", ","),
                    delta_color="inverse",
                )

        cl_accent = (
            SAGE_SAFE
            if assigned_cluster["illiquid_pct"] < 20
            else (CRIMSON_RISK if assigned_cluster["illiquid_pct"] >= 40 else INK_NAVY)
        )
        st.markdown(
            f"""
            <div class="ed-note-card" style="border-top: 3px solid {cl_accent}; margin-top: 0.7rem;">
                <div class="ed-note-num" style="color:{cl_accent};">
                    Przypisany segment K-Means · Klaster {assigned_cluster['cluster_id']}
                </div>
                <div class="ed-note-title">{assigned_cluster['name']}</div>
                <div class="ed-note-body">
                    Historyczny brak płynności w tym segmencie wynosi
                    <strong style="color:{cl_accent};">{str(assigned_cluster['illiquid_pct']).replace('.', ',')}%</strong>
                    (udział w próbie: {str(assigned_cluster['share_pct']).replace('.', ',')}%).
                    {assigned_cluster['description']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
