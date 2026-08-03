"""Дизайн-система QA RAG Studio: «кислотная пастель».

Светлая, радостная тема: фиолетово-сине-розовая гамма с кислотно-жёлтыми
и зелёными акцентами. Подпись дизайна — заголовок с градиентом и «мазком
маркера», как выделение текстовыделителем в конспекте: мы же учимся.

Единственная функция apply_theme() вызывается на каждой странице сразу
после st.set_page_config. Стили опираются на data-testid Streamlit —
при мажорном обновлении Streamlit проверьте, что селекторы живы.
"""

import streamlit as st

# Палитра (все цвета дизайна — только отсюда)
PAPER = "#FBFAFF"        # фон: почти белый с фиолетовым подтоном
PANEL = "#F4F0FF"        # панели: светлая лаванда
INK = "#241B3E"          # текст: тёмно-фиолетовые чернила
VIOLET = "#7C3AED"
BLUE = "#38BDF8"
PINK = "#FF5DA2"
ACID_YELLOW = "#FFDE59"
ACID_GREEN = "#34D399"

_CSS = f"""
<style>
/* Дисплейный шрифт для заголовков; без сети тихо падаем на системный */
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@500;700&display=swap');

/* ── заголовки: градиент + «мазок маркера» ─────────────────────── */
h1 {{
    font-family: 'Unbounded', 'Segoe UI', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    background: linear-gradient(92deg, {VIOLET} 0%, {PINK} 55%, {BLUE} 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    width: fit-content;
}}
h1::after {{
    content: "";
    display: block;
    height: 10px;
    margin-top: 2px;
    border-radius: 6px;
    background: linear-gradient(90deg, {ACID_YELLOW}, {PINK}66);
    transform: skewX(-12deg);
}}
h2 {{
    font-family: 'Unbounded', 'Segoe UI', sans-serif !important;
    font-weight: 500 !important;
    color: {INK} !important;
}}
/* h3 — системный шрифт: дисплейный слишком широк для длинных русских слов */
h3 {{
    font-weight: 700 !important;
    color: {INK} !important;
}}

/* ── сайдбар: лавандовый градиент ──────────────────────────────── */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {PANEL} 0%, #EAF4FF 70%, #EFFFF5 100%);
    border-right: 1px solid {VIOLET}22;
}}
[data-testid="stSidebar"] a span {{
    color: {INK};
}}

/* ── метрики: карточки с цветной кромкой (ротация акцентов) ────── */
[data-testid="stMetric"] {{
    background: #FFFFFF;
    border-radius: 16px;
    padding: 14px 16px;
    border: 1px solid {VIOLET}1f;
    border-top: 4px solid {VIOLET};
    box-shadow: 0 6px 18px {VIOLET}14;
}}
[data-testid="stColumn"]:nth-of-type(4n+2) [data-testid="stMetric"] {{
    border-top-color: {PINK};
}}
[data-testid="stColumn"]:nth-of-type(4n+3) [data-testid="stMetric"] {{
    border-top-color: {ACID_GREEN};
}}
[data-testid="stColumn"]:nth-of-type(4n+4) [data-testid="stMetric"] {{
    border-top-color: {ACID_YELLOW};
}}
[data-testid="stMetricValue"] {{
    color: {VIOLET};
    font-weight: 700;
}}

/* ── кнопки ────────────────────────────────────────────────────── */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    border-radius: 999px;
    border: 1.5px solid {VIOLET}55;
    color: {INK};
    background: #FFFFFF;
    transition: transform .08s ease, box-shadow .12s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: {PINK};
    color: {VIOLET};
    box-shadow: 0 4px 14px {PINK}33;
    transform: translateY(-1px);
}}
.stButton > button[kind="primary"] {{
    background: linear-gradient(92deg, {VIOLET}, {PINK});
    color: #FFFFFF;
    border: none;
    box-shadow: 0 6px 16px {VIOLET}44;
}}
.stButton > button[kind="primary"]:hover {{
    box-shadow: 0 8px 22px {PINK}55;
}}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{
    outline: 3px solid {ACID_YELLOW};
    outline-offset: 2px;
}}

/* ── чат ───────────────────────────────────────────────────────── */
[data-testid="stChatMessage"] {{
    background: #FFFFFF;
    border-radius: 18px;
    border: 1px solid {VIOLET}1a;
    border-left: 5px solid {BLUE};
    box-shadow: 0 4px 14px {VIOLET}0d;
    margin-bottom: .5rem;
}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
    background: {PANEL};
    border-left-color: {PINK};
}}
[data-testid="stChatInput"] {{
    border-radius: 999px;
    border: 1.5px solid {VIOLET}44;
}}

/* ── контейнеры, экспандеры, вкладки ───────────────────────────── */
[data-testid="stExpander"] details {{
    border-radius: 14px;
    border: 1px solid {VIOLET}22;
    background: #FFFFFF;
}}
[data-testid="stExpander"] summary:hover {{
    color: {VIOLET};
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 999px 999px 0 0;
    padding: 6px 18px;
    background: {PANEL};
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(92deg, {VIOLET}22, {PINK}22);
    font-weight: 600;
}}

/* ── таблицы и прогресс ────────────────────────────────────────── */
[data-testid="stDataFrame"] {{
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid {VIOLET}22;
}}
.stProgress > div > div > div > div {{
    background: linear-gradient(90deg, {ACID_GREEN}, {BLUE}, {VIOLET});
}}

/* ── алерты: кислотные, но светлые ─────────────────────────────── */
[data-testid="stAlert"] {{
    border-radius: 14px;
}}

/* ── бережность к людям и устройствам ──────────────────────────── */
@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
}}
</style>
"""


def apply_theme() -> None:
    """Применить дизайн-систему (вызывать сразу после st.set_page_config)."""
    st.markdown(_CSS, unsafe_allow_html=True)
