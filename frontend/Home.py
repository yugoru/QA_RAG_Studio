"""🏠 Главная — статус системы и онбординг из трёх шагов."""

import streamlit as st

from api_client import APIError
from components.common import format_bytes, get_client, show_error, stale_index_banner
from components.theme import apply_theme

st.set_page_config(page_title="QA RAG Studio", page_icon="🧪", layout="wide")
apply_theme()

st.title("🧪 QA RAG Studio")
st.caption("Учебное RAG-приложение: загрузите документы — получите ассистента, "
           "который отвечает по ним со ссылками на источники.")

client = get_client()

try:
    health = client.health()
except APIError as exc:
    show_error(exc)
    st.stop()

stale_index_banner(health)

# ── статус системы ───────────────────────────────────────────────────

llm = health["llm"]
embeddings = health["embeddings"]
index = health["index"]

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("🤖 LLM")
    st.markdown(f"Провайдер: **{llm['provider']}**")
    st.markdown(f"Модель: `{llm['model']}`")
    if llm["key_required"] and not llm["key_set"]:
        st.error("API-ключ не задан — добавьте его в .env "
                 "или выберите локального провайдера в Настройках.")
    else:
        st.success("Подключение настроено")
with col2:
    st.subheader("🧭 Эмбеддинги")
    st.markdown(f"Провайдер: **{embeddings['provider']}**")
    st.markdown(f"Модель: `{embeddings['model']}`")
with col3:
    st.subheader("🗂 Индекс")
    st.metric("Документов", index["documents"])
    st.metric("Чанков", index["chunks"])

st.divider()

# ── онбординг ────────────────────────────────────────────────────────

st.subheader("С чего начать")
step1, step2, step3 = st.columns(3)
with step1:
    st.markdown("### 1️⃣ Загрузите документы")
    st.markdown("Страница **📂 Документы**: pdf, docx, сканы, OpenAPI, "
                "выгрузки Jira и Confluence. Папку — упакуйте в zip.")
    if st.button("Открыть Документы", use_container_width=True):
        st.switch_page("pages/1_📂_Документы.py")
with step2:
    st.markdown("### 2️⃣ Проиндексируйте")
    st.markdown("Кнопка «Индексировать» разрежет документы на чанки "
                "и посчитает вектора. Прогресс виден по каждому файлу.")
with step3:
    st.markdown("### 3️⃣ Спросите")
    st.markdown("Страница **💬 Чат**: вопросы на русском, ответы "
                "со ссылками на источники [1], [2].")
    if st.button("Открыть Чат", use_container_width=True):
        st.switch_page("pages/2_💬_Чат.py")

st.divider()

st.page_link("pages/9_📖_Учебник.py",
             label="📖 Учебник по RAG — как всё устроено и «почему это, а не то»")

with st.expander("📦 Примеры данных для занятия"):
    st.markdown(
        "- `examples/poem/` — оригинальная кумулятивная поэма: показывает, что "
        "модель отвечает по документу, а не из предобучения; рядом «скан» для OCR.\n"
        "- `examples/shop/` — документы вымышленного интернет-магазина: требования, "
        "OpenAPI, выгрузка Jira, страницы Confluence, релиз-ноуты.\n"
        "- Библиотека готовых вопросов — страница **📋 Промпты**.\n"
        "- Датасеты для оценки качества — страница **📈 Оценка**."
    )

try:
    stats = client.stats()
    st.caption(
        f"База: {format_bytes(stats['db_size_bytes'])} · "
        f"вопросов задано: {stats['questions_asked']} · "
        f"поисков: {stats['searches']}"
    )
except APIError:
    pass
