"""🏠 Главная — статус системы и онбординг из трёх шагов."""

import streamlit as st

from api_client import APIError
from components.common import format_bytes, get_client, show_error, stale_index_banner
from components.icons import page_header, section_header, step_badge
from components.promo import promo_block

page_header("logo", "QA RAG Studio",
            "Учебное RAG-приложение: загрузите документы — получите ассистента, "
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
    section_header("llm", "LLM")
    st.markdown(f"Провайдер: **{llm['provider']}**")
    st.markdown(f"Модель: `{llm['model']}`")
    if llm["key_required"] and not llm["key_set"]:
        st.error("API-ключ не задан — добавьте его в .env "
                 "или выберите локального провайдера в Настройках.")
    else:
        st.success("Подключение настроено")
with col2:
    section_header("embed", "Эмбеддинги")
    st.markdown(f"Провайдер: **{embeddings['provider']}**")
    st.markdown(f"Модель: `{embeddings['model']}`")
with col3:
    section_header("index", "Индекс")
    st.metric("Документов", index["documents"])
    st.metric("Чанков", index["chunks"])

st.divider()

# ── онбординг ────────────────────────────────────────────────────────

st.subheader("С чего начать")
step1, step2, step3 = st.columns(3)
with step1:
    step_badge(1, "Загрузите документы")
    st.markdown("Страница **📂 Документы**: pdf, docx, сканы, OpenAPI, "
                "выгрузки Jira и Confluence. Папку — упакуйте в zip.")
    if st.button("Открыть Документы", use_container_width=True):
        st.switch_page("views/docs.py")
with step2:
    step_badge(2, "Проиндексируйте")
    st.markdown("Кнопка «Индексировать» разрежет документы на чанки "
                "и посчитает вектора. Прогресс виден по каждому файлу.")
with step3:
    step_badge(3, "Спросите")
    st.markdown("Страница **💬 Чат**: вопросы на русском, ответы "
                "со ссылками на источники [1], [2].")
    if st.button("Открыть Чат", use_container_width=True):
        st.switch_page("views/chat.py")

st.divider()

st.page_link("views/book.py",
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

st.divider()
st.subheader("Учитесь дальше вместе с нами")
promo_block()

try:
    stats = client.stats()
    st.caption(
        f"База: {format_bytes(stats['db_size_bytes'])} · "
        f"вопросов задано: {stats['questions_asked']} · "
        f"поисков: {stats['searches']}"
    )
except APIError:
    pass
