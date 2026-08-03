"""📋 Промпты — библиотека готовых QA-запросов (config/prompts.yaml)."""

from pathlib import Path

import streamlit as st
import yaml

from components.theme import apply_theme

st.set_page_config(page_title="Промпты — QA RAG Studio", page_icon="📋", layout="wide")
apply_theme()
st.title("📋 Библиотека промптов")
st.caption(
    "Готовые вопросы для занятия (заточены под датасет `examples/shop/`). "
    "Файл `config/prompts.yaml` можно редактировать — добавляйте свои."
)

PROMPTS_PATH = Path("config/prompts.yaml")

if not PROMPTS_PATH.exists():
    st.warning("Файл `config/prompts.yaml` не найден. Создайте его — формат:\n"
               "```yaml\n- title: Название\n  category: Категория\n"
               "  prompt: Текст вопроса\n```")
    st.stop()

try:
    prompts = yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8")) or []
except yaml.YAMLError as exc:
    st.error(f"Не удалось разобрать prompts.yaml: {exc}")
    st.stop()

categories = sorted({p.get("category", "Разное") for p in prompts})
selected_categories = st.multiselect("Категории", categories, default=categories)

search_term = st.text_input("Поиск по промптам", placeholder="например: оплата")

shown = 0
for prompt in prompts:
    category = prompt.get("category", "Разное")
    if category not in selected_categories:
        continue
    text = prompt.get("prompt", "")
    title = prompt.get("title", text[:60])
    if search_term and search_term.lower() not in (title + text).lower():
        continue
    shown += 1
    with st.container(border=True):
        title_col, button_col = st.columns([5, 1])
        with title_col:
            st.markdown(f"**{title}**  \n`{category}`")
            st.markdown(text)
        with button_col:
            if st.button("💬 В чат", key=f"prompt-{shown}", use_container_width=True):
                st.session_state["draft_question"] = text
                st.switch_page("pages/2_💬_Чат.py")

if shown == 0:
    st.info("Ничего не найдено — измените фильтры или поисковый запрос.")
