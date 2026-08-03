"""📖 Учебник по RAG — docs/rag-textbook.md прямо в приложении.

Полный текст лежит в репозитории (docs/rag-textbook.md) и удобен для чтения
на GitHub; эта страница — тот же учебник, не выходя из приложения.
"""

from pathlib import Path

import streamlit as st

from components.theme import apply_theme

st.set_page_config(page_title="Учебник — QA RAG Studio", page_icon="📖", layout="wide")
apply_theme()

TEXTBOOK_PATH = Path("docs/rag-textbook.md")

if not TEXTBOOK_PATH.exists():
    st.title("📖 Учебник по RAG")
    st.warning(
        "Файл `docs/rag-textbook.md` не найден. Если вы запускаете frontend "
        "не из корня репозитория — читайте учебник на GitHub, в каталоге docs/."
    )
    st.stop()

text = TEXTBOOK_PATH.read_text(encoding="utf-8")

# Оглавление в сайдбаре: собираем заголовки глав
with st.sidebar:
    st.subheader("Оглавление")
    for line in text.splitlines():
        if line.startswith("## "):
            st.markdown(f"**{line[3:].strip()}**")
        elif line.startswith("### "):
            st.markdown(f"&nbsp;&nbsp;{line[4:].strip()}", unsafe_allow_html=True)

st.markdown(text)

st.divider()
st.caption(
    "Ссылки на ADR и другие документы ведут в каталог docs/ репозитория — "
    "открывайте их на GitHub или в редакторе."
)
