"""📊 Статистика — объёмы данных, тайминги, последние трейсы."""

import pandas as pd
import streamlit as st

from api_client import APIError
from components.common import format_bytes, get_client, show_error, stale_index_banner
from components.theme import apply_theme

st.set_page_config(page_title="Статистика — QA RAG Studio", page_icon="📊", layout="wide")
apply_theme()
st.title("📊 Статистика")

client = get_client()
stale_index_banner()

try:
    stats = client.stats()
except APIError as exc:
    show_error(exc)
    st.stop()

row1 = st.columns(4)
row1[0].metric("Документов", stats["documents"])
row1[1].metric("Страниц", stats["pages"])
row1[2].metric("Чанков", stats["chunks"])
row1[3].metric("Размер базы", format_bytes(stats["db_size_bytes"]))

row2 = st.columns(4)
row2[0].metric("Вопросов задано", stats["questions_asked"])
row2[1].metric("Поисков", stats["searches"])
row2[2].metric(
    "Средний поиск",
    f"{stats['avg_search_ms']:.0f} мс" if stats["avg_search_ms"] else "—",
)
row2[3].metric(
    "Средний ответ",
    f"{stats['avg_answer_ms']:.0f} мс" if stats["avg_answer_ms"] else "—",
)

st.divider()
st.subheader("Последние трейсы")

if not stats["recent_traces"]:
    st.info("Трейсов пока нет — задайте вопрос в 💬 Чате или выполните поиск "
            "в 🔬 Лаборатории: каждый запрос оставляет полный след.")
else:
    table = pd.DataFrame(
        [
            {
                "Когда": t["created_at"][:19].replace("T", " "),
                "Тип": {"ask": "вопрос", "compare": "сравнение",
                        "search": "поиск"}.get(t["kind"], t["kind"]),
                "Запрос": (t["question"] or "")[:80],
                "Время, мс": t["total_ms"],
                "trace_id": t["id"],
            }
            for t in stats["recent_traces"]
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)

    trace_options = {
        f"{t['created_at'][:19]} · {(t['question'] or '')[:50]}": t["id"]
        for t in stats["recent_traces"]
    }
    chosen = st.selectbox("Открыть трейс", list(trace_options), index=None,
                          placeholder="— выберите запрос —")
    if chosen:
        st.session_state["last_trace_id"] = trace_options[chosen]
        st.switch_page("pages/8_🔍_Трейс_запроса.py")

    st.caption(
        "Трейсы хранят полные промпты и фрагменты документов (последние 1000). "
        "Работали с чувствительными данными — очистите их."
    )
    if st.button("🧹 Удалить все трейсы"):
        try:
            client.clear_traces()
            st.success("Трейсы удалены")
            st.rerun()
        except APIError as exc:
            show_error(exc)
