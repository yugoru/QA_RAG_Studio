"""🧫 Генератор тест-кейсов и чек-листов — по вашим документам.

Инструмент для тестировщика: назовите фичу — ассистент найдёт относящиеся
к ней требования, баги и обсуждения в загруженных документах и составит
тест-кейсы или чек-лист СТРОГО по ним, со ссылками на источники [n].
Не «из головы модели»: чего нет в документах — того не будет и в кейсах.
"""

import streamlit as st

from api_client import APIError
from components.common import get_client, show_error, stale_index_banner
from components.icons import page_header

page_header("cases", "Генератор тест-кейсов",
            "Кейсы и чек-листы по вашим требованиям — с источником у каждой проверки")

client = get_client()
stale_index_banner()

# ── параметры генерации ──────────────────────────────────────────────

feature = st.text_input(
    "Фича или требование",
    placeholder="например: оплата заказа через СБП, или BR-11, или блокировка входа",
)

col1, col2, col3 = st.columns([1.2, 1.6, 1])
with col1:
    artifact = st.radio(
        "Что составить", ["Тест-кейсы", "Чек-лист"],
        help="Тест-кейсы — подробные, с шагами и ожидаемым результатом. "
             "Чек-лист — краткий список проверок.",
    )
with col2:
    focus = st.multiselect(
        "Фокус проверок",
        ["позитивные", "негативные", "граничные (edge cases)"],
        default=["позитивные", "негативные", "граничные (edge cases)"],
    )
with col3:
    count = st.slider("Сколько", 3, 20, 8)

try:
    collections = [c["name"] for c in client.list_collections()]
except APIError:
    collections = []
collection_choice = st.selectbox("Коллекция документов", ["— все —", *collections])
collection = None if collection_choice == "— все —" else collection_choice


def build_instruction() -> str:
    """Собрать задание для LLM (retrieval идёт отдельно, по имени фичи)."""
    focus_text = ", ".join(focus) if focus else "все виды проверок"
    if artifact == "Тест-кейсы":
        format_text = (
            "Формат каждого тест-кейса:\n"
            "### TC-N. Короткое название\n"
            "- **Предусловия:** ...\n"
            "- **Шаги:** нумерованный список\n"
            "- **Ожидаемый результат:** ... (со ссылкой на источник [n])\n"
        )
    else:
        format_text = (
            "Формат чек-листа: markdown-список, каждая строка —\n"
            "- [ ] проверка ... [n]\n"
        )
    return (
        f"Составь {count} {'тест-кейсов' if artifact == 'Тест-кейсы' else 'пунктов чек-листа'} "
        f"для проверки фичи «{feature}» строго по приведённым фрагментам документов.\n"
        f"Фокус: {focus_text}.\n\n{format_text}\n"
        "Правила: каждое требование или факт бери только из фрагментов и указывай "
        "источник [n]; учитывай известные баги и edge cases из обсуждений; "
        "ничего не придумывай."
    )


if st.button("🧫 Сгенерировать", type="primary", disabled=not feature):
    placeholder = st.empty()
    text = ""
    citations: list[dict] = []
    trace_id = None
    error_shown = False
    try:
        for event in client.ask_stream(
            question=build_instruction(),
            session_id="testcase-generator",
            collection=collection,
            use_cache=False,
            overrides={"search_query": feature, "top_k": 8},
        ):
            if event["type"] == "token":
                text += event["text"]
                placeholder.markdown(text + "▌")
            elif event["type"] == "citations":
                citations = event["citations"]
            elif event["type"] == "done":
                trace_id = event["trace_id"]
            elif event["type"] == "error":
                show_error(APIError(event["error"], event.get("hint", "")))
                error_shown = True
    except APIError as exc:
        show_error(exc)
        error_shown = True

    if not error_shown:
        placeholder.markdown(text)
        if citations:
            st.markdown("**Источники проверок:**")
            for citation in citations:
                page = f", стр. {citation['page']}" if citation.get("page") else ""
                with st.expander(
                    f"[{citation['number']}] {citation['filename']}{page}"
                ):
                    st.text(citation["text"])
        st.download_button(
            "⬇️ Скачать (Markdown)", text,
            file_name=f"{'test-cases' if artifact == 'Тест-кейсы' else 'checklist'}.md",
        )
        if trace_id:
            st.session_state["last_trace_id"] = trace_id
            st.caption(f"trace: `{trace_id}` — полный промпт и найденные "
                       "фрагменты видны на странице «Трейс запроса»")

if not feature:
    st.info(
        "Назовите фичу — и получите артефакт, где у каждой проверки есть источник.\n\n"
        "Примеры на shop-датасете: `оплата заказа`, `промокоды`, `блокировка входа`, "
        "`возврат товара`, `гостевой заказ`.\n\n"
        "Если про фичу в документах ничего нет, ассистент честно скажет "
        "«Ответ в документах не найден» — это повод загрузить требования."
    )
