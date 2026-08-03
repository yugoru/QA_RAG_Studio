"""Smoke-тесты frontend: страницы Streamlit рендерятся без исключений.

Используется штатный streamlit.testing.AppTest. Backend в тестах недоступен
(мёртвый порт) — проверяем главный сценарий отказоустойчивости UI:
страница обязана показать человеческую ошибку, а не упасть с трейсбеком.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Streamlit добавляет каталог frontend/ в sys.path при обычном запуске —
# в тестах делаем то же самое
sys.path.insert(0, str(ROOT / "frontend"))

from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture(autouse=True)
def dead_backend(monkeypatch):
    """Backend гарантированно недоступен + кэш клиента сброшен."""
    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:59999")
    import streamlit as st

    st.cache_resource.clear()


def run_page(relative_path: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / relative_path), default_timeout=30)
    at.run()
    return at


def test_home_shows_error_instead_of_crash():
    at = run_page("frontend/Home.py")
    assert not at.exception
    assert any("Backend недоступен" in e.value for e in at.error)


def test_chat_page_renders():
    at = run_page("frontend/pages/2_💬_Чат.py")
    assert not at.exception


def test_prompts_page_renders_library():
    at = run_page("frontend/pages/4_📋_Промпты.py")
    assert not at.exception
    # Библиотека промптов читается из config/prompts.yaml и показывается
    assert at.title[0].value.startswith("📋")


def test_textbook_page_renders():
    at = run_page("frontend/pages/9_📖_Учебник.py")
    assert not at.exception
    body = "".join(m.value for m in at.markdown)
    assert "Почему это, а не то" in body


def test_about_page_renders():
    at = run_page("frontend/pages/10_ℹ️_О_проекте.py")
    assert not at.exception
