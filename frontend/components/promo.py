"""Промо-блок «Эрмита»: три карточки с внешними ссылками.

Показывается на Главной и на странице «О проекте».
Ссылки открываются в новой вкладке.
"""

import streamlit as st

from components.theme import ACID_GREEN, BLUE, PINK, VIOLET

_CARDS = [
    {
        "emoji": "🎓",
        "accent": VIOLET,
        "title": "Эрмита",
        "text": "Курсы, тесты и тренажёры для тестировщиков на ermita.one.",
        "url": "https://ermita.one/",
        "cta": "На сайт",
    },
    {
        "emoji": "✈️",
        "accent": PINK,
        "title": "Телеграм-канал",
        "text": "Канал Эрмиты: анонсы курсов, новости и материалы для QA.",
        "url": "https://t.me/ermita_one",
        "cta": "Подписаться",
    },
    {
        "emoji": "🥷",
        "accent": ACID_GREEN,
        "title": "QA Hacking",
        "text": "Ещё тренажёры для тестировщиков: практика поиска багов.",
        "url": "https://qahacking.ru/",
        "cta": "Тренироваться",
    },
]


def promo_block() -> None:
    """Три одинаковые карточки в палитре сайта, ссылки — в новом окне."""
    # CSS едет вместе с блоком — компонент самодостаточен
    cards_html = "".join(
        f'''<a class="promo-card" href="{card['url']}" target="_blank"
               rel="noopener noreferrer" style="--accent: {card['accent']}">
              <span class="promo-emoji">{card['emoji']}</span>
              <span class="promo-title">{card['title']}</span>
              <span class="promo-text">{card['text']}</span>
              <span class="promo-cta">{card['cta']} →</span>
            </a>'''
        for card in _CARDS
    )
    st.markdown(
        _PROMO_CSS + f'<div class="promo-row">{cards_html}</div>',
        unsafe_allow_html=True,
    )


_PROMO_CSS = f"""
<style>
.promo-row {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin: .6rem 0 1rem;
}}
.promo-card {{
    flex: 1 1 220px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 18px 18px 14px;
    background: #FFFFFF;
    border: 1px solid {VIOLET}22;
    border-top: 4px solid var(--accent);
    border-radius: 16px;
    box-shadow: 0 6px 18px {VIOLET}14;
    text-decoration: none !important;
    transition: transform .1s ease, box-shadow .15s ease;
}}
.promo-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 10px 26px {BLUE}33;
}}
.promo-emoji {{ font-size: 1.7rem; line-height: 1; }}
.promo-title {{
    font-family: 'Rubik', 'Segoe UI', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: #241B3E;
}}
.promo-text {{ color: #241B3Eaa; font-size: .92rem; }}
.promo-cta {{
    margin-top: auto;
    font-weight: 600;
    color: var(--accent);
}}
</style>
"""


def promo_styles() -> str:
    return _PROMO_CSS
