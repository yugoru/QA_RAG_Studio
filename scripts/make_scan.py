"""Генератор «скана» поэмы: PDF из изображений БЕЗ текстового слоя.

Тестовый артефакт для демонстрации OCR: страницы поэмы рендерятся
в картинки и упаковываются обратно в PDF. Текстового слоя в таком PDF
нет — обычное извлечение текста вернёт пустоту, и IngestionService
отправит страницы в OCR-конвейер Docling.

Запуск:  uv run python scripts/make_scan.py
Результат: examples/poem/scan/poem_scan.pdf
"""

from pathlib import Path

import fitz  # PyMuPDF

POEM_PATH = Path("examples/poem/poem.md")
OUTPUT_PATH = Path("examples/poem/scan/poem_scan.pdf")

PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 в пунктах
MARGIN = 60
FONT_SIZE = 12
LINE_HEIGHT = 18

# Встроенные шрифты PDF не знают кириллицу — нужен системный TTF.
# Ищем по типичным путям Windows / Linux (Docker) / macOS.
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def find_cyrillic_font() -> str:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    raise SystemExit(
        "Не найден TTF-шрифт с кириллицей. Добавьте путь к шрифту в FONT_CANDIDATES."
    )


def render_text_pdf(text: str) -> fitz.Document:
    """Собрать обычный PDF с текстом поэмы (промежуточный шаг)."""
    fontfile = find_cyrillic_font()
    doc = fitz.open()
    page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    page.insert_font(fontname="cyr", fontfile=fontfile)
    y = MARGIN
    for line in text.splitlines():
        if y > PAGE_HEIGHT - MARGIN:
            page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            page.insert_font(fontname="cyr", fontfile=fontfile)
            y = MARGIN
        # Заголовки чуть крупнее
        size = FONT_SIZE + 4 if line.startswith("#") else FONT_SIZE
        clean = line.lstrip("#").strip()
        if clean:
            page.insert_text((MARGIN, y), clean, fontsize=size, fontname="cyr")
        y += LINE_HEIGHT
    return doc


def rasterize(doc: fitz.Document) -> fitz.Document:
    """Превратить каждую страницу в картинку — текстовый слой исчезает."""
    scan = fitz.open()
    for page in doc:
        # 150 dpi: достаточно для OCR, файл остаётся небольшим
        pixmap = page.get_pixmap(dpi=150)
        image_page = scan.new_page(width=page.rect.width, height=page.rect.height)
        image_page.insert_image(page.rect, pixmap=pixmap)
    return scan


if __name__ == "__main__":
    if not POEM_PATH.exists():
        raise SystemExit("Сначала сгенерируйте поэму: uv run python scripts/make_poem.py")
    text = POEM_PATH.read_text(encoding="utf-8")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    text_pdf = render_text_pdf(text)
    scan_pdf = rasterize(text_pdf)
    scan_pdf.save(str(OUTPUT_PATH))

    # Самопроверка: в «скане» не должно быть текстового слоя
    with fitz.open(str(OUTPUT_PATH)) as check:
        extracted = "".join(page.get_text() for page in check)
    assert not extracted.strip(), "Ошибка: в скане остался текстовый слой!"
    print(f"Готово: {OUTPUT_PATH} ({scan_pdf.page_count} стр., текстового слоя нет)")
