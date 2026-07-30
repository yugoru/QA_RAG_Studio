"""Точка входа backend.

Запуск для разработки:
    uv run uvicorn backend.app.main:app --reload --port 8000

Приложение стартует без единого API-ключа: ключи нужны только в момент
обращения к выбранному облачному провайдеру LLM.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from backend.app.api import documents, eval, health, history, search, settings, stats
from backend.app.core.constants import APP_NAME, APP_VERSION
from backend.app.core.errors import AppError
from backend.app.core.logging import configure_logging
from backend.app.services.container import ServiceContainer


def create_app(container: ServiceContainer | None = None) -> FastAPI:
    """Фабрика приложения. Тесты передают свой контейнер с фейками."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        app.state.container = container or ServiceContainer()
        logger.info("{} v{} запущен", APP_NAME, APP_VERSION)
        yield
        app.state.container.close()

    app = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description="Учебное RAG-приложение для курса «ИИ в тестировании»",
        lifespan=lifespan,
    )

    # Frontend (Streamlit) живёт на другом порту — разрешаем ему запросы
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        """Единый формат ошибок: {"error": "...", "hint": "что сделать"}."""
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.message, "hint": exc.hint},
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Необработанная ошибка: {}", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Внутренняя ошибка: {exc}",
                "hint": "Подробности в логах backend (docker compose logs backend).",
            },
        )

    for router_module in (health, documents, search, settings, history, eval, stats):
        app.include_router(router_module.router)

    return app


app = create_app()
