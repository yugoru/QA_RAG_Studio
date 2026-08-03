"""Настройки, профили, список моделей Ollama."""

from typing import Any

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_container
from backend.app.core.errors import AppError
from backend.app.models.schemas import (
    LLMProviderPresetOut,
    OllamaModelsResponse,
    SettingsOut,
    SettingsUpdate,
)
from backend.app.services.container import ServiceContainer

router = APIRouter(tags=["settings"])


def _settings_out(container: ServiceContainer) -> SettingsOut:
    stale, reason = container.settings.index_stale()
    return SettingsOut(
        config=container.settings.export_profile(),
        llm_presets=[
            LLMProviderPresetOut(**p) for p in container.settings.llm_presets_for_ui()
        ],
        index_stale=stale,
        index_stale_reason=reason,
        default_system_prompt=container.settings.default_system_prompt(),
    )


@router.get("/api/settings", response_model=SettingsOut)
def get_settings(container: ServiceContainer = Depends(get_container)) -> SettingsOut:
    return _settings_out(container)


@router.put("/api/settings", response_model=SettingsOut)
def update_settings(
    body: SettingsUpdate, container: ServiceContainer = Depends(get_container)
) -> SettingsOut:
    container.settings.update(body.config)
    return _settings_out(container)


# Версия формата профиля: поднимаем при несовместимых изменениях AppConfig
PROFILE_VERSION = 1


@router.get("/api/settings/export")
def export_profile(container: ServiceContainer = Depends(get_container)) -> dict[str, Any]:
    return {"profile_version": PROFILE_VERSION, **container.settings.export_profile()}


@router.post("/api/settings/import", response_model=SettingsOut)
def import_profile(
    body: dict[str, Any], container: ServiceContainer = Depends(get_container)
) -> SettingsOut:
    version = body.pop("profile_version", PROFILE_VERSION)
    if version > PROFILE_VERSION:
        raise AppError(
            f"Профиль создан более новой версией приложения (формат {version}).",
            hint="Обновите QA RAG Studio или экспортируйте профиль заново "
                 "из текущей версии.",
        )
    container.settings.import_profile(body)
    return _settings_out(container)


@router.get("/api/settings/llm-models", response_model=OllamaModelsResponse)
async def list_llm_models(
    container: ServiceContainer = Depends(get_container),
) -> OllamaModelsResponse:
    """Список моделей текущего LLM-провайдера (для Ollama — скачанные)."""
    try:
        models = await container.get_llm().list_models()
        return OllamaModelsResponse(models=models)
    except AppError as exc:
        return OllamaModelsResponse(models=[], error=exc.message, hint=exc.hint)
