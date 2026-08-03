"""IngestionService — координатор индексации.

Конвейер для каждого документа:
    файл → лоадер (парсинг/OCR) → чанкование → эмбеддинги → Chroma
                                        ↘ чанки с текстом → SQLite

Ключевые свойства:
- работает в фоновом потоке, прогресс поллится через /api/index/{task_id};
- инкрементальность: чанк с тем же хэшем текста и теми же параметрами
  индексации не пересчитывается (эмбеддинги — самая дорогая часть);
- ошибка одного файла не роняет весь батч — статус и текст ошибки
  видны по каждому файлу отдельно.
"""

from __future__ import annotations

import asyncio
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from backend.app.core.errors import AppError
from backend.app.core.settings import AppConfig, index_fingerprint
from backend.app.models.db import Database
from backend.app.services.chunking import ChunkService
from backend.app.services.loaders.registry import LoaderRegistry
from backend.app.services.vector_store import VectorStore


class Embedder(Protocol):
    """Что ingestion требует от эмбеддера (реализации: EmbeddingService, FakeEmbedder)."""

    model_name: str

    def embed_texts(self, texts: list[str], kind: str = "passage") -> list[list[float]]: ...


class IndexInvalidator(Protocol):
    """Кому сообщить, что индекс изменился (BM25 нужно перестроить)."""

    def mark_dirty(self) -> None: ...


# doc2query: промпт генерации вопросов к чанку
QUESTIONS_PROMPT = """\
Прочитай фрагмент документа и сформулируй {n} коротких вопроса, на которые
этот фрагмент отвечает. Пиши так, как спросил бы обычный пользователь.
Выведи только вопросы, по одному на строку, без нумерации.
"""


@dataclass
class FileProgress:
    doc_id: str
    filename: str
    status: str = "pending"  # pending|parsing|ocr|chunking|embedding|done|error|skipped
    error: str | None = None


@dataclass
class IndexTask:
    task_id: str
    status: str = "pending"  # pending|running|done|error
    stage: str = ""
    percent: int = 0
    current_file: str | None = None
    files: list[FileProgress] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "stage": self.stage,
            "percent": self.percent,
            "current_file": self.current_file,
            "files": [vars(f) for f in self.files],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


class IngestionService:
    """Запускает и отслеживает фоновые задачи индексации."""

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        chunker: ChunkService,
        registry: LoaderRegistry,
        get_config,  # () -> AppConfig — настройки читаются в момент запуска
        get_embedder,  # () -> Embedder
        lexical: IndexInvalidator | None = None,
        get_llm=None,  # () -> LLMService — нужен только для doc2query
    ):
        self.db = db
        self.vector_store = vector_store
        self.chunker = chunker
        self.registry = registry
        self.get_config = get_config
        self.get_embedder = get_embedder
        self.lexical = lexical
        self.get_llm = get_llm
        self._tasks: dict[str, IndexTask] = {}
        self._lock = threading.Lock()

    # ── публичный интерфейс ──────────────────────────────────────────

    def start(self, doc_ids: list[str] | None, force: bool = False) -> str:
        """Запустить индексацию в фоне. Возвращает task_id для поллинга."""
        if doc_ids is None:
            doc_ids = [d["id"] for d in self.db.list_documents()]
        docs = [self.db.get_document(d) for d in doc_ids]
        missing = [doc_ids[i] for i, d in enumerate(docs) if d is None]
        if missing:
            raise AppError(
                f"Документы не найдены: {', '.join(missing[:5])}",
                hint="Обновите список документов и попробуйте ещё раз.",
            )
        if not docs:
            raise AppError(
                "Нет документов для индексации.",
                hint="Сначала загрузите документы на странице «Документы».",
            )

        task = IndexTask(
            task_id=uuid.uuid4().hex,
            files=[FileProgress(doc_id=d["id"], filename=d["filename"]) for d in docs],
        )
        with self._lock:
            self._tasks[task.task_id] = task

        thread = threading.Thread(
            target=self._run, args=(task, [d["id"] for d in docs], force), daemon=True
        )
        thread.start()
        return task.task_id

    def progress(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise AppError(
                "Задача индексации не найдена.",
                hint="Возможно, backend перезапускался. Запустите индексацию заново.",
                status_code=404,
            )
        return task.to_dict()

    # ── фоновая работа ───────────────────────────────────────────────

    def _run(self, task: IndexTask, doc_ids: list[str], force: bool) -> None:
        task.status = "running"
        task.started_at = datetime.now(UTC).isoformat()
        try:
            config = self.get_config()
            embedder = self.get_embedder()
            fingerprint = index_fingerprint(config)

            self._check_model_compatibility(embedder.model_name, force, doc_ids)

            for position, doc_id in enumerate(doc_ids):
                file_state = task.files[position]
                task.current_file = file_state.filename
                task.percent = int(position / len(doc_ids) * 100)
                try:
                    self._index_one(doc_id, file_state, task, config, embedder,
                                    fingerprint, force)
                except AppError as exc:
                    self._fail_file(file_state, doc_id, f"{exc.message} {exc.hint}".strip())
                except Exception as exc:
                    logger.exception("Ошибка индексации {}", file_state.filename)
                    self._fail_file(file_state, doc_id, str(exc))

            # Запоминаем параметры, которыми построен индекс, —
            # по ним определяется «устарел ли индекс» после смены настроек
            self.db.state_set("index_fingerprint", fingerprint)
            if self.lexical is not None:
                self.lexical.mark_dirty()

            task.percent = 100
            task.current_file = None
            task.stage = "Готово"
            task.status = "done"
        except AppError as exc:
            task.status = "error"
            task.error = f"{exc.message} {exc.hint}".strip()
        except Exception as exc:
            logger.exception("Индексация упала")
            task.status = "error"
            task.error = str(exc)
        finally:
            task.finished_at = datetime.now(UTC).isoformat()

    def _check_model_compatibility(
        self, model_name: str, force: bool, doc_ids: list[str]
    ) -> None:
        """Смена модели эмбеддингов: старый индекс несовместим с новой моделью."""
        stored_model = self.vector_store.index_model()
        if stored_model is None or stored_model == model_name:
            return
        all_doc_ids = {d["id"] for d in self.db.list_documents()}
        if force and set(doc_ids) == all_doc_ids:
            # Полная переиндексация всем набором — можно пересоздать индекс
            logger.info("Смена модели эмбеддингов: {} → {}, индекс пересоздаётся",
                        stored_model, model_name)
            self.vector_store.reset()
            return
        raise AppError(
            f"Индекс построен моделью «{stored_model}», а выбрана «{model_name}». "
            "Вектора разных моделей несовместимы.",
            hint="Запустите полную переиндексацию всех документов (кнопка "
                 "«Переиндексировать всё» на странице «Документы»).",
        )

    def _index_one(
        self,
        doc_id: str,
        file_state: FileProgress,
        task: IndexTask,
        config: AppConfig,
        embedder: Embedder,
        fingerprint: str,
        force: bool,
    ) -> None:
        doc = self.db.get_document(doc_id)
        assert doc is not None

        # Инкрементальность уровня документа: ничего не менялось — пропускаем
        if not force and doc["status"] == "indexed" and doc["index_fingerprint"] == fingerprint:
            file_state.status = "skipped"
            logger.info("Пропуск (не изменился): {}", doc["filename"])
            return

        # 1. Парсинг (для сканов — OCR)
        task.stage = "Парсинг"
        file_state.status = "parsing"
        self.db.update_document(doc_id, status="parsing", error=None)
        loader = self.registry.get_loader(
            doc["source_type"], doc["filename"], config.ocr, bool(doc["force_ocr"])
        )
        parsed = loader.load(Path(doc["stored_path"]))
        if parsed.ocr_used:
            file_state.status = "ocr"
            self.db.update_document(doc_id, status="ocr")

        if not parsed.blocks or not any(b.text.strip() for b in parsed.blocks):
            raise AppError(
                "Из файла не удалось извлечь текст.",
                hint="Если это скан — попробуйте флаг «Принудительный OCR» при загрузке.",
            )

        # 2. Чанкование
        task.stage = "Чанкование"
        file_state.status = "chunking"
        drafts = self.chunker.split(parsed, config.chunking, doc["filetype"])
        new_chunks = [
            {**draft, "id": f"{doc_id}:{draft['chunk_index']}"} for draft in drafts
        ]

        # 3. Инкрементальность уровня чанков: не пересчитывать совпавшие
        old_chunks = {c["id"]: c for c in self.db.get_chunks(doc_id)}
        can_reuse = not force and doc["index_fingerprint"] == fingerprint
        reusable_ids = [
            c["id"] for c in new_chunks
            if can_reuse
            and c["id"] in old_chunks
            and old_chunks[c["id"]]["sha256"] == c["sha256"]
            and old_chunks[c["id"]]["embedded"]
        ]
        # Проверяем, что «переиспользуемые» вектора реально есть в Chroma
        reusable_ids = list(self.vector_store.existing_ids(reusable_ids))
        to_embed = [c for c in new_chunks if c["id"] not in set(reusable_ids)]

        # Чанки, которых больше нет (документ стал короче), убираем из Chroma
        # вместе с их вопросами-спутниками (doc2query)
        removed_ids = [cid for cid in old_chunks if cid not in {c["id"] for c in new_chunks}]
        removed_ids += [f"{cid}::q{i}" for cid in removed_ids for i in range(3)]
        self.vector_store.delete_ids(removed_ids)

        # doc2query: сгенерировать вопросы к новым/изменённым чанкам —
        # до записи в БД, чтобы вопросы попали в метаданные чанка
        if config.chunking.generate_questions and to_embed:
            task.stage = "Генерация вопросов (doc2query)"
            self._generate_questions(to_embed, config)

        for chunk in new_chunks:
            chunk["embedded"] = chunk["id"] in set(reusable_ids)
        self.db.replace_chunks(doc_id, new_chunks)

        # 4. Эмбеддинги — только для новых/изменённых чанков
        task.stage = "Эмбеддинги"
        file_state.status = "embedding"
        self.db.update_document(doc_id, status="indexing")
        if to_embed:
            logger.info(
                "Эмбеддинги: {} новых чанков из {} ({})",
                len(to_embed), len(new_chunks), doc["filename"],
            )
            batch = config.embeddings.batch_size
            for start in range(0, len(to_embed), batch):
                chunk_batch = to_embed[start : start + batch]
                vectors = embedder.embed_texts(
                    [c["text"] for c in chunk_batch], kind="passage"
                )
                self.vector_store.upsert(
                    embedder.model_name,
                    ids=[c["id"] for c in chunk_batch],
                    embeddings=vectors,
                    metadatas=[self._chroma_metadata(doc, c) for c in chunk_batch],
                )
                self.db.mark_chunks_embedded([c["id"] for c in chunk_batch])
                self._embed_generated_questions(doc, chunk_batch, embedder)
        else:
            logger.info("Все чанки без изменений, эмбеддинги не пересчитаны: {}",
                        doc["filename"])

        # 5. Готово
        self.db.update_document(
            doc_id,
            status="indexed",
            num_pages=parsed.num_pages,
            ocr_used=int(parsed.ocr_used),
            indexed_at=datetime.now(UTC).isoformat(),
            index_fingerprint=fingerprint,
            error=None,
        )
        file_state.status = "done"

    # ── doc2query ────────────────────────────────────────────────────

    def _generate_questions(self, chunks: list[dict[str, Any]], config: AppConfig) -> None:
        """Сгенерировать LLM-ом вопросы к чанкам (кладутся в metadata)."""
        if self.get_llm is None:
            logger.warning("doc2query включён, но LLM не подключён — пропускаю")
            return
        llm = self.get_llm()
        n = config.chunking.questions_per_chunk
        prompt = QUESTIONS_PROMPT.format(n=n)
        for chunk in chunks:
            try:
                # Ingestion работает в обычном потоке, LLM-клиент асинхронный —
                # запускаем каждый вызов через event loop
                text, _ = asyncio.run(llm.generate([
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": chunk["text"][:2000]},
                ]))
                questions = [
                    re.sub(r"^[\d\-.)\s]+", "", line).strip()
                    for line in text.splitlines() if line.strip()
                ][:n]
                if questions:
                    chunk.setdefault("metadata", {})["generated_questions"] = questions
            except Exception as exc:
                # Вопросы — улучшение, а не необходимость: ошибка LLM
                # не должна ронять индексацию
                logger.warning("doc2query не сработал для чанка {}: {}",
                               chunk.get("id"), exc)

    def _embed_generated_questions(
        self, doc: dict[str, Any], chunks: list[dict[str, Any]], embedder: Embedder
    ) -> None:
        """Проиндексировать вопросы-спутники: id = «chunk_id::qN»."""
        ids, texts, metadatas = [], [], []
        for chunk in chunks:
            for i, question in enumerate(
                (chunk.get("metadata") or {}).get("generated_questions", [])
            ):
                ids.append(f"{chunk['id']}::q{i}")
                texts.append(question)
                metadatas.append(self._chroma_metadata(doc, chunk))
        if not ids:
            return
        vectors = embedder.embed_texts(texts, kind="passage")
        self.vector_store.upsert(embedder.model_name, ids, vectors, metadatas)
        logger.info("doc2query: проиндексировано вопросов: {}", len(ids))

    def _fail_file(self, file_state: FileProgress, doc_id: str, message: str) -> None:
        file_state.status = "error"
        file_state.error = message
        self.db.update_document(doc_id, status="error", error=message)

    @staticmethod
    def _chroma_metadata(doc: dict[str, Any], chunk: dict[str, Any]) -> dict[str, Any]:
        """Метаданные для Chroma: только то, по чему фильтруем (без None)."""
        metadata = {
            "doc_id": doc["id"],
            "collection": doc["collection"],
            "source_type": doc["source_type"],
        }
        if chunk.get("page") is not None:
            metadata["page"] = chunk["page"]
        if chunk.get("issue_key"):
            metadata["issue_key"] = chunk["issue_key"]
        return metadata
