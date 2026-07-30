# QA RAG Studio — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline, послойно — сессия автономная). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Эталонный учебный open-source репозиторий: полнофункциональное RAG-приложение (FastAPI + Streamlit + ChromaDB + SQLite + Docling + sentence-transformers) для курса «ИИ в тестировании».

**Architecture:** Backend — слой сервисов с внедрением зависимостей через конструктор (контейнер собирается в lifespan FastAPI). Два слоя хранения: SQLite — источник истины (документы, чанки, история, трейсы, eval), Chroma — только вектора. Frontend — Streamlit multipage, общается с backend исключительно через `frontend/api_client.py`.

**Tech Stack:** Python 3.12+, uv, FastAPI, Pydantic v2, pydantic-settings, Streamlit, chromadb (persistent), SQLite (stdlib sqlite3), sentence-transformers, rank-bm25, Docling (EasyOCR/RapidOCR), PyMuPDF, openai SDK, httpx, loguru, pytest, ruff, Docker Compose.

## Global Constraints

- Запрещены: LangChain, LlamaIndex, Haystack, FAISS, Tesseract.
- Язык: UI/README/docstrings — русский; идентификаторы — английские.
- Приложение стартует без единого API-ключа; никаких сетевых вызовов при импорте модулей.
- Секреты только в `.env` (`.env.example` в репо). Лицензия MIT. Без телеметрии.
- Фраза-константа отказа: `Ответ в документах не найден` (одна константа для промпта и eval).
- Ошибки API в формате `{"error": "...", "hint": "..."}`.
- Тесты не качают модели и не требуют ключей (FakeLLM — детерминированный, FakeEmbedder — хэш-вектора).
- Heavy ML-зависимости (sentence-transformers, docling, easyocr) — в extras `ml` и `parsing`; базовая установка лёгкая, Docker ставит всё. Импорт heavy-библиотек — лениво, внутри функций.
- Эмбеддинг по умолчанию: BAAI/bge-m3; e5-семейство получает префиксы `query:`/`passage:` автоматически.
- Python `requires-python >= 3.12`; Docker-образ python:3.12-slim.

---

## Зафиксированные контракты

### Структура репозитория

Как в ТЗ (§3). Ключевые модули backend:

```
backend/app/
├── main.py                 # FastAPI app, lifespan → ServiceContainer
├── core/
│   ├── settings.py         # AppSettings (pydantic-settings) + слои: default json → storage/settings.json → .env
│   ├── constants.py        # NOT_FOUND_PHRASE, лимиты, whitelist расширений
│   ├── logging.py          # конфиг loguru
│   └── errors.py           # AppError(message, hint) + FastAPI handler
├── models/
│   ├── db.py               # схема SQLite + Database (тонкая обёртка sqlite3)
│   └── schemas.py          # все Pydantic-схемы API
├── services/
│   ├── container.py        # ServiceContainer: собирает все сервисы
│   ├── documents.py        # DocumentService
│   ├── ingestion.py        # IngestionService + TaskRegistry (прогресс)
│   ├── loaders/            # base.py, registry.py, docling_loader.py, text_loader.py,
│   │                       # openapi_loader.py, jira_loader.py, confluence_loader.py, code_zip_loader.py
│   ├── chunking.py         # ChunkService (recursive, markdown, code-by-lines)
│   ├── embeddings.py       # EmbeddingService (local ST / OpenAI-compatible / fake)
│   ├── vector_store.py     # VectorStore (Chroma, проверка модели коллекции)
│   ├── lexical.py          # LexicalIndex (BM25 из SQLite)
│   ├── search.py           # SearchService (vector/bm25/hybrid+RRF, MMR, фильтры)
│   ├── rerank.py           # RerankService (CrossEncoder, opt-in)
│   ├── llm.py              # LLMService (openai SDK, пресеты, человеческие ошибки)
│   ├── chat.py             # ChatService (rewriting → retrieval → prompt → stream → citations)
│   ├── trace.py            # TraceService
│   ├── history.py          # HistoryService
│   ├── settings_service.py # SettingsService (persist, профили, флаг stale-индекса)
│   ├── stats.py            # StatsService
│   ├── eval.py             # EvalService
│   └── fakes.py            # FakeEmbedder (хэш-вектора), FakeLLM (детерминированный)
└── api/
    ├── deps.py             # достаёт контейнер из app.state
    ├── health.py, documents.py, collections.py, index.py, search.py,
    ├── ask.py (SSE), trace.py, settings.py, history.py, eval.py, stats.py, danger.py
```

### Схема SQLite (`storage/app.db`)

```sql
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,              -- uuid4 hex
  filename TEXT NOT NULL,
  filetype TEXT NOT NULL,           -- расширение без точки
  source_type TEXT NOT NULL,        -- generic|api|jira|confluence|code|scan
  collection TEXT NOT NULL DEFAULT 'default',
  sha256 TEXT NOT NULL,             -- содержимое файла
  size_bytes INTEGER NOT NULL,
  num_pages INTEGER,
  status TEXT NOT NULL,             -- uploaded|parsing|ocr|parsed|indexing|indexed|error
  error TEXT,
  ocr_used INTEGER NOT NULL DEFAULT 0,
  force_ocr INTEGER NOT NULL DEFAULT 0,
  stored_path TEXT NOT NULL,        -- путь в documents/
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  indexed_at TEXT,
  index_fingerprint TEXT            -- хэш параметров чанкования+модели на момент индексации
);
CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,              -- f"{doc_id}:{chunk_index}"
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index INTEGER NOT NULL,
  text TEXT NOT NULL,
  sha256 TEXT NOT NULL,             -- хэш текста чанка
  page INTEGER,
  heading_path TEXT,
  issue_key TEXT,
  path TEXT,
  language TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  embedded INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS collections (
  name TEXT PRIMARY KEY, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS qa_history (
  id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
  content TEXT NOT NULL, citations_json TEXT, trace_id TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS query_traces (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL,        -- ask|search|compare
  question TEXT, rewritten_query TEXT, params_json TEXT,
  stages_json TEXT,                               -- [{name, duration_ms, detail}]
  chunks_json TEXT, final_prompt TEXT, answer TEXT,
  usage_json TEXT, session_id TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
  id TEXT PRIMARY KEY, dataset_name TEXT NOT NULL, created_at TEXT NOT NULL,
  settings_json TEXT NOT NULL, summary_json TEXT NOT NULL, results_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS app_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- app_state: 'index_fingerprint' (параметры действующего индекса), служебные флаги
```

### Ключевые схемы Pydantic (models/schemas.py)

- `HealthResponse{status, app_version, llm: {provider, base_url, model, reachable?}, embeddings: {provider, model}, index: {documents, chunks, stale: bool, stale_reason?}}`
- `DocumentOut{id, filename, filetype, source_type, collection, status, error?, size_bytes, num_pages?, ocr_used, chunk_count, created_at, indexed_at?}`
- `UploadResponse{documents: [DocumentOut], skipped: [str], updated: [str]}`
- `IndexRequest{doc_ids?: [str], all: bool=false, force: bool=false}` → `IndexTaskOut{task_id}`
- `IndexProgress{task_id, status: pending|running|done|error, stage, percent, current_file?, files: [{doc_id, filename, status, error?}], started_at, finished_at?}`
- `SearchRequest{query, mode: vector|bm25|hybrid, top_k=5, threshold?, filters?: {collection?, source_type?, doc_id?}, use_mmr=false, mmr_lambda=0.5, use_reranker=false}` → `SearchResponse{results: [ChunkHit], trace_id, timings}`; `ChunkHit{chunk_id, doc_id, filename, page?, heading_path?, source_type, text, score, rank, pre_rerank_rank?}`
- `AskRequest{question, session_id, stream=true, use_history=false, collection?: str, compare_no_rag=false, overrides?: dict}` → JSON `AskResponse{answer, answer_no_rag?, citations: [Citation], trace_id, usage: {prompt_tokens, completion_tokens, estimated}}`; SSE события: `token`, `citations`, `usage`, `done`, `error`
- `TraceOut{id, kind, question, rewritten_query?, params, stages: [{name, duration_ms, detail}], chunks: [ChunkHit], final_prompt?, answer?, usage?, created_at}`
- `SettingsOut / SettingsUpdate` — зеркало AppSettings без секретов (api_key отдаётся как `is_set: bool`)
- `EvalRunRequest{dataset: builtin-имя | uploaded-контент, top_k?}` → `EvalReport{run_id, dataset_name, summary: {total, retrieval_hit_rate, keyword_coverage_avg, refusal_accuracy, avg_latency_ms}, rows: [...]}`
- `ErrorBody{error, hint}`

### Контракт REST — как в ТЗ §6, без изменений.

### Пресеты LLM-провайдеров (уточнение заказчика)

Развилка облачных и локальных провайдеров. Пресеты: **OpenAI** (`https://api.openai.com/v1`, ключ `OPENAI_API_KEY`), **DeepSeek** (`https://api.deepseek.com/v1`, ключ `DEEPSEEK_API_KEY`), **Ollama** (`http://ollama:11434/v1`, без ключа, + список моделей через `/api/tags`), **LM Studio** (`http://host.docker.internal:1234/v1`), **Custom** (любой OpenAI-совместимый base_url, ключ `CUSTOM_LLM_API_KEY`). Выбор провайдера и модели — в UI (Настройки → LLM), ключи — только в `.env`.

### Решения (фиксируются, ADR при необходимости)

1. **Chroma:** одна коллекция `main`, метаданные `{"embedding_model": ...}`; коллекции приложения — поле `collection` в метаданных чанков (where-фильтр). Несовпадение модели → `AppError` с подсказкой «переиндексируйте».
2. **BM25:** in-memory `BM25Okapi`, пересборка после индексации/удаления; токенизация `re.findall(r"\w+", lower)`.
3. **RRF:** `score(d) = Σ 1/(rrf_k + rank_i)`, `rrf_k` настраиваемый (default 60).
4. **MMR:** свой, поверх top_n кандидатов (вектора из Chroma `include=["embeddings"]`), lambda настраиваемая.
5. **Фоновая индексация:** `TaskRegistry` (in-memory dict) + `asyncio.create_task(to_thread(...))`; прогресс поллится.
6. **Fingerprint индекса:** sha256 от `{chunk_size, chunk_overlap, embedding_provider, embedding_model}`; расхождение с текущими настройками → `index.stale=true` → баннер в UI.
7. **Extras:** `[project.optional-dependencies] ml = [sentence-transformers], parsing = [docling, easyocr, rapidocr-onnxruntime], rerank`; Docker ставит всё; тесты — на фейках. ADR-001.
8. **Confluence-очистка:** beautifulsoup4 (лёгкая, не в запрещённом списке).
9. **Fakes:** `services/fakes.py` — FakeEmbedder (детерминированные хэш-вектора dim=64, косинус осмыслен на пересечении токенов), FakeLLM (эхо контекста/правил, для тестов отказа).

---

## Задачи (слои)

### Task 1: Скелет проекта
Files: pyproject.toml, uv.lock, .gitignore, .env.example, LICENSE, Makefile, config/settings.default.json, backend/app/core/*, backend/app/models/schemas.py (все схемы), README-заглушка.
Steps: [ ] pyproject+lock; [ ] core.settings со слоями; [ ] constants (NOT_FOUND_PHRASE, whitelist); [ ] errors; [ ] схемы; [ ] ruff чистый; [ ] commit.

### Task 2: Слой хранения
Files: models/db.py, services/vector_store.py, services/documents.py, tests/test_db.py, tests/test_vector_store.py.
Contract: `Database(path)` — `.executescript(SCHEMA)` при старте, методы-репозитории (insert_document, upsert_chunks, get_chunks(filters), delete_document, state_get/set, история/трейсы/eval CRUD). `VectorStore(path, collection_name='main')`: `ensure_model(model_name)` (ошибка при несовпадении), `upsert(ids, embeddings, metadatas)`, `query(embedding, top_k, where)`, `get_embeddings(ids)`, `delete(ids|doc_id)`, `reset()`.
Steps: [ ] тесты; [ ] реализация; [ ] pytest зелёный; [ ] commit.

### Task 3: Chunking + лоадеры + ingestion
Files: services/chunking.py, services/loaders/*, services/ingestion.py, tests/test_chunking.py, tests/test_loaders.py (+fixtures: openapi.yaml, jira.csv, confluence.html, repo.zip), tests/test_ingestion.py.
Contract: `Loader.load(path, meta) -> ParsedDocument{text_blocks: [Block{text, page?, heading_path?, extra}] , num_pages?, source_type}`; `ChunkService.split(parsed, params) -> [ChunkDraft]`; `IngestionService.ingest(doc_ids, force, progress_cb)` — дедуп sha256, инкрементальность по хэшу чанка+fingerprint, ошибки per-file. Docling/OCR — лениво, отдельный `docling_loader` c PyMuPDF-детектом текстового слоя (постранично).
Steps: [ ] unit-тесты чанкера (размер/overlap/markdown-заголовки); [ ] лоадеры OpenAPI (1 endpoint = 1 чанк), Jira CSV (гибкий маппинг), Confluence HTML (чистка), zip-код (whitelist, игнор .git/node_modules); [ ] ingestion c FakeEmbedder: инкрементальность (повторный прогон — 0 пересчётов); [ ] commit.

### Task 4: Embeddings + поиск
Files: services/embeddings.py, services/fakes.py, services/lexical.py, services/search.py, services/rerank.py, tests/test_search.py (RRF, MMR, hybrid, фильтры, threshold).
Contract: `EmbeddingService.embed_texts(texts, kind='passage'|'query') -> list[list[float]]` (префиксы e5, батчи, нормализация); `SearchService.search(SearchRequest) -> [ChunkHit]`.
Steps: [ ] unit RRF/MMR на синтетике; [ ] интеграция bm25+vector на FakeEmbedder; [ ] commit.

### Task 5: LLM + Chat + Trace + History
Files: services/llm.py, services/chat.py, services/trace.py, services/history.py, tests/test_chat.py.
Contract: `LLMService.chat(messages, stream, **params) -> AsyncIterator[str] | str + usage`; переводы ошибок (нет ключа/Ollama недоступен/модель не найдена). `ChatService.ask(AskRequest) -> AsyncIterator[SSE-событий]`: rewriting (если история) → retrieval → контекст `[1..n]` с бюджетом → системный промпт (редактируемый, NOT_FOUND_PHRASE) → стрим → citations `[n]`→чанк → трейс полный (этапы+тайминги+промпт+usage). compare_no_rag — параллельный второй вызов без контекста.
Steps: [ ] FakeLLM-тесты (citations, отказ, rewriting, trace записан); [ ] commit.

### Task 6: REST API + интеграционные тесты
Files: main.py, api/*, services/container.py, services/settings_service.py, services/stats.py, tests/test_api.py (TestClient, полный путь ingest→index→search→ask на фейках).
Steps: [ ] все роуты §6; [ ] единый обработчик ошибок `{error, hint}`; [ ] интеграционный тест end-to-end; [ ] commit.

### Task 7: EvalService
Files: services/eval.py, api/eval.py, tests/test_eval.py, examples/eval/poem.yaml, examples/eval/shop.yaml.
Contract: датасет YAML/CSV `{id, question, expected_keywords[], reference_answer?, must_refuse}`; метрики: retrieval hit@k, keyword coverage, refusal accuracy (точное совпадение с константой), latency; опц. LLM-judge. Отчёты в SQLite; экспорт Markdown; сравнение прогонов.
Steps: [ ] тесты на фейках; [ ] commit.

### Task 8: Frontend Streamlit
Files: frontend/Home.py, frontend/pages/1_📂_Документы.py … 9_ℹ️_О_проекте.py, frontend/components/*, frontend/api_client.py, .streamlit/config.toml.
Steps: [ ] api_client (httpx, единая обработка ErrorBody); [ ] все 10 страниц §15 (стриминг чата, 3 колонки лаборатории, баннер stale-индекса, empty states); [ ] commit.

### Task 9: Примеры данных
Files: examples/poem/poem.md, questions.md, scan/poem_scan.pdf (+генератор scripts/make_scan.py на PyMuPDF), examples/shop/* (requirements.md BR-1..25 с 2 противоречиями, openapi.yaml 8–12 endpoints, jira_export.csv 30–40 issues, confluence_pages/*.html 3–5 стр., release_notes.md ≥2 релиза, known_bugs.md; перекрёстные ссылки BR↔JIRA↔API↔релизы), config/prompts.yaml (20+ промптов).
Steps: [ ] оригинальная кумулятивная поэма 20–25 уровней, 3 ловушки; [ ] 10+2 вопроса; [ ] скан-PDF без текстового слоя; [ ] shop согласован; [ ] commit.

### Task 10: Docker
Files: docker/backend.Dockerfile, docker/frontend.Dockerfile, docker/entrypoint-preload.py, docker-compose.yml (profiles: default, local-llm с ollama), healthchecks.
Steps: [ ] compose up без ключей; [ ] предзагрузка bge-m3 (entrypoint с кэшем в volume); [ ] commit.

### Task 11: README + docs + CI
Files: README.md (9 разделов ТЗ §19, 2 mermaid-диаграммы, запрос для лаборатории), docs/architecture.md, docs/lesson-scenario.md (поминутно, 2 ч), docs/troubleshooting.md, docs/adr/001-extras.md и др., .github/workflows/ci.yml (ruff+pytest).
Steps: [ ] написать; [ ] mermaid валиден; [ ] commit.

### Task 12: Definition of Done
Steps: [ ] pytest полный зелёный; [ ] ruff чистый; [ ] локальная проверка DoD-пунктов, выполнимых без GPU/моделей; [ ] отчёт о прохождении в docs/dod-report.md (честно: что проверено локально, что требует docker-стенда); [ ] финальный commit.

## Self-Review
- Покрытие ТЗ: §4→Task 2; §7→Task 3; §8→Task 3; §9→Task 4; §10→Task 4; §11–12→Task 5; §6→Task 6; §13→Task 7; §15→Task 8; §14→Task 9; §18→Task 10; §19→Task 11; §16→Task 1/6; §17→сквозной; §20→Task 12. Пробелов нет.
- Отступление от микро-шагов TDD-скилла: осознанно — сессия автономная, ТЗ (§21) предписывает послойную реализацию с тестами после каждого слоя; тесты пишутся в рамках каждого слоя.
