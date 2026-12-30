"""
app.py
Точка входа приложения "Компьютерный ИИ-ассистент".

Запускает локальный веб-сервер (Flask) и открывает интерфейс в браузере.
Вся отладочная информация (запуск, входящие запросы, ошибки провайдеров,
статус подключений) выводится в терминал через logger_setup.

Запуск:  python app.py
"""

import json
import logging
import threading
import time
import uuid
import webbrowser

from flask import Flask, Response, jsonify, request, render_template, stream_with_context

import config
import database
import rag
from agent import ComplianceAgent, render_markdown
from logger_setup import setup_logging, get_logger
from providers import CloudProvider, OllamaProvider
from providers.base import ProviderError, ProviderStopped
from report import DocumentReportAgent
from report import render_markdown as render_report_markdown

setup_logging(level=logging.DEBUG if config.DEBUG else logging.INFO)
log = get_logger("app")

app = Flask(__name__)

# Кэширование статики и шаблона отключаем: иначе браузер продолжит
# использовать старую версию script.js/style.css и отрендеренный HTML.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["TEMPLATES_AUTO_RELOAD"] = True

database.init_db()

PROVIDERS = {
    "cloud": CloudProvider(),
    "ollama": OllamaProvider(),
}

# Реестр активных потоковых генераций: request_id -> threading.Event.
# Клиент шлёт свой request_id, по /api/chat/stop мы ставим Event,
# и провайдер закрывает соединение.
_stream_lock = threading.Lock()
_active_streams: dict[str, threading.Event] = {}


def _register_stream(request_id: str) -> threading.Event:
    stop_event = threading.Event()
    with _stream_lock:
        _active_streams[request_id] = stop_event
    return stop_event


_SNIPPET_MAX_LEN = 320
# Длина краткой строки второго яруса контекста: фрагмент показывается
# одной строкой, но с названием раздела — чтобы модель понимала, ГДЕ искать.
_TIER2_SNIPPET_LEN = 160


def _make_snippet(chunk_text: str, max_len: int = None) -> str:
    """Готовит текст чанка для показа пользователю: убирает служебный
    префикс пути заголовков (rag.chunk_text), который нужен модели, но не
    нужен человеку как часть цитаты, и обрезает до разумной длины."""
    text = chunk_text
    if text.startswith("["):
        end = text.find("]\n")
        if end != -1:
            text = text[end + 2:]
    text = text.strip()
    limit = max_len or _SNIPPET_MAX_LEN
    if len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def _chunk_heading(chunk_text: str) -> str:
    """Возвращает путь заголовков чанка («Раздел > Подраздел») или пустую
    строку — нужно для краткого (второго) яруса контекста."""
    if chunk_text.startswith("[") and "]\n" in chunk_text:
        return chunk_text[1:chunk_text.index("]")].strip()
    return ""


def _unregister_stream(request_id: str) -> None:
    with _stream_lock:
        _active_streams.pop(request_id, None)


def _save_check_status(conversation_id: int, text: str, status: str,
                       error: str = None) -> None:
    """Сохраняет в диалоге проверки отметку о том, чем она закончилась.

    Без этого диалог остался бы пустым — в списке это выглядит как
    потерянная история."""
    meta = {"type": "check_status", "status": status}
    if error:
        meta["error"] = error
    database.add_message(conversation_id, "assistant", text, meta=meta)


def _save_report_status(conversation_id: int, text: str, status: str,
                        error: str = None) -> None:
    """Сохраняет в диалоге отчёта отметку о том, чем он закончился.

    Без этого диалог остался бы пустым — в списке это выглядит как
    потерянная история."""
    meta = {"type": "report_status", "status": status}
    if error:
        meta["error"] = error
    database.add_message(conversation_id, "assistant", text, meta=meta)


@app.route("/")
def index():
    log.debug("Открыта главная страница интерфейса.")
    return render_template(
        "index.html",
        cloud_default_base_url=config.CLOUD_DEFAULT_BASE_URL,
        cloud_default_model=config.CLOUD_DEFAULT_MODEL,
        ollama_default_host=config.OLLAMA_DEFAULT_HOST,
        embedding_default_provider=config.EMBEDDING_DEFAULT_PROVIDER,
        embedding_default_model_ollama=config.EMBEDDING_DEFAULT_MODEL_OLLAMA,
        embedding_default_model_cloud=config.EMBEDDING_DEFAULT_MODEL_CLOUD,
        retrieval_default_top_k=config.RETRIEVAL_TOP_K,
    )


@app.route("/api/health")
def health():
    """Статус приложения — используется интерфейсом для индикатора и
    может использоваться для отладки из терминала (curl .../api/health)."""
    log.debug("Проверка состояния приложения (/api/health).")
    return jsonify(status="ok", providers=list(PROVIDERS.keys()))


@app.route("/api/ollama/models")
def ollama_models():
    host = request.args.get("host", "")
    try:
        models = PROVIDERS["ollama"].list_models(host=host)
        return jsonify(ok=True, models=models)
    except ProviderError as exc:
        log.warning("Список моделей Ollama недоступен: %s", exc)
        return jsonify(ok=False, error=str(exc)), 502


@app.route("/api/conversations", methods=["GET"])
def conversations_list():
    """Список диалогов. Параметр type фильтрует по типу: 'chat' — диалоги
    чата, 'check' — проверки документов, 'report' — отчёты по документу.
    Без параметра — все."""
    conv_type = request.args.get("type", "").strip() or None
    if conv_type is not None and conv_type not in database.CONVERSATION_TYPES:
        conv_type = None
    convs = database.list_conversations(conv_type)
    log.debug("Запрошен список диалогов (тип=%s, %d шт.)", conv_type or "все", len(convs))
    return jsonify(ok=True, conversations=convs)


@app.route("/api/conversations", methods=["POST"])
def conversations_create():
    """Создаёт пустой диалог заранее — чтобы можно было прикрепить документ
    ДО отправки первого сообщения (иначе conversation_id появляется только
    вместе с первым сообщением)."""
    conv_type = (request.args.get("type") or request.form.get("type") or "chat").strip()
    if conv_type not in database.CONVERSATION_TYPES:
        conv_type = "chat"
    conversation_id = database.create_conversation(
        first_message="", provider="", model="", conv_type=conv_type
    )
    return jsonify(ok=True, conversation_id=conversation_id)


@app.route("/api/conversations/<int:conversation_id>/messages", methods=["GET"])
def conversation_messages(conversation_id):
    if not database.conversation_exists(conversation_id):
        return jsonify(ok=False, error="Диалог не найден."), 404
    messages = database.get_messages(conversation_id)
    log.debug("Загружена история диалога #%d (%d сообщ.)", conversation_id, len(messages))
    return jsonify(ok=True, messages=messages)


@app.route("/api/conversations/<int:conversation_id>", methods=["DELETE"])
def conversation_delete(conversation_id):
    deleted = database.delete_conversation(conversation_id)
    if not deleted:
        return jsonify(ok=False, error="Диалог не найден."), 404
    return jsonify(ok=True)


@app.route("/api/documents", methods=["GET"])
def documents_list():
    """Список документов базы знаний.

    Все документы общие — область видимости больше не разделяется.
    У каждого документа есть флаг enabled: включён ли он в поиск по базе
    знаний. Именно этим флагом управляют галочки в интерфейсе."""
    docs = database.list_documents()
    enabled_count = sum(1 for doc in docs if doc.get("enabled"))
    return jsonify(ok=True, documents=docs,
                   enabled_count=enabled_count, total_count=len(docs))


@app.route("/api/documents", methods=["PATCH"])
def documents_set_all_enabled():
    """Включает или выключает все документы разом."""
    payload = request.get_json(silent=True) or {}
    if "enabled" not in payload:
        return jsonify(ok=False, error="Не передан параметр 'enabled'."), 400
    enabled = bool(payload.get("enabled"))
    changed = database.set_all_documents_enabled(enabled)
    return jsonify(ok=True, changed=changed)


@app.route("/api/documents/<int:document_id>", methods=["PATCH"])
def documents_set_enabled(document_id):
    """Включает или выключает один документ (галочка у документа в списке)."""
    payload = request.get_json(silent=True) or {}
    if "enabled" not in payload:
        return jsonify(ok=False, error="Не передан параметр 'enabled'."), 400
    if database.get_document(document_id) is None:
        return jsonify(ok=False, error="Документ не найден."), 404
    enabled = bool(payload.get("enabled"))
    database.set_document_enabled(document_id, enabled)
    return jsonify(ok=True, document_id=document_id, enabled=enabled)


@app.route("/api/documents", methods=["POST"])
def documents_upload():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify(ok=False, error="Файл не передан."), 400

    embedding_provider = (request.form.get("embedding_provider") or config.EMBEDDING_DEFAULT_PROVIDER).strip()
    embedding_model = (request.form.get("embedding_model") or "").strip()
    if not embedding_model:
        embedding_model = (config.EMBEDDING_DEFAULT_MODEL_OLLAMA if embedding_provider == "ollama"
                             else config.EMBEDDING_DEFAULT_MODEL_CLOUD)

    try:
        raw_bytes = uploaded.read()
        text = rag.extract_text(uploaded.filename, raw_bytes)
    except ProviderError as exc:
        return jsonify(ok=False, error=str(exc)), 400
    except Exception as exc:
        return jsonify(ok=False, error=f"Не удалось прочитать файл: {exc}"), 400

    embed_kwargs = {}
    if embedding_provider == "cloud":
        embed_kwargs["api_key"] = request.form.get("api_key", "")
        embed_kwargs["base_url"] = request.form.get("base_url", "")
    elif embedding_provider == "ollama":
        embed_kwargs["host"] = request.form.get("host", "")

    log.info("Загрузка документа '%s' в базу знаний (эмбеддинги=%s/%s)",
              uploaded.filename, embedding_provider, embedding_model)
    try:
        result = rag.add_document(
            filename=uploaded.filename, text=text,
            embedding_provider=embedding_provider, embedding_model=embedding_model,
            **embed_kwargs,
        )
    except ProviderError as exc:
        log.error("Ошибка индексации документа '%s': %s", uploaded.filename, exc)
        return jsonify(ok=False, error=str(exc)), 502
    except Exception as exc:
        log.exception("Непредвиденная ошибка индексации документа '%s'", uploaded.filename)
        return jsonify(ok=False, error=f"Внутренняя ошибка: {exc}"), 500

    return jsonify(ok=True, document_id=result["document_id"], chunk_count=result["chunk_count"])


@app.route("/api/documents/reindex", methods=["POST"])
def documents_reindex():
    """Пересобирает векторный индекс базы знаний текущими настройками
    эмбеддингов.

    Нужна, когда модель эмбеддингов сменилась: векторы разных моделей имеют
    разную размерность (768 у nomic-embed-text, 3072 у gemini-embedding-001)
    и в одной коллекции не смешиваются.

    Текст документов берётся из базы знаний (SQLite), заново загружать
    файлы не нужно."""
    payload = request.get_json(silent=True) or {}

    embedding_provider = (payload.get("embedding_provider") or config.EMBEDDING_DEFAULT_PROVIDER).strip()
    embedding_model = (payload.get("embedding_model") or "").strip()
    if not embedding_model:
        embedding_model = (config.EMBEDDING_DEFAULT_MODEL_OLLAMA if embedding_provider == "ollama"
                           else config.EMBEDDING_DEFAULT_MODEL_CLOUD)

    embed_kwargs = {}
    if embedding_provider == "cloud":
        embed_kwargs["api_key"] = payload.get("api_key", "")
        embed_kwargs["base_url"] = payload.get("base_url", "")
    elif embedding_provider == "ollama":
        embed_kwargs["host"] = payload.get("host", "")

    log.info("Переиндексация базы знаний (эмбеддинги=%s/%s)", embedding_provider, embedding_model)
    try:
        results = rag.reindex_all_documents(embedding_provider, embedding_model, **embed_kwargs)
    except ProviderError as exc:
        log.error("Переиндексация не удалась: %s", exc)
        return jsonify(ok=False, error=str(exc)), 400
    except Exception as exc:
        log.exception("Непредвиденная ошибка переиндексации базы знаний")
        return jsonify(ok=False, error=f"Внутренняя ошибка: {exc}"), 500

    failed = [item for item in results if item.get("status") != "ok"]
    error = None
    if failed:
        error = "; ".join(f"#{item['document_id']}: {item['status']}" for item in failed)
    total = sum(item.get("chunk_count", 0) for item in results if item.get("status") == "ok")
    return jsonify(ok=not failed, results=results, chunk_count=total, error=error)


@app.route("/api/documents/<int:document_id>", methods=["DELETE"])
def documents_delete(document_id):
    doc = database.get_document(document_id)
    if doc is None:
        return jsonify(ok=False, error="Документ не найден."), 404
    rag.delete_document(document_id)
    database.delete_document(document_id)
    return jsonify(ok=True)


def _compose_system_prompt(user_instructions: str) -> str:
    """Собирает системный промпт для чата: базовые правила ассистента плюс
    пользовательские инструкции из раздела «Настройки».

    Инструкции идут после базовых и помечены как обязательные к исполнению —
    так модель понимает, что это требования пользователя, а не текст
    очередного сообщения в диалоге."""
    base = config.SYSTEM_PROMPT_BASE
    extra = (user_instructions or "").strip()
    if not extra:
        return base
    return (
        f"{base}\n\n"
        "ДОПОЛНИТЕЛЬНЫЕ ИНСТРУКЦИИ ПОЛЬЗОВАТЕЛЯ (обязательны к исполнению):\n"
        f"{extra}"
    )


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    payload = request.get_json(silent=True) or {}

    provider_key = payload.get("provider")
    model = (payload.get("model") or "").strip()
    message = (payload.get("message") or "").strip()
    conversation_id = payload.get("conversation_id")
    request_id = (payload.get("request_id") or "").strip() or str(uuid.uuid4())
    # Пользовательские инструкции из раздела «Настройки» становятся
    # системным промптом.
    instructions = (payload.get("instructions") or "").strip()
    system_prompt = _compose_system_prompt(instructions)

    if provider_key not in PROVIDERS:
        log.warning("Запрошен неизвестный провайдер: %s", provider_key)
        return jsonify(ok=False, error=f"Неизвестный провайдер: {provider_key}"), 400
    if not message:
        return jsonify(ok=False, error="Пустое сообщение."), 400

    # Диалог либо продолжается, либо создаётся новый — заголовок в БД берётся
    # из первого сообщения.
    if conversation_id is not None:
        if not database.conversation_exists(conversation_id):
            return jsonify(ok=False, error=f"Диалог #{conversation_id} не найден."), 404
    else:
        conversation_id = database.create_conversation(
            first_message=message, provider=provider_key, model=model
        )

    database.add_message(conversation_id, "user", message)

    # Контекст для модели — ВСЯ сохранённая история диалога из БД, а не то,
    # что прислал клиент: так контекст достоверен независимо от браузера.
    history = database.get_messages(conversation_id)
    provider_messages = [{"role": m["role"], "content": m["content"]} for m in history]

    log.info("Потоковый запрос: диалог=#%d provider=%s model=%s request_id=%s "
              "сообщений_в_контексте=%d%s",
              conversation_id, provider_key, model, request_id, len(provider_messages),
              f", инструкций_пользователя={len(instructions)}" if instructions else "")

    provider = PROVIDERS[provider_key]
    kwargs = {}
    if provider_key == "cloud":
        kwargs["api_key"] = payload.get("api_key", "")
        kwargs["base_url"] = payload.get("base_url", "")
    elif provider_key == "ollama":
        kwargs["host"] = payload.get("host", "")

    # --- База знаний (RAG) ---
    # Поиск идёт по ИСХОДНОМУ сообщению пользователя, а не по всей истории.
    # Найденные фрагменты подставляются в копию последнего сообщения,
    # которая уходит модели — сохранённое в БД остаётся чистым текстом.
    #
    # Отдельного переключателя базы знаний нет: поиск идёт по тем документам,
    # которые пользователь оставил включёнными. Если включённых документов
    # нет — работаем как обычный чат, без блока про поиск.
    sources = []
    # Причина, по которой поиск не сработал, — показывается пользователю
    # и уходит в поток событий.
    search_error = None
    enabled_documents = database.list_enabled_document_ids()
    if enabled_documents:
        embedding_provider = (payload.get("embedding_provider") or config.EMBEDDING_DEFAULT_PROVIDER).strip()
        embedding_model = (payload.get("embedding_model") or "").strip() or (
            config.EMBEDDING_DEFAULT_MODEL_OLLAMA if embedding_provider == "ollama"
            else config.EMBEDDING_DEFAULT_MODEL_CLOUD
        )
        embed_kwargs = {}
        if embedding_provider == "cloud":
            embed_kwargs["api_key"] = payload.get("api_key", "")
            embed_kwargs["base_url"] = payload.get("base_url", "")
        elif embedding_provider == "ollama":
            embed_kwargs["host"] = payload.get("host", "")

        search_failed = False
        search_error = None
        # Сколько фрагментов уходит в модель целиком и сколько кандидатов
        # сверх этого показывается кратко (второй ярус контекста).
        try:
            top_k = int(payload.get("retrieval_top_k") or config.RETRIEVAL_TOP_K)
        except (TypeError, ValueError):
            top_k = config.RETRIEVAL_TOP_K
        if top_k < 1:
            top_k = config.RETRIEVAL_TOP_K
        tier2_limit = config.RETRIEVAL_TIER2

        try:
            hits = rag.search(message,
                               embedding_provider=embedding_provider,
                               embedding_model=embedding_model,
                               top_k=top_k, extra=tier2_limit, **embed_kwargs)
        except ProviderError as exc:
            log.warning("Поиск по базе знаний не удался (диалог #%d): %s", conversation_id, exc)
            hits = []
            search_failed = True
            # Причину показываем пользователю: чаще всего это несовпадение
            # модели эмбеддингов с той, которой построен индекс.
            search_error = str(exc)

        # Augmentation выполняется ВСЕГДА, когда включена база знаний — даже
        # если hits пуст, иначе модель не узнает, что поиск шёл, и молча
        # ответит из общих знаний.
        if hits:
            # Два яруса контекста: полные фрагменты (модель читает их целиком)
            # и краткие строки сверх top-K — они показывают, что тема
            # встречается и в других местах, почти не увеличивая контекст.
            full_hits = hits[:top_k]
            short_hits = hits[top_k:top_k + tier2_limit]
            found = len(hits)

            def _source_label(h: dict) -> str:
                page = h.get("page")
                return f"{h['filename']}, стр. {page}" if page else h["filename"]

            sources = []
            for tier, group in ((1, full_hits), (2, short_hits)):
                for h in group:
                    sources.append({
                        "filename": h["filename"],
                        "distance": round(h["distance"], 4),
                        "match_type": h.get("match_type", "semantic"),
                        "page": h.get("page"),
                        "snippet": _make_snippet(h["text"],
                                                 _SNIPPET_MAX_LEN if tier == 1 else _TIER2_SNIPPET_LEN),
                        "tier": tier,
                    })

            full_blocks = [
                f"[Источник: {_source_label(h)}]\n{h['text']}" for h in full_hits
            ]
            short_blocks = []
            for h in short_hits:
                heading = _chunk_heading(h["text"])
                place = f"{_source_label(h)} — {heading}" if heading else _source_label(h)
                short_blocks.append(
                    f"[Кратко: {place}] {_make_snippet(h['text'], _TIER2_SNIPPET_LEN)}"
                )
            context_block = "\n\n".join(full_blocks + short_blocks)

            # Счётчик найденного: без него обрезка невидима — модель решила бы,
            # что тема встречается только в показанных местах.
            count_note = (
                f"По теме найдено кандидатов: {found}. "
                f"Полностью приведено фрагментов: {len(full_hits)}. "
                f"Кратко, одной строкой: {len(short_hits)}."
            )
            if found > len(full_hits) + len(short_hits):
                count_note += (
                    f" Остальные {found - len(full_hits) - len(short_hits)} не показаны — "
                    "не утверждай, что тема встречается в базе знаний только в "
                    "перечисленных местах."
                )

            augmented = (
                "Ниже приведены фрагменты из базы знаний пользователя, найденные "
                "по его вопросу.\n"
                "Полные фрагменты приведены целиком, краткие — одной строкой "
                "с указанием файла, страницы и раздела.\n"
                "Правила:\n"
                "1. Если фрагменты отвечают на вопрос — отвечай на их основе и "
                "указывай источник/страницу, на которую опираешься.\n"
                "2. Если ни один фрагмент не относится к вопросу — явно напиши "
                "об этом (например: «В базе знаний по этому вопросу ничего не "
                "нашлось») и только потом, если уместно, ответь из общих знаний, "
                "ясно обозначив это как ответ НЕ по документам.\n"
                "3. Если в полных фрагментах ответа нет, но краткие строки "
                "указывают на подходящие разделы — назови эти разделы и скажи, "
                "что их полный текст не приведён.\n"
                "4. Учитывай счётчик в конце: если кандидатов больше, чем "
                "показано, — не утверждай, что тема встречается только в "
                "перечисленных местах.\n\n"
                f"Фрагменты:\n{context_block}\n\n"
                f"{count_note}\n\n"
                f"Вопрос пользователя: {message}"
            )
        else:
            # Поиск не дал результата. Различаем две ситуации: поиск шёл и
            # ничего не нашлось (сообщаем об этом) и поиск сломался (тогда
            # говорить «ничего не нашлось» было бы неправдой).
            if search_failed:
                augmented = (
                    "Поиск по базе знаний пользователя не удалось выполнить "
                    "(техническая ошибка). Ответь по общим знаниям и явно "
                    "обозначь, что ответ НЕ основан на документах "
                    "пользователя, и не утверждай, что в документах ничего "
                    f"не нашлось.\n\nВопрос пользователя: {message}"
                )
            else:
                augmented = (
                    "Поиск по базе знаний пользователя выполнен, но ни одного "
                    "релевантного фрагмента не найдено. Явно сообщи об этом в начале "
                    "ответа (например: «В базе знаний по этому вопросу ничего не "
                    "нашлось») и только затем, если уместно, ответь из общих знаний, "
                    "ясно обозначив это как ответ НЕ по документам пользователя.\n\n"
                    f"Вопрос пользователя: {message}"
                )

        provider_messages[-1] = {"role": "user", "content": augmented}

    stop_event = _register_stream(request_id)

    def sse(data: dict) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def generate():
        full_text_parts: list[str] = []
        start = time.monotonic()
        try:
            yield sse({"type": "start", "conversation_id": conversation_id,
                        "request_id": request_id, "sources": sources,
                        "search_warning": search_error})

            try:
                for text_chunk in provider.stream_message(provider_messages, model, stop_event,
                                                          system=system_prompt, **kwargs):
                    full_text_parts.append(text_chunk)
                    yield sse({"type": "chunk", "text": text_chunk})
                    if stop_event.is_set():
                        break
            except ProviderError as exc:
                log.error("Ошибка провайдера '%s' (диалог #%d, request_id=%s): %s",
                           provider_key, conversation_id, request_id, exc)
                text_so_far = "".join(full_text_parts)
                if text_so_far:
                    database.add_message(conversation_id, "assistant", text_so_far)
                yield sse({"type": "error", "error": str(exc), "text_so_far": text_so_far,
                            "conversation_id": conversation_id})
                return
            except Exception as exc:  # неожиданная ошибка — логируем полностью
                log.exception("Непредвиденная ошибка потоковой генерации (диалог #%d, request_id=%s)",
                                conversation_id, request_id)
                text_so_far = "".join(full_text_parts)
                if text_so_far:
                    database.add_message(conversation_id, "assistant", text_so_far)
                yield sse({"type": "error", "error": f"Внутренняя ошибка: {exc}",
                            "text_so_far": text_so_far, "conversation_id": conversation_id})
                return

            elapsed = time.monotonic() - start
            text_so_far = "".join(full_text_parts)
            stopped_by_user = stop_event.is_set()

            if text_so_far:
                database.add_message(conversation_id, "assistant", text_so_far)

            log.info("%s за %.2f сек (диалог=#%d, provider=%s, model=%s, символов=%d)",
                       "Генерация остановлена пользователем" if stopped_by_user else "Ответ получен полностью",
                       elapsed, conversation_id, provider_key, model, len(text_so_far))

            yield sse({
                "type": "stopped" if stopped_by_user else "done",
                "conversation_id": conversation_id,
                "elapsed_sec": round(elapsed, 2),
                "context_size": len(provider_messages) + 1,
            })
        finally:
            _unregister_stream(request_id)

    response = Response(stream_with_context(generate()), mimetype="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"  # отключаем буферизацию на реверс-прокси (nginx и т.п.)
    return response


@app.route("/api/chat/stop", methods=["POST"])
def chat_stop():
    payload = request.get_json(silent=True) or {}
    request_id = (payload.get("request_id") or "").strip()

    with _stream_lock:
        stop_event = _active_streams.get(request_id)

    if stop_event is None:
        # Не ошибка сама по себе: генерация могла уже завершиться сама
        # к моменту нажатия "Остановить" — гонка, а не сбой.
        log.debug("Остановка запрошена для неактивного request_id=%s", request_id)
        return jsonify(ok=False, error="Активная генерация с таким идентификатором не найдена."), 404

    stop_event.set()
    log.info("Получен запрос на остановку генерации: request_id=%s", request_id)
    return jsonify(ok=True)


@app.route("/api/check/stream", methods=["POST"])
def check_stream():
    """Агентная проверка документа на соответствие требованиям.

    Пользователь явно указывает РОЛИ документов: один проверяемый и один или
    несколько критериев (методичка, ГОСТ, ТЗ, регламент). Агент извлекает из
    критериев требования, проверяет по ним проверяемый документ и отдаёт
    таблицу соответствия.

    Поток событий: stage (этап), requirements (найденные требования),
    verdict (вердикт по очередному требованию), result (итоговый отчёт),
    stopped / error."""
    payload = request.get_json(silent=True) or {}

    provider_key = payload.get("provider")
    model = (payload.get("model") or "").strip()
    instruction = (payload.get("instruction") or "").strip()
    request_id = (payload.get("request_id") or "").strip() or str(uuid.uuid4())

    if provider_key not in PROVIDERS:
        log.warning("Запрошен неизвестный провайдер для проверки: %s", provider_key)
        return jsonify(ok=False, error=f"Неизвестный провайдер: {provider_key}"), 400
    if not model:
        return jsonify(ok=False, error="Не выбрана модель для проверки."), 400

    try:
        target_document_id = int(payload.get("target_document_id"))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="Не выбран проверяемый документ."), 400

    target_doc = database.get_document(target_document_id)
    if target_doc is None:
        return jsonify(ok=False, error="Проверяемый документ не найден."), 404

    # Критерии — остальные выбранные документы; проверяемый исключаем,
    # чтобы агент не сверял документ с самим собой.
    criteria_ids = []
    for raw in payload.get("criteria_document_ids") or []:
        try:
            doc_id = int(raw)
        except (TypeError, ValueError):
            continue
        if doc_id != target_document_id and doc_id not in criteria_ids:
            criteria_ids.append(doc_id)

    if not criteria_ids:
        return jsonify(
            ok=False,
            error="Не выбрано ни одного документа-критерия. Отметьте методичку, "
                  "ГОСТ, ТЗ или регламент, по которому проверяется документ.",
        ), 400

    # Каждая проверка — ОТДЕЛЬНЫЙ диалог типа 'check', чтобы история
    # проверок не смешивалась с перепиской чата.
    conversation_id = database.create_conversation(
        first_message=f"Проверка документа «{target_doc['filename']}»",
        provider=provider_key,
        model=model,
        conv_type="check",
    )

    provider = PROVIDERS[provider_key]
    provider_kwargs = {}
    if provider_key == "cloud":
        provider_kwargs["api_key"] = payload.get("api_key", "")
        provider_kwargs["base_url"] = payload.get("base_url", "")
    elif provider_key == "ollama":
        provider_kwargs["host"] = payload.get("host", "")

    embedding_provider = (payload.get("embedding_provider") or "").strip() or None
    embedding_model = (payload.get("embedding_model") or "").strip() or None
    embedding_kwargs = {}
    if embedding_provider == "cloud":
        embedding_kwargs["api_key"] = payload.get("api_key", "")
        embedding_kwargs["base_url"] = payload.get("base_url", "")
    elif embedding_provider == "ollama":
        embedding_kwargs["host"] = payload.get("host", "")

    stop_event = _register_stream(request_id)

    def sse(data: dict) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def generate():
        start = time.monotonic()
        try:
            yield sse({"type": "start", "conversation_id": conversation_id,
                       "request_id": request_id,
                       "target_document": target_doc["filename"]})

            agent = ComplianceAgent(
                provider=provider,
                model=model,
                provider_kwargs=provider_kwargs,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                embedding_kwargs=embedding_kwargs,
                stop_event=stop_event,
            )

            report = None
            try:
                for event in agent.run(target_document_id, criteria_ids, instruction):
                    if event.get("type") == "result":
                        report = event["report"]
                    else:
                        yield sse(event)
            except ProviderStopped:
                log.info("Проверка остановлена пользователем (request_id=%s).", request_id)
                # Отметку остановки тоже сохраняем: иначе диалог проверки
                # остался бы пустым и в списке выглядел бы как сбой.
                _save_check_status(conversation_id, "Проверка остановлена пользователем.",
                                   status="stopped")
                yield sse({"type": "stopped", "conversation_id": conversation_id,
                           "elapsed_sec": round(time.monotonic() - start, 2)})
                return
            except ProviderError as exc:
                log.error("Ошибка агента проверки (request_id=%s): %s", request_id, exc)
                _save_check_status(conversation_id, f"Проверка не выполнена: {exc}",
                                   status="error", error=str(exc))
                yield sse({"type": "error", "error": str(exc),
                           "conversation_id": conversation_id})
                return
            except Exception as exc:  # noqa: BLE001 — не должно ронять поток
                log.exception("Непредвиденная ошибка агента проверки (request_id=%s)", request_id)
                _save_check_status(conversation_id, f"Проверка не выполнена: {exc}",
                                   status="error", error=str(exc))
                yield sse({"type": "error", "error": f"Внутренняя ошибка: {exc}",
                           "conversation_id": conversation_id})
                return

            if report is None:
                _save_check_status(conversation_id, "Проверка не выполнена: агент не сформировал отчёт.",
                                   status="error", error="Агент не сформировал отчёт.")
                yield sse({"type": "error", "error": "Агент не сформировал отчёт.",
                           "conversation_id": conversation_id})
                return

            # Отчёт сохраняем в истории диалога: структурированные данные
            # (meta) — чтобы интерфейс показал таблицу, и текст — чтобы
            # отчёт читался даже без структуры.
            markdown = render_markdown(report)
            database.add_message(conversation_id, "assistant", markdown, meta=report)
            log.info("Проверка завершена за %.2f сек: требований=%d, документов-критериев=%d",
                     report.get("elapsed_sec", 0), len(report.get("requirements", [])), len(criteria_ids))

            yield sse({"type": "done", "conversation_id": conversation_id,
                       "report": report,
                       "elapsed_sec": round(time.monotonic() - start, 2)})
        finally:
            _unregister_stream(request_id)

    response = Response(stream_with_context(generate()), mimetype="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@app.route("/api/report/stream", methods=["POST"])
def report_stream():
    """Отчёт по одному документу: карта разделов, тезисы по разделам,
    нормативные пункты, резюме — всё с цитатами и номерами страниц.

    Отличие от /api/check/stream: там документу противостоит внешний критерий,
    здесь же разбирается сам документ — «что в нём есть». Поэтому отчёт
    строится по одному выбранному документу, без документов-критериев.

    Поток событий: stage (этап), outline (карта разделов), section (разбор
    очередного раздела), items (нормативные пункты), abstract (резюме),
    result (итоговый отчёт), stopped / error."""
    payload = request.get_json(silent=True) or {}

    provider_key = payload.get("provider")
    model = (payload.get("model") or "").strip()
    instruction = (payload.get("instruction") or "").strip()
    request_id = (payload.get("request_id") or "").strip() or str(uuid.uuid4())

    if provider_key not in PROVIDERS:
        log.warning("Запрошен неизвестный провайдер для отчёта: %s", provider_key)
        return jsonify(ok=False, error=f"Неизвестный провайдер: {provider_key}"), 400
    if not model:
        return jsonify(ok=False, error="Не выбрана модель для отчёта."), 400

    try:
        document_id = int(payload.get("document_id"))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="Не выбран документ для отчёта."), 400

    document = database.get_document(document_id)
    if document is None:
        return jsonify(ok=False, error="Документ не найден."), 404

    # Каждый отчёт — ОТДЕЛЬНЫЙ диалог типа 'report', чтобы история отчётов
    # не смешивалась с перепиской чата.
    conversation_id = database.create_conversation(
        first_message=f"Отчёт по документу «{document['filename']}»",
        provider=provider_key,
        model=model,
        conv_type="report",
    )

    provider = PROVIDERS[provider_key]
    provider_kwargs = {}
    if provider_key == "cloud":
        provider_kwargs["api_key"] = payload.get("api_key", "")
        provider_kwargs["base_url"] = payload.get("base_url", "")
    elif provider_key == "ollama":
        provider_kwargs["host"] = payload.get("host", "")

    stop_event = _register_stream(request_id)

    def sse(data: dict) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def generate():
        start = time.monotonic()
        try:
            yield sse({"type": "start", "conversation_id": conversation_id,
                       "request_id": request_id,
                       "document": document["filename"]})

            agent = DocumentReportAgent(
                provider=provider,
                model=model,
                provider_kwargs=provider_kwargs,
                stop_event=stop_event,
            )

            report = None
            try:
                for event in agent.run(document_id, instruction):
                    if event.get("type") == "result":
                        report = event["report"]
                    else:
                        yield sse(event)
            except ProviderStopped:
                log.info("Отчёт остановлен пользователем (request_id=%s).", request_id)
                _save_report_status(conversation_id, "Отчёт остановлен пользователем.",
                                    status="stopped")
                yield sse({"type": "stopped", "conversation_id": conversation_id,
                           "elapsed_sec": round(time.monotonic() - start, 2)})
                return
            except ProviderError as exc:
                log.error("Ошибка построения отчёта (request_id=%s): %s", request_id, exc)
                _save_report_status(conversation_id, f"Отчёт не построен: {exc}",
                                    status="error", error=str(exc))
                yield sse({"type": "error", "error": str(exc),
                           "conversation_id": conversation_id})
                return
            except Exception as exc:  # noqa: BLE001 — не должно ронять поток
                log.exception("Непредвиденная ошибка построения отчёта (request_id=%s)", request_id)
                _save_report_status(conversation_id, f"Отчёт не построен: {exc}",
                                    status="error", error=str(exc))
                yield sse({"type": "error", "error": f"Внутренняя ошибка: {exc}",
                           "conversation_id": conversation_id})
                return

            if report is None:
                _save_report_status(conversation_id, "Отчёт не построен: анализатор не сформировал отчёт.",
                                    status="error", error="Анализатор не сформировал отчёт.")
                yield sse({"type": "error", "error": "Анализатор не сформировал отчёт.",
                           "conversation_id": conversation_id})
                return

            # Отчёт сохраняем в истории диалога: структурированные данные
            # (meta) — чтобы интерфейс показал разбор, и текст — чтобы отчёт
            # читался даже без структуры.
            markdown = render_report_markdown(report)
            database.add_message(conversation_id, "assistant", markdown, meta=report)
            log.info("Отчёт построен за %.2f сек: разделов=%d, тезисов=%d, пунктов=%d",
                     report.get("elapsed_sec", 0),
                     report.get("summary", {}).get("sections", 0),
                     report.get("summary", {}).get("highlights", 0),
                     report.get("summary", {}).get("items", 0))

            yield sse({"type": "done", "conversation_id": conversation_id,
                       "report": report,
                       "elapsed_sec": round(time.monotonic() - start, 2)})
        finally:
            _unregister_stream(request_id)

    response = Response(stream_with_context(generate()), mimetype="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


def _open_browser():
    time.sleep(1.0)
    url = f"http://{config.HOST}:{config.PORT}"
    log.info("Открываю интерфейс в браузере: %s", url)
    webbrowser.open(url)


if __name__ == "__main__":
    log.info("=" * 60)
    log.info("Запуск 'Компьютерный ИИ-ассистент'")
    log.info("Хост: %s   Порт: %s   Debug: %s", config.HOST, config.PORT, config.DEBUG)
    log.info("Ollama по умолчанию: %s", config.OLLAMA_DEFAULT_HOST)
    log.info("Облачный API по умолчанию: %s", config.CLOUD_DEFAULT_BASE_URL)
    log.info("База данных диалогов: %s", config.DB_PATH)
    log.info("=" * 60)

    threading.Thread(target=_open_browser, daemon=True).start()

    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG,
             use_reloader=False, threaded=True)
