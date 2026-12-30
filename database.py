"""
database.py
Слой хранения диалогов в SQLite. Каждый диалог (conversation) содержит
последовательность сообщений (messages) в хронологическом порядке.
При каждом новом запросе к модели вся история конкретного диалога
читается из БД и передаётся провайдеру как контекст — это и есть
"память" диалога.

В отличие от хранения истории в памяти вкладки браузера, файловая БД
переживает перезапуск сервера, закрытие браузера и позволяет вести
несколько диалогов параллельно, переключаясь между ними.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from config import DB_PATH
from logger_setup import get_logger

log = get_logger("database")

# Типы диалогов: 'chat' — обычный чат, 'check' — отчёт о проверке документа,
# 'report' — отчёт о разборе документа (карта разделов, тезисы, пункты).
CONVERSATION_TYPES = ("chat", "check", "report")

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global' CHECK (scope IN ('global', 'conversation')),
    conversation_id INTEGER REFERENCES conversations(id) ON DELETE CASCADE,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    embedding_provider TEXT,
    embedding_model TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_conversation ON documents(conversation_id);

-- Полный текст загруженных документов. Нужен агентной проверке:
-- там требуется разбирать документ целиком (извлекать требования из
-- критериев и сверять структуру проверяемого), а не только отдельные
-- чанки, как в обычном RAG-поиске.
CREATE TABLE IF NOT EXISTS document_texts (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _migrate(conn) -> None:
    """Добавляет колонки, появившиеся после первого релиза.

    Схема применяется через CREATE TABLE IF NOT EXISTS, поэтому новые
    ТАБЛИЦЫ подхватываются сами, а вот новая КОЛОНКА в уже существующей
    таблице требует ALTER TABLE. Проверяем наличие колонки и добавляем
    её, если её ещё нет — так обновление работает на любой существующей
    базе без ручных действий."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
    if "meta" not in columns:
        conn.execute("ALTER TABLE messages ADD COLUMN meta TEXT")
        log.info("Миграция БД: в таблицу messages добавлена колонка 'meta'.")

    # Тип диалога: 'chat' — обычный чат, 'check' — отчёт о проверке
    # документа, 'report' — отчёт о разборе документа. Нужен, чтобы у режимов
    # были разные истории.
    conv_columns = {row["name"] for row in conn.execute("PRAGMA table_info(conversations)")}
    if "type" not in conv_columns:
        conn.execute(
            "ALTER TABLE conversations ADD COLUMN type TEXT NOT NULL DEFAULT 'chat'"
        )
        log.info("Миграция БД: в таблицу conversations добавлена колонка 'type'.")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversations_type ON conversations(type)"
    )

    # Флаг включения документа в базу знаний: 1 — участвует в поиске,
    # 0 — выключен пользователем.
    doc_columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
    if "enabled" not in doc_columns:
        conn.execute("ALTER TABLE documents ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1")
        log.info("Миграция БД: в таблицу documents добавлена колонка 'enabled'.")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_enabled ON documents(enabled)")

    # Разделение на «общие» и «локальные» документы больше не существует:
    # все документы становятся общими, привязка к диалогу снимается.
    cursor = conn.execute(
        "UPDATE documents SET scope = 'global', conversation_id = NULL "
        "WHERE scope != 'global' OR conversation_id IS NOT NULL"
    )
    if cursor.rowcount:
        log.info("Миграция БД: %d документов переведены в общий доступ.",
                 cursor.rowcount)


@contextmanager
def _connect():
    """Короткоживущее соединение на каждую операцию. Flask dev-сервер
    обслуживает запросы в отдельных потоках, а sqlite3-соединение нельзя
    свободно делить между потоками — поэтому проще и безопаснее открывать
    новое соединение на каждый вызов, а не держать одно общее."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
    log.info("База данных диалогов готова: %s", DB_PATH)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_conversation(first_message: str = "", provider: str = "", model: str = "",
                        conv_type: str = "chat") -> int:
    """Создаёт новый диалог. Заголовок берётся из первого сообщения
    пользователя (обрезается до 60 символов) — как в большинстве чат-клиентов.

    conv_type — тип диалога: 'chat' (обычный чат), 'check' (отчёт о
    проверке документа) или 'report' (отчёт о разборе документа). Тип нужен,
    чтобы у режимов работы были разные истории, и по нему же интерфейс
    фильтрует список диалогов."""
    if conv_type not in CONVERSATION_TYPES:
        conv_type = "chat"
    title = (first_message or "Новый диалог").strip().splitlines()[0][:60] or "Новый диалог"
    now = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (title, provider, model, type, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (title, provider, model, conv_type, now, now),
        )
        conversation_id = cur.lastrowid
    log.info("Создан новый диалог #%d (тип=%s): '%s'", conversation_id, conv_type, title)
    return conversation_id


def add_message(conversation_id: int, role: str, content: str, meta: dict = None) -> int:
    """Добавляет сообщение в диалог.

    meta — необязательные структурированные данные сообщения (хранятся
    как JSON). Ими пользуется агентная проверка: вместе с текстом отчёта
    кладётся полная таблица соответствия, чтобы интерфейс мог показать
    её таблицей, а не текстом, — и после перезагрузки страницы, и после
    перезапуска сервера."""
    now = _now()
    meta_json = json.dumps(meta, ensure_ascii=False) if meta else None
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, meta, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, meta_json, now),
        )
        message_id = cur.lastrowid
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
    return message_id


def get_messages(conversation_id: int) -> list[dict]:
    """Возвращает историю диалога в хронологическом порядке —
    именно этот список отправляется провайдеру как контекст."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, meta, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()

    messages = []
    for row in rows:
        item = dict(row)
        raw_meta = item.pop("meta", None)
        item["meta"] = _decode_meta(raw_meta)
        messages.append(item)
    return messages


def _decode_meta(raw: str | None) -> dict | None:
    """Разбирает JSON из колонки meta. Битое значение не должно ронять
    загрузку истории — возвращаем None."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        log.warning("Не удалось разобрать meta сообщения (%r) — игнорируем.", raw[:120])
        return None
    return parsed if isinstance(parsed, dict) else None


def conversation_exists(conversation_id: int) -> bool:
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return row is not None


def list_conversations(conv_type: str | None = None) -> list[dict]:
    """Возвращает список диалогов, свежие сверху.

    conv_type — фильтр по типу ('chat', 'check', 'report'). None означает
    «все типы»: так интерфейс может показать общий список, а в режиме чата,
    проверки или отчёта — только свои диалоги."""
    query = """
        SELECT c.id, c.title, c.provider, c.model, c.type,
               c.created_at, c.updated_at,
               COUNT(m.id) AS message_count
        FROM conversations c
        LEFT JOIN messages m ON m.conversation_id = c.id
    """
    params: tuple = ()
    if conv_type in CONVERSATION_TYPES:
        query += " WHERE c.type = ?"
        params = (conv_type,)
    query += " GROUP BY c.id ORDER BY c.updated_at DESC"

    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: int) -> dict | None:
    """Возвращает метаданные диалога (в т.ч. его тип) или None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return dict(row) if row else None


def delete_conversation(conversation_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        deleted = cur.rowcount > 0
    if deleted:
        log.info("Диалог #%d удалён.", conversation_id)
    return deleted


# ---------- База знаний (документы для RAG) ----------
# Здесь хранятся только метаданные документа (имя файла, включён ли он,
# сколько чанков получилось). Тексты чанков и их векторы живут в Chroma
# (см. rag.py) — эта таблица нужна для отображения списка в интерфейсе,
# для отбора включённых документов при поиске и для каскадного удаления.
#
# Все документы общие и доступны всем диалогам. Управляет тем, попадёт ли
# документ в контекст ответа, флаг enabled — его переключает пользователь
# галочкой у каждого документа.

def create_document(filename: str, chunk_count: int,
                     embedding_provider: str, embedding_model: str) -> int:
    now = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO documents (filename, scope, conversation_id, chunk_count, "
            "embedding_provider, embedding_model, enabled, created_at) "
            "VALUES (?, 'global', NULL, ?, ?, ?, 1, ?)",
            (filename, chunk_count, embedding_provider, embedding_model, now),
        )
        document_id = cur.lastrowid
    log.info("Документ #%d добавлен в базу знаний: '%s' (чанков=%d)",
              document_id, filename, chunk_count)
    return document_id


def list_documents() -> list[dict]:
    """Возвращает все документы базы знаний (свежие сверху).

    Все документы общие, поэтому область видимости в выдаче не участвует.
    Поле enabled показывает, участвует ли документ в поиске по базе знаний."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def list_enabled_document_ids() -> list[int]:
    """id документов, включённых в базу знаний.

    Именно по этому списку идёт поиск (см. rag.search) — выключенный
    документ не попадает в контекст ответа."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id FROM documents WHERE enabled = 1"
        ).fetchall()
    return [row["id"] for row in rows]


def set_document_enabled(document_id: int, enabled: bool) -> bool:
    """Включает или выключает документ. Возвращает False, если документа нет."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE documents SET enabled = ? WHERE id = ?",
            (1 if enabled else 0, document_id),
        )
        changed = cur.rowcount > 0
    if changed:
        log.info("Документ #%d %s в базе знаний.",
                 document_id, "включён" if enabled else "выключен")
    return changed


def set_all_documents_enabled(enabled: bool) -> int:
    """Включает или выключает все документы разом. Возвращает число изменённых."""
    with _connect() as conn:
        cur = conn.execute("UPDATE documents SET enabled = ?", (1 if enabled else 0,))
        changed = cur.rowcount
    log.info("%s документов в базе знаний (%d шт.).",
             "Включены" if enabled else "Выключены", changed)
    return changed


def get_document(document_id: int) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return dict(row) if row else None


def update_document_index_info(document_id: int, chunk_count: int,
                               embedding_provider: str, embedding_model: str) -> bool:
    """Обновляет сведения об индексации документа: число чанков и модель
    эмбеддингов, которой он переиндексирован.

    Нужно после переиндексации — иначе интерфейс показывал бы пользователю
    неверные сведения о документе."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE documents SET chunk_count = ?, embedding_provider = ?, "
            "embedding_model = ? WHERE id = ?",
            (chunk_count, embedding_provider, embedding_model, document_id),
        )
        changed = cur.rowcount > 0
    if changed:
        log.info("Документ #%d переиндексирован: чанков=%d, эмбеддинги=%s/%s",
                 document_id, chunk_count, embedding_provider, embedding_model)
    return changed


def delete_document(document_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        deleted = cur.rowcount > 0
    if deleted:
        log.info("Документ #%d удалён из базы знаний.", document_id)
    return deleted


# ---------- Полный текст документов ----------

def save_document_text(document_id: int, text: str) -> None:
    """Сохраняет полный извлечённый текст документа.

    Текст нужен агентной проверке и отчёту по документу: они разбирают
    документ целиком (структура разделов, обязательные сведения), а не по
    отдельным найденным фрагментам, как обычный RAG-поиск."""
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO document_texts (document_id, text, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(document_id) DO UPDATE SET text = excluded.text",
            (document_id, text, now),
        )


def get_document_text(document_id: int) -> str | None:
    """Возвращает сохранённый полный текст документа или None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT text FROM document_texts WHERE document_id = ?", (document_id,)
        ).fetchone()
    return row["text"] if row else None
