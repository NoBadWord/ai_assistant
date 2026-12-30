"""
rag.py
Retrieval-Augmented Generation: превращает загруженные документы в чанки
и векторы (эмбеддинги), хранит их в локальной векторной БД (Chroma) и по
вопросу пользователя находит наиболее релевантные фрагменты — они
подкладываются в запрос к модели как дополнительный контекст.

Область видимости у документов больше не разделяется: все документы общие
и доступны всем диалогам. Участвует ли документ в поиске, решает флаг
enabled в SQLite — пользователь переключает его галочкой у каждого
документа. Поиск идёт только по включённым документам (см. search()).
"""

import io
import re
import uuid

import chromadb
import requests

import config
import database
from logger_setup import get_logger
from providers.base import ProviderError

log = get_logger("rag")

_client = None
_collection = None


def _get_collection():
    """Ленивая инициализация клиента Chroma — файлы БД открываются только
    когда база знаний действительно используется.

    Метрика (hnsw:space) задаётся здесь и фиксируется навсегда: Chroma не
    умеет менять пространство у созданной коллекции. Поэтому при смене
    метрики меняется и имя коллекции, а документы переиндексируются через
    reindex_all_documents()."""
    global _client, _collection
    if _collection is None:
        if _client is None:
            _client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        _collection = _client.get_or_create_collection(
            config.KNOWLEDGE_COLLECTION,
            metadata={"hnsw:space": config.KNOWLEDGE_SPACE},
        )
        log.info("Векторная БД (Chroma) готова: %s, коллекция '%s', метрика %s",
                 config.CHROMA_DIR, config.KNOWLEDGE_COLLECTION, config.KNOWLEDGE_SPACE)
    return _collection


def _is_missing_collection(exc: Exception) -> bool:
    """Похоже ли исключение на «коллекции больше нет»."""
    if type(exc).__name__ == "NotFoundError":
        return True
    text = str(exc).lower()
    return "does not exist" in text or "not found" in text


def _ensure_collection(force_refresh: bool = False):
    """Возвращает живую коллекцию, переподключаясь, если прежняя исчезла.

    Chroma хранит коллекции по внутреннему идентификатору: если коллекцию
    пересоздали (переиндексация, перезапуск), старый дескриптор перестаёт
    работать и любая операция падает с NotFoundError. Здесь это
    обнаруживается и лечится переподключением.

    force_refresh=True сбрасывает и клиента, и дескриптор: это нужно, когда
    коллекцию могли пересоздать в другом процессе и у клиента остался
    устаревший кэш имён.
    """
    global _client, _collection
    if force_refresh:
        _client = None
        _collection = None
    collection = _get_collection()
    try:
        collection.count()
    except Exception as exc:
        log.warning("Коллекция '%s' недоступна (%s) — переподключаюсь.",
                    config.KNOWLEDGE_COLLECTION, exc)
        _client = None
        _collection = None
        collection = _get_collection()
    return collection


def _translate_chroma_error(exc: Exception, embedding_model: str) -> ProviderError:
    """Превращает ошибку Chroma в понятное сообщение на русском.

    Самое частое — несовпадение размерности: индекс построен одной
    моделью эмбеддингов, а поиск идёт другой (768 у nomic-embed-text,
    3072 у gemini-embedding-001). Раньше это вылезало сырым исключением
    и роняло весь чат с 500."""
    text = str(exc)
    match = re.search(r"dimension of (\d+), got (\d+)", text)
    if match:
        expected, got = match.group(1), match.group(2)
        return ProviderError(
            f"База знаний проиндексирована эмбеддингами другой размерности "
            f"({expected}), а в настройках выбрана модель {embedding_model} ({got}). "
            "Смешать их нельзя. Либо верните прежнюю модель эмбеддингов, либо "
            "нажмите «Переиндексировать» в блоке «База знаний» — файлы заново "
            "загружать не нужно."
        )
    return ProviderError(f"База знаний временно недоступна: {text}")


def _collection_embedding_dim(collection) -> int | None:
    """Размерность векторов, которыми построен индекс (None — неизвестно).

    Chroma не отдаёт её отдельным полем, но она видна в любом записанном
    векторе: достаточно посмотреть на первый фрагмент коллекции (peek —
    дешёвый запрос, в отличие от get по всем элементам)."""
    try:
        peek = collection.peek(limit=1)
    except Exception as exc:
        log.debug("Не удалось определить размерность индекса: %s", exc)
        return None
    embeddings = (peek or {}).get("embeddings")
    if embeddings is None or len(embeddings) == 0:
        return None
    first = embeddings[0]
    if first is None or len(first) == 0:
        return None
    return len(first)


def _ensure_embedding_dim(collection, vector: list[float], model: str) -> None:
    """Проверяет, что размерность эмбеддинга совпадает с размерностью индекса.

    Разные модели эмбеддингов дают векторы разной длины: 768 у
    nomic-embed-text, 3072 у gemini-embedding-001. Смешать их в одной
    коллекции нельзя, и без проверки это вылезает сырым исключением
    Chroma — из-за него падал весь чат. Здесь вместо этого — понятное
    сообщение с указанием, что делать."""
    dim = len(vector)
    expected = _collection_embedding_dim(collection)
    if expected is None:
        # Индекс пустой — размерность задаст первый же фрагмент.
        return
    if expected != dim:
        raise ProviderError(
            f"База знаний проиндексирована эмбеддингами другой размерности "
            f"({expected}), а в настройках выбрана модель {model} ({dim}). "
            "Смешать их нельзя. Либо верните прежнюю модель эмбеддингов, либо "
            "нажмите «Переиндексировать» в блоке «База знаний» — файлы заново "
            "загружать не нужно."
        )


def _document_chunk_uuids(collection, document_id: int) -> list[str]:
    """Идентификаторы групп фрагментов документа (document_uuid).

    Нужны, чтобы при переиндексации удалить именно старые фрагменты
    документа, а не все сразу: новые получают другой uuid."""
    try:
        result = collection.get(where={"document_id": document_id})
    except Exception as exc:
        # Пустой индекс или иная особенность Chroma — просто считаем, что
        # старых фрагментов нет.
        log.debug("Не удалось получить фрагменты документа #%d: %s", document_id, exc)
        return []
    uuids = []
    for meta in result.get("metadatas") or []:
        value = (meta or {}).get("document_uuid")
        if value and value not in uuids:
            uuids.append(value)
    return uuids


# ---------- Извлечение текста из файлов ----------

# Служебная метка границы страницы PDF. \x00 (NUL) не встречается в
# нормально декодированном тексте, поэтому не совпадёт случайно с содержимым
# документа. Метка нужна chunk_text(), чтобы прикрепить номер страницы к
# каждому фрагменту.
_PAGE_MARKER_RE = re.compile(r"^\x00PAGE:(\d+)\x00$")


def extract_text(filename: str, raw_bytes: bytes) -> str:
    """Достаёт текст из загруженного файла по расширению. Поддерживаются
    обычный текст/markdown, PDF и DOCX (Word). Для PDF текст постранично
    склеивается через двойной перенос строки с вставкой служебной метки
    номера страницы перед каждой страницей — метка невидима для пользователя
    (вырезается на этапе чанкования), но позволяет каждому чанку запомнить,
    с какой страницы PDF он взят. Для DOCX структура заголовков переносится
    в markdown-разметку, чтобы документ разбирался так же, как .md."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext in ("txt", "md", "markdown"):
        return raw_bytes.decode("utf-8", errors="replace")

    if ext == "pdf":
        import pypdf
        try:
            reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise ProviderError(f"Не удалось открыть PDF: {exc}") from exc

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ProviderError("PDF защищён паролем — сначала снимите защиту.") from exc

        pages_text = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception as exc:
                log.warning("Не удалось извлечь текст со страницы PDF '%s': %s", filename, exc)

        pieces = []
        for page_number, page_text in enumerate(pages_text, start=1):
            page_text = (page_text or "").strip()
            if not page_text:
                continue  # пустая страница (например, разделитель) — пропускаем, номер не тратим
            pieces.append(f"\x00PAGE:{page_number}\x00")
            pieces.append(page_text)
        text = "\n\n".join(pieces)

        if not text.strip():
            raise ProviderError(
                "Не удалось извлечь текст из PDF — возможно, это скан без "
                "текстового слоя (нужна OCR-обработка, которая пока не поддерживается)."
            )
        return text

    if ext == "docx":
        return _extract_docx(filename, raw_bytes)

    raise ProviderError(
        f"Формат файла '.{ext}' не поддерживается. Поддерживаются: .txt, .md, .pdf, .docx"
    )


# ---------- Извлечение текста из DOCX (Word) ----------

# Пространство имён WordprocessingML — нужно для обхода XML внутри .docx.
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Word хранит уровень заголовка в стиле абзаца. Имя стиля локализовано
# ("Heading 1" / "Заголовок 1"), а идентификатор (style_id) — нет
# ("Heading1", иногда просто "1"). Поэтому уровень ищем и по имени,
# и по идентификатору.
_DOCX_HEADING_STYLE_RE = re.compile(r"^(?:heading|заголовок)\s*(\d+)$", re.IGNORECASE)


def _docx_paragraph_events(element) -> list[tuple[str, str | None]]:
    """Разбирает абзац DOCX на фрагменты текста и разрывы страниц.

    Текст собирается напрямую из XML, а не через paragraph.text: так
    учитываются гиперссылки (их runs не входят в paragraph.runs),
    табуляции и переносы строк внутри абзаца. Служебные узлы (коды полей
    w:instrText и удалённый при правках текст w:delText) пропускаются —
    в индексируемый текст они не нужны.

    Возвращает список событий: ("text", фрагмент) и ("break", None) —
    разрыв страницы внутри абзаца."""
    events: list[tuple[str, str | None]] = []
    buf: list[str] = []

    def flush():
        if buf:
            events.append(("text", "".join(buf)))
            buf.clear()

    for node in element.iter():
        tag = node.tag
        if tag == f"{_W_NS}t":
            buf.append(node.text or "")
        elif tag == f"{_W_NS}tab":
            buf.append("\t")
        elif tag == f"{_W_NS}noBreakHyphen":
            buf.append("-")
        elif tag == f"{_W_NS}br":
            if node.get(f"{_W_NS}type") == "page":
                # Явный разрыв страницы, вставленный автором.
                flush()
                events.append(("break", None))
            else:
                buf.append("\n")
        elif tag == f"{_W_NS}cr":
            buf.append("\n")
        elif tag == f"{_W_NS}lastRenderedPageBreak":
            # Метка Word: здесь начиналась новая страница при последней
            # вёрстке документа — по ней восстанавливается пагинация.
            flush()
            events.append(("break", None))
    flush()
    return events


def _docx_table_text(table) -> str:
    """Текст таблицы DOCX: строки таблицы, ячейки разделены через ' | '."""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        line = " | ".join(cells).strip()
        if line.strip(" |"):
            rows.append(line)
    return "\n".join(rows)


def _docx_heading_level(paragraph) -> int | None:
    """Возвращает уровень заголовка абзаца (1..9) или None для обычного текста."""
    style = getattr(paragraph, "style", None)
    if style is not None:
        for candidate in (getattr(style, "name", "") or "", getattr(style, "style_id", "") or ""):
            candidate = candidate.strip()
            match = _DOCX_HEADING_STYLE_RE.match(candidate)
            if match:
                level = int(match.group(1))
                if 1 <= level <= 9:
                    return level
            # Локализованные версии Word нередко используют числовой
            # идентификатор стиля ("1", "2", ...) для встроенных заголовков.
            if candidate.isdigit():
                level = int(candidate)
                if 1 <= level <= 9:
                    return level

    # Запасной вариант: уровень структуры задан прямо в свойствах абзаца.
    p_element = getattr(paragraph, "_p", None)
    if p_element is None:
        return None
    p_pr = p_element.find(f"{_W_NS}pPr")
    if p_pr is not None:
        outline = p_pr.find(f"{_W_NS}outlineLvl")
        if outline is not None:
            value = outline.get(f"{_W_NS}val")
            if value is not None and value.isdigit():
                level = int(value) + 1
                if 1 <= level <= 9:
                    return level
    return None


def _iter_docx_blocks(document):
    """Отдаёт содержимое документа по порядку: абзацы и таблицы."""
    if hasattr(document, "iter_inner_content"):
        yield from document.iter_inner_content()
        return

    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in document.element.body.iterchildren():
        if child.tag == f"{_W_NS}p":
            yield Paragraph(child, document)
        elif child.tag == f"{_W_NS}tbl":
            yield Table(child, document)


class _DocxPager:
    """Собирает текст DOCX по страницам — по разметке Word.

    Формат .docx не хранит номера страниц: страницы существуют только как
    результат вёрстки. Но Word оставляет в разметке две метки:
      * <w:lastRenderedPageBreak/> — граница, на которой Word разбил
        документ при последней вёрстке;
      * <w:br w:type="page"/> — явный разрыв страницы, вставленный автором.
    Обе метки в одной границе (Word ставит их вместе после ручного разрыва)
    считаются одним разрывом — иначе номера страниц задваивались бы.
    """

    def __init__(self):
        self.page = 1
        self.pages_known = False
        self._parts: list[str] = []
        self._segments: list[tuple[int, str]] = []
        self._pending_break = False

    def add_block(self, text: str) -> None:
        """Добавляет блок текста (абзац или таблицу) на текущую страницу."""
        text = (text or "").strip()
        if not text:
            return
        self._parts.append(text)
        self._pending_break = False

    def break_page(self) -> None:
        """Засчитывает разрыв страницы, если эта граница ещё не засчитана."""
        if self._pending_break:
            return
        self._flush()
        self.page += 1
        self.pages_known = True
        self._pending_break = True

    def _flush(self) -> None:
        if self._parts:
            self._segments.append((self.page, "\n\n".join(self._parts)))
            self._parts = []

    def finish(self) -> list[tuple[int, str]]:
        self._flush()
        return self._segments


def _extract_docx(filename: str, raw_bytes: bytes) -> str:
    """Достаёт текст из DOCX (Word) вместе с разбивкой на страницы.

    Заголовки превращаются в markdown ("# Заголовок"), поэтому документ
    разбирается дальше так же, как .md. Таблицы выгружаются построчно с
    разделением ячеек через " | ". Номера страниц восстанавливаются по
    разметке Word и вставляются служебными метками — дальше они работают
    так же, как для PDF. Если меток разрыва нет (документ создан не в
    Word), пагинация неизвестна и номера страниц не выдумываются.
    """
    try:
        import docx
    except ImportError as exc:
        raise ProviderError(
            "Для поддержки .docx нужен пакет python-docx. Установите зависимости: "
            "pip install -r requirements.txt"
        ) from exc

    try:
        document = docx.Document(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ProviderError(f"Не удалось открыть DOCX: {exc}") from exc

    pager = _DocxPager()
    for block in _iter_docx_blocks(document):
        if isinstance(block, docx.table.Table):
            pager.add_block(_docx_table_text(block))
            continue

        events = _docx_paragraph_events(block._p)
        level = _docx_heading_level(block)
        if level:
            for index, (kind, value) in enumerate(events):
                if kind == "text" and value.strip():
                    # В markdown допустимы только уровни 1..6 — более глубокие
                    # заголовки Word схлопываем до шестого.
                    prefix = "#" * min(level, 6) + " "
                    events[index] = ("text", prefix + " ".join(value.split()))
                    break

        for kind, value in events:
            if kind == "break":
                pager.break_page()
            else:
                pager.add_block(value or "")

    segments = pager.finish()
    if not segments:
        raise ProviderError(
            "Не удалось извлечь текст из DOCX — в файле нет текстового слоя "
            "(возможно, это сканы или изображения)."
        )

    if pager.pages_known:
        pieces = []
        for page, text in segments:
            pieces.append(f"\x00PAGE:{page}\x00")
            pieces.append(text)
        text = "\n\n".join(pieces)
    else:
        # Разметки с разрывами страниц нет — пагинация неизвестна.
        text = "\n\n".join(segment_text for _, segment_text in segments)
        log.warning(
            "В DOCX '%s' нет меток разрыва страниц — номера страниц неизвестны, "
            "ссылка на источник будет без номера страницы.", filename)

    log.info("Извлечён текст из DOCX '%s': страниц=%d (пагинация %s), символов=%d",
             filename, pager.page,
             "восстановлена" if pager.pages_known else "неизвестна", len(text))
    return text


# ---------- Разбиение текста на чанки (по абзацам и заголовкам) ----------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# Методички и нормативные документы редко содержат markdown-заголовки —
# вместо них нумерованные пункты ("4.2.1 Порядок включения") или
# структурные ключевые слова ("Раздел II", "Глава 3"). Без распознавания
# этих заголовков чанкование деградирует до группировки абзацев, и модель
# теряет контекст «из какого пункта это взято».
#
# Требуем многоуровневый номер (минимум одна точка: "4.2", "4.2.1") — это
# отсекает одноуровневые "1. Первый пункт плана", которые в обычном тексте
# почти всегда элемент перечисления. Плата за эвристику: часть заголовков
# вида "1 Общие положения" не распознаётся.
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.{2,150})$")
_KEYWORD_HEADING_RE = re.compile(
    r"^(Раздел|Глава|Статья|Приложение|Пункт)\s+([IVXLCDM]+|\d+)\.?\s*(.{0,150})$",
    re.IGNORECASE,
)


def _detect_heading(stripped_line: str) -> tuple[int, str] | None:
    """Возвращает (уровень, заголовок) если строка похожа на заголовок —
    markdown ('#'), нумерованный пункт ('4.2.1 ...') или структурное
    ключевое слово ('Раздел II ...') — иначе None."""
    m = _HEADING_RE.match(stripped_line)
    if m:
        return len(m.group(1)), m.group(2).strip()

    m = _NUMBERED_HEADING_RE.match(stripped_line)
    if m:
        level = m.group(1).count(".") + 1  # "4.2" -> 2, "4.2.1" -> 3
        return level, f"{m.group(1)} {m.group(2).strip()}"

    m = _KEYWORD_HEADING_RE.match(stripped_line)
    if m:
        title = f"{m.group(1)} {m.group(2)}" + (f". {m.group(3).strip()}" if m.group(3).strip() else "")
        return 1, title  # разделы/главы всегда верхнего уровня

    return None


def _split_into_blocks(text: str) -> list[dict]:
    """Разбивает текст на последовательность блоков: метки страниц PDF,
    заголовки (markdown, нумерованные пункты, структурные ключевые слова)
    и абзацы (текст между пустыми строками)."""
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[dict] = []
    buf: list[str] = []

    def flush_paragraph():
        if buf:
            para = "\n".join(buf).strip()
            if para:
                blocks.append({"type": "paragraph", "text": para})
            buf.clear()

    for line in lines:
        stripped = line.strip()

        page_match = _PAGE_MARKER_RE.match(stripped)
        if page_match:
            flush_paragraph()
            blocks.append({"type": "page", "page": int(page_match.group(1))})
            continue

        heading = _detect_heading(stripped)
        if heading:
            flush_paragraph()
            level, title = heading
            blocks.append({"type": "heading", "level": level, "text": title})
        elif stripped == "":
            flush_paragraph()
        else:
            buf.append(line)
    flush_paragraph()
    return blocks


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[dict]:
    """Собирает фрагменты из целых абзацев, сохраняя путь заголовков
    (H1 > H2 > ...) префиксом каждого фрагмента — так эмбеддинг и модель
    видят, из какого раздела взят текст.

    Абзац длиннее chunk_size режется по символам со скользящим перекрытием.
    Между соседними фрагментами одного раздела последний абзац предыдущего
    переносится в начало следующего, если он не длиннее overlap.

    Возвращает список {"text": str, "page": int | None}: page заполнен
    только для PDF — это страница, на которой фрагмент начинается.
    Пустые обрывки выбрасываются, см. _drop_garbage_chunks.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP
    text = text.strip()
    if not text:
        return []

    blocks = _split_into_blocks(text)
    if not blocks:
        return []

    chunks: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    current_parts: list[str] = []
    current_len = 0
    carry_over: str | None = None
    current_page: int | None = None   # страница последней встреченной метки
    chunk_page: int | None = None     # страница, на которой начат ТЕКУЩИЙ накапливаемый чанк

    def heading_prefix() -> str:
        return " > ".join(title for _, title in heading_stack)

    def emit(body: str, page: int | None):
        body = body.strip()
        if not body:
            return
        prefix = heading_prefix()
        chunks.append({"text": f"[{prefix}]\n{body}" if prefix else body, "page": page})

    def close_chunk(allow_carry: bool):
        nonlocal current_parts, current_len, carry_over
        if current_parts:
            emit("\n\n".join(current_parts), chunk_page)
            last = current_parts[-1]
            carry_over = last if (allow_carry and overlap > 0 and len(last) <= overlap) else None
        else:
            carry_over = None
        current_parts = []
        current_len = 0

    def start_new_chunk():
        nonlocal current_parts, current_len, chunk_page
        chunk_page = current_page
        if carry_over:
            current_parts = [carry_over]
            current_len = len(carry_over) + 2
        else:
            current_parts = []
            current_len = 0

    start_new_chunk()

    for block in blocks:
        if block["type"] == "page":
            current_page = block["page"]
            # Если ничего ещё не накоплено в текущем чанке — он фактически
            # "начинается" с этой страницы (а не с предыдущей).
            if not current_parts:
                chunk_page = current_page
            continue

        if block["type"] == "heading":
            # Новый раздел — закрываем накопленное, перекрытие через границу
            # заголовка не тащим (разделы смыслово не связаны напрямую).
            close_chunk(allow_carry=False)
            level = block["level"]
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, block["text"]))
            start_new_chunk()
            continue

        para = block["text"]

        if len(para) > chunk_size:
            close_chunk(allow_carry=False)
            start = 0
            plen = len(para)
            while start < plen:
                end = min(start + chunk_size, plen)
                emit(para[start:end], current_page)
                if end == plen:
                    break
                start = end - overlap
            start_new_chunk()
            continue

        added_len = len(para) + 2  # +2 за разделитель "\n\n" между абзацами
        if current_parts and current_len + added_len > chunk_size:
            close_chunk(allow_carry=True)
            start_new_chunk()

        current_parts.append(para)
        current_len += added_len

    close_chunk(allow_carry=False)
    return _drop_garbage_chunks(chunks)


# Буквенные символы (кириллица + латиница) — по ним отсекаются мусорные
# обрывки: пустые ячейки таблиц («1.2 0 | 2. 0»), разделители, строки
# из одних цифр и точек.
_LETTERS_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")


def _drop_garbage_chunks(chunks: list[dict]) -> list[dict]:
    """Убирает из списка фрагментов совсем пустые куски текста.

    При извлечении из PDF таблицы нередко дают обрывки вроде «1.2 0 | 2. 0» —
    это разметка, а не содержание: такие фрагменты занимали место в выдаче
    и портили ранжирование.

    Считаются буквы по всему фрагменту вместе с префиксом пути заголовков,
    поэтому короткий осмысленный кусок («Отзыв» из раздела «ПРИЛОЖЕНИЕ А»)
    сохраняется, а пустая ячейка таблицы — нет."""
    minimum = getattr(config, "CHUNK_MIN_LETTERS", 0)
    if not minimum:
        return chunks
    kept = []
    dropped = 0
    for chunk in chunks:
        if len(_LETTERS_RE.findall(chunk["text"])) < minimum:
            dropped += 1
            continue
        kept.append(chunk)
    if dropped:
        log.info("Отброшено мусорных чанков: %d (из %d)", dropped, len(chunks))
    return kept


# ---------- Эмбеддинги ----------

def _embed_ollama(texts: list[str], host: str, model: str) -> list[list[float]]:
    if not model:
        raise ProviderError("Не указана модель эмбеддингов для Ollama.")
    host = (host or config.OLLAMA_DEFAULT_HOST).rstrip("/")
    url = f"{host}/api/embeddings"
    vectors = []
    for text in texts:
        try:
            response = requests.post(
                url, json={"model": model, "prompt": text},
                timeout=(config.REQUEST_CONNECT_TIMEOUT, 120),
            )
        except requests.exceptions.RequestException as exc:
            raise ProviderError(
                f"Не удалось подключиться к Ollama для эмбеддингов ({host})."
            ) from exc
        if response.status_code == 404:
            raise ProviderError(
                f"Модель эмбеддингов '{model}' не найдена в Ollama. "
                f"Установите её: ollama pull {model}"
            )
        if not response.ok:
            raise ProviderError(f"Ollama вернула ошибку {response.status_code} при эмбеддинге.")
        data = response.json()
        vector = data.get("embedding")
        if not vector:
            raise ProviderError("Ollama вернула пустой эмбеддинг.")
        vectors.append(vector)
    return vectors


def _gemini_model_path(model: str) -> str:
    model = model.strip()
    return model if model.startswith("models/") else f"models/{model}"


def _format_gemini_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        message = payload.get("error", {}).get("message")
        status = payload.get("error", {}).get("status")
        if message:
            return f"Gemini вернула ошибку ({status or response.status_code}): {message}"
    except ValueError:
        pass
    return f"Gemini вернула ошибку {response.status_code}: {response.text[:300]}"


def _embed_cloud(texts: list[str], api_key: str, base_url: str, model: str,
                  task_type: str = None) -> list[list[float]]:
    if not api_key:
        raise ProviderError("Не указан API-ключ для облачных эмбеддингов (Gemini).")
    if not model:
        raise ProviderError("Не указана модель эмбеддингов Gemini.")

    base_url = (base_url or config.CLOUD_DEFAULT_BASE_URL).rstrip("/")
    model_path = _gemini_model_path(model)
    url = f"{base_url}/{model_path}:batchEmbedContents"

    requests_payload = {
        "requests": [
            {
                "model": model_path,
                "content": {"parts": [{"text": text}]},
                **({"taskType": task_type} if task_type else {}),
            }
            for text in texts
        ]
    }

    try:
        response = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=requests_payload,
            timeout=(config.REQUEST_CONNECT_TIMEOUT, 120),
        )
    except requests.exceptions.RequestException as exc:
        raise ProviderError(f"Не удалось подключиться к {url} для эмбеддингов.") from exc

    if response.status_code in (401, 403):
        raise ProviderError("Неверный или недействительный API-ключ Gemini (эмбеддинги).")
    if not response.ok:
        raise ProviderError(_format_gemini_error(response))

    data = response.json()
    try:
        return [item["values"] for item in data["embeddings"]]
    except (KeyError, IndexError) as exc:
        raise ProviderError("Некорректный формат ответа эмбеддингов от Gemini.") from exc


def embed_texts(texts: list[str], provider: str, model: str, task_type: str = None, **kwargs) -> list[list[float]]:
    if not texts:
        return []
    if provider == "ollama":
        return _embed_ollama(texts, host=kwargs.get("host", ""), model=model)
    if provider == "cloud":
        return _embed_cloud(texts, api_key=kwargs.get("api_key", ""),
                             base_url=kwargs.get("base_url", ""), model=model,
                             task_type=task_type)
    raise ProviderError(f"Неизвестный провайдер эмбеддингов: {provider}")


# ---------- Индексация и поиск ----------

def _index_chunks(chunks: list[dict], filename: str, document_id: int,
                   embedding_provider: str, embedding_model: str,
                   vectors: list[list[float]] = None, collection=None,
                   **embed_kwargs) -> None:
    """Считает эмбеддинги чанков и складывает их в векторную БД.

    document_id — номер документа в SQLite: он попадает в метаданные чанков,
    чтобы включение/выключение документа (enabled) и удаление работали по
    одному понятному полю."""
    log.info("Индексация документа '%s': %d чанков, эмбеддинги через %s/%s",
             filename, len(chunks), embedding_provider, embedding_model)
    chunk_texts = [c["text"] for c in chunks]
    if vectors is None:
        vectors = embed_texts(chunk_texts, embedding_provider, embedding_model,
                               task_type="RETRIEVAL_DOCUMENT", **embed_kwargs)

    document_uuid = str(uuid.uuid4())
    ids = [f"{document_uuid}:{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "document_uuid": document_uuid,
            "filename": filename,
            "chunk_index": i,
            # Chroma не допускает None в метаданных — -1 означает "номер
            # страницы неизвестен/неприменим" (txt/md или не определился при извлечении).
            "page": chunks[i]["page"] if chunks[i]["page"] is not None else -1,
        }
        for i in range(len(chunks))
    ]

    collection = collection or _ensure_collection()
    _ensure_embedding_dim(collection, vectors[0], embedding_model)
    try:
        collection.add(ids=ids, embeddings=vectors, documents=chunk_texts, metadatas=metadatas)
    except Exception as exc:
        raise _translate_chroma_error(exc, embedding_model) from exc
    # document_uuid связывает строку в SQLite с фрагментами в Chroma. Связь
    # хранится в обратную сторону: удаление ищет фрагменты по document_id.
    _link_sqlite_id_to_chunks(collection, document_uuid, document_id)


def add_document(filename: str, text: str, embedding_provider: str,
                 embedding_model: str, **embed_kwargs) -> dict:
    chunks = chunk_text(text)
    if not chunks:
        raise ProviderError("Документ пуст или не удалось извлечь из него текст.")

    document_id = database.create_document(
        filename=filename, chunk_count=len(chunks),
        embedding_provider=embedding_provider, embedding_model=embedding_model,
    )
    try:
        _index_chunks(chunks, filename, document_id,
                      embedding_provider, embedding_model, **embed_kwargs)
    except Exception:
        # Документ, который не удалось проиндексировать, не должен остаться
        # в списке «пустым» — убираем строку целиком.
        database.delete_document(document_id)
        raise
    # Полный текст хранится отдельно от фрагментов: агентной проверке нужно
    # разбирать документ целиком, а не по отдельным найденным фрагментам.
    database.save_document_text(document_id, text)

    return {"document_id": document_id, "chunk_count": len(chunks)}


def reindex_document(document_id: int, text: str, embedding_provider: str,
                     embedding_model: str, **embed_kwargs) -> int:
    """Переиндексирует один документ: текст делится заново по текущим
    правилам чанкинга и кладётся в индекс вместо прежних фрагментов.

    Нужна после смены метрики векторного поиска, правил разбиения на
    фрагменты или модели эмбеддингов: старые фрагменты посчитаны в
    другой системе координат и с новыми настройками ранжируются неправильно.
    Возвращает новое число фрагментов.

    Порядок важен: сначала считаются эмбеддинги и проверяется их
    совместимость с индексом, и только потом удаляются старые фрагменты.
    Иначе неудачная переиндексация оставила бы документ вовсе без
    фрагментов."""
    document = database.get_document(document_id)
    if document is None:
        raise ProviderError(f"Документ #{document_id} не найден.")

    chunks = chunk_text(text)
    if not chunks:
        raise ProviderError(f"Из документа «{document['filename']}» не удалось получить фрагменты.")

    collection = _ensure_collection()
    chunk_texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(chunk_texts, embedding_provider, embedding_model,
                           task_type="RETRIEVAL_DOCUMENT", **embed_kwargs)
    # Проверка до удаления старых фрагментов: если размерность векторов не
    # та, документ останется в индексе прежним.
    _ensure_embedding_dim(collection, vectors[0], embedding_model)

    old_uuids = _document_chunk_uuids(collection, document_id)
    _index_chunks(chunks, document["filename"], document_id,
                  embedding_provider, embedding_model, vectors=vectors)
    if old_uuids:
        collection.delete(where={"document_uuid": {"$in": old_uuids}})
        log.info("Старые фрагменты документа #%d удалены из индекса.", document_id)

    database.update_document_index_info(document_id, len(chunks),
                                        embedding_provider, embedding_model)
    database.save_document_text(document_id, text)
    return len(chunks)


def _recreate_collection():
    """Пересоздаёт коллекцию векторной БД с нуля.

    Коллекция Chroma привязана к размерности эмбеддингов: сменить модель
    эмбеддингов внутри существующей коллекции нельзя — только пересоздать.
    Поэтому переиндексация со сменой модели идёт так: сначала считаются
    все эмбеддинги, потом коллекция пересоздаётся, потом в неё
    складываются уже посчитанные векторы."""
    global _collection
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        client.delete_collection(config.KNOWLEDGE_COLLECTION)
        log.info("Коллекция '%s' удалена — будет создана заново.",
                 config.KNOWLEDGE_COLLECTION)
    except Exception:
        # Коллекции могло не быть — это нормально.
        pass
    _collection = None
    return _ensure_collection()


def reindex_all_documents(embedding_provider: str, embedding_model: str,
                          **embed_kwargs) -> list[dict]:
    """Переиндексирует все документы базы знаний по сохранённому в SQLite
    тексту. Возвращает по каждому документу его id и результат.

    Текст берётся из таблицы document_texts, поэтому переиндексация не
    требует исходных файлов. Документы без сохранённого текста
    пропускаются — их придётся загрузить заново.

    Порядок важен: сначала считаются эмбеддинги ВСЕХ документов и только
    потом пересоздаётся коллекция. Так неудача (нет ключа, модель не
    отвечает) не оставит базу знаний пустой — старый индекс продолжит
    работать."""
    documents = database.list_documents()
    if not documents:
        return []

    prepared = []
    for document in documents:
        document_id = document["id"]
        text = database.get_document_text(document_id)
        if not text:
            log.warning("Документ #%d пропущен при переиндексации: нет сохранённого текста.",
                        document_id)
            prepared.append({"document_id": document_id, "status": "пропущен: нет текста"})
            continue
        try:
            chunks = chunk_text(text)
            if not chunks:
                raise ProviderError("не удалось получить фрагменты")
            vectors = embed_texts([chunk["text"] for chunk in chunks], embedding_provider,
                                   embedding_model, task_type="RETRIEVAL_DOCUMENT",
                                   **embed_kwargs)
        except Exception as exc:
            log.error("Не удалось подготовить документ #%d: %s", document_id, exc)
            prepared.append({"document_id": document_id, "status": f"ошибка: {exc}"})
            continue
        prepared.append({"document_id": document_id, "status": "готово",
                         "filename": document["filename"], "text": text,
                         "chunks": chunks, "vectors": vectors})

    ready = [item for item in prepared if item["status"] == "готово"]
    failed = [item for item in prepared if item["status"] != "готово"]
    if not ready:
        # Ни один документ не подготовлен — старый индекс не трогаем.
        return [{"document_id": item["document_id"], "status": item["status"]}
                for item in prepared]
    if failed:
        # Часть документов не удалась: пересоздавать коллекцию нельзя —
        # она останется без их фрагментов. Старый индекс сохраняем.
        log.warning("Переиндексация остановлена: не удалось подготовить %d документ(ов).",
                    len(failed))
        return [{"document_id": item["document_id"], "status": item["status"]}
                for item in prepared]

    collection = _recreate_collection()

    results = []
    for item in prepared:
        document_id = item["document_id"]
        try:
            _index_chunks(item["chunks"], item["filename"], document_id,
                          embedding_provider, embedding_model, vectors=item["vectors"],
                          collection=collection)
        except Exception as exc:
            log.error("Не удалось переиндексировать документ #%d: %s", document_id, exc)
            results.append({"document_id": document_id, "status": f"ошибка: {exc}"})
            continue
        database.update_document_index_info(document_id, len(item["chunks"]),
                                            embedding_provider, embedding_model)
        database.save_document_text(document_id, item["text"])
        results.append({"document_id": document_id, "status": "ok",
                        "chunk_count": len(item["chunks"])})
    return results


def _link_sqlite_id_to_chunks(collection, document_uuid: str, document_id: int) -> None:
    """Дописывает numeric document_id (из SQLite) в метаданные уже
    добавленных чанков, чтобы delete_document мог удалить их по одному
    понятному полю."""
    result = collection.get(where={"document_uuid": document_uuid})
    ids = result["ids"]
    if not ids:
        return
    updated_metadatas = []
    for meta in result["metadatas"]:
        meta = dict(meta)
        meta["document_id"] = document_id
        updated_metadatas.append(meta)
    collection.update(ids=ids, metadatas=updated_metadatas)


def delete_document(document_id: int) -> None:
    collection = _ensure_collection()
    try:
        collection.delete(where={"document_id": document_id})
    except Exception as exc:
        # Пустой индекс: удалять нечего, и это не ошибка.
        log.debug("Не удалось удалить фрагменты документа #%d: %s", document_id, exc)
        return
    log.info("Чанки документа #%d удалены из векторной БД.", document_id)


# Термин в кавычках — сильный сигнал, что нужен точный поиск по всем
# фрагментам: векторный поиск ранжирует по смыслу и может не довезти до
# буквального, но редкого совпадения (код, номер, обозначение).
_QUOTED_TERM_RE = re.compile(r'[«"\']([^«»"\']{2,60})[»"\']')


def _extract_quoted_terms(query: str) -> list[str]:
    return [t.strip() for t in _QUOTED_TERM_RE.findall(query) if t.strip()]


def search(query: str, embedding_provider: str, embedding_model: str,
           top_k: int = None, extra: int = 0, **embed_kwargs) -> list[dict]:
    """Ищет по базе знаний — только по включённым документам.

    Список включённых документов берётся из SQLite: он остаётся единственным
    источником правды, и переключение галочки не пишет в векторную БД.

    top_k — сколько фрагментов уходит в модель целиком. extra — сколько
    кандидатов сверх этого возвращается дополнительно: их показывают кратко,
    чтобы модель видела, что тема встречается в большем числе мест, но
    контекст почти не рос."""
    top_k = top_k or config.RETRIEVAL_TOP_K
    extra = max(0, int(extra or 0))
    collection = _ensure_collection()
    if collection.count() == 0:
        return []

    enabled_ids = database.list_enabled_document_ids()
    if not enabled_ids:
        log.info("Поиск по базе знаний пропущен: нет включённых документов.")
        return []
    enabled_set = set(enabled_ids)

    where = {"document_id": {"$in": enabled_ids}}

    # --- Точный поиск по терминам в кавычках (полнота превыше всего) ---
    keyword_hits: list[dict] = []
    quoted_terms = _extract_quoted_terms(query)
    if quoted_terms:
        matched_chunks = collection.get(where=where)
        for doc_text, meta in zip(matched_chunks["documents"], matched_chunks["metadatas"]):
            meta = meta or {}
            if meta.get("document_id") not in enabled_set:
                continue
            if any(term.lower() in doc_text.lower() for term in quoted_terms):
                page = meta.get("page", -1)
                keyword_hits.append({
                    "text": doc_text, "filename": meta.get("filename", "?"),
                    "distance": 0.0, "match_type": "keyword",
                    "page": page if page != -1 else None,
                })
        if keyword_hits:
            log.info("Точное совпадение по терминам %s: найдено чанков=%d",
                      quoted_terms, len(keyword_hits))

    # --- Семантический поиск (как раньше) ---
    query_vector = embed_texts([query], embedding_provider, embedding_model,
                                task_type="RETRIEVAL_QUERY", **embed_kwargs)[0]

    # Индекс и запрос должны считаться одной моделью эмбеддингов — иначе
    # векторы разной длины, и поиск падает (см. _ensure_embedding_dim).
    _ensure_embedding_dim(collection, query_vector, embedding_model)

    try:
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k + extra, collection.count()),
            where=where,
        )
    except Exception as exc:
        # Коллекцию могли пересоздать (другой процесс) прямо во время поиска —
        # тогда дескриптор устарел. Переподключаемся и пробуем ещё раз.
        if _is_missing_collection(exc):
            log.warning("Коллекция исчезла во время поиска — переподключаюсь.")
            collection = _ensure_collection(force_refresh=True)
            try:
                result = collection.query(
                    query_embeddings=[query_vector],
                    n_results=min(top_k + extra, collection.count()),
                    where=where,
                )
            except Exception as retry_exc:
                raise _translate_chroma_error(retry_exc, embedding_model) from retry_exc
        else:
            # Любой другой сбой Chroma (в том числе несовпадение размерности)
            # должен превращаться в понятное сообщение, а не ронять весь чат.
            raise _translate_chroma_error(exc, embedding_model) from exc

    vector_hits = []
    if result["ids"] and result["ids"][0]:
        for doc_text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            meta = meta or {}
            # Страховка: даже если фильтр Chroma по $in отработал не так,
            # выключенный документ в выдачу не попадёт.
            if meta.get("document_id") not in enabled_set:
                continue
            page = meta.get("page", -1)
            vector_hits.append({
                "text": doc_text,
                "filename": meta.get("filename", "?"),
                "distance": distance,
                "page": page if page != -1 else None,
            })

    # Объединяем: точные совпадения по кавычкам идут первыми и гарантированно
    # попадают в контекст, семантические результаты дополняют их, дубликаты
    # убираем по тексту чанка.
    seen_texts = set()
    hits: list[dict] = []
    for h in keyword_hits + vector_hits:
        if h["text"] in seen_texts:
            continue
        seen_texts.add(h["text"])
        hits.append(h)

    log.info("Поиск по базе знаний: запрос=%r, точных совпадений=%d, семантических=%d, итого=%d",
              query[:60], len(keyword_hits), len(vector_hits), len(hits))
    return hits


# ---------- Работа с конкретным документом (для агентной проверки) ----------
# Агентная проверка работает с двумя конкретными документами: проверяемым
# и документами-критериями. Здесь — функции доступа к одному документу.

# Префикс пути заголовков, который chunk_text добавляет к каждому чанку:
# "[4.2 Порядок включения > 4.2.1 Режимы работы]\n<текст чанка>"
_HEADING_PREFIX_RE = re.compile(r"^\[([^\]]*)\]\n(.*)$", re.DOTALL)


def strip_heading_prefix(chunk_text: str) -> str:
    """Убирает служебный префикс пути заголовков из текста чанка."""
    m = _HEADING_PREFIX_RE.match(chunk_text)
    return m.group(2).strip() if m else chunk_text.strip()


def get_document_chunks(document_id: int) -> list[dict]:
    """Возвращает все чанки документа в порядке следования.

    Каждый чанк: {"text": str, "page": int | None, "chunk_index": int}.
    Текст чанка содержит служебный префикс пути заголовков."""
    collection = _ensure_collection()
    result = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    chunks = []
    for chunk_id, text, meta in zip(ids, documents, metadatas):
        meta = meta or {}
        page = meta.get("page", -1)
        chunks.append({
            "id": chunk_id,
            "text": text or "",
            "page": page if page not in (None, -1) else None,
            "chunk_index": meta.get("chunk_index", 0),
        })
    chunks.sort(key=lambda c: c["chunk_index"])
    return chunks


def get_document_outline(document_id: int) -> list[dict]:
    """Восстанавливает структуру документа (разделы) из префиксов чанков.

    Путь заголовков уже записан в каждый чанк на этапе чанкования, поэтому
    структура восстанавливается детерминированно и без затрат на модель —
    в отличие от «попросить LLM перечислить разделы», что даёт выдуманные
    или пропущенные заголовки.

    Возвращает список {"path": str, "level": int, "sample": str} — по одному
    элементу на уникальный путь заголовков."""
    sections = []
    seen = set()
    for chunk in get_document_chunks(document_id):
        m = _HEADING_PREFIX_RE.match(chunk["text"])
        if not m:
            continue
        path = m.group(1).strip()
        if not path or path in seen:
            continue
        seen.add(path)
        sections.append({
            "path": path,
            "level": len(path.split(" > ")),
            "sample": strip_heading_prefix(chunk["text"])[:300],
        })
    return sections


def get_document_text(document_id: int) -> str:
    """Возвращает полный текст документа.

    Основной путь — чтение сохранённого текста из SQLite (он попадает туда
    при загрузке файла). Запасной путь — сборка текста обратно из чанков:
    он нужен для документов, загруженных до появления сохранения текста.
    Собранный текст сразу сохраняется, чтобы больше не пересобирать."""
    text = database.get_document_text(document_id)
    if text:
        return text

    chunks = get_document_chunks(document_id)
    if not chunks:
        return ""

    blocks = []
    current_page = None
    for chunk in chunks:
        page = chunk.get("page")
        if page is not None and page != current_page:
            blocks.append(f"\x00PAGE:{page}\x00")
            current_page = page
        blocks.append(strip_heading_prefix(chunk["text"]))

    text = "\n\n".join(blocks).strip()
    if text:
        database.save_document_text(document_id, text)
        log.info("Текст документа #%d восстановлен из чанков (%d симв.) и сохранён.",
                 document_id, len(text))
    return text


def split_by_pages(text: str) -> list[tuple[int | None, str]]:
    """Разбивает текст документа по страницам PDF.

    Возвращает список пар (номер страницы, текст). Для txt/md страница
    всегда None — такой текст приходит одним блоком."""
    parts: list[tuple[int | None, str]] = []
    current_page: int | None = None
    buf: list[str] = []

    def flush():
        chunk = "\n".join(buf).strip()
        if chunk:
            parts.append((current_page, chunk))
        buf.clear()

    for line in text.replace("\r\n", "\n").split("\n"):
        match = _PAGE_MARKER_RE.match(line.strip())
        if match:
            flush()
            current_page = int(match.group(1))
            continue
        buf.append(line)
    flush()
    return parts


def format_with_page_markers(text: str) -> str:
    """Готовит текст документа к передаче модели: страницы PDF помечаются
    как [стр. N], чтобы модель могла сослаться на конкретную страницу
    источника, а не на файл в целом."""
    blocks = []
    for page, part in split_by_pages(text):
        if page is not None:
            blocks.append(f"[стр. {page}]\n{part}")
        else:
            blocks.append(part)
    return "\n\n".join(blocks)


def search_in_document(query: str, document_id: int, top_k: int = None,
                       embedding_provider: str = None, embedding_model: str = None,
                       **embed_kwargs) -> list[dict]:
    """Семантический (и точный по кавычкам) поиск ТОЛЬКО внутри одного документа.

    В отличие от search() не смотрит на область видимости диалога — он
    ограничен конкретным документом, потому что при проверке нужно
    собирать доказательства именно по проверяемому документу."""
    top_k = top_k or config.RETRIEVAL_TOP_K
    collection = _ensure_collection()
    if collection.count() == 0:
        return []

    where = {"document_id": document_id}

    # Точные совпадения по терминам в кавычках — они не зависят от модели
    # эмбеддингов и потому работают всегда.
    keyword_hits: list[dict] = []
    quoted_terms = _extract_quoted_terms(query)
    if quoted_terms:
        matched_chunks = collection.get(where=where)
        for doc_text, meta in zip(matched_chunks["documents"], matched_chunks["metadatas"]):
            if any(term.lower() in (doc_text or "").lower() for term in quoted_terms):
                meta = meta or {}
                page = meta.get("page", -1)
                keyword_hits.append({
                    "text": doc_text,
                    "filename": meta.get("filename", "?"),
                    "distance": 0.0,
                    "match_type": "keyword",
                    "page": page if page not in (None, -1) else None,
                })

    vector_hits: list[dict] = []
    if embedding_provider and embedding_model:
        query_vector = embed_texts(
            [query], embedding_provider, embedding_model,
            task_type="RETRIEVAL_QUERY", **embed_kwargs,
        )[0]
        try:
            result = collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, collection.count()),
                where=where,
            )
        except Exception as exc:
            if _is_missing_collection(exc):
                log.warning("Коллекция исчезла во время поиска по документу — "
                            "переподключаюсь.")
                collection = _ensure_collection(force_refresh=True)
                try:
                    result = collection.query(
                        query_embeddings=[query_vector],
                        n_results=min(top_k, collection.count()),
                        where=where,
                    )
                except Exception as retry_exc:
                    raise _translate_chroma_error(retry_exc, embedding_model) from retry_exc
            else:
                raise _translate_chroma_error(exc, embedding_model) from exc
        if result["ids"] and result["ids"][0]:
            for doc_text, meta, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            ):
                meta = meta or {}
                page = meta.get("page", -1)
                vector_hits.append({
                    "text": doc_text,
                    "filename": meta.get("filename", "?"),
                    "distance": distance,
                    "match_type": "semantic",
                    "page": page if page not in (None, -1) else None,
                })

    # Сливаем: точные совпадения идут первыми, дубликаты убираем по тексту.
    seen_texts = set()
    hits: list[dict] = []
    for hit in keyword_hits + vector_hits:
        if hit["text"] in seen_texts:
            continue
        seen_texts.add(hit["text"])
        hits.append(hit)
    return hits
