"""
report.py
Отчёт по документу: структурный разбор одного документа с проверяемыми
ссылками на источник.

Отчёт отвечает на вопрос «что в этом документе» и отвечает структурой:
перечень разделов, тезисы по каждому разделу, нормативные пункты (то, что
документ требует) и резюме. Каждый пункт привязан к цитате и номеру страницы.

Отличия от соседних режимов:

  * Суммаризация — сжатие текста в пересказ; её умеет и обычный чат с базой
    знаний, поэтому отдельной функцией она ничего не добавляет.
  * Проверка документа (agent.py) отвечает на вопрос «соответствует ли этот
    документ этим требованиям» — там документу противостоит внешний критерий.
  * Отчёт разбирает сам документ: критерии ему не нужны.

Свойства, которые делают отчёт пригодным для проверки:

  1. Полнота: карта разделов строится детерминированно — из заголовков,
     записанных в чанки при индексации (rag.get_document_outline). Модель не
     решает, какие разделы существуют, — она наполняет заранее известный
     список. Поэтому видны и разделы, где содержания нет.
  2. Прослеживаемость: у каждого тезиса и пункта есть точная цитата и
     номер страницы.
  3. Явность происхождения: отчёт строится по одному документу, а не по всей
     базе знаний.

Пайплайн: карта → разбор разделов (по вызову модели на раздел) →
нормативные пункты (по батчам разделов) → резюме → сводка.
"""

import re
import time

import config
import database
import rag
from agent import _clip_text, _parse_json
from logger_setup import get_logger
from providers.base import ProviderError, ProviderStopped

log = get_logger("report")

# Системный промпт отчёта: задаёт роль и главное правило — не выдумывать,
# а цитировать.
_SYSTEM = (
    "Ты — аналитик, который разбирает документ по разделам и извлекает из "
    "него факты с проверяемыми ссылками на источник. Ты работаешь строго с "
    "предоставленным текстом и не подменяешь его общими знаниями. Каждый "
    "тезис сопровождай ТОЧНОЙ цитатой из текста — дословным фрагментом, "
    "который можно найти поиском по документу. Все ответы — на русском языке."
)

# Нормативная лексика — по ней модель понимает, что считать «пунктом».
_NORMATIVE_HINT = (
    "Требованиями считай утверждения о том, что должно быть сделано, "
    "должно присутствовать, запрещено или обязательно: «должен», «должна», "
    "«должно», «должны», «необходимо», «обязательно», «не допускается», "
    "«запрещается», «следует», «требуется», «предусматривается», а также "
    "конкретные сроки, объёмы и реквизиты, которые документ устанавливает."
)

# Знаки препинания и кавычки при проверке цитат не считаются различием:
# «должен.» и «должен» — одна и та же цитата.
_PUNCT_RE = re.compile(r"[^0-9a-zа-яё]+")


def _normalize(text: str) -> str:
    """Нормализует текст для сравнения: регистр, знаки препинания, кавычки.

    Нужна для машинной проверки цитат. Регистр и «ё» приводятся к нижнему
    регистру и к «е»: в тексте документа «ё» может не встречаться, а в
    цитате модели — встречаться.
    """
    text = (text or "").lower().replace("ё", "е")
    text = _PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _quote_parts(quote: str) -> list[str]:
    """Делит цитату на части по многоточиям.

    Модели часто цитируют с пропуском: «должен … не допускается». Такая
    цитата не является подстрокой текста, хотя каждая её часть — является.
    Поэтому цитата проверяется по частям: подтверждена, если найдена каждая
    часть.
    """
    parts = [part.strip() for part in re.split(r"\.\.\.|…", quote or "")]
    return [part for part in parts if part]


def _verify_quote(quote: str, doc_norm: str, page_norms: dict) -> dict:
    """Проверяет, что цитата действительно есть в документе.

    Возвращает {"verified": bool, "where": "страница"|"документ"|None,
    "checked": bool}. Цитаты короче REPORT_MIN_QUOTE_CHARS не проверяются:
    короткая цитата совпадёт с текстом почти всегда, и это ничего не значит.
    """
    quote = (quote or "").strip()
    if not quote:
        return {"verified": False, "where": None, "checked": False}

    parts = [part for part in _quote_parts(quote)
             if len(part) >= config.REPORT_MIN_QUOTE_CHARS]
    if not parts:
        return {"verified": False, "where": None, "checked": False}

    in_pages = True
    first_page = None
    for part in parts:
        part_norm = _normalize(part)
        if not part_norm:
            continue
        page = None
        for page_number, page_norm in page_norms.items():
            if part_norm in page_norm:
                page = page_number
                break
        if page is None:
            if part_norm not in doc_norm:
                # Части цитаты в документе нет — цитата не подтверждена.
                return {"verified": False, "where": None, "checked": True}
            in_pages = False
            continue
        if first_page is None:
            first_page = page

    if in_pages and first_page is not None:
        return {"verified": True, "where": "страница", "checked": True, "page": first_page}
    return {"verified": True, "where": "документ", "checked": True}


def _group_sections(chunks: list[dict]) -> list[dict]:
    """Группирует фрагменты документа по разделам (путь заголовков).

    Путь заголовков записывается в каждый чанк при индексации
    (rag.chunk_text), поэтому структура восстанавливается детерминированно
    и не требует обращения к модели. Фрагменты без заголовков (текст до
    первого заголовка, приложения) собираются в отдельную секцию
    «Текст без заголовков» — иначе они потерялись бы.
    """
    sections: list[dict] = []
    index_by_path: dict[str, dict] = {}
    # Фрагменты без заголовков (титульный лист, введение до первого раздела)
    # собираются в ОДИН раздел — иначе каждый такой фрагмент стал бы
    # отдельным разделом с одинаковым названием.
    plain_section: dict | None = None

    for chunk in chunks:
        text = chunk.get("text") or ""
        heading = rag.strip_heading_prefix(text)  # без префикса
        path = ""
        if text.startswith("["):
            end = text.find("]\n")
            if end != -1:
                path = text[1:end].strip()
        body = heading

        if path:
            section = index_by_path.get(path)
            if section is None:
                section = {
                    "path": path,
                    "level": len(path.split(" > ")),
                    "has_heading": True,
                    "chunks": [],
                    "pages": [],
                }
                sections.append(section)
                index_by_path[path] = section
        else:
            if plain_section is None:
                plain_section = {
                    "path": "Текст без заголовков",
                    "level": 1,
                    "has_heading": False,
                    "chunks": [],
                    "pages": [],
                }
                sections.append(plain_section)
            section = plain_section

        section["chunks"].append({"text": body, "page": chunk.get("page")})
        page = chunk.get("page")
        if page and page not in section["pages"]:
            section["pages"].append(page)

    for section in sections:
        section["pages"].sort()
        section["chars"] = sum(len(c["text"]) for c in section["chunks"])
    return sections


def _section_text(section: dict) -> str:
    """Текст раздела с метками страниц — в таком виде модель может сослаться
    на конкретную страницу, а не на файл целиком."""
    blocks = []
    for chunk in section["chunks"]:
        body = chunk["text"]
        page = chunk.get("page")
        if page:
            blocks.append(f"[стр. {page}]\n{body}")
        else:
            blocks.append(body)
    return "\n\n".join(blocks)


class DocumentReportAgent:
    """Строит отчёт по одному документу.

    Работает за один проход по четырём этапам (см. модульный docstring).
    Метод run() — генератор: он отдаёт промежуточные события прогресса
    (чтобы интерфейс показывал, на каком этапе отчёт), а в конце — итоговый
    отчёт."""

    def __init__(self, provider, model: str, provider_kwargs: dict = None,
                 stop_event=None):
        self.provider = provider
        self.model = model
        self.provider_kwargs = provider_kwargs or {}
        self.stop_event = stop_event

    # ---------- Служебные ----------

    def _check_stop(self) -> None:
        """Прерывает отчёт, если пользователь нажал «Остановить»."""
        if self.stop_event is not None and self.stop_event.is_set():
            raise ProviderStopped("Построение отчёта остановлено пользователем.")

    @staticmethod
    def _progress(stage: str, message: str) -> dict:
        return {"type": "stage", "stage": stage, "message": message}

    def _json_call(self, user_prompt: str, max_attempts: int = 3) -> dict:
        """Один вызов модели с разбором JSON-ответа.

        Повторяем запрос только тогда, когда модель ответила, но ответ не
        разбирается как JSON — это частый случай для локальных моделей.
        Ошибки провайдера («нет ключа», «сеть недоступна») пробрасываются
        как есть: прятать их за «модель не вернула JSON» нельзя."""
        prompt = user_prompt
        last_error = None

        for _ in range(max_attempts):
            self._check_stop()
            try:
                raw = self.provider.complete(
                    [{"role": "user", "content": prompt}],
                    self.model,
                    system=_SYSTEM,
                    stop_event=self.stop_event,
                    json_mode=True,
                    **self.provider_kwargs,
                )
            except ProviderStopped:
                raise
            except ProviderError:
                raise

            parsed = _parse_json(raw)
            if parsed is not None:
                return parsed

            last_error = "ответ не разобран как JSON"
            prompt = (
                user_prompt
                + "\n\nВАЖНО: предыдущий ответ не был корректным JSON. "
                "Ответь ТОЛЬКО объектом JSON — без пояснений, без текста до и после, "
                "без обрамления в тройные кавычки."
            )

        raise ProviderError(f"Модель не вернула корректный JSON: {last_error}")

    def _text_call(self, user_prompt: str) -> str:
        """Вызов модели без разбора JSON — для резюме документа."""
        self._check_stop()
        try:
            raw = self.provider.complete(
                [{"role": "user", "content": user_prompt}],
                self.model,
                system=_SYSTEM,
                stop_event=self.stop_event,
                **self.provider_kwargs,
            )
        except ProviderStopped:
            raise
        return (raw or "").strip()

    # ---------- Этап 2: разбор раздела ----------

    def _analyze_section(self, section: dict, instruction: str) -> list[dict]:
        """Извлекает из раздела 1–4 тезиса с точной цитатой и страницей."""
        text = _clip_text(_section_text(section), config.REPORT_SECTION_CHARS)

        prompt = (
            "Ниже — ТЕКСТ ОДНОГО РАЗДЕЛА документа.\n\n"
            f"=== РАЗДЕЛ: {section['path']} ===\n\n{text}\n\n"
            "ЗАДАЧА: выдели из этого раздела ключевые тезисы — что в нём "
            "сказано по существу.\n\n"
            "Правила:\n"
            f"1. От 1 до {config.REPORT_MAX_HIGHLIGHTS} тезисов. Если раздел "
            "пустой или состоит из одной строки — верни пустой массив.\n"
            "2. Каждый тезис — 1–2 предложения, по-русски, без общих слов "
            "вроде «раздел описывает...».\n"
            "3. Поле quote — ТОЧНАЯ цитата из текста раздела (дословный "
            "фрагмент, который реально есть в тексте выше). Не пересказывай "
            "и не исправляй цитату.\n"
            "4. Поле page — номер страницы, на которой находится цитата. "
            "Берётся из метки [стр. N] рядом с цитатой; если метки нет — "
            "поставь null.\n"
            "5. Не выдумывай того, чего в тексте нет.\n"
        )
        if instruction:
            prompt += f"\nДОПОЛНИТЕЛЬНОЕ УКАЗАНИЕ ПОЛЬЗОВАТЕЛЯ: {instruction}\n"

        prompt += (
            "\nФОРМАТ ОТВЕТА — строго JSON без пояснений:\n"
            '{"highlights":[{"text":"тезис по-русски","quote":"точная цитата",'
            '"page":3}]}'
        )

        data = self._json_call(prompt)
        raw = data.get("highlights")
        if not isinstance(raw, list):
            raw = []

        highlights = []
        for item in raw[:config.REPORT_MAX_HIGHLIGHTS]:
            if not isinstance(item, dict):
                continue
            text_value = (item.get("text") or "").strip()
            if not text_value:
                continue
            page = item.get("page")
            if page is not None:
                try:
                    page = int(page)
                except (TypeError, ValueError):
                    page = None
            highlights.append({
                "text": text_value,
                "quote": (item.get("quote") or "").strip(),
                "page": page,
            })
        return highlights

    # ---------- Этап 3: нормативные пункты ----------

    def _extract_items(self, sections: list[dict], instruction: str) -> list[dict]:
        """Извлекает из документа нормативные пункты (что он требует)."""
        items: list[dict] = []
        batch_size = max(1, config.REPORT_SECTIONS_PER_CALL)

        for start in range(0, len(sections), batch_size):
            self._check_stop()
            batch = sections[start:start + batch_size]
            blocks = []
            for section in batch:
                text = _clip_text(_section_text(section), config.REPORT_SECTION_CHARS)
                blocks.append(f"=== РАЗДЕЛ: {section['path']} ===\n{text}")

            prompt = (
                "Ниже — ФРАГМЕНТЫ ОДНОГО ДОКУМЕНТА.\n\n"
                + "\n\n".join(blocks)
                + "\n\nЗАДАЧА: выпиши нормативные пункты — то, что документ "
                "ТРЕБУЕТ, ПРЕДПИСЫВАЕТ или ЗАПРЕЩАЕТ.\n\n"
                "Правила:\n"
                f"1. {_NORMATIVE_HINT}\n"
                "2. Каждый пункт — отдельная самодостаточная формулировка, "
                "сохранённая близко к оригиналу.\n"
                "3. Поле quote — ТОЧНАЯ цитата из текста. Поле page — номер "
                "страницы из метки [стр. N], иначе null.\n"
                "4. НЕ ВЫДУМЫВАЙ пункты, которых в тексте нет. Если "
                "нормативных требований нет — верни пустой массив.\n"
                "5. Не дублируй один и тот же пункт из разных разделов.\n"
            )
            if instruction:
                prompt += f"\nДОПОЛНИТЕЛЬНОЕ УКАЗАНИЕ ПОЛЬЗОВАТЕЛЯ: {instruction}\n"

            prompt += (
                "\nФОРМАТ ОТВЕТА — строго JSON без пояснений:\n"
                '{"items":[{"text":"пункт по-русски","quote":"точная цитата",'
                '"page":3}]}'
            )

            data = self._json_call(prompt)
            raw = data.get("items")
            if not isinstance(raw, list):
                raw = []

            for item in raw:
                if len(items) >= config.REPORT_MAX_ITEMS:
                    break
                if not isinstance(item, dict):
                    continue
                text_value = (item.get("text") or "").strip()
                if not text_value:
                    continue
                page = item.get("page")
                if page is not None:
                    try:
                        page = int(page)
                    except (TypeError, ValueError):
                        page = None
                items.append({
                    "id": f"I{len(items) + 1}",
                    "text": text_value,
                    "quote": (item.get("quote") or "").strip(),
                    "page": page,
                    "section": self._section_of_page(sections, page),
                })
        return items

    @staticmethod
    def _section_of_page(sections: list[dict], page) -> str:
        """Ищет раздел, которому принадлежит страница (для контекста пункта)."""
        if page is None:
            return ""
        for section in sections:
            if page in section.get("pages", []):
                return section["path"]
        return ""

    # ---------- Этап 4: резюме ----------

    def _abstract(self, document: dict, sections: list[dict],
                  highlights: list[dict], items: list[dict], instruction: str) -> str:
        """Короткое резюме документа — по собранным тезисам, а не по сырому
        тексту: так контекст остаётся небольшим, а резюме опирается на
        уже проверенные находки."""
        if not highlights and not items:
            return ""

        lines = []
        for section in sections:
            section_highlights = [h for h in highlights if h.get("_section") == section["path"]]
            if not section_highlights:
                continue
            bullet = "; ".join(h["text"] for h in section_highlights)
            lines.append(f"- {section['path']}: {bullet}")

        prompt = (
            f"Документ: «{document['filename']}».\n"
            f"В нём {len(sections)} разделов.\n\n"
            "Ниже — найденные по разделам тезисы:\n"
            + "\n".join(lines)
            + "\n\nЗАДАЧА: напиши краткое резюме документа — что это за документ "
            "и о чём он, — в 3–6 предложениях, по-русски, без преамбул и "
            "без перечисления разделов подряд.\n"
        )
        if instruction:
            prompt += f"\nДОПОЛНИТЕЛЬНОЕ УКАЗАНИЕ ПОЛЬЗОВАТЕЛЯ: {instruction}\n"

        try:
            return self._text_call(prompt)
        except ProviderError as exc:
            # Резюме — украшение: если модель не ответила, отчёт всё равно
            # ценен (карта, тезисы, пункты). Молча не роняем весь отчёт.
            log.warning("Не удалось получить резюме документа: %s", exc)
            return ""

    # ---------- Основной проход ----------

    def run(self, document_id: int, instruction: str = ""):
        """Генератор: отдаёт события прогресса, в конце — итоговый отчёт.

        События: {"type": "stage", ...}, {"type": "outline", ...},
        {"type": "section", ...}, {"type": "items", ...},
        {"type": "abstract", ...}. Финальное событие —
        {"type": "result", "report": {...}}."""
        started = time.monotonic()

        yield self._progress("document", "Читаю документ…")
        self._check_stop()

        document = database.get_document(document_id)
        if document is None:
            raise ProviderError("Документ не найден в базе знаний.")

        chunks = rag.get_document_chunks(document_id)
        if not chunks:
            raise ProviderError(
                f"У документа «{document['filename']}» нет проиндексированных "
                "фрагментов. Загрузите его заново, чтобы построить отчёт."
            )

        # --- Этап 1: карта документа (без модели) ---
        yield self._progress("outline", "Строю карту разделов…")
        sections = _group_sections(chunks)
        if len(sections) > config.REPORT_MAX_SECTIONS:
            log.info("Документ «%s»: разделов %d, разбираю первые %d.",
                     document["filename"], len(sections), config.REPORT_MAX_SECTIONS)
            sections = sections[:config.REPORT_MAX_SECTIONS]

        pages = sorted({chunk["page"] for chunk in chunks if chunk.get("page")})
        outline = [{
            "path": section["path"],
            "level": section["level"],
            "pages": section["pages"],
            "chars": section["chars"],
            "has_heading": section["has_heading"],
        } for section in sections]
        yield {"type": "outline", "sections": outline, "pages": pages}

        # Нормализованный текст документа и тексты страниц — для проверки цитат.
        doc_text = "\n".join(chunk["text"] for chunk in chunks)
        doc_norm = _normalize(doc_text)
        page_norms = {}
        for chunk in chunks:
            page = chunk.get("page")
            if page and page not in page_norms:
                page_norms[page] = _normalize(chunk["text"])
        # Страница может состоять из нескольких фрагментов — склеиваем их.
        for page in list(page_norms):
            parts = [_normalize(chunk["text"]) for chunk in chunks if chunk.get("page") == page]
            page_norms[page] = " ".join(parts)

        # --- Этап 2: разбор разделов ---
        highlights: list[dict] = []
        section_reports: list[dict] = []
        for index, section in enumerate(sections, start=1):
            self._check_stop()
            yield self._progress(
                "sections",
                f"Разбираю раздел {index} из {len(sections)}: {section['path']}",
            )
            section_highlights = self._analyze_section(section, instruction)
            for highlight in section_highlights:
                highlight["_section"] = section["path"]
            highlights.extend(section_highlights)

            section_report = {
                "path": section["path"],
                "level": section["level"],
                "pages": section["pages"],
                "chars": section["chars"],
                "has_heading": section["has_heading"],
                "highlights": section_highlights,
                "empty": not section_highlights,
            }
            section_reports.append(section_report)
            yield {"type": "section", "section": section_report}

        # --- Этап 3: нормативные пункты ---
        yield self._progress("items", "Выписываю нормативные пункты…")
        items = self._extract_items(sections, instruction)
        yield {"type": "items", "count": len(items),
               "items": [{"id": i["id"], "text": i["text"], "page": i["page"]}
                         for i in items]}

        # --- Проверка цитат (машинная, без модели) ---
        yield self._progress("verify", "Проверяю цитаты по исходному тексту…")
        for group in (highlights, items):
            for entry in group:
                check = _verify_quote(entry.get("quote"), doc_norm, page_norms)
                entry["verified"] = check["verified"]
                entry["quote_checked"] = check["checked"]
                entry["quote_where"] = check.get("where")

        # --- Этап 4: резюме ---
        yield self._progress("abstract", "Формулирую резюме…")
        abstract = self._abstract(document, sections, highlights, items, instruction)
        if abstract:
            yield {"type": "abstract", "text": abstract}

        # Служебное поле «какому разделу принадлежит тезис» в отчёт не попадает:
        # оно нужно было только для сборки резюме.
        for highlight in highlights:
            highlight.pop("_section", None)

        # --- Сводка ---
        empty_sections = [s["path"] for s in section_reports if s["empty"]]
        verified = sum(1 for h in highlights if h.get("verified"))
        verified_items = sum(1 for i in items if i.get("verified"))
        report = {
            "type": "document_report",
            "document": {"id": document_id, "filename": document["filename"]},
            "instruction": instruction,
            "abstract": abstract,
            "sections": section_reports,
            "items": items,
            "summary": {
                "sections": len(section_reports),
                "empty_sections": len(empty_sections),
                "empty_section_paths": empty_sections,
                "highlights": len(highlights),
                "items": len(items),
                "pages": len(pages),
                "chars": sum(s["chars"] for s in section_reports),
                "verified_highlights": verified,
                "verified_items": verified_items,
                "checked_highlights": sum(1 for h in highlights if h.get("quote_checked")),
                "checked_items": sum(1 for i in items if i.get("quote_checked")),
            },
            "elapsed_sec": round(time.monotonic() - started, 2),
            "provider": getattr(self.provider, "name", "?"),
            "model": self.model,
        }
        yield {"type": "result", "report": report}


def render_markdown(report: dict) -> str:
    """Готовит текст отчёта для сохранения в истории диалога.

    Это «плоская» версия того же отчёта, что показывает интерфейс: она
    нужна для случая, когда сообщение открывают без структурированных
    данных (например, при экспорте переписки)."""
    summary = report.get("summary") or {}
    lines = [
        "### Отчёт по документу",
        "",
        f"**Документ:** {report['document']['filename']}",
        "",
        f"**Разделов:** {summary.get('sections', 0)} "
        f"(без содержания — {summary.get('empty_sections', 0)}), "
        f"**страниц:** {summary.get('pages', 0)}, "
        f"**тезисов:** {summary.get('highlights', 0)}, "
        f"**нормативных пунктов:** {summary.get('items', 0)}",
    ]
    if report.get("abstract"):
        lines += ["", "**Резюме:**", report["abstract"]]

    if report.get("sections"):
        lines += ["", "### Разделы", ""]
        for section in report["sections"]:
            pages = ", ".join(f"стр. {p}" for p in section.get("pages", []))
            title = section["path"]
            if pages:
                title += f" ({pages})"
            lines.append(f"**{title}**")
            if not section.get("highlights"):
                lines.append("- содержания не найдено")
            for highlight in section.get("highlights", []):
                mark = "" if highlight.get("verified") else " (цитата не проверена)"
                page = f" (стр. {highlight['page']})" if highlight.get("page") else ""
                lines.append(f"- {highlight['text']}{page}{mark}")
                if highlight.get("quote"):
                    lines.append(f"  > «{highlight['quote']}»")
            lines.append("")

    if report.get("items"):
        lines += ["### Нормативные пункты", ""]
        for item in report["items"]:
            page = f" (стр. {item['page']})" if item.get("page") else ""
            mark = "" if item.get("verified") else " (цитата не проверена)"
            lines.append(f"- {item['text']}{page}{mark}")
            if item.get("quote"):
                lines.append(f"  > «{item['quote']}»")

    return "\n".join(lines)
