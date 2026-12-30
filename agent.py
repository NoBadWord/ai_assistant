"""
agent.py
Агентная функция проверки документов на соответствие требованиям.

Задача агента — ответить на вопрос «соответствует ли этот документ этим
требованиям» и дать проверяемый, структурированный результат: таблицу
«требование — результат — комментарий с указанием необходимых действий».

Пайплайн состоит из трёх этапов, на каждом из которых языковой модели
задаётся узкая задача (узкая — потому что большая постановка вопроса
целиком («проверь документ») даёт на выходе воду, а не проверяемый
результат):

  1. ИЗВЛЕЧЕНИЕ ТРЕБОВАНИЙ — из документов-критериев (методичка, ГОСТ,
     техническое задание, регламент) выписывается список проверяемых
     требований с цитатами и ссылками на страницы источника.
  2. ОЦЕНКА — по каждому требованию подбираются релевантные фрагменты
     ПРОВЕРЯЕМОГО документа (семантический поиск внутри этого документа
     плюс лексический отбор) и модель выносит вердикт: соответствует /
     частично соответствует / не соответствует. Структура проверяемого
     документа (её заголовки) передаётся целиком — по ней детерминированно
     видно, есть ли требуемый раздел.
  3. ЗАКЛЮЧЕНИЕ — сводка по вердиктам, оценка и список первоочередных
     действий по устранению замечаний.

Два принципа, на которых держится пригодность результата:

  * «Не нашёл» — это результат. Отсутствие подтверждения в документе
    считается несоответствием, а не поводом ответить из общих знаний.
  * Любой вердикт опирается на конкретный фрагмент документа (с номером
    страницы для PDF), а любое требование — на цитату из критерия. Поэтому
    и требование, и вердикт можно проверить глазами.

Агент работает с двумя РОЛЯМИ документов: проверяемый документ и
документы-критерии. Роли задаёт пользователь в интерфейсе (см. app.py).
"""

import json
import re
import time

import config
import database
import rag
from logger_setup import get_logger
from providers.base import ProviderError, ProviderStopped

log = get_logger("agent")

# Статусы соответствия — ровно те три, что нужны пользователю.
STATUS_COMPLIES = "complies"
STATUS_PARTIAL = "partial"
STATUS_FAILS = "fails"

STATUS_LABELS = {
    STATUS_COMPLIES: "соответствует",
    STATUS_PARTIAL: "частично соответствует",
    STATUS_FAILS: "не соответствует",
}

CATEGORY_LABELS = {
    "structure": "структура",
    "content": "содержание",
    "data": "сведения",
    "format": "оформление",
}

# Системный промпт агента. Общий для всех этапов — задаёт роль и главное
# правило: опираться на предоставленный текст, а не на память модели.
_SYSTEM = (
    "Ты — эксперт по проверке документов на соответствие требованиям "
    "(методическим рекомендациям, ГОСТам, техническим заданиям, регламентам). "
    "Ты работаешь строго с предоставленным текстом документов и не "
    "подменяешь его общими знаниями. Все ответы — на русском языке."
)


# ---------- Работа с текстом и JSON ----------

def _clip_text(text: str, limit: int) -> str:
    """Обрезает текст до лимита, сохраняя начало и конец.

    Начало и конец структурно значимы (заголовок — что это за документ,
    концовка — итоговые формулировки и требования), поэтому режем середину,
    а не хвост."""
    if limit <= 0 or len(text) <= limit:
        return text
    marker_len = 46
    head = int((limit - marker_len) * 0.65)
    tail = limit - marker_len - head
    skipped = len(text) - head - tail
    return f"{text[:head]}\n\n[... пропущено {skipped} символов ...]\n\n{text[-tail:]}"


def _balanced_block(text: str, opener: str = "{", closer: str = "}") -> str | None:
    """Находит в тексте первый сбалансированный блок {...} или [...],
    учитывая строковые литералы и экранирование."""
    start = text.find(opener)
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _parse_json(raw: str):
    """Достаёт JSON-объект из ответа модели.

    Модели часто оборачивают JSON в пояснения или обрамление ```json ... ```,
    поэтому пробуем несколько вариантов извлечения."""
    if not raw:
        return None
    text = raw.strip()

    # Снимаем обрамление ```json ... ```
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text).strip()

    candidates = [text]
    block = _balanced_block(text, "{", "}")
    if block:
        candidates.append(block)
    block = _balanced_block(text, "[", "]")
    if block:
        candidates.append(block)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


# ---------- Лексический отбор фрагментов ----------

_WORD_RE = re.compile(r"[a-zа-яё0-9]{3,}", re.IGNORECASE)

# Служебные слова, которые не несут смысловой нагрузки при сопоставлении
# требования и текста документа.
_STOPWORDS = {
    "должен", "должна", "должно", "должны", "также", "который", "которая",
    "которые", "которых", "этом", "этого", "этому", "эти", "при", "для",
    "или", "если", "что", "как", "все", "всех", "быть", "есть", "наличие",
    "содержать", "содержит", "указан", "указать", "требование", "требования",
    "документ", "документа", "документе", "раздел", "разделе", "часть",
    "страница", "страницу", "пункт", "пункта", "пункте", "сведения",
    "проверка", "проверке", "соответств", "соответствие", "необходимо",
    "согласно", "настоящ", "настоящего", "методическ", "рекомендаци",
}


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS}


def _lexical_hits(query: str, chunks: list[dict], limit: int) -> list[dict]:
    """Отбирает фрагменты документа по пересечению значимых слов.

    Это запасной путь, который работает всегда — даже если эмбеддинги
    недоступны. Семантика здесь слабее, но для проверки «есть ли в документе
    раздел X» лексического совпадения достаточно."""
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    scored = []
    for chunk in chunks:
        body = rag.strip_heading_prefix(chunk["text"])
        chunk_tokens = _tokens(body)
        if not chunk_tokens:
            continue
        overlap = len(query_tokens & chunk_tokens)
        if overlap:
            # Нормируем по длине запроса: чем больше требование, тем
            # больше у него «шансов» на пересечение с любым текстом.
            score = overlap / (len(query_tokens) ** 0.5)
            scored.append((score, chunk))

    scored.sort(key=lambda pair: -pair[0])
    return [chunk for _, chunk in scored[:limit]]


def _merge_chunks(*groups: list[dict]) -> list[dict]:
    """Объединяет списки фрагментов, убирая дубли по тексту."""
    seen = set()
    merged = []
    for group in groups:
        for chunk in group:
            key = chunk.get("text") or chunk.get("id")
            if key in seen:
                continue
            seen.add(key)
            merged.append(chunk)
    return merged


# ---------- Агент ----------

class ComplianceAgent:
    """Агент проверки документа на соответствие требованиям.

    Работает за один проход по трём этапам (см. модульный docstring).
    Метод run() — генератор: отдаёт промежуточные события прогресса,
    а в конце — итоговый отчёт."""

    def __init__(self, provider, model: str, provider_kwargs: dict = None,
                 embedding_provider: str = None, embedding_model: str = None,
                 embedding_kwargs: dict = None, stop_event=None):
        self.provider = provider
        self.model = model
        self.provider_kwargs = provider_kwargs or {}
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.embedding_kwargs = embedding_kwargs or {}
        self.stop_event = stop_event

    # ---------- Служебное ----------

    def _check_stop(self) -> None:
        """Прерывает агента, если пользователь нажал «Остановить»."""
        if self.stop_event is not None and self.stop_event.is_set():
            raise ProviderStopped("Проверка остановлена пользователем.")

    @staticmethod
    def _progress(stage: str, message: str) -> dict:
        return {"type": "stage", "stage": stage, "message": message}

    def _json_call(self, user_prompt: str, max_attempts: int = 3) -> dict:
        """Один вызов модели с разбором JSON-ответа.

        Ошибки провайдера здесь НЕ перехватываются и НЕ переформулируются:
        «нет API-ключа», «сеть недоступна», «превышена квота» — это и есть
        причина сбоя, и прятать её за «модель не вернула корректный JSON»
        нельзя: тогда пользователь не поймёт, что именно чинить.

        Повторяем запрос только тогда, когда модель ответила, но ответ не
        разбирается как JSON — это частый случай для локальных моделей."""
        prompt = user_prompt
        last_error = None

        for attempt in range(max_attempts):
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
                # Настоящая причина сбоя — пробрасываем её как есть.
                raise

            parsed = _parse_json(raw)
            if parsed is not None:
                return parsed

            last_error = ValueError(f"ответ не разобран как JSON: {str(raw)[:200]}")
            prompt = (
                user_prompt
                + "\n\nВАЖНО: предыдущий ответ не был корректным JSON. "
                "Ответь ТОЛЬКО объектом JSON — без пояснений, без текста до и после, "
                "без обрамления в тройные кавычки."
            )

        raise ProviderError(f"Модель не вернула корректный JSON: {last_error}")

    # ---------- Этап 1: извлечение требований ----------

    def _extract_requirements(self, criteria: list[dict]) -> list[dict]:
        """Превращает документы-критерии в список проверяемых требований."""
        budget = config.CHECK_CRITERIA_TEXT_BUDGET
        per_doc = max(2000, budget // max(1, len(criteria)))

        blocks = []
        for index, doc in enumerate(criteria, start=1):
            marked = rag.format_with_page_markers(doc["text"])
            blocks.append(
                f"=== КРИТЕРИЙ {index}: {doc['filename']} ===\n"
                f"{_clip_text(marked, per_doc)}"
            )

        instruction = (
            "Ты — эксперт по проверке документов на соответствие требованиям.\n\n"
            "Перед тобой НОРМАТИВНЫЕ ДОКУМЕНТЫ — критерии, по которым будут "
            "оценивать другой документ.\n\n"
            + "\n\n".join(blocks)
            + "\n\nЗАДАЧА: выдели из этих документов ПРОВЕРЯЕМЫЕ требования.\n\n"
            "Правила:\n"
            "1. Извлекай только требования, которые можно объективно проверить "
            "в другом документе.\n"
            "2. Каждое требование — отдельный самодостаточный пункт. Если в "
            "источнике один пункт требует нескольких вещей (например, наличие "
            "раздела И подписей), перечисли это одним требованием с конкретным "
            "перечислением — так проверка будет честнее.\n"
            "3. НЕ ВЫДУМЫВАЙ требований, которых нет в тексте. Если требований "
            "нет — верни пустой массив.\n"
            "4. Сохраняй формулировки близко к оригиналу, особенно если там есть "
            "«должен», «обязательно», «не допускается».\n"
            "5. Поле category:\n"
            "   - structure — про наличие раздела/части/главы;\n"
            "   - content — про содержание (что должно быть раскрыто);\n"
            "   - data — про конкретные сведения, реквизиты, подписи, даты, объёмы;\n"
            "   - format — про оформление и структуру оформления.\n"
            "6. Поле mandatory: true, если требование выглядит обязательным; "
            "false — если рекомендательное («желательно», «рекомендуется»).\n"
            "7. Поля source_file (имя файла-критерия), source_page (номер страницы, "
            "если он виден в разметке [стр. N], иначе null) и quote (короткая "
            "точная цитата из источника) — по ним требование можно проверить "
            "в исходном документе.\n"
            "8. Требования к оформлению, которые невозможно проверить по тексту "
            "(шрифт, поля, интервалы), тоже включай: агент отметит, что "
            "подтверждения в тексте нет.\n\n"
            "ФОРМАТ ОТВЕТА — строго JSON без пояснений:\n"
            '{"requirements":[{"id":"R1","title":"Краткое название требования",'
            '"requirement":"Полная формулировка: что именно должно быть в проверяемом '
            'документе","category":"structure|content|data|format","mandatory":true,'
            '"source_file":"методичка.pdf","source_page":3,'
            '"quote":"Цитата из источника"}]}'
        )

        data = self._json_call(instruction)
        raw_requirements = data.get("requirements")
        if not isinstance(raw_requirements, list):
            raw_requirements = []

        requirements = []
        for index, item in enumerate(raw_requirements, start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            text = str(item.get("requirement") or item.get("description") or "").strip()
            if not title and not text:
                continue
            category = str(item.get("category") or "content").strip().lower()
            if category not in CATEGORY_LABELS:
                category = "content"
            page = item.get("source_page")
            try:
                page = int(page) if page is not None else None
            except (TypeError, ValueError):
                page = None
            requirements.append({
                "id": str(item.get("id") or f"R{index}"),
                "title": title or text[:80],
                "requirement": text or title,
                "category": category,
                "mandatory": bool(item.get("mandatory", True)),
                "source_file": str(item.get("source_file") or "").strip() or None,
                "source_page": page,
                "quote": str(item.get("quote") or "").strip(),
            })

        if len(requirements) > config.CHECK_MAX_REQUIREMENTS:
            log.warning("Извлечено %d требований — оставляем первые %d.",
                        len(requirements), config.CHECK_MAX_REQUIREMENTS)
            requirements = requirements[:config.CHECK_MAX_REQUIREMENTS]

        log.info("Извлечено требований из критериев: %d", len(requirements))
        return requirements

    # ---------- Этап 2: оценка требований ----------

    def _evidence_for(self, requirement: dict, target_document_id: int,
                      target_chunks: list[dict]) -> list[dict]:
        """Подбирает фрагменты проверяемого документа, релевантные требованию."""
        query = f"{requirement.get('title', '')} {requirement.get('requirement', '')}".strip()

        semantic: list[dict] = []
        if self.embedding_provider and self.embedding_model:
            try:
                hits = rag.search_in_document(
                    query, target_document_id,
                    top_k=config.CHECK_EVIDENCE_TOP_K,
                    embedding_provider=self.embedding_provider,
                    embedding_model=self.embedding_model,
                    **self.embedding_kwargs,
                )
                semantic = [h for h in hits if h.get("text")]
            except ProviderError as exc:
                # Недоступные эмбеддинги не должны ронять проверку —
                # дальше работает лексический отбор.
                log.warning("Семантический поиск по документу не удался: %s", exc)
            except Exception as exc:  # noqa: BLE001 — эмбеддинги не критичны
                log.warning("Непредвиденная ошибка семантического поиска: %s", exc)

        lexical = _lexical_hits(query, target_chunks, config.CHECK_EVIDENCE_TOP_K)
        merged = _merge_chunks(semantic, lexical)
        return merged[:config.CHECK_EVIDENCE_TOP_K * 2]

    @staticmethod
    def _format_evidence(chunks: list[dict]) -> str:
        """Оформляет найденные фрагменты для передачи модели."""
        if not chunks:
            return "(релевантных фрагментов в документе не найдено)"

        blocks = []
        used = 0
        for index, chunk in enumerate(chunks, start=1):
            text = rag.strip_heading_prefix(chunk.get("text") or "")
            page = chunk.get("page")
            label = f"[{index}]" + (f" (стр. {page})" if page else "")
            block = f"{label}\n{text}"
            if used + len(block) > config.CHECK_EVIDENCE_CHARS and blocks:
                blocks.append(f"[{index}] … (фрагмент обрезан по лимиту контекста)")
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    def _evaluate_batch(self, requirements: list[dict], target_document_id: int,
                        target_chunks: list[dict], outline_text: str,
                        instruction: str) -> list[dict]:
        """Оценивает пачку требований одним вызовом модели."""
        blocks = []
        for req in requirements:
            evidence = self._evidence_for(req, target_document_id, target_chunks)
            source = req.get("source_file") or "?"
            if req.get("source_page"):
                source += f", стр. {req['source_page']}"
            quote = req.get("quote") or "—"
            blocks.append(
                f"=== ТРЕБОВАНИЕ {req['id']} ===\n"
                f"Название: {req['title']}\n"
                f"Требование: {req['requirement']}\n"
                f"Категория: {CATEGORY_LABELS.get(req['category'], req['category'])}"
                f"({'обязательное' if req.get('mandatory') else 'рекомендательное'})\n"
                f"Источник: {source}\n"
                f"Цитата из источника: \"{quote}\"\n\n"
                f"Релевантные фрагменты ПРОВЕРЯЕМОГО ДОКУМЕНТА:\n"
                f"{self._format_evidence(evidence)}"
            )

        extra = f"\n\n=== УТОЧНЕНИЕ ПОЛЬЗОВАТЕЛЯ ===\n{instruction}" if instruction else ""

        prompt = (
            "Ты — эксперт по проверке документов. Оцени, соответствует ли "
            "ПРОВЕРЯЕМЫЙ документ перечисленным требованиям.\n\n"
            "=== СТРУКТУРА ПРОВЕРЯЕМОГО ДОКУМЕНТА ===\n"
            "Разделы, найденные в документе (если список пуст — явных заголовков "
            "в документе не найдено):\n"
            f"{outline_text}\n\n"
            + "\n\n".join(blocks)
            + extra
            + "\n\nОЦЕНИ КАЖДОЕ ТРЕБОВАНИЕ:\n"
            '- "complies" — требование выполнено полностью, есть прямое '
            "подтверждение в тексте документа;\n"
            '- "partial" — выполнено частично: раздел или сведения есть, но не '
            "полно, или подтверждение частичное;\n"
            '- "fails" — требование не выполнено, либо подтверждения в тексте '
            "документа нет.\n\n"
            "КРИТИЧЕСКИ ВАЖНО: оценивай ТОЛЬКО по приведённым данным. Если "
            "подтверждения нет — это \"fails\", а не догадка по общим знаниям. "
            "Отсутствие подтверждения само по себе — предмет проверки, и его "
            "нужно назвать в комментарии.\n\n"
            "Для каждого требования верни:\n"
            '- "id" — идентификатор требования (например R1);\n'
            '- "status" — один из статусов: complies / partial / fails;\n'
            '- "comment" — что именно не так и КАКИЕ ДЕЙСТВИЯ нужно предпринять, '
            "чтобы привести документ в соответствие (конкретно: что дописать или "
            "исправить);\n"
            '- "evidence" — краткая цитата или описание того, что нашли в '
            "документе (пустая строка, если ничего не нашли);\n"
            '- "section" — раздел проверяемого документа, где найдено '
            "подтверждение (пустая строка, если не найдено).\n\n"
            "ФОРМАТ ОТВЕТА — строго JSON без пояснений:\n"
            '{"verdicts":[{"id":"R1","status":"complies|partial|fails",'
            '"comment":"...","evidence":"...","section":"..."}]}'
        )

        data = self._json_call(prompt)
        raw_verdicts = data.get("verdicts")
        if not isinstance(raw_verdicts, list):
            raw_verdicts = []

        by_id = {}
        for item in raw_verdicts:
            if isinstance(item, dict) and item.get("id"):
                by_id[str(item["id"]).strip()] = item

        results = []
        for req in requirements:
            verdict = by_id.get(req["id"], {})
            status = str(verdict.get("status") or "").strip().lower()
            if status not in STATUS_LABELS:
                # Модель ответила ерундой — не выдумываем вердикт, но и не
                # теряем требование: фиксируем отсутствие подтверждения.
                status = STATUS_FAILS
                comment = (verdict.get("comment")
                           or "Модель не смогла однозначно оценить требование; "
                              "подтверждение в документе не найдено.")
            else:
                comment = str(verdict.get("comment") or "").strip()
            results.append({
                **req,
                "status": status,
                "status_label": STATUS_LABELS[status],
                "comment": comment or "—",
                "evidence": str(verdict.get("evidence") or "").strip(),
                "section": str(verdict.get("section") or "").strip(),
            })
        return results

    # ---------- Этап 3: заключение ----------

    def _summarize(self, results: list[dict], target: dict,
                   criteria: list[dict], instruction: str) -> dict:
        """Собирает заключение по результатам проверки."""
        lines = []
        for item in results:
            lines.append(
                f"{item['id']} — {item['title']}\n"
                f"   Результат: {item['status_label']}\n"
                f"   Комментарий: {item['comment']}"
            )
        body = "\n".join(lines)

        criteria_names = ", ".join(f"«{c['filename']}»" for c in criteria)
        extra = f"\n\nУточнение пользователя: {instruction}" if instruction else ""

        prompt = (
            "Ты — эксперт по проверке документов. Составь заключение по "
            "результатам проверки.\n\n"
            f"Проверяемый документ: «{target['filename']}»\n"
            f"Критерии: {criteria_names}\n\n"
            "РЕЗУЛЬТАТЫ ПРОВЕРКИ:\n"
            f"{body}{extra}\n\n"
            "Составь заключение:\n"
            '- "conclusion" — 2-4 предложения: общая оценка соответствия, что '
            "в порядке, что критично;\n"
            '- "priority_actions" — 3-5 самых важных действий по устранению '
            "замечаний, конкретных и в порядке приоритета;\n"
            '- "score" — оценка соответствия от 0 до 100 (100 — полное '
            "соответствие, 0 — требования не выполнены).\n\n"
            "ФОРМАТ ОТВЕТА — строго JSON без пояснений:\n"
            '{"conclusion":"...","priority_actions":["...","..."],"score":75}'
        )

        try:
            data = self._json_call(prompt)
        except ProviderError as exc:
            # Заключение — украшение, а не суть проверки: если модель не
            # справилась, собираем сводку сами по вердиктам.
            log.warning("Не удалось получить заключение от модели: %s", exc)
            data = {}

        conclusion = str(data.get("conclusion") or "").strip()
        actions = data.get("priority_actions")
        if not isinstance(actions, list):
            actions = []
        actions = [str(a).strip() for a in actions if str(a).strip()]

        score = data.get("score")
        try:
            score = max(0, min(100, int(score)))
        except (TypeError, ValueError):
            score = None

        if not conclusion:
            counts = self._counts(results)
            conclusion = (
                f"Проверено требований: {counts['total']}. "
                f"Соответствует: {counts[STATUS_COMPLIES]}, "
                f"частично соответствует: {counts[STATUS_PARTIAL]}, "
                f"не соответствует: {counts[STATUS_FAILS]}."
            )
        if not actions:
            actions = [
                f"{item['id']}: {item['comment']}"
                for item in results if item["status"] != STATUS_COMPLIES
            ][:5]

        return {"conclusion": conclusion, "priority_actions": actions, "score": score}

    @staticmethod
    def _counts(results: list[dict]) -> dict:
        counts = {STATUS_COMPLIES: 0, STATUS_PARTIAL: 0, STATUS_FAILS: 0}
        for item in results:
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        counts["total"] = len(results)
        return counts

    # ---------- Основной проход ----------

    def run(self, target_document_id: int, criteria_document_ids: list[int],
            instruction: str = ""):
        """Генератор: отдаёт события прогресса, в конце — итоговый отчёт.

        События прогресса: {"type": "stage", ...} и {"type": "verdict", ...}.
        Финальное событие — {"type": "result", "report": {...}}."""
        started = time.monotonic()

        # --- Подготовка документов ---
        yield self._progress("documents", "Читаю проверяемый документ и критерии…")
        self._check_stop()

        target_doc = database.get_document(target_document_id)
        if target_doc is None:
            raise ProviderError("Проверяемый документ не найден в базе знаний.")

        target_text = rag.get_document_text(target_document_id)
        if not target_text.strip():
            raise ProviderError(
                f"У документа «{target_doc['filename']}» нет доступного текста. "
                "Загрузите его заново, чтобы агент мог его разобрать."
            )

        criteria = []
        for doc_id in criteria_document_ids:
            doc = database.get_document(doc_id)
            if doc is None:
                log.warning("Документ-критерий #%s не найден — пропускаем.", doc_id)
                continue
            text = rag.get_document_text(doc_id)
            if not text.strip():
                log.warning("У документа-критерия «%s» нет текста — пропускаем.",
                            doc["filename"])
                continue
            criteria.append({"id": doc_id, "filename": doc["filename"], "text": text})

        if not criteria:
            raise ProviderError(
                "Не выбрано ни одного документа-критерия с доступным текстом. "
                "Загрузите методичку, ГОСТ, ТЗ или регламент в базу знаний."
            )

        # --- Этап 1: требования ---
        yield self._progress(
            "requirements",
            f"Извлекаю требования из {len(criteria)} документов-критериев…",
        )
        requirements = self._extract_requirements(criteria)
        if not requirements:
            raise ProviderError(
                "В выбранных критериях не удалось найти ни одного проверяемого "
                "требования. Убедитесь, что в документе есть требования к "
                "проверяемому документу."
            )
        yield {"type": "requirements", "count": len(requirements),
               "requirements": [{"id": r["id"], "title": r["title"],
                                 "category": r["category"]} for r in requirements]}

        # --- Этап 2: оценка ---
        target_chunks = rag.get_document_chunks(target_document_id)
        outline = rag.get_document_outline(target_document_id)
        outline_text = self._outline_text(outline)

        results: list[dict] = []
        batch_size = max(1, config.CHECK_REQUIREMENTS_BATCH)
        for start in range(0, len(requirements), batch_size):
            self._check_stop()
            batch = requirements[start:start + batch_size]
            done = len(results)
            total = len(requirements)
            yield self._progress(
                "evaluation",
                f"Проверяю требования ({done + 1}–{done + len(batch)} из {total})…",
            )
            batch_results = self._evaluate_batch(
                batch, target_document_id, target_chunks, outline_text, instruction
            )
            results.extend(batch_results)
            for item in batch_results:
                yield {"type": "verdict", "requirement": item}

        # --- Этап 3: заключение ---
        yield self._progress("summary", "Формирую заключение…")
        self._check_stop()
        summary = self._summarize(results, target_doc, criteria, instruction)

        counts = self._counts(results)
        report = {
            "type": "compliance_report",
            "target_document": {"id": target_document_id, "filename": target_doc["filename"]},
            "criteria_documents": [{"id": c["id"], "filename": c["filename"]} for c in criteria],
            "instruction": instruction,
            "summary": counts,
            "requirements": results,
            "conclusion": summary["conclusion"],
            "priority_actions": summary["priority_actions"],
            "score": summary["score"],
            "elapsed_sec": round(time.monotonic() - started, 2),
            "provider": getattr(self.provider, "name", "?"),
            "model": self.model,
        }
        yield {"type": "result", "report": report}

    @staticmethod
    def _outline_text(outline: list[dict]) -> str:
        """Оформляет структуру документа для передачи модели."""
        if not outline:
            return "(разделы не обнаружены)"
        lines = []
        for section in outline[:config.CHECK_MAX_OUTLINE_SECTIONS]:
            indent = "  " * max(0, section["level"] - 1)
            lines.append(f"{indent}- {section['path']}")
        if len(outline) > config.CHECK_MAX_OUTLINE_SECTIONS:
            lines.append(f"- … и ещё {len(outline) - config.CHECK_MAX_OUTLINE_SECTIONS} разделов")
        return "\n".join(lines)


def render_markdown(report: dict) -> str:
    """Готовит текст отчёта для сохранения в истории диалога.

    Это «плоская» версия той же таблицы, что показывает интерфейс: она
    нужна, когда сообщение открывают без структурированных данных."""
    summary = report.get("summary") or {}
    criteria_names = ", ".join(f"«{c['filename']}»" for c in report.get("criteria_documents", []))

    lines = [
        "### Отчёт о проверке документа",
        "",
        f"**Проверяемый документ:** {report['target_document']['filename']}",
        f"**Критерии:** {criteria_names}",
        "",
        f"**Итог:** соответствует — {summary.get(STATUS_COMPLIES, 0)}, "
        f"частично — {summary.get(STATUS_PARTIAL, 0)}, "
        f"не соответствует — {summary.get(STATUS_FAILS, 0)} "
        f"(всего требований: {summary.get('total', 0)})",
    ]
    if report.get("score") is not None:
        lines.append(f"**Оценка соответствия:** {report['score']} из 100")
    lines.append("")

    lines.append("| № | Требование | Результат | Комментарий и необходимые действия |")
    lines.append("|---|---|---|---|")
    for index, item in enumerate(report.get("requirements", []), start=1):
        requirement_text = item.get("requirement") or item.get("title", "")
        comment = item.get("comment", "")
        if item.get("evidence"):
            comment = f"{comment} (найдено: {item['evidence']})" if comment else f"Найдено: {item['evidence']}"
        lines.append(
            f"| {index} | {requirement_text} | {item.get('status_label', '')} | {comment} |"
        )

    lines.append("")
    if report.get("conclusion"):
        lines.append(f"**Заключение:** {report['conclusion']}")
        lines.append("")
    if report.get("priority_actions"):
        lines.append("**Что нужно сделать в первую очередь:**")
        for action in report["priority_actions"]:
            lines.append(f"- {action}")

    return "\n".join(lines)
