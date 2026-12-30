# -*- coding: utf-8 -*-
"""Тесты модуля отчёта по документу (report.py) и его интеграции.

Проверяются:
  * группировка фрагментов по разделам (карта строится без модели);
  * машинная проверка цитат по тексту документа;
  * полный проход агента на подставном провайдере: структура отчёта,
    порядок событий, проверка цитат;
  * эндпоинт /api/report/stream (через тестовый клиент Flask);
  * наличие разметки, стилей и обработчиков в интерфейсе.

Провайдер подставной: реальные модели не вызываются.
"""
import json
import os
import sys
import types


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

import config
import database
import report as report_module

results = []


def check(name, fn):
    try:
        fn()
        results.append((name, "OK", ""))
        print(f"[OK]   {name}")
    except Exception as exc:
        results.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
        print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()


# ---------- Подставной провайдер ----------

class FakeProvider:
    """Возвращает заранее заданные ответы: JSON для разделов и пунктов,
    обычный текст для резюме."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model, system=None, stop_event=None,
                 json_mode=False, **kwargs):
        prompt = messages[0]["content"]
        self.calls.append(prompt)
        if '"highlights"' in prompt:
            return json.dumps({
                "highlights": [
                    {"text": "Требования к интерфейсу описаны в разделе.",
                     "quote": "Интерфейс должен отображать историю переписки",
                     "page": 3},
                    {"text": "Пересказ без цитаты.",
                     "quote": "Такого текста в документе нет",
                     "page": 3},
                ]
            }, ensure_ascii=False)
        if '"items"' in prompt:
            return json.dumps({
                "items": [
                    {"text": "Документ должен содержать историю переписки.",
                     "quote": "Интерфейс должен отображать историю переписки",
                     "page": 3},
                ]
            }, ensure_ascii=False)
        return "Это краткое резюме документа."


# ---------- Данные для проверок ----------

def make_chunks():
    return [
        {"text": "[Введение]\nВведение к документу.", "page": 1, "chunk_index": 0},
        {"text": "[Требования > К интерфейсу]\nИнтерфейс должен отображать историю переписки.",
         "page": 3, "chunk_index": 1},
        {"text": "[Требования > К интерфейсу]\nПродолжение раздела про интерфейс.",
         "page": 3, "chunk_index": 2},
        {"text": "[Требования > К оформлению]\nТекст без заголовков.",
         "page": 5, "chunk_index": 3},
    ]


# ---------- Проверки ----------

def t_normalize():
    assert report_module._normalize("Ёлка, «должен».") == "елка должен"
    assert report_module._normalize("Раздел 2.1") == "раздел 2 1"


def t_verify_quote():
    doc = report_module._normalize(
        "Интерфейс должен отображать историю переписки. Далее идёт текст документа.")
    pages = {3: report_module._normalize("Интерфейс должен отображать историю переписки")}
    ok = report_module._verify_quote("Интерфейс должен отображать историю переписки", doc, pages)
    assert ok["verified"] is True, ok
    assert ok["where"] == "страница", ok

    ok2 = report_module._verify_quote("историю переписки. Далее идёт текст документа", doc, pages)
    assert ok2["verified"] is True and ok2["where"] == "документ", ok2

    bad = report_module._verify_quote("Такого текста в документе нет", doc, pages)
    assert bad["verified"] is False and bad["checked"] is True, bad

    short = report_module._verify_quote("должен", doc, pages)
    assert short["checked"] is False, short


def t_verify_quote_with_ellipsis():
    """Цитата с многоточием проверяется по частям: каждая часть есть."""
    doc = report_module._normalize("Должен быть раздел. Не допускается сносок в тексте.")
    pages = {5: doc}
    result = report_module._verify_quote(
        "Должен быть раздел … не допускается сносок", doc, pages)
    assert result["verified"] is True, result
    assert result["where"] == "страница", result

    broken = report_module._verify_quote(
        "Должен быть раздел … а вот этого в тексте нет", doc, pages)
    assert broken["verified"] is False, broken


def t_group_sections():
    sections = report_module._group_sections(make_chunks())
    paths = [s["path"] for s in sections]
    assert paths == ["Введение", "Требования > К интерфейсу", "Требования > К оформлению"], paths
    # Два фрагмента одного раздела попадают в один раздел.
    assert len(sections[1]["chunks"]) == 2, sections[1]
    assert sections[1]["pages"] == [3], sections[1]
    assert sections[1]["level"] == 2, sections[1]

    # Фрагмент без заголовка — в отдельную секцию, а не потерян.
    no_heading = report_module._group_sections([{"text": "Просто текст.", "page": 7}])
    assert no_heading[0]["path"] == "Текст без заголовков", no_heading
    assert no_heading[0]["has_heading"] is False

    # Несколько фрагментов без заголовка — это ОДИН раздел, а не несколько
    # одинаковых (иначе титульный лист разбирается как шесть разделов).
    merged = report_module._group_sections([
        {"text": "Титульный лист.", "page": 1},
        {"text": "Аннотация.", "page": 2},
    ])
    assert len(merged) == 1, merged
    assert merged[0]["path"] == "Текст без заголовков", merged
    assert merged[0]["pages"] == [1, 2], merged


def t_agent_run():
    provider = FakeProvider()
    agent = report_module.DocumentReportAgent(provider=provider, model="fake-model")

    document = database.get_document(72)

    class _Doc:
        id = 72
        filename = "Тест.docx"

    original_get_document = database.get_document
    database.get_document = lambda _id: {"id": 72, "filename": "Тест.docx"}
    chunks = make_chunks()
    original_get_chunks = report_module.rag.get_document_chunks
    report_module.rag.get_document_chunks = lambda _id: chunks
    try:
        events = list(agent.run(72, "уточнение"))
    finally:
        report_module.rag.get_document_chunks = original_get_chunks
        database.get_document = original_get_document

    types_ = [e["type"] for e in events]
    assert "stage" in types_ and "outline" in types_, types_
    assert "section" in types_ and "items" in types_, types_
    assert types_[-1] == "result", types_

    final = events[-1]["report"]
    assert final["type"] == "document_report", final["type"]
    assert final["document"]["filename"] == "Тест.docx", final["document"]
    assert final["summary"]["sections"] == 3, final["summary"]
    assert final["summary"]["highlights"] == 6, final["summary"]  # по 2 тезиса на раздел
    assert final["summary"]["items"] == 1, final["summary"]
    assert final["summary"]["empty_sections"] == 0, final["summary"]

    # Цитата, найденная в тексте, — подтверждена; выдуманная — нет.
    section = final["sections"][1]
    assert section["highlights"][0]["verified"] is True, section["highlights"][0]
    assert section["highlights"][1]["verified"] is False, section["highlights"][1]
    assert section["highlights"][0]["quote_where"] == "страница", section["highlights"][0]
    assert final["items"][0]["verified"] is True, final["items"][0]

    assert final["abstract"], "резюме должно быть"
    assert final["elapsed_sec"] >= 0


def t_render_markdown():
    provider = FakeProvider()
    agent = report_module.DocumentReportAgent(provider=provider, model="fake")
    original = report_module.rag.get_document_chunks
    report_module.rag.get_document_chunks = lambda _id: make_chunks()
    try:
        events = list(agent.run(72, ""))
    finally:
        report_module.rag.get_document_chunks = original
    markdown = report_module.render_markdown(events[-1]["report"])
    assert "### Отчёт по документу" in markdown, markdown[:200]
    assert "Разделы" in markdown
    assert "Нормативные пункты" in markdown
    assert "Интерфейс должен отображать историю переписки" in markdown


def t_endpoint_exists():
    import app as flask_app
    rules = {rule.rule for rule in flask_app.app.url_map.iter_rules()}
    assert "/api/report/stream" in rules, sorted(rules)
    assert "/api/check/stream" in rules


def t_endpoint_stream():
    import app as flask_app
    original = flask_app.PROVIDERS["ollama"]
    flask_app.PROVIDERS["ollama"] = FakeProvider()
    client = flask_app.app.test_client()
    conversation_id = None
    try:
        response = client.post("/api/report/stream", json={
            "provider": "ollama",
            "model": "fake-model",
            "document_id": 72,
            "instruction": "",
            "request_id": "test-report-1",
        }, buffered=False)
        assert response.status_code == 200, response.status_code
        chunks = []
        for chunk in response.response:
            chunks.append(chunk.decode("utf-8", errors="replace"))
        response.close()
        text = "".join(chunks)
        assert '"type": "start"' in text, text[:400]
        assert '"type": "outline"' in text, text[:400]
        assert '"type": "done"' in text, text[-400:]
        # Эндпоинт создаёт диалог отчёта — запоминаем его, чтобы удалить
        # за собой: иначе тест оставляет мусор в истории пользователя.
        import json as _json
        for line in text.splitlines():
            if line.startswith("data: "):
                try:
                    event = _json.loads(line[6:])
                except ValueError:
                    continue
                if event.get("type") == "start" and event.get("conversation_id"):
                    conversation_id = event["conversation_id"]
    finally:
        flask_app.PROVIDERS["ollama"] = original
        if conversation_id:
            database.delete_conversation(conversation_id)


def t_database_type():
    assert "report" in database.CONVERSATION_TYPES, database.CONVERSATION_TYPES
    conversation_id = database.create_conversation(
        first_message="Отчёт по документу «Тест»", provider="ollama",
        model="fake", conv_type="report")
    conversation = database.get_conversation(conversation_id)
    assert conversation["type"] == "report", conversation
    listed = database.list_conversations(conv_type="report")
    assert any(c["id"] == conversation_id for c in listed), listed
    database.delete_conversation(conversation_id)


def t_ui_wiring():
    import os
    root = PROJECT

    with open(os.path.join(root, "templates", "index.html"), encoding="utf-8") as fh:
        html = fh.read()
    for marker in ['data-tab="report"', 'id="panelReport"', 'id="reportDocument"',
                   'id="runReport"', 'id="stopReport"', 'id="reportResult"',
                   'data-filter="report"']:
        assert marker in html, marker

    with open(os.path.join(root, "static", "script.js"), encoding="utf-8") as fh:
        js = fh.read()
    for marker in ["function renderDocumentReport", "renderReportDocuments",
                   "renderReportConversation", "/api/report/stream",
                   "updateRunReportState", "renderHighlightItem"]:
        assert marker in js, marker

    with open(os.path.join(root, "static", "style.css"), encoding="utf-8") as fh:
        css = fh.read()
    for marker in [".report__sections", ".report__section", ".report__quote",
                   ".report__items", ".report__chip", ".report__abstract"]:
        assert marker in css, marker


def t_config_limits():
    assert config.REPORT_MAX_SECTIONS > 0
    assert config.REPORT_MAX_ITEMS > 0
    assert config.REPORT_SECTION_CHARS > 500
    assert config.REPORT_MIN_QUOTE_CHARS >= 8


check("Нормализация текста", t_normalize)
check("Проверка цитат по документу", t_verify_quote)
check("Проверка цитаты с многоточием", t_verify_quote_with_ellipsis)
check("Группировка фрагментов по разделам", t_group_sections)
check("Полный проход агента отчёта", t_agent_run)
check("Текстовая версия отчёта (markdown)", t_render_markdown)
check("Эндпоинт /api/report/stream зарегистрирован", t_endpoint_exists)
check("Эндпоинт отдаёт поток событий", t_endpoint_stream)
check("Тип диалога 'report' в БД", t_database_type)
check("Разметка, стили и обработчики интерфейса", t_ui_wiring)
check("Лимиты отчёта в конфигурации", t_config_limits)

failed = [r for r in results if r[1] != "OK"]
print("-" * 60)
print(f"Всего: {len(results)}, OK: {len(results) - len(failed)}, FAIL: {len(failed)}")
for name, status, detail in failed:
    print(f"  FAIL: {name} -> {detail}")
sys.exit(1 if failed else 0)
