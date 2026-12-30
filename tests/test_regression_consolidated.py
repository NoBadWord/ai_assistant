# -*- coding: utf-8 -*-
"""Сводная регрессия: DOCX, модель базы знаний, разделение истории, агентная
проверка, пользовательские инструкции. Запуск: py tests\test_regression_consolidated.py"""
import io
import json
import os
import re
import sys
import uuid

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

os.chdir(PROJECT)

import config
import database
import rag
import app as app_module

# Образцы документов лежат вне репозитория, поэтому блок ниже пропускается,
# если файла нет.
DOCX = os.path.join(PROJECT, "test_files", "Отчет_по_практике_AI_ассистент_1.docx")

passed = 0
failed = 0
skipped = 0
created_conversations = []


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  OK   {name}")
    else:
        failed += 1
        print(f"  FAIL {name} :: {detail}")


def skip(name, detail=""):
    global skipped
    skipped += 1
    print(f"  SKIP {name}" + (f" :: {detail}" if detail else ""))


def section(title):
    print(f"\n--- {title} ---")


# ======================= 1. Поддержка DOCX =======================
section("DOCX: извлечение текста и нумерация страниц")

if not os.path.exists(DOCX):
    skip("DOCX: проверки пропущены", f"нет файла {os.path.basename(DOCX)}")
else:
    with open(DOCX, "rb") as fh:
        raw = fh.read()

    text = rag.extract_text(DOCX, raw)
    pages = sorted({int(m) for m in re.findall(r"\x00PAGE:(\d+)\x00", text)})
    check("DOCX: извлечён непустой текст", len(text) > 5000, f"len={len(text)}")
    check("DOCX: номера страниц восстановлены", len(pages) >= 20, f"страниц={len(pages)}")
    check("DOCX: пагинация непрерывна с 1", pages[:1] == [1] if pages else False, f"{pages[:5]}")

    chunks = rag.chunk_text(text)
    with_page = [c for c in chunks if c.get("page") is not None]
    check("DOCX: у чанков есть номера страниц", len(with_page) == len(chunks),
          f"с номером {len(with_page)} из {len(chunks)}")
    check("DOCX: в тексте для модели есть [стр. N]", "[стр. " in rag.format_with_page_markers(text))

    check("DOCX: заголовки Word стали markdown",
          bool(re.search(r"^#{1,3} ", text, re.M)), "нет заголовков #")
    check("DOCX: таблицы перенесены в строки с разделителем", " | " in text)

# ======================= 2. Модель базы знаний =======================
section("База знаний: флаг enabled и фильтрация поиска")

docs = database.list_documents()
check("БД: у документов есть поле enabled", all("enabled" in d for d in docs), f"{len(docs)} док.")
check("БД: документы в базе есть", len(docs) >= 2, f"{len(docs)}")

original = {d["id"]: bool(d["enabled"]) for d in docs}
original_ids = database.list_enabled_document_ids()
check("БД: список включённых документов совпадает с флагами",
      sorted(original_ids) == sorted(i for i, v in original.items() if v),
      f"{original_ids} vs {original}")

database.set_all_documents_enabled(False)
check("БД: «Отключить все» снимает все флаги", database.list_enabled_document_ids() == [])
database.set_all_documents_enabled(True)
check("БД: «Включить все» поднимает все флаги",
      sorted(database.list_enabled_document_ids()) == sorted(original.keys()))

if docs:
    one_id = docs[0]["id"]
    database.set_document_enabled(one_id, False)
    check("БД: галочка снимается у одного документа",
          one_id not in database.list_enabled_document_ids())
    database.set_document_enabled(one_id, original[one_id])
else:
    skip("БД: галочка снимается у одного документа", "в базе нет документов")

# Возвращаем ВСЕ флаги, а не только один: «Включить все» выше поднял их
# у всех документов, и оставлять базу знаний в чужом состоянии нельзя.
for document_id, was_enabled in original.items():
    database.set_document_enabled(document_id, was_enabled)
check("БД: исходное состояние восстановлено",
      sorted(database.list_enabled_document_ids()) == sorted(original_ids))
check("БД: все флаги включения вернулись в исходное состояние",
      {d["id"]: d["enabled"] for d in database.list_documents()} == original,
      f"{original} → "
      f"{ {d['id']: d['enabled'] for d in database.list_documents()} }")

# Поиск возвращает только чанки включённых документов. Размерность вектора
# должна совпадать с индексом (768 у nomic-embed-text, 3072 у
# gemini-embedding-001) — иначе сработает защита от смешивания моделей.
INDEX_DIM = rag._collection_embedding_dim(rag._get_collection()) or 768
rag.embed_texts = lambda texts, provider, model, **kw: [[0.01] * INDEX_DIM for _ in texts]

# Ищем по включённым документам: если пользователь всё выключил, поиск
# закономерно пуст. Поэтому на время проверки включаем документы, а потом
# возвращаем исходные флаги.
database.set_all_documents_enabled(True)
try:
    hits = rag.search("отчёт по практике", embedding_provider="ollama",
                      embedding_model="nomic-embed-text", top_k=5)
    enabled_set = set(database.list_enabled_document_ids())
    enabled_names = {d["filename"] for d in database.list_documents() if d["enabled"]}
    hit_names = {h.get("filename") for h in hits}
    check("БД: поиск возвращает только включённые документы",
          bool(hit_names) and hit_names.issubset(enabled_names),
          f"{hit_names} ⊄ {enabled_names}")
    check("БД: поиск не пустой при включённых документах", len(hits) > 0, f"hits={len(hits)}")
finally:
    for document_id, was_enabled in original.items():
        database.set_document_enabled(document_id, was_enabled)

# ======================= 3. Разделение истории =======================
section("История: типы диалогов чат и проверка")

all_convs = database.list_conversations()
check("История: у диалогов есть тип", all("type" in c for c in all_convs), f"{len(all_convs)} диалогов")
chats = database.list_conversations("chat")
checks_ = database.list_conversations("check")
check("История: фильтр «chat» возвращает только чаты", all(c["type"] == "chat" for c in chats))
check("История: фильтр «check» возвращает только проверки",
      all(c["type"] == "check" for c in checks_))
check("История: чаты и проверки не пересекаются",
      not ({c["id"] for c in chats} & {c["id"] for c in checks_}))

tmp_id = database.create_conversation("Тестовый диалог проверки", conv_type="check")
try:
    ids_check = {c["id"] for c in database.list_conversations("check")}
    ids_chat = {c["id"] for c in database.list_conversations("chat")}
    check("История: новый диалог типа check попадает в проверки", tmp_id in ids_check)
    check("История: новый диалог типа check не попадает в чаты", tmp_id not in ids_chat)
finally:
    database.delete_conversation(tmp_id)
check("История: тестовый диалог удалён",
      tmp_id not in {c["id"] for c in database.list_conversations()})

# ======================= 4. Агентная проверка документов =======================
section("Агентная проверка: контракт эндпоинта")

client = app_module.app.test_client()

resp = client.get("/api/documents")
check("API: /api/documents отдаёт 200", resp.status_code == 200, str(resp.status_code))
payload = resp.get_json()
check("API: у документов в ответе есть enabled", all("enabled" in d for d in payload.get("documents", [])))

resp = client.get("/api/conversations")
check("API: /api/conversations отдаёт 200", resp.status_code == 200)
check("API: в списке диалогов есть тип", all("type" in c for c in resp.get_json().get("conversations", [])))

resp = client.post("/api/check/stream", json={"provider": "cloud", "model": "m"})
check("API: проверка без документов отвергается", resp.status_code == 400, str(resp.status_code))

doc_ids = [d["id"] for d in docs]
if len(doc_ids) >= 2:
    resp = client.post("/api/check/stream", json={
        "provider": "cloud", "model": "m", "target_document_id": doc_ids[0],
        "criteria_document_ids": [doc_ids[0]],
    })
    check("API: документ не может быть и целью, и критерием", resp.status_code == 400, str(resp.status_code))
    check("API: понятное сообщение о критериях",
          "критери" in resp.get_json().get("error", "").lower(), resp.get_json().get("error"))

    resp = client.post("/api/check/stream", json={
        "provider": "cloud", "model": "m", "target_document_id": doc_ids[0],
        "criteria_document_ids": [doc_ids[1]],
    })
    check("API: проверка с критерием проходит валидацию", resp.status_code != 400, str(resp.status_code))
    # проверка создаёт отдельный диалог — запоминаем, чтобы удалить его в конце
    for line in resp.get_data(as_text=True).splitlines():
        if line.startswith("data: "):
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if event.get("type") == "start" and event.get("conversation_id"):
                created_conversations.append(event["conversation_id"])
else:
    skip("API: документ не может быть и целью, и критерием", "в базе нет документов")
    skip("API: проверка с критерием проходит валидацию", "в базе нет документов")

resp = client.post("/api/check/stream", json={"provider": "нет-такого", "model": "m"})
check("API: неизвестный провайдер отвергается", resp.status_code == 400, str(resp.status_code))

# ======================= 5. Пользовательские инструкции =======================
section("Пользовательские инструкции: системный промпт")

base = app_module._compose_system_prompt("")
check("Инструкции: без инструкций возвращается базовый промпт", base == config.SYSTEM_PROMPT_BASE)
prompt = app_module._compose_system_prompt("Пиши кратко и по-русски")
check("Инструкции: пользовательский текст попадает в промпт", "Пиши кратко" in prompt)
check("Инструкции: базовые правила сохраняются", config.SYSTEM_PROMPT_BASE in prompt)

captured = {}


class FakeProvider:
    def stream_message(self, messages, model, stop_event, system=None, **kwargs):
        captured["system"] = system
        captured["messages"] = messages
        yield "тестовый ответ"


original_provider = app_module.PROVIDERS["cloud"]
app_module.PROVIDERS["cloud"] = FakeProvider()
try:
    resp = client.post("/api/chat/stream", json={
        "provider": "cloud", "model": "m", "message": "Привет",
        "instructions": "Отвечай только по базе знаний",
    })
    body = resp.get_data(as_text=True)
    check("Инструкции: чат принимает поток", resp.status_code == 200, str(resp.status_code))
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if event.get("type") == "start" and event.get("conversation_id"):
                captured["conversation_id"] = event["conversation_id"]
                created_conversations.append(event["conversation_id"])
    check("Инструкции: системный промпт передан провайдеру",
          "Отвечай только по базе знаний" in (captured.get("system") or ""),
          repr(captured.get("system"))[:120])
    check("Инструкции: инструкции не попали в сообщения диалога",
          all("Отвечай только по базе знаний" not in m["content"]
              for m in (captured.get("messages") or [])))
finally:
    app_module.PROVIDERS["cloud"] = original_provider

# проверяем, что в БД инструкция не сохранилась
msgs = database.get_messages(captured.get("conversation_id") or 0) if captured.get("conversation_id") else []
check("Инструкции: в истории диалога нет текста инструкций",
      all("Отвечай только по базе знаний" not in m["content"] for m in msgs))

# убираем за собой диалоги, созданные тестом
for conversation_id in created_conversations:
    database.delete_conversation(conversation_id)

print(f"\nИТОГО: OK={passed} FAIL={failed} SKIP={skipped}")
sys.exit(0 if failed == 0 else 1)
