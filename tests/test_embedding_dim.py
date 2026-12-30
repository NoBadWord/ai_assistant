# -*- coding: utf-8 -*-
"""Проверки защиты от несовпадения размерности эмбеддингов и кнопки
переиндексации.

Ситуация, ради которой это сделано: документы проиндексированы моделью
эмбеддингов одной размерности (768 у nomic-embed-text), а в настройках
пользователь выбрал другую (3072 у gemini-embedding-001). Без проверки
Chroma бросает сырое исключение, и весь чат падает с 500.

Запуск: py tests\test_embedding_dim.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

import config
import database
import rag
import app as app_module
from providers.base import ProviderError

passed = 0
failed = 0
created_conversations = []


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  OK   {name}")
    else:
        failed += 1
        print(f"  FAIL {name} :: {detail}")


def section(title):
    print(f"\n--- {title} ---")


# ======================= 1. Размерность индекса =======================
section("Размерность индекса и защита от несовпадения")

collection = rag._get_collection()
dim = rag._collection_embedding_dim(collection)
check("размерность эмбеддингов записана в метаданные коллекции",
      dim is not None, f"{dim}")
print(f"       размерность индекса: {dim}")

# Размерность индекса бывает разной: 768 у nomic-embed-text, 3072 у
# gemini-embedding-001. Проверка должна работать с ЛЮБЫМ индексом, поэтому
# «чужая» размерность вычисляется, а не задаётся константой.
INDEX_DIM = dim or 768
FOREIGN_DIM = 3072 if INDEX_DIM != 3072 else 768

# Поиск идёт только по ВКЛЮЧЁННЫМ документам. Пользователь вправе держать
# базу знаний выключенной — тогда проверки бессмысленны. Документы
# включаются на время проверок и потом возвращаются как были.
enabled_before = {d["id"]: d["enabled"] for d in database.list_documents()}
if enabled_before and not any(enabled_before.values()):
    for document_id in enabled_before:
        database.set_document_enabled(document_id, True)
    print("       (документы временно включены для проверок)")

# Подменяем эмбеддинги на векторы ЧУЖОЙ размерности — и проверяем, что
# приложение ругается понятно.
original_embed_texts = rag.embed_texts
rag.embed_texts = lambda texts, provider, model, **kw: [[0.01] * FOREIGN_DIM for _ in texts]
try:
    rag.search("оформление отчёта", embedding_provider="cloud",
               embedding_model="gemini-embedding-001", top_k=4)
    check("поиск с чужой размерностью отвергнут", False, "исключения не было")
except ProviderError as exc:
    check("поиск с чужой размерностью отвергнут", True)
    check("ошибка понятная: упоминает размерности",
          str(INDEX_DIM) in str(exc) and str(FOREIGN_DIM) in str(exc), str(exc)[:160])
    check("ошибка предлагает переиндексацию",
          "Переиндексировать" in str(exc), str(exc)[:160])
except Exception as exc:
    check("поиск с чужой размерностью отвергнут", False,
          f"сырое исключение: {type(exc).__name__}: {exc}")

# ======================= 2. Чат не падает =======================
section("Чат при несовпадении размерности")

captured = {}


class FakeProvider:
    def stream_message(self, messages, model, stop_event, system=None, **kwargs):
        captured["messages"] = messages
        yield "ответ без базы знаний"


original_provider = app_module.PROVIDERS["cloud"]
app_module.PROVIDERS["cloud"] = FakeProvider()
client = app_module.app.test_client()
try:
    resp = client.post("/api/chat/stream", json={
        "provider": "cloud", "model": "m", "message": "оформление отчёта",
        "embedding_provider": "cloud", "embedding_model": "gemini-embedding-001",
    })
    body = resp.get_data(as_text=True)
    check("чат не падает (код ответа 200)", resp.status_code == 200, str(resp.status_code))

    warning = None
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if event.get("type") == "start":
                warning = event.get("search_warning")
                if event.get("conversation_id"):
                    created_conversations.append(event["conversation_id"])
    check("причина передана в событие start", bool(warning), str(warning))
    augmented = ""
    for message in captured.get("messages") or []:
        if message.get("role") == "user":
            augmented = message.get("content", "")
    check("модель предупреждена, что поиск не удался",
          "не удалось" in augmented.lower(), augmented[:160])
finally:
    app_module.PROVIDERS["cloud"] = original_provider

# ======================= 3. Кнопка переиндексации =======================
section("Переиндексация по текущим настройкам")

check("есть эндпоинт переиндексации",
      "/api/documents/reindex" in {str(r) for r in app_module.app.url_map.iter_rules()})

before = {d["id"]: (d["chunk_count"], d["embedding_model"], d["enabled"]) for d in database.list_documents()}

# Переиндексация пересобирает коллекцию заново — то есть МЕНЯЕТ рабочий
# индекс. Поэтому её запускаем только с той же моделью, которой индекс
# построен сейчас: результат идентичен, а состояние базы знаний не страдает.
# Если индекс построен облачной моделью, ключа у теста нет — переиндексацию
# не запускаем вовсе и ограничиваемся проверкой доступности эндпоинта.
index_model = (before.get(next(iter(before))) if before else (None, None, None))[1]
index_provider = "ollama"
for document in database.list_documents():
    if document.get("embedding_provider") == "cloud":
        index_provider = "cloud"
    if document.get("embedding_model"):
        index_model = document["embedding_model"]

if index_provider == "cloud":
    print("       (индекс построен облачной моделью — реальная переиндексация "
          "пропущена, чтобы не менять рабочий индекс)")
    # Возвращаем настоящие эмбеддинги: с подставными переиндексация прошла бы
    # успешно (без ключа и без обращения к API) и пересоздала бы коллекцию
    # из мусорных векторов. С настоящими — честный отказ по ключу.
    rag.embed_texts = original_embed_texts
    # Проверяем, что переиндексация без ключа отказывает ПОНЯТНО и не портит
    # индекс: эмбеддинги считаются до пересоздания коллекции.
    count_before = rag._get_collection().count()
    resp = client.post("/api/documents/reindex", json={
        "embedding_provider": "cloud", "embedding_model": index_model,
    })
    check("переиндексация без ключа отказала, а не упала с 500",
          resp.status_code == 400, str(resp.status_code))
    check("индекс при отказе не пострадал",
          rag._get_collection().count() == count_before,
          f"{count_before} → {rag._get_collection().count()}")
else:
    # Возвращаем настоящие эмбеддинги — иначе переиндексация будет отвергнута
    # (и это правильно: размерность не та).
    rag.embed_texts = original_embed_texts
    resp = client.post("/api/documents/reindex", json={
        "embedding_provider": index_provider, "embedding_model": index_model,
    })
    data = resp.get_json()
    check("переиндексация прошла", resp.status_code == 200 and data.get("ok"),
          str(data.get("error"))[:200])
    check("в ответе есть сводка по документам",
          isinstance(data.get("results"), list) and len(data["results"]) == len(before),
          str(data.get("results"))[:200])

    after = {d["id"]: (d["chunk_count"], d["embedding_model"], d["enabled"]) for d in database.list_documents()}
    check("число фрагментов и модель эмбеддингов обновились",
          after == before, f"{before} → {after}")
    check("состояние включения документов не изменилось",
          {i: v[2] for i, v in after.items()} == {i: v[2] for i, v in before.items()},
          f"{before} → {after}")
    check("число фрагментов в индексе совпадает с базой",
          rag._get_collection().count() == sum(d["chunk_count"] for d in database.list_documents()),
          f"{rag._get_collection().count()}")
    check("размерность индекса определяется",
          rag._collection_embedding_dim(rag._get_collection()) == INDEX_DIM,
          str(rag._collection_embedding_dim(rag._get_collection())))

# ======================= 4. Фронтенд =======================
section("Интерфейс: кнопка переиндексации и предупреждение")

with open(os.path.join(PROJECT, "static", "script.js"), "r", encoding="utf-8") as fh:
    script = fh.read()
check("есть обработчик переиндексации", "/api/documents/reindex" in script)
check("предупреждение о поиске выводится", "search_warning" in script)
check("есть функция показа предупреждения", "setMessageWarning" in script)

with open(os.path.join(PROJECT, "templates", "index.html"), "r", encoding="utf-8") as fh:
    html = fh.read()
check("есть кнопка «Переиндексировать»", 'id="reindexDocs"' in html)

with open(os.path.join(PROJECT, "static", "style.css"), "r", encoding="utf-8") as fh:
    style = fh.read()
check("есть стили предупреждения", ".msg__warning" in style)

# убираем за собой диалоги, созданные тестом
for conversation_id in created_conversations:
    database.delete_conversation(conversation_id)

# состояние включения документов возвращается как было
for document_id, was_enabled in enabled_before.items():
    database.set_document_enabled(document_id, was_enabled)

print(f"\nИТОГО: OK={passed} FAIL={failed}")
sys.exit(0 if failed == 0 else 1)
