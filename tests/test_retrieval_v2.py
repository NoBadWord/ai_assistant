# -*- coding: utf-8 -*-
"""Проверки шагов 1 и 2: новая метрика векторного поиска, отсев мусорных
чанков, дефолт top-K, ярусный контекст, счётчик найденного, дистанция в
источниках.

Запуск: py tests\test_retrieval_v2.py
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

passed = 0
failed = 0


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


# ======================= 1. Метрика и дефолты =======================
section("Метрика векторного поиска и дефолты")

check("метрика в конфиге — cosine", config.KNOWLEDGE_SPACE == "cosine", config.KNOWLEDGE_SPACE)
check("дефолт top-K поднят до 12", config.RETRIEVAL_TOP_K == 12, str(config.RETRIEVAL_TOP_K))
check("размер второго яруса задан", config.RETRIEVAL_TIER2 >= 1, str(config.RETRIEVAL_TIER2))
check("порог отсева мусорных чанков задан", config.CHUNK_MIN_LETTERS >= 1,
      str(config.CHUNK_MIN_LETTERS))

collection = rag._get_collection()
meta = collection.metadata or {}
check("коллекция создана с hnsw:space=cosine",
      meta.get("hnsw:space") == "cosine", str(meta))
check("имя коллекции новое (метрика фиксируется при создании)",
      collection.name == config.KNOWLEDGE_COLLECTION, collection.name)

docs = database.list_documents()
check("документы в базе есть", len(docs) >= 2, str(len(docs)))
for document in docs:
    print(f"       #{document['id']} {document['filename']}: "
          f"чанков={document['chunk_count']}, "
          f"эмбеддинги={document['embedding_provider']}/{document['embedding_model']}")

# Поиск идёт только по ВКЛЮЧЁННЫМ документам. Пользователь вправе держать
# базу знаний выключенной — тогда проверки поиска бессмысленны, а виноват
# окажется не код. Поэтому на время проверок документы включаются, а после
# них состояние возвращается ровно таким, каким было.
enabled_before = {d["id"]: d["enabled"] for d in docs}
if docs and not any(enabled_before.values()):
    for document_id in enabled_before:
        database.set_document_enabled(document_id, True)
    docs = database.list_documents()
    print("       (документы временно включены для проверок поиска)")

# Размерность индекса может быть любой: 768 у nomic-embed-text, 3072 у
# gemini-embedding-001. Подставной вектор должен совпадать с ней, иначе
# сработает защита от смешивания моделей.
INDEX_DIM = rag._collection_embedding_dim(collection) or 768
print(f"       (размерность индекса: {INDEX_DIM})")

# ======================= 2. Отсев мусорных чанков =======================
section("Отсев мусорных чанков")

garbage = "1.2 0 | 2. 0\n\n3. 0 | 4. 0"
chunks = rag.chunk_text(garbage)
check("мусорные чанки без букв отбрасываются", len(chunks) == 0, f"{len(chunks)} чанков")

good = "Отчёт по практике содержит описание выполненной работы и выводы."
chunks = rag.chunk_text(good)
check("осмысленные чанки сохраняются", len(chunks) == 1, f"{len(chunks)} чанков")

short_with_heading = "[ПРИЛОЖЕНИЕ А]\nОтзыв"
chunks = rag.chunk_text(short_with_heading)
check("короткий чанк с заголовком сохраняется", len(chunks) == 1, f"{len(chunks)} чанков")

# на реальных документах: число чанков должно совпадать с базой
for document in docs:
    text = database.get_document_text(document["id"]) or ""
    real = rag.chunk_text(text)
    check(f"фрагменты документа #{document['id']} совпадают с индексом",
          len(real) == document["chunk_count"],
          f"пересчёт={len(real)}, в базе={document['chunk_count']}")

# ======================= 3. Поиск: extra и дистанции =======================
section("Поиск: расширенная выдача и косинусные дистанции")

rag.embed_texts = lambda texts, provider, model, **kw: [[0.01] * INDEX_DIM for _ in texts]
hits = rag.search("оформление отчёта", embedding_provider="ollama",
                  embedding_model="nomic-embed-text", top_k=4, extra=4)
check("поиск возвращает top-K плюс extra кандидатов", len(hits) >= 4, f"{len(hits)} хитов")
check("все хиты с дистанцией", all("distance" in h for h in hits))
if hits:
    distances = [h["distance"] for h in hits]
    check("дистанции отсортированы по возрастанию",
          distances == sorted(distances), f"{distances[:5]}")
    check("дистанции в осмысленной шкале (0…2 для cosine)",
          all(0.0 <= d <= 2.0 for d in distances), f"{distances[:5]}")

hits_plain = rag.search("оформление отчёта", embedding_provider="ollama",
                        embedding_model="nomic-embed-text", top_k=4)
check("без extra выдача короче", len(hits_plain) <= len(hits), f"{len(hits_plain)} vs {len(hits)}")

# ======================= 4. Ярусный контекст и счётчик =======================
section("Ярусный контекст: полные фрагменты, краткие строки, счётчик")

captured = {}


class FakeProvider:
    def stream_message(self, messages, model, stop_event, system=None, **kwargs):
        captured["messages"] = messages
        yield "тестовый ответ"


original_provider = app_module.PROVIDERS["cloud"]
app_module.PROVIDERS["cloud"] = FakeProvider()
client = app_module.app.test_client()
try:
    resp = client.post("/api/chat/stream", json={
        "provider": "cloud", "model": "m", "message": "оформление отчёта",
    })
    body = resp.get_data(as_text=True)
    check("запрос чата проходит", resp.status_code == 200, str(resp.status_code))

    augmented = ""
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if event.get("type") == "start":
                captured["sources"] = event.get("sources") or []
    for message in captured.get("messages") or []:
        if message.get("role") == "user":
            augmented = message.get("content", "")

    check("в контексте есть полные фрагменты", "[Источник:" in augmented, augmented[:120])
    check("в контексте есть краткие строки", "[Кратко:" in augmented, augmented[:120])
    check("в контексте есть счётчик найденного",
          "По теме найдено кандидатов:" in augmented, augmented[:200])
    check("правила дополнены указанием на счётчик",
          "не утверждай, что тема встречается" in augmented, augmented[:200])
    check("краткая строка содержит раздел и страницу источника",
          "стр." in augmented or "— " in augmented, augmented[:200])

    sources = captured.get("sources") or []
    check("источники пришли в ответе", len(sources) > 0, str(len(sources)))
    check("у источников есть ярус (tier)",
          all("tier" in s for s in sources), str(sources[:1]))
    check("есть полные и краткие источники",
          {s["tier"] for s in sources} >= {1, 2},
          str(sorted({s["tier"] for s in sources})))
    check("у источников есть дистанция",
          all("distance" in s for s in sources), str(sources[:1]))
finally:
    app_module.PROVIDERS["cloud"] = original_provider

# убираем тестовый диалог
if captured.get("sources") is not None:
    for conversation in database.list_conversations():
        if conversation["title"] == "оформление отчёта":
            database.delete_conversation(conversation["id"])

# ======================= 5. Фронтенд: дистанция и пометка =======================
section("Интерфейс: дистанция и пометка кратких источников")

with open(os.path.join(PROJECT, "static", "script.js"), "r", encoding="utf-8") as fh:
    script = fh.read()
check("в источниках показывается дистанция", "msg__source-dist" in script)
check("дистанция выводится в формате d=...", "d=${s.distance.toFixed(3)}" in script)
check("точное совпадение помечается отдельно", '"точно"' in script)
check("краткие источники помечаются", "msg__source-tier" in script)
check("второй ярус учитывается в интерфейсе", 's.tier === 2' in script)

with open(os.path.join(PROJECT, "static", "style.css"), "r", encoding="utf-8") as fh:
    style = fh.read()
check("стили для дистанции есть", ".msg__source-dist" in style)
check("стили для кратких источников есть", ".msg__source--brief" in style)

# ======================= 6. Переиндексация =======================
section("Переиндексация: доступность функции")

check("есть функция переиндексации одного документа",
      hasattr(rag, "reindex_document"))
check("есть функция переиндексации всех документов",
      hasattr(rag, "reindex_all_documents"))
check("в базе есть обновление сведений об индексации",
      hasattr(database, "update_document_index_info"))

# ======================= 7. Возврат состояния =======================
# Флаги включения документов возвращаются в исходное состояние: набор не
# должен менять то, что настроил пользователь.
for document_id, was_enabled in enabled_before.items():
    database.set_document_enabled(document_id, was_enabled)
print("\n  состояние включения документов восстановлено")

print(f"\nИТОГО: OK={passed} FAIL={failed}")
sys.exit(0 if failed == 0 else 1)
