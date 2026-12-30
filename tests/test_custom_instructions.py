"""
Проверка пользовательских инструкций (правил поведения модели):
  * инструкции собираются в системный промпт вместе с базовыми правилами;
  * системный промпт доходит до обоих провайдеров (Gemini — systemInstruction,
    Ollama — роль "system");
  * инструкции передаются в запрос чата и НЕ попадают в историю диалога
    (в БД остаётся чистый текст сообщения пользователя);
  * без инструкций модель получает только базовый системный промпт.
"""
import json
import os
import sys
import threading


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config                     # noqa: E402
import database                   # noqa: E402
import app as app_mod             # noqa: E402
import providers.cloud_provider   # noqa: E402
import providers.ollama_provider  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("  OK   " if condition else "  FAIL ") + message)
    if not condition:
        FAILURES.append(message)


class _FakeResponse:
    """Ответ-заглушка: провайдеры проверяются на уровне формируемого запроса."""

    status_code = 200
    ok = True
    encoding = None

    def iter_lines(self, decode_unicode=False):
        return iter([])

    def json(self):
        return {}

    def close(self):
        pass


print("== 1. Сборка системного промпта ==")
base_only = app_mod._compose_system_prompt("")
check(base_only == config.SYSTEM_PROMPT_BASE,
      "без инструкций системный промпт = базовые правила")

with_rules = app_mod._compose_system_prompt("  Отвечай кратко.\nПользуйся базой знаний.  ")
check("Отвечай кратко." in with_rules, "инструкция пользователя попала в промпт")
check("Пользуйся базой знаний." in with_rules, "вторая строка инструкции тоже")
check(config.SYSTEM_PROMPT_BASE in with_rules, "базовые правила остались в промпте")
check(with_rules.index(config.SYSTEM_PROMPT_BASE) < with_rules.index("Отвечай кратко."),
      "инструкции идут после базовых правил")
check("  Отвечай кратко." not in with_rules, "инструкции обрезаны от лишних пробелов")

print("\n== 2. Провайдеры получают системный промпт ==")
captured = {}


def fake_cloud_post(url, headers=None, json=None, timeout=None, stream=False):
    captured["cloud"] = json
    return _FakeResponse()


# Подменяем только функцию, которой пользуется облачный провайдер:
# requests — общий модуль, поэтому иначе подмена утекла бы в эмбеддинги.
_original_cloud_post = providers.cloud_provider.requests.post
providers.cloud_provider.requests.post = fake_cloud_post
try:
    list(providers.cloud_provider.CloudProvider().stream_message(
        [{"role": "user", "content": "привет"}], "gemini-2.5-flash",
        threading.Event(), system="МОИ ПРАВИЛА", api_key="ключ"))
finally:
    providers.cloud_provider.requests.post = _original_cloud_post

check("systemInstruction" in captured.get("cloud", {}),
      "Gemini получает systemInstruction")
check(captured.get("cloud", {}).get("systemInstruction", {}).get("parts", [{}])[0].get("text")
      == "МОИ ПРАВИЛА", "текст инструкций передан в systemInstruction")
check(len(captured.get("cloud", {}).get("contents", [])) == 1,
      "история сообщений не раздута системным промптом")

captured_ollama = {}


def fake_ollama_post(url, json=None, timeout=None, stream=False):
    captured_ollama["body"] = json
    return _FakeResponse()


_original_ollama_post = providers.ollama_provider.requests.post
providers.ollama_provider.requests.post = fake_ollama_post
try:
    list(providers.ollama_provider.OllamaProvider().stream_message(
        [{"role": "user", "content": "привет"}], "llama3",
        threading.Event(), system="МОИ ПРАВИЛА", host="http://localhost:11434"))
finally:
    providers.ollama_provider.requests.post = _original_ollama_post

messages = captured_ollama.get("body", {}).get("messages", [])
check(bool(messages) and messages[0] == {"role": "system", "content": "МОИ ПРАВИЛА"},
      "Ollama получает сообщение с ролью 'system' первым")
check(len(messages) == 2, "история сообщений не раздута системным промптом")

print("\n== 3. Инструкции в запросе чата ==")
client = app_mod.app.test_client()
captured_call = {}


class _FakeProvider:
    name = "fake"

    def stream_message(self, messages, model, stop_event, system=None, **kwargs):
        captured_call["messages"] = messages
        captured_call["system"] = system
        yield "ответ модели"

    def check_connection(self, **kwargs):
        return True


def read_events(resp):
    raw = resp.get_data(as_text=True)
    events = []
    for part in raw.split("\n\n"):
        part = part.strip()
        if part.startswith("data: "):
            events.append(json.loads(part[6:]))
    return events


# На время проверки выключаем базу знаний: иначе чат пошёл бы искать
# фрагменты и дёрнул бы эмбеддинги (Ollama на машине не поднята).
saved_state = {doc["id"]: doc["enabled"] for doc in database.list_documents()}
database.set_all_documents_enabled(False)

original_provider = app_mod.PROVIDERS.get("cloud")
app_mod.PROVIDERS["cloud"] = _FakeProvider()
try:
    resp = client.post("/api/chat/stream", json={
        "provider": "cloud",
        "model": "gemini-2.5-flash",
        "message": "Привет",
        "api_key": "ключ",
        "instructions": "Отвечай только по базе знаний.",
    }, buffered=True)
    check(resp.status_code == 200, f"запрос чата принят (HTTP {resp.status_code})")
    events = read_events(resp)
    check(any(e.get("type") == "done" for e in events), "поток завершился штатно")

    system = captured_call.get("system", "")
    check("Отвечай только по базе знаний." in system,
          "инструкции пользователя дошли до провайдера как системный промпт")
    check(config.SYSTEM_PROMPT_BASE in system, "базовые правила тоже в промпте")

    conversation_id = next((e.get("conversation_id") for e in events
                            if e.get("conversation_id")), None)
    check(conversation_id is not None, "создан диалог")
    if conversation_id:
        history = database.get_messages(conversation_id)
        texts = " ".join(m["content"] for m in history)
        check("Отвечай только по базе знаний." not in texts,
              "инструкции НЕ попали в историю диалога (в БД только чистый текст)")
        check("Привет" in texts, "сообщение пользователя сохранено как есть")
        database.delete_conversation(conversation_id)
        check(not database.get_conversation(conversation_id),
              "тестовый диалог удалён после проверки")

    print("\n== 4. Без инструкций ==")
    captured_call.clear()
    resp = client.post("/api/chat/stream", json={
        "provider": "cloud",
        "model": "gemini-2.5-flash",
        "message": "Привет",
        "api_key": "ключ",
    }, buffered=True)
    check(captured_call.get("system") == config.SYSTEM_PROMPT_BASE,
          "без инструкций модель получает только базовый промпт")
    events = read_events(resp)
    conversation_id = next((e.get("conversation_id") for e in events
                            if e.get("conversation_id")), None)
    if conversation_id:
        database.delete_conversation(conversation_id)
finally:
    if original_provider is not None:
        app_mod.PROVIDERS["cloud"] = original_provider
    # Возвращаем состояние базы знаний пользователю как было.
    for doc_id, enabled in saved_state.items():
        database.set_document_enabled(doc_id, bool(enabled))
    check(all((d["enabled"] == 1) == bool(enabled)
              for d in database.list_documents() if d["id"] in saved_state
              for enabled in [saved_state[d["id"]]]),
          "состояние включения документов восстановлено")

print()
if FAILURES:
    print(f"ПРОВАЛЕНО: {len(FAILURES)}")
    for item in FAILURES:
        print("  -", item)
    sys.exit(1)
print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
