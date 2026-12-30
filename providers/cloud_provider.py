"""
providers/cloud_provider.py
Провайдер для облачных LLM через API-ключ Google Gemini
(Generative Language API). В отличие от OpenAI-совместимых API, у Gemini:
  - модель указывается в пути URL, а не в теле запроса;
  - авторизация — заголовком x-goog-api-key, а не Bearer-токеном;
  - роли называются "user"/"model" (не "user"/"assistant"), сообщения
    лежат в "contents", а не в "messages", текст — во вложенных "parts";
  - потоковая генерация — тот же SSE, но эндпоинт называется
    streamGenerateContent и требует параметр ?alt=sse.
"""

import json

import requests

from config import CLOUD_DEFAULT_BASE_URL, REQUEST_CONNECT_TIMEOUT
from logger_setup import get_logger
from .base import BaseProvider, ProviderError, ProviderStopped

log = get_logger("providers.cloud")

# Gemini использует "model" там, где мы (и большинство API) говорим "assistant".
_ROLE_TO_GEMINI = {"user": "user", "assistant": "model"}


def _model_path(model: str) -> str:
    """Gemini ожидает путь вида 'models/gemini-2.5-flash' — добавляем
    префикс, если пользователь ввёл голое имя модели."""
    model = model.strip()
    return model if model.startswith("models/") else f"models/{model}"


def _format_gemini_error(response: requests.Response) -> str:
    """Gemini возвращает ошибки в виде {"error": {"code","message","status"}} —
    вытаскиваем понятное сообщение, а не просто код статуса."""
    try:
        payload = response.json()
        message = payload.get("error", {}).get("message")
        status = payload.get("error", {}).get("status")
        if message:
            return f"Gemini вернула ошибку ({status or response.status_code}): {message}"
    except ValueError:
        pass
    return f"Gemini вернула ошибку {response.status_code}: {response.text[:300]}"


def _messages_to_contents(messages: list[dict]) -> list[dict]:
    contents = []
    for m in messages:
        role = _ROLE_TO_GEMINI.get(m["role"], "user")
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    return contents


class CloudProvider(BaseProvider):
    name = "cloud"

    def stream_message(self, messages: list[dict], model: str, stop_event,
                        system: str = None, api_key: str = "", base_url: str = "",
                        **kwargs):
        if not api_key:
            raise ProviderError("Не указан API-ключ для облачного провайдера (Gemini).")
        if not model:
            raise ProviderError("Не указано имя модели Gemini.")
        if not messages:
            raise ProviderError("Пустая история диалога.")

        base_url = (base_url or CLOUD_DEFAULT_BASE_URL).rstrip("/")
        url = f"{base_url}/{_model_path(model)}:streamGenerateContent?alt=sse"

        # Системный промпт (инструкции пользователя) Gemini понимает нативно —
        # передаём его отдельным полем systemInstruction, а не вставляем в
        # текст сообщения: так инструкции имеют больший вес в ответе.
        request_body = {"contents": _messages_to_contents(messages)}
        if system:
            request_body["systemInstruction"] = {"parts": [{"text": system}]}

        log.info("Потоковый запрос в Gemini '%s' -> %s (сообщений в контексте: %d%s)",
                  model, url, len(messages),
                  ", с системным промптом" if system else "")

        try:
            response = requests.post(
                url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json=request_body,
                timeout=(REQUEST_CONNECT_TIMEOUT, None),
                stream=True,
            )
        except requests.exceptions.Timeout as exc:
            log.error("Таймаут установления соединения с Gemini: %s", exc)
            raise ProviderError("Gemini не ответила вовремя (таймаут соединения).") from exc
        except requests.exceptions.ConnectionError as exc:
            log.error("Ошибка соединения с Gemini: %s", exc)
            raise ProviderError(f"Не удалось подключиться к {url}.") from exc

        if response.status_code == 400:
            msg = _format_gemini_error(response)
            response.close()
            log.error(msg)
            raise ProviderError(msg)
        if response.status_code in (401, 403):
            response.close()
            log.error("Gemini отклонила авторизацию (%s).", response.status_code)
            raise ProviderError("Неверный или недействительный API-ключ Gemini.")
        if response.status_code == 404:
            response.close()
            log.error("Gemini: модель не найдена (404): %s", model)
            raise ProviderError(f"Модель '{model}' не найдена в Gemini.")
        if response.status_code == 429:
            response.close()
            log.error("Gemini: превышена квота (429).")
            raise ProviderError("Превышена квота запросов к Gemini (429). Попробуйте позже.")
        if not response.ok:
            msg = _format_gemini_error(response)
            response.close()
            log.error(msg)
            raise ProviderError(msg)

        # requests по умолчанию считает text/event-stream без явного charset
        # ISO-8859-1, а Gemini charset в заголовке не присылает — без этой
        # строки кириллица придёт побитой.
        response.encoding = "utf-8"

        received_chars = 0
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if stop_event.is_set():
                    log.info("Генерация остановлена пользователем (Gemini, модель '%s').", model)
                    break
                if not raw_line or not raw_line.startswith("data:"):
                    continue

                data_str = raw_line[len("data:"):].strip()
                if not data_str:
                    continue
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                candidates = chunk.get("candidates") or []
                if not candidates:
                    feedback = chunk.get("promptFeedback") or {}
                    block_reason = feedback.get("blockReason")
                    if block_reason:
                        raise ProviderError(
                            f"Gemini заблокировала запрос фильтрами безопасности: {block_reason}"
                        )
                    continue

                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if "text" in p)

                finish_reason = candidates[0].get("finishReason")
                if finish_reason and finish_reason not in ("STOP", "MAX_TOKENS"):
                    log.warning("Gemini завершила генерацию с причиной %s (модель '%s').",
                                 finish_reason, model)

                if text:
                    received_chars += len(text)
                    yield text
        finally:
            response.close()

        log.info("Поток от Gemini ('%s') завершён (%d симв. получено).", model, received_chars)

    def complete(self, messages: list[dict], model: str, system: str = None,
                 stop_event=None, json_mode: bool = False,
                 api_key: str = "", base_url: str = "", **kwargs) -> str:
        """Однократный вызов Gemini (эндпоинт generateContent) — возвращает
        полный текст ответа. Используется агентной проверкой документов,
        где модель должна вернуть структурированный JSON, а не поток
        «кусочков» в интерфейс.

        Отличие от stream_message: поддерживается системный промпт
        (systemInstruction), а в режиме json_mode Gemini возвращает
        гарантированный JSON (responseMimeType: application/json).
        """
        if not api_key:
            raise ProviderError("Не указан API-ключ для облачного провайдера (Gemini).")
        if not model:
            raise ProviderError("Не указано имя модели Gemini.")
        if not messages:
            raise ProviderError("Пустая история диалога.")

        base_url = (base_url or CLOUD_DEFAULT_BASE_URL).rstrip("/")
        url = f"{base_url}/{_model_path(model)}:generateContent"

        payload = {"contents": _messages_to_contents(messages)}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        # Режим JSON просим у Gemini один раз. Если API его не принимает
        # (400) — повторяем запрос без него, а ответ разбираем сами.
        use_json = bool(json_mode)

        for attempt in range(2):
            request_payload = dict(payload)
            if use_json:
                request_payload["generationConfig"] = {"responseMimeType": "application/json"}

            log.info("Одиночный запрос в Gemini '%s' -> %s (сообщений: %d, json=%s)",
                      model, url, len(messages), use_json)

            try:
                response = requests.post(
                    url,
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json=request_payload,
                    timeout=(REQUEST_CONNECT_TIMEOUT, None),
                    # Тело читаем по частям — это позволяет оборвать запрос
                    # по «Остановить», не дожидаясь полной генерации.
                    stream=True,
                )
            except requests.exceptions.Timeout as exc:
                log.error("Таймаут установления соединения с Gemini: %s", exc)
                raise ProviderError("Gemini не ответила вовремя (таймаут соединения).") from exc
            except requests.exceptions.ConnectionError as exc:
                log.error("Ошибка соединения с Gemini: %s", exc)
                raise ProviderError(f"Не удалось подключиться к {url}.") from exc

            if response.status_code == 400 and use_json and attempt == 0:
                response.close()
                log.warning("Gemini отклонила режим JSON (400) — повторяем запрос без него.")
                use_json = False
                continue

            if response.status_code in (401, 403):
                response.close()
                raise ProviderError("Неверный или недействительный API-ключ Gemini.")
            if response.status_code == 404:
                response.close()
                raise ProviderError(f"Модель '{model}' не найдена в Gemini.")
            if response.status_code == 429:
                response.close()
                raise ProviderError("Превышена квота запросов к Gemini (429). Попробуйте позже.")
            if not response.ok:
                msg = _format_gemini_error(response)
                response.close()
                raise ProviderError(msg)

            response.encoding = "utf-8"

            raw_parts = []
            try:
                for raw in response.iter_content(chunk_size=None, decode_unicode=True):
                    if stop_event is not None and stop_event.is_set():
                        log.info("Одиночный запрос к Gemini остановлен пользователем (модель '%s').", model)
                        raise ProviderStopped("Генерация остановлена пользователем.")
                    if raw:
                        raw_parts.append(raw)
            finally:
                response.close()

            body = "".join(raw_parts)
            try:
                data = json.loads(body)
            except json.JSONDecodeError as exc:
                raise ProviderError("Gemini вернула ответ, который не является JSON.") from exc

            candidates = data.get("candidates") or []
            if not candidates:
                feedback = data.get("promptFeedback") or {}
                block_reason = feedback.get("blockReason")
                if block_reason:
                    raise ProviderError(
                        f"Gemini заблокировала запрос фильтрами безопасности: {block_reason}"
                    )
                raise ProviderError("Gemini вернула пустой ответ.")

            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if "text" in p)
            if not text:
                raise ProviderError("Gemini вернула ответ без текста.")
            return text

        raise ProviderError("Gemini не вернула ответ.")

    def check_connection(self, api_key: str = "", base_url: str = "", **kwargs) -> bool:
        if not api_key:
            return False
        base_url = (base_url or CLOUD_DEFAULT_BASE_URL).rstrip("/")
        url = f"{base_url}/models"
        try:
            response = requests.get(url, headers={"x-goog-api-key": api_key}, timeout=10)
            log.debug("Проверка облачного подключения (Gemini): статус %s", response.status_code)
            return response.status_code not in (401, 403) and response.status_code < 500
        except requests.exceptions.RequestException as exc:
            log.warning("Gemini недоступна: %s", exc)
            return False
