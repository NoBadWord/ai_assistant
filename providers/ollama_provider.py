"""
providers/ollama_provider.py
Провайдер для локальных моделей, развёрнутых через Ollama
(https://ollama.com). Использует REST API Ollama:
  GET  /api/tags   — список установленных локальных моделей
  POST /api/chat    — отправка сообщения и получение ответа потоком
                       построчного JSON (NDJSON), по одному фрагменту
                       текста в каждой строке.
"""

import json

import requests

from config import OLLAMA_DEFAULT_HOST, REQUEST_CONNECT_TIMEOUT
from logger_setup import get_logger
from .base import BaseProvider, ProviderError, ProviderStopped

log = get_logger("providers.ollama")


class OllamaProvider(BaseProvider):
    name = "ollama"

    def list_models(self, host: str = "") -> list[str]:
        host = (host or OLLAMA_DEFAULT_HOST).rstrip("/")
        url = f"{host}/api/tags"
        log.info("Запрос списка локальных моделей Ollama -> %s", url)
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            log.error("Не удалось получить список моделей Ollama: %s", exc)
            raise ProviderError(
                f"Ollama недоступна по адресу {host}. "
                "Убедитесь, что сервис Ollama запущен."
            ) from exc

        models = [m["name"] for m in response.json().get("models", [])]
        log.info("Ollama: найдено моделей — %d (%s)", len(models), ", ".join(models) or "нет")
        return models

    def stream_message(self, messages: list[dict], model: str, stop_event,
                        system: str = None, host: str = "", **kwargs):
        if not model:
            raise ProviderError("Не выбрана локальная модель Ollama.")
        if not messages:
            raise ProviderError("Пустая история диалога.")

        host = (host or OLLAMA_DEFAULT_HOST).rstrip("/")
        url = f"{host}/api/chat"
        log.info("Потоковый запрос в локальную модель '%s' -> %s (сообщений в контексте: %d%s)",
                  model, url, len(messages),
                  ", с системным промптом" if system else "")

        # Ollama понимает роль "system" нативно.
        payload_messages = [dict(m) for m in messages]
        if system:
            payload_messages.insert(0, {"role": "system", "content": system})

        try:
            response = requests.post(
                url,
                json={
                    "model": model,
                    "messages": payload_messages,
                    "stream": True,
                },
                timeout=(REQUEST_CONNECT_TIMEOUT, None),
                stream=True,
            )
        except requests.exceptions.Timeout as exc:
            log.error("Таймаут установления соединения с Ollama: %s", exc)
            raise ProviderError("Локальная модель не ответила вовремя (таймаут соединения).") from exc
        except requests.exceptions.ConnectionError as exc:
            log.error("Ошибка соединения с Ollama: %s", exc)
            raise ProviderError(
                f"Не удалось подключиться к Ollama по адресу {host}. "
                "Проверьте, что служба Ollama запущена (ollama serve)."
            ) from exc

        if response.status_code == 404:
            response.close()
            log.error("Ollama: модель '%s' не найдена (404).", model)
            raise ProviderError(
                f"Модель '{model}' не найдена в Ollama. "
                f"Установите её командой: ollama pull {model}"
            )
        if not response.ok:
            body = response.text[:500]
            response.close()
            log.error("Ollama вернула ошибку %s: %s", response.status_code, body)
            raise ProviderError(f"Ollama вернула ошибку {response.status_code}.")

        # Как в cloud_provider.py — форсируем UTF-8, чтобы не зависеть от того,
        # прислал ли сервер charset явно.
        response.encoding = "utf-8"

        received_chars = 0
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if stop_event.is_set():
                    log.info("Генерация остановлена пользователем (ollama, модель '%s').", model)
                    break
                if not raw_line:
                    continue
                try:
                    data = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                if data.get("error"):
                    raise ProviderError(f"Ollama вернула ошибку: {data['error']}")

                text = data.get("message", {}).get("content")
                if text:
                    received_chars += len(text)
                    yield text
                if data.get("done"):
                    break
        finally:
            response.close()

        log.info("Поток от '%s' завершён (%d симв. получено).", model, received_chars)

    def complete(self, messages: list[dict], model: str, system: str = None,
                 stop_event=None, json_mode: bool = False,
                 host: str = "", **kwargs) -> str:
        """Одиночный вызов локальной модели (эндпоинт /api/chat) — возвращает
        полный текст ответа. Нужен агентной проверке документов, где модель
        возвращает структурированный JSON.

        Запрос уходит в потоковом режиме (stream=True) даже несмотря на то,
        что ответ нужен целиком: так появляется возможность оборвать
        генерацию по кнопке «Остановить», не дожидаясь конца.

        Локальные модели не всегда умеют строгий JSON, поэтому при
        json_mode=True просится формат "json" (Ollama сам подставляет
        в промпт требование вернуть JSON).
        """
        if not model:
            raise ProviderError("Не выбрана локальная модель Ollama.")
        if not messages:
            raise ProviderError("Пустая история диалога.")

        host = (host or OLLAMA_DEFAULT_HOST).rstrip("/")
        url = f"{host}/api/chat"

        chat_messages = [dict(m) for m in messages]
        if system:
            chat_messages.insert(0, {"role": "system", "content": system})

        payload = {"model": model, "messages": chat_messages, "stream": True}

        # Режим JSON просим у Ollama один раз. Если конкретная модель или
        # версия сервера его не принимает (400) — повторяем запрос без него,
        # а ответ разбираем сами.
        use_json = bool(json_mode)

        for attempt in range(2):
            request_payload = dict(payload)
            if use_json:
                request_payload["format"] = "json"

            log.info("Одиночный запрос к локальной модели '%s' -> %s (сообщений: %d, json=%s)",
                      model, url, len(chat_messages), use_json)

            try:
                response = requests.post(
                    url,
                    json=request_payload,
                    timeout=(REQUEST_CONNECT_TIMEOUT, None),
                    stream=True,
                )
            except requests.exceptions.Timeout as exc:
                log.error("Таймаут установления соединения с Ollama: %s", exc)
                raise ProviderError("Локальная модель не ответила вовремя (таймаут соединения).") from exc
            except requests.exceptions.ConnectionError as exc:
                log.error("Ошибка соединения с Ollama: %s", exc)
                raise ProviderError(
                    f"Не удалось подключиться к Ollama по адресу {host}. "
                    f"Проверьте, что служба Ollama запущена (ollama serve)."
                ) from exc

            if response.status_code == 400 and use_json and attempt == 0:
                response.close()
                log.warning("Ollama отклонила режим JSON (400) — повторяем запрос без него.")
                use_json = False
                continue

            if response.status_code == 404:
                response.close()
                raise ProviderError(
                    f"Модель '{model}' не найдена в Ollama. "
                    f"Установите модель командой: ollama pull {model}"
                )
            if not response.ok:
                body = response.text[:500]
                response.close()
                raise ProviderError(f"Ollama вернула ошибку {response.status_code}: {body}")

            response.encoding = "utf-8"

            parts = []
            try:
                for raw_line in response.iter_lines(decode_unicode=True):
                    if stop_event is not None and stop_event.is_set():
                        log.info("Одиночный запрос к Ollama остановлен пользователем (модель '%s').", model)
                        raise ProviderStopped("Генерация остановлена пользователем.")
                    if not raw_line:
                        continue
                    try:
                        data = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    if data.get("error"):
                        raise ProviderError(f"Ollama вернула ошибку: {data['error']}")

                    text = data.get("message", {}).get("content")
                    if text:
                        parts.append(text)
                    if data.get("done"):
                        break
            finally:
                response.close()

            answer = "".join(parts)
            if not answer:
                raise ProviderError("Локальная модель вернула пустой ответ.")
            return answer

        raise ProviderError("Локальная модель не вернула ответ.")

    def check_connection(self, host: str = "", **kwargs) -> bool:
        host = (host or OLLAMA_DEFAULT_HOST).rstrip("/")
        try:
            response = requests.get(f"{host}/api/tags", timeout=5)
            return response.ok
        except requests.exceptions.RequestException as exc:
            log.warning("Ollama недоступна: %s", exc)
            return False
