"""
providers/base.py
Общий контракт для всех провайдеров моделей (облачных и локальных).
Любой новый провайдер (Anthropic, Google, LM Studio, ...) должен
реализовать этот интерфейс — это и есть точка расширения "основы"
приложения на следующих этапах разработки.
"""

from abc import ABC, abstractmethod
from typing import Iterator


class ProviderError(Exception):
    """Единая ошибка уровня провайдера — оборачивает сетевые/API-ошибки
    в понятное пользователю сообщение, при этом полная трассировка
    остаётся в терминальном логе."""


class ProviderStopped(ProviderError):
    """Генерация прервана по требованию пользователя — это НЕ ошибка:
    провайдер закрыл соединение, потому что был установлен stop_event."""


class BaseProvider(ABC):
    """Абстрактный провайдер языковой модели."""

    name: str = "base"

    @abstractmethod
    def stream_message(self, messages: list[dict], model: str,
                        stop_event, system: str = None, **kwargs) -> Iterator[str]:
        """Отправить диалог модели и вернуть генератор текстовых фрагментов
        ответа (потоковая генерация) — это позволяет показывать ответ по
        мере поступления, не дожидаясь его целиком, и не упираться в
        таймаут на длинных ответах.

        messages — история диалога в формате
        [{"role": "user"|"assistant", "content": "..."}], в хронологическом
        порядке, включая последнее (новое) сообщение пользователя.

        system — необязательный системный промпт (инструкции и правила
        поведения модели). Провайдеры, у которых есть нативная поддержка
        системного промпта (Gemini — systemInstruction, Ollama — роль
        "system"), передают его провайдеру как есть. Провайдеры без такой
        поддержки могут воспользоваться вспомогательным методом
        _messages_with_system(), который вставит текст в первое
        пользовательское сообщение.

        stop_event — threading.Event. Реализация обязана периодически
        (минимум — между фрагментами) проверять stop_event.is_set() и,
        если он установлен, закрыть соединение с провайдером и прекратить
        генерацию — это и есть механизм прерывания ответа пользователем.

        Обязана бросать ProviderError с понятным сообщением при ошибке,
        возникшей до получения первого фрагмента (сеть, авторизация и т.д.).
        """
        raise NotImplementedError

    @staticmethod
    def _messages_with_system(messages: list[dict], system: str) -> list[dict]:
        """Копия истории с системным промптом для провайдеров, у которых нет
        нативной роли system. Текст подставляется в первое пользовательское
        сообщение — так он доходит до любой модели, включая Gemini, где в
        contents нет роли "system"."""
        msgs = [dict(m) for m in messages]
        if not system:
            return msgs
        if msgs and msgs[0].get("role") == "user":
            msgs[0]["content"] = f"{system}\n\n{msgs[0]['content']}"
        else:
            msgs.insert(0, {"role": "user", "content": system})
        return msgs

    @abstractmethod
    def check_connection(self, **kwargs) -> bool:
        """Быстрая проверка доступности провайдера (используется /api/health)."""
        raise NotImplementedError

    def complete(self, messages: list[dict], model: str, system: str = None,
                 stop_event=None, json_mode: bool = False, **kwargs) -> str:
        """Однократный (НЕ потоковый) вызов модели — возвращает полный текст
        ответа одной строкой.

        Нужен агентной проверке документов и отчёту по документу: там модель
        должна не «выдавать текст постепенно», а вернуть структурированный
        ответ (JSON), который можно разобрать и показать таблицей.

        Провайдеры переопределяют этот метод ради нативной поддержки
        системного промпта и режима JSON. Значение по умолчанию собирает
        ответ из потокового API — этого достаточно для сторонних
        провайдеров, которые реализуют только stream_message.
        """
        msgs = [dict(m) for m in messages]
        if system:
            # Системный промпт вставляем в первое пользовательское сообщение:
            # так он доходит и до Gemini (где нет роли "system"), и до Ollama.
            if msgs and msgs[0].get("role") == "user":
                msgs[0]["content"] = f"{system}\n\n{msgs[0]['content']}"
            else:
                msgs.insert(0, {"role": "user", "content": system})

        if stop_event is None:
            import threading
            stop_event = threading.Event()

        parts = []
        for text_chunk in self.stream_message(msgs, model, stop_event, **kwargs):
            parts.append(text_chunk)
        return "".join(parts)
