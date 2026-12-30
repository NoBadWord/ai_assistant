"""
logger_setup.py
Централизованная настройка логирования приложения.
Все модули получают логгер через get_logger(__name__), чтобы в терминале
было видно, из какого компонента пришло сообщение.
"""

import logging
import sys


class ColorFormatter(logging.Formatter):
    """Раскрашивает уровень лога в терминале (если терминал поддерживает ANSI)."""

    COLORS = {
        logging.DEBUG: "\033[90m",     # серый
        logging.INFO: "\033[36m",      # голубой
        logging.WARNING: "\033[33m",   # жёлтый
        logging.ERROR: "\033[31m",     # красный
        logging.CRITICAL: "\033[41m",  # красный фон
    }
    RESET = "\033[0m"

    def format(self, record):
        color = self.COLORS.get(record.levelno, "")
        base = super().format(record)
        if not sys.stdout.isatty():
            return base
        return f"{color}{base}{self.RESET}"


def setup_logging(level: int = logging.INFO) -> None:
    """Вызывается один раз при старте приложения (см. app.py)."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        ColorFormatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)

    # Приглушаем болтливые логи werkzeug (Flask dev server) до WARNING,
    # чтобы не засорять терминал служебными HTTP-строками на каждый запрос.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
