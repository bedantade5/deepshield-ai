"""Centralized logging configuration for DeepShield AI."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str | int = "INFO",
    log_file: Path | str | None = None,
    fmt: str = _DEFAULT_FORMAT,
) -> logging.Logger:
    """Configure root logger for the `deepshield` namespace.

    Args:
        level: Logging level name (e.g., 'INFO', 'DEBUG') or numeric level.
        log_file: Optional file path to also write logs to disk.
        fmt: Log message format string.

    Returns:
        Configured `deepshield` logger instance.
    """
    resolved_level = (
        getattr(logging, level.upper(), logging.INFO)
        if isinstance(level, str)
        else level
    )

    logger = logging.getLogger("deepshield")
    logger.setLevel(resolved_level)
    logger.propagate = False

    # Clear existing handlers to make repeated configuration idempotent.
    logger.handlers.clear()

    formatter = logging.Formatter(fmt=fmt, datefmt=_DEFAULT_DATEFMT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `deepshield` namespace."""
    if name.startswith("deepshield"):
        return logging.getLogger(name)
    return logging.getLogger(f"deepshield.{name}")
