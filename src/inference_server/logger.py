"""Configure isolated Loguru console and file sinks for each service process."""

from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

from loguru._logger import Core, Logger

if TYPE_CHECKING:
    from loguru import Logger as LoguruLogger
    from loguru import Record


# Loguru 0.7 exposes its default logger publicly but constructs independent
# loggers through Core. An isolated core leaves third-party sinks intact.
logger = cast(
    "LoguruLogger",
    Logger(
        core=Core(),
        exception=None,
        depth=0,
        record=False,
        lazy=False,
        colors=False,
        raw=False,
        capture=True,
        patchers=[],
        extra={},
    ),
)
atexit.register(logger.remove)


def _minimal_format(record: Record) -> str:
    """Build the inline console format with Minifly's short warning label.

    Parameters
    ----------
    record
        Event being formatted by Loguru.

    Returns
    -------
    str
        Colorized template including the exception traceback.
    """
    level = "WARN" if record["level"].name == "WARNING" else "{level}"
    return (
        "<green>{time:HH:mm:ss}</green> "
        f"<level>[{level}]</level> <magenta>[{{extra[role]}}]</magenta> "
        "<level>{message}</level> <cyan>({file.name}:{line})</cyan>\n{exception}"
    )


def configure_logging(role: str) -> None:
    """Install Minifly-style sinks for one service process.

    Parameters
    ----------
    role
        Component tag and basename of the log file in INFERENCE_LOG_DIR.

    Raises
    ------
    OSError
        The configured log directory or file cannot be opened.
    ValueError
        A configured level is not a Loguru level.
    """
    logger.remove()
    logger.configure(extra={"role": role})
    style = os.getenv("INFERENCE_CONSOLE_LOG_FORMAT", "minimal").strip().lower()
    compact = (
        "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
        "<magenta>[{extra[role]}]</magenta> <cyan>{file.name}:{line}</cyan> - "
        "<level>{message}</level>"
    )
    logger.add(
        sys.stderr,
        level=os.getenv("INFERENCE_CONSOLE_LOG_LEVEL", "INFO").upper(),
        format=compact if style == "compact" else _minimal_format,
        colorize=True,
        diagnose=False,
        backtrace=False,
    )
    if directory := os.getenv("INFERENCE_LOG_DIR"):
        logger.add(
            Path(directory) / f"{role}.log",
            level=os.getenv("INFERENCE_FILE_LOG_LEVEL", "DEBUG").upper(),
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
                "inference-server:{extra[role]} | {name}:{function}:{line} - {message}"
            ),
            rotation="10 MiB",
            retention=5,
            compression="zip",
            encoding="utf-8",
            enqueue=True,
            colorize=False,
            diagnose=False,
            backtrace=False,
        )
