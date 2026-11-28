"""Verify application log destinations and rotation at process startup."""

import os
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("style", ["minimal", "compact"])
def test_process_logs_rotate_and_filter_independently(
    tmp_path: Path, style: str
) -> None:
    """Exercise process isolation, repeated setup, levels, and file rollover.

    Parameters
    ----------
    tmp_path
        Directory that stands in for the service's persistent log volume.
    style
        Minifly console layout to verify.
    """
    path = tmp_path / "worker.log"
    with path.open("wb") as previous:
        previous.truncate(10 * 1024**2)
    script = """
from loguru import logger as external
from inference_server.logger import configure_logging, logger

configure_logging("worker")
configure_logging("worker")
logger.debug("file-only")
logger.warning("both-outputs <image>")
external.warning("external-message")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "INFERENCE_LOG_DIR": str(tmp_path),
            "INFERENCE_CONSOLE_LOG_LEVEL": "INFO",
            "INFERENCE_CONSOLE_LOG_FORMAT": style,
            "INFERENCE_FILE_LOG_LEVEL": "DEBUG",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr.count("both-outputs") == 1
    assert "file-only" not in result.stderr
    assert "external-message" in result.stderr
    console = re.sub(r"\x1b\[[0-9;]*m", "", result.stderr)
    if style == "minimal":
        assert re.search(
            r"\d\d:\d\d:\d\d \[WARN\] \[worker\] both-outputs <image> \(<string>:\d+\)",
            console,
        )
    else:
        assert re.search(
            r"\d\d:\d\d:\d\d \| WARNING  \| \[worker\] <string>:\d+ - both-outputs <image>",
            console,
        )
    contents = path.read_text(encoding="utf-8")
    assert contents.count("both-outputs") == contents.count("file-only") == 1
    assert "external-message" not in contents
    assert "\x1b" not in contents
    assert re.search(
        r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \| WARNING  \| "
        r"inference-server:worker \| __main__:<module>:\d+ - both-outputs <image>",
        contents,
    )
    (archive,) = tmp_path.glob("worker.*.log.zip")
    with ZipFile(archive) as rotated:
        (entry,) = rotated.infolist()
        assert entry.file_size == 10 * 1024**2
