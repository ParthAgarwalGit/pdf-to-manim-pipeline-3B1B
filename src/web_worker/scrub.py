"""Keep secrets, URLs and local paths out of logs and out of what the site shows.

Two levels:
- ``for_log``: secrets become ``[redacted]`` and every URL keeps only its scheme
  and host (a presigned URL's query string is a credential). Local paths stay;
  the log is on this PC.
- ``for_user``: the same, plus absolute paths become their file name, URLs keep
  only the host, whitespace is collapsed and the text is capped at 300 chars.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional
from urllib.parse import urlsplit

USER_TEXT_LIMIT = 300
LOGGER_NAME = "pdf2manim.web_worker"

_URL = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>()\[\]{}]+")
# C:\a\b or C:/a/b, and UNC \\server\share\...
_WINDOWS_PATH = re.compile(r"(?:\b[A-Za-z]:[\\/]|\\\\[^\\\s]+\\)[^\s'\"<>|]*")
# /a/b (two or more segments), not part of a word, URL or relative path
_POSIX_PATH = re.compile(r"(?<![\w.~:/\\-])/(?:[^\s/'\"<>|]+/)+[^\s/'\"<>|]*")
# What is left of a Windows path that held a space: Files\ffmpeg\bin\ffmpeg.exe
_BACKSLASH_PATH = re.compile(r"[^\s'\"<>|\\]*(?:\\[^\s'\"<>|\\]*)+")


def scrub_secrets(text: str, secrets: Iterable[str]) -> str:
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    return text


def url_host(url: str) -> str:
    try:
        return urlsplit(url).hostname or "an unknown host"
    except ValueError:
        return "an unknown host"


def for_log(text: str, secrets: Iterable[str] = ()) -> str:
    # URLs first: a secret scrubbed inside a URL would cut the URL match short.
    def short(match: re.Match) -> str:
        try:
            parts = urlsplit(match.group(0))
            return f"{parts.scheme}://{parts.hostname or '?'}/..."
        except ValueError:
            return "[url]"

    return scrub_secrets(_URL.sub(short, text), secrets)


def _last_part(path: str) -> str:
    parts = [part for part in re.split(r"[\\/]+", path) if part]
    return parts[-1] if parts else ""


def for_user(text: Optional[str], secrets: Iterable[str] = ()) -> str:
    text = _URL.sub(lambda m: url_host(m.group(0)), text or "")
    text = scrub_secrets(text, secrets)
    text = _WINDOWS_PATH.sub(lambda m: _last_part(m.group(0)), text)
    text = _POSIX_PATH.sub(lambda m: _last_part(m.group(0)), text)
    text = _BACKSLASH_PATH.sub(lambda m: _last_part(m.group(0)), text)
    text = " ".join(text.split())
    if len(text) > USER_TEXT_LIMIT:
        text = text[: USER_TEXT_LIMIT - 1].rstrip() + "…"
    return text


class ScrubbingFormatter(logging.Formatter):
    """Formats the whole record, traceback included, then scrubs it."""

    def __init__(self, secrets: Callable[[], Iterable[str]]):
        super().__init__("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        return for_log(super().format(record), self._secrets())


def setup_logging(work_dir: Path, secrets: Callable[[], Iterable[str]]) -> logging.Logger:
    """The worker logger: stdout and <WORK_DIR>/worker.log, never the root logger."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    formatter = ScrubbingFormatter(secrets)
    work_dir.mkdir(parents=True, exist_ok=True)
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(work_dir / "worker.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    # httpx logs every request with its full URL at INFO.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logger


def close_logging() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def failure_text(log_path: Path, secrets: Iterable[str] = (), start: int = 0) -> Optional[str]:
    """The user-facing reason from a pipeline log: the last ``Message:`` line, else the last ``Error:``."""
    try:
        with open(log_path, "rb") as handle:
            handle.seek(start)
            raw = handle.read()
    except OSError:
        return None
    message = error = None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        found = re.match(r"\s*Message:\s*(.*\S)", line)
        if found:
            message = found.group(1)
            continue
        found = re.match(r"\s*Error:\s*(.*\S)", line)
        if found:
            error = found.group(1)
    chosen = message or error
    return for_user(chosen, secrets) if chosen else None
