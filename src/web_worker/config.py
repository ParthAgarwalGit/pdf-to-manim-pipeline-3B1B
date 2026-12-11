"""Worker settings from worker.env, and the pipeline keys from keys.env."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from dotenv import dotenv_values

DEFAULT_CONFIG = Path("C:/Users/Parth/Documents/3B1B/worker.env")
DEFAULT_WORK_DIR = Path("C:/Users/Parth/Documents/3B1B/output/web_jobs")
# The checkout this package was loaded from, unless REPO_DIR names another one.
DEFAULT_REPO_DIR = Path(__file__).resolve().parents[2]

# keys.env values shorter than this are settings (FLAG=1), not secrets worth scrubbing.
MIN_SECRET_LENGTH = 8


class ConfigError(ValueError):
    """worker.env is missing or incomplete. Messages never quote a value."""


@dataclass
class WorkerConfig:
    studio_url: str
    token: str
    work_dir: Path = DEFAULT_WORK_DIR
    daily_cap_usd: float = 60.0
    max_job_budget_usd: float = 30.0
    repo_dir: Path = DEFAULT_REPO_DIR
    keys_env: Path = field(default_factory=lambda: DEFAULT_CONFIG.parent / "keys.env")
    python: str = sys.executable
    # Timing (seconds). Tests shrink these.
    claim_interval: float = 45.0
    progress_interval: float = 30.0
    heartbeat_after: float = 60.0
    poll_interval: float = 1.0
    # The smallest job budget (brief); below this much room the worker pauses.
    min_job_budget_usd: float = 4.0

    def keys(self) -> dict[str, str]:
        """The pipeline keys, read fresh for each job; empty when keys.env is absent."""
        if not self.keys_env.is_file():
            return {}
        return {name: value for name, value in dotenv_values(self.keys_env).items() if value}

    def secrets(self) -> list[str]:
        """Every value that must never reach a log line or the site."""
        values = [self.token] if self.token else []
        values += [value for value in self.keys().values() if len(value) >= MIN_SECRET_LENGTH]
        return values


def load_config(path: Path) -> WorkerConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    values = {name: (value or "").strip() for name, value in dotenv_values(path).items()}
    studio_url = values.get("STUDIO_URL", "").rstrip("/")
    token = values.get("WORKER_TOKEN", "")
    if not studio_url:
        raise ConfigError(f"STUDIO_URL is missing from {path.name}")
    if not token:
        raise ConfigError(f"WORKER_TOKEN is missing from {path.name}")
    parts = urlsplit(studio_url)
    local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ConfigError("STUDIO_URL must be an https:// address (http only for localhost)")
    keys_env = values.get("KEYS_ENV") or os.environ.get("KEYS_ENV") or str(path.parent / "keys.env")
    return WorkerConfig(
        studio_url=studio_url,
        token=token,
        work_dir=Path(values.get("WORK_DIR") or DEFAULT_WORK_DIR),
        daily_cap_usd=_number(values, "DAILY_CAP_USD", 60.0),
        max_job_budget_usd=_number(values, "MAX_JOB_BUDGET_USD", 30.0),
        repo_dir=Path(values.get("REPO_DIR") or DEFAULT_REPO_DIR),
        keys_env=Path(keys_env),
    )


def _number(values: dict[str, str], name: str, default: float) -> float:
    raw = values.get(name)
    if not raw:
        return default
    try:
        number = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if number <= 0:
        raise ConfigError(f"{name} must be above zero")
    return number


def subprocess_env(config: WorkerConfig, keys: Optional[dict[str, str]] = None) -> dict[str, str]:
    """The pipeline's environment: this process's, plus keys.env, never the worker token."""
    env = dict(os.environ)
    env.pop("WORKER_TOKEN", None)
    env.update(config.keys() if keys is None else keys)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env
