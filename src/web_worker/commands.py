"""Job options to fixed CLI arguments. No free text from a user ever reaches the CLI."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

JOB_ID = re.compile(r"j[a-z2-7]{20}")

MODES = ("brief", "deep")
VOICES = {"female": "Sulafat", "male": "Charon"}
AUDIENCES = {"high-school": "high school", "undergraduate": "undergraduate", "graduate": "graduate"}
TARGET_MINUTES = {"brief": (3, 5, 8), "deep": (15, 20, 30)}

CLI_ENTRY = "from src.cli import main; main()"
FIXED_CONVERT_ARGS = ("--quality", "high")
TIMEOUT_ARGS = ("--preview-timeout", "900", "--render-timeout", "3600")


class OptionError(ValueError):
    """The job's options or budget are outside the allowlist."""


def valid_job_id(value: Any) -> bool:
    return isinstance(value, str) and JOB_ID.fullmatch(value) is not None


def job_budget(job: dict, max_job_budget_usd: float) -> float:
    """min(job.budgetUsd, MAX_JOB_BUDGET_USD); raises OptionError for a missing or bad budget."""
    budget = job.get("budgetUsd")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not budget >= 0.01:
        raise OptionError("budgetUsd")
    return round(min(float(budget), float(max_job_budget_usd)), 2)


def money(value: float) -> str:
    return f"{value:g}"


def _choice(options: dict, name: str, allowed) -> Any:
    value = options.get(name)
    if not isinstance(value, str) or value not in allowed:
        raise OptionError(name)
    return value


def _flag(options: dict, name: str) -> bool:
    value = options.get(name)
    if not isinstance(value, bool):
        raise OptionError(name)
    return value


def option_args(options: Any) -> tuple[list[str], list[str]]:
    """The CLI arguments for a job's options, after the allowlist check: (base, extras)."""
    if not isinstance(options, dict):
        raise OptionError("options")
    mode = _choice(options, "mode", MODES)
    voice = _choice(options, "voice", VOICES)
    audience = _choice(options, "audience", AUDIENCES)
    presenter = _flag(options, "presenter")
    object_shots = _flag(options, "objectShots")
    minutes = options.get("targetMinutes")
    if minutes is not None:
        if (isinstance(minutes, bool) or not isinstance(minutes, (int, float))
                or minutes not in TARGET_MINUTES[mode]):
            raise OptionError("targetMinutes")
    base = ["--mode", mode, *FIXED_CONVERT_ARGS, "--voice", VOICES[voice],
            "--audience", AUDIENCES[audience]]
    extras: list[str] = []
    if presenter:
        extras += ["--presenter", "gemini", "--approve-bridges"]
        if voice == "male":
            extras += ["--presenter-persona", "male"]
    if object_shots:
        extras += ["--object-shots", "auto", "--render-workers", "2"]
    if minutes is not None:
        extras += ["--target-minutes", str(int(minutes))]
    return base, extras


@dataclass
class CommandBuilder:
    """Builds the pipeline commands. Tests swap ``prefix`` for a fake pipeline script."""

    prefix: list[str] = field(default_factory=lambda: [sys.executable, "-c", CLI_ENTRY])

    def convert(self, job_dir: Path, options: Any, budget: float) -> list[str]:
        base, extras = option_args(options)
        return [
            *self.prefix, "convert", str(job_dir / "input.pdf"), "-o", str(job_dir / "runs"),
            *base, "--max-cost", money(budget), *TIMEOUT_ARGS, *extras,
        ]

    def resume(self, run_dir: Path, budget: float) -> list[str]:
        return [*self.prefix, "resume", str(run_dir), "--max-cost", money(budget)]


def describe(options: Optional[dict]) -> str:
    """A short log line for validated options."""
    if not isinstance(options, dict):
        return "?"
    extras = [name for name in ("presenter", "objectShots") if options.get(name) is True]
    minutes = options.get("targetMinutes")
    return " ".join(str(part) for part in [
        options.get("mode"), options.get("voice"), options.get("audience"),
        f"{minutes} min" if minutes else None, *extras,
    ] if part)
