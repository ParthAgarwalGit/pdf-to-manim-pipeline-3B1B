"""The daily spend ledger, <WORK_DIR>/ledger.json.

Per IST day: ``reserved[jobId] = budget`` at claim, replaced by
``spent[jobId] = actual cost`` when the job ends, on the day of the
reservation (even when the job ends after midnight). Committed = spent + reserved.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

IST = timezone(timedelta(hours=5, minutes=30))


def ist_day(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(IST).date().isoformat()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class LedgerError(ValueError):
    """ledger.json can't be read. The worker stops rather than forget what it spent."""


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.days: dict[str, dict[str, dict[str, float]]] = {}
        if self.path.is_file():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                for day, entry in (payload.get("days") or {}).items():
                    self.days[day] = {
                        "reserved": {k: float(v) for k, v in (entry.get("reserved") or {}).items()},
                        "spent": {k: float(v) for k, v in (entry.get("spent") or {}).items()},
                    }
            except (ValueError, TypeError, AttributeError):
                raise LedgerError(f"{self.path} is not a valid ledger; fix or move it") from None

    def _save(self) -> None:
        write_json_atomic(self.path, {"days": self.days})

    def _day(self, day: str) -> dict[str, dict[str, float]]:
        return self.days.setdefault(day, {"reserved": {}, "spent": {}})

    def spent(self, day: str) -> float:
        return round(sum(self.days.get(day, {}).get("spent", {}).values()), 6)

    def committed(self, day: str) -> float:
        entry = self.days.get(day, {})
        return round(sum(entry.get("spent", {}).values()) + sum(entry.get("reserved", {}).values()), 6)

    def entry_day(self, job_id: str) -> Optional[str]:
        """The day holding this job's reservation or spend, if any."""
        for day, entry in self.days.items():
            if job_id in entry.get("reserved", {}) or job_id in entry.get("spent", {}):
                return day
        return None

    def reserved_jobs(self) -> list[str]:
        """Jobs whose reservation hasn't been settled yet, on any day."""
        return [job_id for entry in self.days.values() for job_id in entry.get("reserved", {})]

    def reserve(self, job_id: str, amount: float, day: str) -> bool:
        """Reserve once; False (and no change) when the job already has an entry on any day."""
        if self.entry_day(job_id) is not None:
            return False
        self._day(day)["reserved"][job_id] = round(float(amount), 6)
        self._save()
        return True

    def settle(self, job_id: str, cost: float, today: str) -> str:
        """Replace the reservation with the actual cost, on the reservation's day."""
        day = self.entry_day(job_id) or today
        entry = self._day(day)
        entry["reserved"].pop(job_id, None)
        entry["spent"][job_id] = round(max(float(cost), 0.0), 6)
        self._save()
        return day
