"""HTTP clients: the Studio worker API (bearer token) and presigned blob URLs (no token).

Error messages name the method and API path, or the blob host, never a full
URL: httpx's own exception text carries the URL, so it is never passed on.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import httpx

from .scrub import LOGGER_NAME, url_host

log = logging.getLogger(LOGGER_NAME)

RETRY_PAUSES = (2.0, 4.0, 8.0)  # 3 retries after the first try
CHUNK_BYTES = 1024 * 1024


class TransferError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class ApiError(TransferError):
    """A Studio API call failed (after retries, for network errors and 5xx)."""


class BlobError(TransferError):
    """A presigned GET/PUT failed."""


def _retrying(send: Callable[[], httpx.Response], what: str, pauses, sleep, error_cls):
    """Send, retrying network errors and 5xx; a 4xx comes straight back."""
    pauses = list(pauses)
    while True:
        try:
            response = send()
        except httpx.TransportError as exc:
            problem = f"{what}: network error ({type(exc).__name__})"
            status = None
        except httpx.HTTPError as exc:
            # Not a network fault, so not retried; its text holds the URL, so it is dropped.
            raise error_cls(f"{what}: {type(exc).__name__}") from None
        else:
            if response.status_code < 500:
                return response
            problem = f"{what}: HTTP {response.status_code}"
            status = response.status_code
        if not pauses:
            raise error_cls(problem, status)
        log.warning("%s; retrying", problem)
        sleep(pauses.pop(0))


class StudioApi:
    """The worker endpoints of the Studio API."""

    def __init__(self, base_url: str, token: str, transport: Optional[httpx.BaseTransport] = None,
                 pauses=RETRY_PAUSES, sleep: Callable[[float], None] = time.sleep):
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}", "User-Agent": "pdf2manim-studio-worker"},
            timeout=30.0,
            transport=transport,
        )
        self.pauses = pauses
        self.sleep = sleep

    def close(self) -> None:
        self.client.close()

    def request(self, method: str, path: str, body: Optional[dict] = None,
                params: Optional[dict] = None, retry: bool = True) -> dict:
        what = f"{method} {path}"
        response = _retrying(
            lambda: self.client.request(method, path, json=body, params=params),
            what, self.pauses if retry else (), self.sleep, ApiError,
        )
        if response.status_code >= 400:
            raise ApiError(f"{what}: HTTP {response.status_code} ({_error_sentence(response)})",
                           response.status_code)
        try:
            payload = response.json()
        except ValueError:
            raise ApiError(f"{what}: the reply was not JSON", response.status_code) from None
        if not isinstance(payload, dict):
            raise ApiError(f"{what}: the reply was not a JSON object", response.status_code)
        return payload

    # -- endpoints ---------------------------------------------------------
    def claim(self, worker: dict, max_budget_usd: float) -> dict:
        # Never retried: a claim can commit on the server and lose its reply, and a
        # retry would then take a second job. The worker recovers after a failed claim.
        return self.request("POST", "/api/worker/claim",
                            {"worker": worker, "maxBudgetUsd": max_budget_usd}, retry=False)

    def heartbeat(self, worker: dict) -> None:
        self.request("POST", "/api/worker/heartbeat", {"worker": worker})

    def running_jobs(self) -> list[dict]:
        jobs = self.request("GET", "/api/worker/jobs", params={"status": "running"}).get("jobs")
        return [job for job in jobs or [] if isinstance(job, dict)]

    def job(self, job_id: str) -> dict:
        return self.request("GET", f"/api/worker/jobs/{job_id}")

    def progress(self, job_id: str, body: dict) -> bool:
        reply = self.request("POST", f"/api/worker/jobs/{job_id}/progress", body)
        return reply.get("cancelRequested") is True

    def release_input(self, job_id: str) -> None:
        self.request("POST", f"/api/worker/jobs/{job_id}/release-input", {})

    def upload_target(self, job_id: str, kind: str, size: int) -> dict:
        return self.request("POST", f"/api/worker/jobs/{job_id}/upload", {"kind": kind, "bytes": size})

    def complete(self, job_id: str, body: dict) -> dict:
        return self.request("POST", f"/api/worker/jobs/{job_id}/complete", body)

    def fail(self, job_id: str, cost_usd: float, error: str) -> dict:
        return self.request("POST", f"/api/worker/jobs/{job_id}/fail",
                            {"costUsd": cost_usd, "error": error})


def _error_sentence(response: httpx.Response) -> str:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        error = None
    return str(error)[:200] if error else "no detail"


class BlobClient:
    """Presigned GET/PUT. A separate client, so the bearer token is never sent to blob storage."""

    def __init__(self, transport: Optional[httpx.BaseTransport] = None, pauses=RETRY_PAUSES,
                 sleep: Callable[[float], None] = time.sleep):
        self.client = httpx.Client(timeout=httpx.Timeout(60.0, connect=30.0), transport=transport,
                                   headers={"User-Agent": "pdf2manim-studio-worker"})
        self.pauses = pauses
        self.sleep = sleep

    def close(self) -> None:
        self.client.close()

    def download(self, url: str, destination: Path, max_bytes: int) -> int:
        host = url_host(url)
        log.info("Downloading the PDF from %s", host)
        partial = destination.with_name(destination.name + ".part")

        def send() -> httpx.Response:
            with self.client.stream("GET", url) as response:
                if response.status_code >= 400:
                    return response
                written = 0
                with open(partial, "wb") as handle:
                    for chunk in response.iter_bytes(CHUNK_BYTES):
                        written += len(chunk)
                        if written > max_bytes:
                            raise BlobError(f"The PDF from {host} is larger than {max_bytes} bytes")
                        handle.write(chunk)
                return response

        try:
            response = _retrying(send, f"GET from {host}", self.pauses, self.sleep, BlobError)
            if response.status_code >= 400:
                raise BlobError(f"GET from {host}: HTTP {response.status_code}")
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
        return destination.stat().st_size

    def upload(self, url: str, path: Path, headers: dict, tick: Callable[[], None]) -> None:
        """PUT a file. ``tick`` runs between chunks (it rate-limits itself) and may raise to stop."""
        host = url_host(url)
        size = path.stat().st_size
        send_headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()
                        if str(k).lower() not in {"authorization", "content-length", "host"}}
        send_headers["content-length"] = str(size)
        log.info("Uploading %s (%.1f MB) to %s", path.name, size / 1e6, host)

        def chunks() -> Iterator[bytes]:
            with open(path, "rb") as handle:
                while True:
                    chunk = handle.read(CHUNK_BYTES)
                    if not chunk:
                        return
                    yield chunk
                    tick()

        response = _retrying(
            lambda: self.client.put(url, content=chunks(), headers=send_headers),
            f"PUT to {host}", self.pauses, self.sleep, BlobError,
        )
        if response.status_code >= 400:
            raise BlobError(f"PUT to {host}: HTTP {response.status_code}")


def as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}
