"""D-ID REST client for the V2 presenter's ``d-id`` provider.

``pipeline_v2.presenter.DIDPresenter`` drives it for one bridge at a time:

    bridge text --POST /talks--> talk id --GET /talks/{id} (poll)--> done
        --> result_url --download--> the bridge clip (video + stock voice)

Safety rules this module enforces:
- The portrait is an explicit public HTTPS image URL of a fictional or
  licensed avatar. Nothing here generates portraits or clones a voice.
- The API key comes from the environment (``DID_API_KEY``, or the older
  ``D_ID_API_KEY``) and is never logged, stored or put in an exception
  message: every string that leaves this module passes through ``redact``.
- The signed ``result_url`` is used for the download only and never stored.

HTTP goes through a small injectable transport (standard library by
default), so the hermetic test suite never reaches the network.
"""

import base64
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple, TypeVar

from src.agents.base import AgentExecutionError, BackoffStrategy, RetryPolicy

logger = logging.getLogger(__name__)

# ── configuration constants ─────────────────────────────────────────────
DID_API_BASE = "https://api.d-id.com"
TALKS_PATH = "/talks"
AUDIOS_PATH = "/audios"
CREDITS_PATH = "/credits"
DID_KEY_ENV_NAMES = ("DID_API_KEY", "D_ID_API_KEY")  # documented name, then legacy alias
DEFAULT_VOICE_ID = "en-US-JennyNeural"  # Microsoft stock voice; no cloning
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_MAX_POLL_ATTEMPTS = 120          # 10 minutes per scene at the default interval
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0   # one API call
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 300.0  # one clip download
DEFAULT_MAX_ESTIMATED_SECONDS = 600.0    # narration budget per run (spend cap)
WORDS_PER_SECOND = 2.5                   # ~150 wpm, for the budget estimate
AVATAR_DIRNAME = "avatar"
REPORT_FILENAME = "did_avatar.json"

# Error codes. Transient ones are retried with the agent's backoff policy.
RATE_LIMITED = "DID_RATE_LIMITED"
SERVER_ERROR = "DID_SERVER_ERROR"
NETWORK_ERROR = "DID_NETWORK_ERROR"
UNAUTHORIZED = "DID_UNAUTHORIZED"
INSUFFICIENT_CREDITS = "DID_INSUFFICIENT_CREDITS"
BAD_REQUEST = "DID_BAD_REQUEST"
BAD_RESPONSE = "DID_BAD_RESPONSE"
TALK_FAILED = "DID_TALK_FAILED"
TIMEOUT = "DID_TIMEOUT"
MISSING_API_KEY = "MISSING_API_KEY"
INVALID_IMAGE_URL = "INVALID_AVATAR_IMAGE_URL"
BUDGET_EXCEEDED = "AVATAR_BUDGET_EXCEEDED"
TRANSIENT_ERRORS = [RATE_LIMITED, SERVER_ERROR, NETWORK_ERROR]
# Failures that would repeat for every scene: stop calling D-ID for the run.
RUN_FATAL_ERRORS = {UNAUTHORIZED, INSUFFICIENT_CREDITS}

PENDING_STATUSES = {"created", "started", "queued", "processing"}
FAILED_STATUSES = {"error", "rejected"}


# ── secrets and inputs ──────────────────────────────────────────────────

def resolve_did_api_key(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The D-ID key from ``DID_API_KEY``, falling back to ``D_ID_API_KEY``."""
    env = os.environ if environ is None else environ
    for name in DID_KEY_ENV_NAMES:
        value = (env.get(name) or "").strip()
        if value:
            return value
    return None


_AUTH_HEADER = re.compile(r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?)(?:basic|bearer)?\s*[^\s,;'\"}]+")
_AUTH_SCHEME = re.compile(r"(?i)\b(basic|bearer)\s+[A-Za-z0-9+/=._:\-]{8,}")
_URL_QUERY = re.compile(r"(https?://[^\s?#'\"]+)\?[^\s'\"]*")


def redact(text: Any, secrets: Iterable[Optional[str]] = ()) -> str:
    """``text`` with keys, auth headers and signed URL query strings removed.

    Each secret is removed verbatim, base64-encoded, URL-quoted and per
    ``:``-separated part (a D-ID key is ``<base64 user>:<secret>``).
    """
    out = str(text)
    forms = set()
    for secret in secrets:
        if not secret:
            continue
        forms.update({
            secret,
            base64.b64encode(secret.encode("utf-8")).decode("ascii"),
            urllib.parse.quote(secret, safe=""),
        })
        forms.update(part for part in secret.split(":") if len(part) >= 8)
    for form in sorted(forms, key=len, reverse=True):
        out = out.replace(form, "[REDACTED]")
    out = _AUTH_HEADER.sub(r"\1[REDACTED]", out)
    out = _AUTH_SCHEME.sub(r"\1 [REDACTED]", out)
    return _URL_QUERY.sub(r"\1?[REDACTED]", out)


def validate_avatar_image_url(url: Optional[str]) -> str:
    """The portrait URL, or ValueError saying why it cannot be used.

    D-ID fetches the image itself, so it must be publicly reachable over
    HTTPS. Credentials in the URL are refused (they would be stored).
    """
    if not url or not str(url).strip():
        raise ValueError(
            "--avatar-image-url is required for the did-avatar backend: a public HTTPS URL "
            "of a fictional or licensed portrait."
        )
    value = str(url).strip()
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"The avatar image URL must use https:// (got {parsed.scheme or 'no scheme'}).")
    if not parsed.hostname:
        raise ValueError("The avatar image URL has no host.")
    if parsed.username or parsed.password:
        raise ValueError("The avatar image URL must not contain credentials.")
    if parsed.hostname in {"localhost", "127.0.0.1", "::1"} or parsed.hostname.endswith(".local"):
        raise ValueError("The avatar image URL must be publicly reachable, not a local address.")
    return value


def display_url(url: Optional[str]) -> str:
    """A URL safe to store: no query string or fragment (they may be signed)."""
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    return urllib.parse.urlunparse(parsed._replace(query="", fragment=""))


def estimate_seconds(text: str) -> float:
    return len((text or "").split()) / WORDS_PER_SECOND


# ── errors and transport ────────────────────────────────────────────────

class DIDAPIError(AgentExecutionError):
    """A D-ID call failed. Messages are already redacted."""


Transport = Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, bytes]]


def urllib_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Tuple[int, bytes]:
    """Standard-library HTTP: returns (status, body); HTTP errors are statuses."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() or b""
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise DIDAPIError(NETWORK_ERROR, f"Network error calling D-ID: {type(exc).__name__}: {reason}")


def _error_summary(body: bytes) -> str:
    """D-ID's ``{kind, description}`` error body, shortened."""
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return body.decode("utf-8", "replace").strip()[:200]
    if isinstance(data, dict):
        kind = data.get("kind") or data.get("error") or ""
        description = data.get("description") or data.get("message") or ""
        if isinstance(kind, dict):
            kind, description = kind.get("kind", ""), kind.get("description", description)
        text = ": ".join(str(p) for p in (kind, description) if p)
        return (text or json.dumps(data))[:300]
    return str(data)[:300]


def default_retry_policy() -> RetryPolicy:
    """Transient D-ID failures are retried with exponential backoff."""
    return RetryPolicy(
        max_attempts=4,
        backoff_strategy=BackoffStrategy.EXPONENTIAL,
        base_delay_seconds=2.0,
        max_delay_seconds=30.0,
        retryable_errors=list(TRANSIENT_ERRORS),
    )


T = TypeVar("T")


def execute_with_retry(call: Callable[[], T], policy: RetryPolicy, label: str) -> T:
    """Run ``call``, retrying failures whose ``error_code`` the policy lists as retryable."""
    for attempt in range(max(1, policy.max_attempts)):
        try:
            return call()
        except Exception as exc:
            code = getattr(exc, "error_code", None)
            last = attempt >= policy.max_attempts - 1
            if last or code is None or code not in policy.retryable_errors:
                raise
            if policy.backoff_strategy == BackoffStrategy.EXPONENTIAL:
                delay = policy.base_delay_seconds * 2 ** attempt
            elif policy.backoff_strategy == BackoffStrategy.LINEAR:
                delay = policy.base_delay_seconds * (attempt + 1)
            else:
                delay = policy.base_delay_seconds
            delay = min(delay, policy.max_delay_seconds)
            logger.warning("%s failed with %s; retrying in %.1fs.", label, code, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


class DIDClient:
    """Minimal D-ID REST client. Every request goes through ``transport``."""

    def __init__(
        self,
        api_key: str,
        transport: Optional[Transport] = None,
        retry_policy: Optional[RetryPolicy] = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
        base_url: str = DID_API_BASE,
    ):
        if not api_key:
            raise ValueError("A D-ID API key is required.")
        self._api_key = api_key
        self._transport = transport or urllib_transport
        self.retry_policy = retry_policy or default_retry_policy()
        self.request_timeout = request_timeout
        self.download_timeout = download_timeout
        self.base_url = base_url.rstrip("/")

    def __repr__(self) -> str:  # never show the key
        return f"DIDClient(base_url={self.base_url!r})"

    def _redact(self, text: Any) -> str:
        return redact(text, [self._api_key])

    def _headers(self) -> Dict[str, str]:
        return {
            # D-ID Basic auth takes the key exactly as issued.
            "Authorization": f"Basic {self._api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _once(
        self,
        method: str,
        path: str,
        payload: Optional[dict],
        raw_body: Optional[bytes] = None,
        content_type: Optional[str] = None,
    ) -> Any:
        body = raw_body if raw_body is not None else (
            json.dumps(payload).encode("utf-8") if payload is not None else None
        )
        headers = self._headers()
        if content_type:
            headers["Content-Type"] = content_type
        try:
            status, raw = self._transport(method, self.base_url + path, headers, body, self.request_timeout)
        except DIDAPIError as exc:
            raise DIDAPIError(exc.error_code, self._redact(exc.message))
        if 200 <= status < 300:
            try:
                return json.loads(raw.decode("utf-8")) if raw else {}
            except (ValueError, UnicodeDecodeError):
                raise DIDAPIError(BAD_RESPONSE, f"D-ID {method} {path} returned non-JSON (HTTP {status}).")
        summary = self._redact(_error_summary(raw))
        if status == 429:
            code = RATE_LIMITED
        elif status >= 500:
            code = SERVER_ERROR
        elif status in (401, 403):
            code = UNAUTHORIZED
        elif status == 402:
            code = INSUFFICIENT_CREDITS
        else:
            code = BAD_REQUEST
        raise DIDAPIError(code, f"D-ID {method} {path} failed with HTTP {status}: {summary}")

    def _call(self, method: str, path: str, payload: Optional[dict] = None) -> Any:
        return execute_with_retry(
            lambda: self._once(method, path, payload), self.retry_policy, f"D-ID {method} {path.split('/tlk_')[0]}",
        )

    def create_talk(self, image_url: str, text: str, voice_id: str = DEFAULT_VOICE_ID) -> str:
        data = self._call("POST", TALKS_PATH, {
            "source_url": image_url,
            "script": {
                "type": "text",
                "input": text,
                "provider": {"type": "microsoft", "voice_id": voice_id},
            },
            # Paste the animated face back onto the full portrait.
            "config": {"stitch": True},
        })
        talk_id = (data or {}).get("id") if isinstance(data, dict) else None
        if not talk_id:
            raise DIDAPIError(BAD_RESPONSE, "D-ID accepted the talk but returned no id.")
        return str(talk_id)

    def upload_audio(self, path: Path) -> str:
        """Upload narration audio; returns the D-ID-hosted URL a talk can use."""
        path = Path(path)
        boundary = "----pdf2manim" + uuid.uuid4().hex
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; "
            f"filename=\"{path.name}\"\r\nContent-Type: audio/mpeg\r\n\r\n"
        ).encode("utf-8") + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")
        data = execute_with_retry(
            lambda: self._once("POST", AUDIOS_PATH, None, raw_body=body,
                               content_type=f"multipart/form-data; boundary={boundary}"),
            self.retry_policy, f"D-ID POST {AUDIOS_PATH}",
        )
        url = (data or {}).get("url") if isinstance(data, dict) else None
        if not url:
            raise DIDAPIError(BAD_RESPONSE, "D-ID accepted the audio but returned no URL.")
        return str(url)

    def create_talk_from_audio(self, image_url: str, audio_url: str) -> str:
        """A talk lip-synced to uploaded narration (the pipeline's own voice)."""
        data = self._call("POST", TALKS_PATH, {
            "source_url": image_url,
            "script": {"type": "audio", "audio_url": audio_url},
            "config": {"stitch": True},
        })
        talk_id = (data or {}).get("id") if isinstance(data, dict) else None
        if not talk_id:
            raise DIDAPIError(BAD_RESPONSE, "D-ID accepted the talk but returned no id.")
        return str(talk_id)

    def wait_and_download(
        self,
        talk_id: str,
        dest: Path,
        poll_interval_seconds: float,
        max_poll_attempts: int,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Tuple[Dict[str, Any], int]:
        """Poll a talk until done, then download it. Returns (status, polls).

        Raises DIDAPIError (with ``talk_id`` and ``polls`` set) on a rejected,
        failed or timed-out talk.
        """
        polls = 0
        status: Dict[str, Any] = {}
        for polls in range(1, max(1, int(max_poll_attempts)) + 1):
            try:
                status = self.get_talk(talk_id)
            except DIDAPIError as exc:
                exc.talk_id, exc.polls = talk_id, polls
                raise
            state = str(status.get("status", "")).lower()
            if state == "done":
                result_url = status.get("result_url")
                if not result_url:
                    error = DIDAPIError(BAD_RESPONSE, "D-ID reported the talk done without a result URL.")
                    error.talk_id, error.polls = talk_id, polls
                    raise error
                self.download(str(result_url), Path(dest))
                return status, polls
            if state in FAILED_STATUSES:
                detail = status.get("error") or status.get("result") or {}
                summary = _error_summary(json.dumps(detail).encode("utf-8")) if detail else state
                error = DIDAPIError(TALK_FAILED, f"D-ID talk {state}: {self._redact(summary)}")
                error.talk_id, error.polls = talk_id, polls
                raise error
            if polls < max_poll_attempts:
                sleep(poll_interval_seconds)
        error = DIDAPIError(
            TIMEOUT,
            f"D-ID talk not done after {max_poll_attempts} polls "
            f"({poll_interval_seconds:g}s apart); last status: {status.get('status', 'unknown')}.",
        )
        error.talk_id, error.polls = talk_id, polls
        raise error

    def get_talk(self, talk_id: str) -> Dict[str, Any]:
        data = self._call("GET", f"{TALKS_PATH}/{urllib.parse.quote(talk_id, safe='')}")
        if not isinstance(data, dict):
            raise DIDAPIError(BAD_RESPONSE, "D-ID returned an unexpected talk status.")
        return data

    def remaining_credits(self) -> Optional[int]:
        data = self._call("GET", CREDITS_PATH)
        value = data.get("remaining") if isinstance(data, dict) else None
        return int(value) if isinstance(value, (int, float)) else None

    def download(self, url: str, dest: Path) -> Path:
        """Fetch the finished clip. The signed URL gets no Authorization header."""

        def once() -> bytes:
            try:
                status, raw = self._transport("GET", url, {"Accept": "*/*"}, None, self.download_timeout)
            except DIDAPIError as exc:
                raise DIDAPIError(exc.error_code, self._redact(exc.message))
            if status == 429:
                raise DIDAPIError(RATE_LIMITED, f"Clip download rate-limited (HTTP {status}).")
            if status >= 500:
                raise DIDAPIError(SERVER_ERROR, f"Clip download failed (HTTP {status}).")
            if not 200 <= status < 300 or not raw:
                raise DIDAPIError(BAD_RESPONSE, f"Clip download failed (HTTP {status}, {len(raw)} bytes).")
            return raw

        raw = execute_with_retry(once, self.retry_policy, "D-ID clip download")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(raw)
        tmp.replace(dest)
        return dest
