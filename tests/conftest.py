"""Global pytest configuration: a fresh cost tracker per test and keyless defaults."""

import pytest


@pytest.fixture(autouse=True)
def _reset_cost_tracker():
    """The OpenAI TTS agent meters calls on a process-wide CostTracker; start each test at zero."""
    from src.utils.cost_tracker import CostTracker

    CostTracker.reset_instance()
    yield


# ---------------------------------------------------------------------------
# API-key isolation (hermetic default lane)
# ---------------------------------------------------------------------------
# src/cli.py calls load_dotenv() at IMPORT time, so the moment test_cli is
# collected real provider keys into the whole
# pytest process. Any test that doesn't explicitly clear them then takes the
# live-provider path — slow (~11 min), costs real money, and flakes on
# non-deterministic LLM output. This fixture makes the default lane hermetic:
# every test starts keyless unless it is explicitly marked @pytest.mark.live_api
# (those legitimately need credentials and are excluded from the default sweep).
# Tests that exercise a "key present" branch set their own key via monkeypatch
# in the test body, which runs after this fixture.

@pytest.fixture(autouse=True)
def _isolate_api_keys(request, monkeypatch):
    """Strip real provider API keys for every non-live_api test."""
    if request.node.get_closest_marker("live_api"):
        return
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DID_API_KEY", raising=False)
    monkeypatch.delenv("D_ID_API_KEY", raising=False)
