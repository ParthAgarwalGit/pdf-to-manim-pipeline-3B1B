"""The D-ID REST client's input checks and secret handling.

Its talk / poll / download flow is exercised through the V2 ``d-id``
presenter in tests/test_v2_presenter.py.
"""

import pytest

from src.agents.did_avatar_renderer import (
    DIDClient,
    redact,
    resolve_did_api_key,
    validate_avatar_image_url,
)


KEY = "cGFydGhAZXhhbXBsZS5jb20:SuperSecretValue123456"


KEY_PARTS = KEY.split(":")


IMAGE = "https://example.com/avatars/professor.jpg"
SIGNED = "https://d-id-talks.s3.amazonaws.com/clips/"
SIGNATURE = "Signature=abcSIG123"


def _assert_no_secret(text: str):
    for secret in (KEY, *KEY_PARTS, SIGNATURE):
        assert secret not in text


class TestInputs:

    def test_key_comes_from_documented_name_then_alias(self):
        assert resolve_did_api_key({"DID_API_KEY": "a"}) == "a"
        assert resolve_did_api_key({"D_ID_API_KEY": "b"}) == "b"
        assert resolve_did_api_key({"DID_API_KEY": "a", "D_ID_API_KEY": "b"}) == "a"
        assert resolve_did_api_key({"DID_API_KEY": "  "}) is None
        assert resolve_did_api_key({}) is None

    @pytest.mark.parametrize("url", [
        None, "", "http://example.com/a.jpg", "ftp://example.com/a.jpg", "https:///a.jpg",
        "https://user:pw@example.com/a.jpg", "https://localhost/a.jpg", "professor.jpg",
    ])
    def test_unusable_image_urls_are_rejected(self, url):
        with pytest.raises(ValueError):
            validate_avatar_image_url(url)

    def test_public_https_url_is_accepted(self):
        assert validate_avatar_image_url(f" {IMAGE} ") == IMAGE


class TestSecrets:

    def test_redact_removes_every_form_of_the_key(self):
        import base64
        import urllib.parse

        text = (
            f"key={KEY} b64={base64.b64encode(KEY.encode()).decode()} "
            f"q={urllib.parse.quote(KEY, safe='')} user={KEY_PARTS[0]} secret={KEY_PARTS[1]} "
            "Authorization: Basic abcdefgh12345 Bearer zzzzzzzzzzzz "
            f"url={SIGNED}x.mp4?{SIGNATURE}"
        )
        out = redact(text, [KEY])
        _assert_no_secret(out)
        assert "abcdefgh12345" not in out and "zzzzzzzzzzzz" not in out
        assert f"{SIGNED}x.mp4?[REDACTED]" in out

    def test_client_requires_a_key(self):
        with pytest.raises(ValueError):
            DIDClient("")
