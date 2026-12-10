"""Signed consent and vendor verification for a professor's likeness (``src.schemas.professor_profile``)."""

import pytest

from src.schemas.professor_profile import ConsentError, ProfessorProfile, require_consent


PROFILE = {
    "name": "Prof. Ada",
    "consent": {"statement": "I consent to an AI likeness of me presenting my lectures.",
                "signed_by": "Ada", "signed_at": "2026-11-01"},
    "voice": {"provider": "elevenlabs", "id": "voice_123", "verified": True},
    "avatar": {"provider": "heygen", "id": "avatar_456", "verified": False},
}


class TestConsent:

    def test_require_consent(self):
        profile = ProfessorProfile.model_validate(PROFILE)
        assert require_consent(profile, "voice", "elevenlabs").id == "voice_123"
        with pytest.raises(ConsentError, match="identity verification"):
            require_consent(profile, "avatar", "heygen")
        with pytest.raises(ConsentError, match="no openai voice"):
            require_consent(profile, "voice", "openai")
        with pytest.raises(ConsentError, match="profile"):
            require_consent(None, "voice", "elevenlabs")
        unsigned = ProfessorProfile(name="X")
        with pytest.raises(ConsentError, match="consent statement"):
            require_consent(unsigned, "voice", "elevenlabs")
