"""Static safety checks for generated Manim code (``pipeline_v2.static_verifier`` extends them)."""

from src.manim_verifier.models import VerificationIssue, VerificationReport
from src.manim_verifier.static_verifier import StaticManimVerifier

__all__ = [
    "StaticManimVerifier",
    "VerificationIssue",
    "VerificationReport",
]
