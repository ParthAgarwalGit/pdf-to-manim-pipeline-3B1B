"""Provider clients the V2 pipeline (``src.pipeline_v2``) calls.

- ``gemini_presenter``: the Gemini Omni on-camera presenter engine.
- ``did_avatar_renderer``: the D-ID REST client for the consented avatar presenter.
- ``tts_agent``: OpenAI text-to-speech, for ``--tts-provider openai``.
- ``professor_input_interpreter``: the rule-based reading of a professor's brief.
- ``base``: the retry policy and error types they share.
"""

from .base import Agent, AgentInput, AgentOutput, RetryPolicy

__all__ = [
    "Agent",
    "AgentInput",
    "AgentOutput",
    "RetryPolicy",
]
