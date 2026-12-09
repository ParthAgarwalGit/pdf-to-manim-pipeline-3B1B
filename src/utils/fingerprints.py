"""Content fingerprints for revision runs.

A revision rebuilds an artifact only when its own inputs changed:

- ``beats_fingerprint``: what a scene says. A scene whose beats are unchanged
  keeps its visual plan.
- ``narration_fingerprint``: spoken text and voice. Unchanged means the TTS
  audio is reused.
- ``visual_fingerprint``: visual plan, beats, timing and render quality.
  Unchanged means the scene code and render are reused.

Fingerprints never include scene ids or indices, which shift whenever scenes
are inserted or removed.
"""

from typing import Dict, Optional


def lexicon_for(text: str, lexicon: Optional[Dict[str, str]]) -> Dict[str, str]:
    """The lexicon entries whose word occurs in ``text`` (case-insensitive)."""
    import re

    return {
        word: say for word, say in (lexicon or {}).items()
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text or "", re.IGNORECASE)
    }


def apply_lexicon(text: str, lexicon: Optional[Dict[str, str]]) -> str:
    """Text as TTS should read it: lexicon words replaced by their respelling."""
    import re

    for word, say in (lexicon or {}).items():
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", say, text, flags=re.IGNORECASE)
    return text


