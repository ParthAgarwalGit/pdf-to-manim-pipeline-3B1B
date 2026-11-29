"""Whole-script narration flow: measure repeated explanations and smooth them out.

Segments are scripted one at a time, so a script can restate the same idea
(the definition, the formula, the analogy) in several places and every
section can start over instead of following on. ``repetition`` measures that
deterministically; ``smoothing_prompt`` + ``apply_smoothing`` turn one LLM
rewrite of the whole script into a validated new script, kept only when it is
no longer and no more repetitive than the original.
"""

import re
from typing import List


_STOP = {
    "the", "an", "and", "so", "it", "is", "of", "to", "that", "this", "we", "you", "i",
    "then", "by", "in", "on", "for", "with", "as", "be", "are", "now", "just", "what",
    "how", "its", "it's", "here", "there", "our", "your", "really", "again", "all",
}


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'")) if w not in _STOP]


def _trigrams(text: str) -> set:
    w = _words(text)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def overlaps(text: str, other: str) -> float:
    """Share of ``text``'s trigrams that also occur in ``other``."""
    grams = _trigrams(text)
    return len(grams & _trigrams(other)) / len(grams) if grams else 0.0


