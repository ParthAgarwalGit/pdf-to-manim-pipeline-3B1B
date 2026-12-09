"""Turn a professor's free-form brief into ``ProfessorDirectives``.

The brief given with the PDF (``pdf2manim convert --brief``) becomes scope,
depth, analogies, notation, length and notes. ``pipeline_v2.directives``
asks the model for the JSON (with ``_brief_prompt``) and falls back on the
deterministic rule-based reading here. Nothing is dropped: brief text no
rule understands is kept verbatim as notes.
"""

import logging
import re
from typing import Any, Callable, List, Optional

from src.schemas.directives import (
    ConceptDirective, GlobalDirective, NotationDirective, ProfessorDirectives, ScopeDirective,
)

logger = logging.getLogger(__name__)

# Takes the brief prompt, returns the parsed JSON object.
LLM = Callable[[str], Any]


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip()]


_QUOTE = "[\"'“”‘’]?"


def _prefers(brief: str, first: str, second: str) -> bool:
    """The brief says to use ``first`` rather than / instead of ``second``."""
    pattern = (
        rf"{_QUOTE}{re.escape(first)}{_QUOTE}\s*,?\s+(?:rather than|instead of|not)\s+"
        rf"{_QUOTE}{re.escape(second)}{_QUOTE}"
    )
    return re.search(pattern, brief or "", re.IGNORECASE) is not None


def _reconcile_terms(directives: ProfessorDirectives, brief: str) -> None:
    """Fix the two ways an interpreter garbles vocabulary preferences.

    1. A terminology entry {avoid: preferred} written backwards: flipped when
       the brief's own words ("A rather than B") or a notation directive
       (use A instead of B) say the opposite.
    2. A term listed as a rejected analogy: dropped, since vocabulary and
       notation are not analogies.
    """
    terminology = {}
    for avoid, preferred in (directives.global_.terminology or {}).items():
        reversed_by_notation = any(
            (n.use or "").lower() == avoid.lower() and (n.instead_of or "").lower() == preferred.lower()
            for n in directives.notation
        )
        reversed_by_brief = _prefers(brief, avoid, preferred) and not _prefers(brief, preferred, avoid)
        if reversed_by_notation or reversed_by_brief:
            logger.info("Brief terminology was reversed; using '%s' rather than '%s'.", avoid, preferred)
            avoid, preferred = preferred, avoid
        terminology[avoid] = preferred

    # Vocabulary is not notation. A "notation" rule between two phrases
    # ("singular values", not "sigma values") reached codegen and replaced
    # σ with words inside formulas. Keep it as a terminology preference only.
    notation = []
    for rule in directives.notation:
        use, instead = (rule.use or "").strip(), (rule.instead_of or "").strip()
        if " " in use and (not instead or " " in instead):
            if instead and instead.lower() not in {k.lower() for k in terminology}:
                terminology[instead] = use
            logger.info("Brief notation '%s' / '%s' is vocabulary; kept as terminology only.", use, instead)
            continue
        notation.append(rule)
    directives.notation = notation
    directives.global_.terminology = terminology

    terms = {t.lower() for pair in terminology.items() for t in pair}
    terms |= {t.lower() for n in directives.notation for t in (n.use, n.instead_of) if t}
    for concept in directives.concepts:
        concept.avoid_analogies = [a for a in concept.avoid_analogies if a.lower() not in terms]

    # Run-wide settings override the command line, so an interpreter must not
    # invent them: keep one only if the brief actually talks about it.
    if directives.global_.verbosity and not _VERBOSITY_CUE.search(brief or ""):
        logger.info("Ignoring verbosity '%s': the brief does not mention it.", directives.global_.verbosity)
        directives.global_.verbosity = None
    if directives.global_.audience and not _AUDIENCE_CUE.search(brief or ""):
        logger.info("Ignoring audience '%s': the brief does not mention it.", directives.global_.audience)
        directives.global_.audience = None


_VERBOSITY_CUE = re.compile(
    r"(?i)\b(verbos\w*|concise\w*|terse|succinct\w*|wordy|detail\w*|thorough\w*|in depth|"
    r"brief(?:ly)?\s+narration|short narration|fewer words|more words|elaborat\w*)\b"
)
_AUDIENCE_CUE = re.compile(
    r"(?i)\b(audience|students?|undergrad\w*|graduate\w*|high[- ]school\w*|freshm[ae]n|"
    r"first[- ]year|second[- ]year|\d(?:st|nd|rd|th)[- ]year|phd|masters?|beginners?|experts?)\b"
)


_PRESENTER_WORDS = re.compile(
    r"\b(presenter|camera|avatar|on[- ]screen|face|bridges?|split|appear\w*|talking head|lecturer)\b", re.I
)


def _rehome_presenter_notes(directives: ProfessorDirectives) -> None:
    """Content rules misfiled as presenter notes go back to the script notes.

    Only the script writer reads ``notes``; a sentence like "Skip the proofs"
    filed under presenter.notes would silently never reach the script.
    """
    presenter = getattr(directives, "presenter", None)
    text = (getattr(presenter, "notes", "") or "").strip()
    if not text or _PRESENTER_WORDS.search(text):
        return
    if text not in directives.notes:
        directives.notes.append(text)
    presenter.notes = ""


class ProfessorInputInterpreter:
    def __init__(self, llm: Optional[LLM] = None):
        self.llm = llm

    # ── brief (pre-generation) ──────────────────────────────────────────

    def interpret_brief(self, brief: str) -> ProfessorDirectives:
        brief = (brief or "").strip()
        if not brief:
            return ProfessorDirectives()
        directives = None
        if self.llm is not None:
            try:
                data = self.llm(self._brief_prompt(brief))
                directives = ProfessorDirectives.model_validate(data)
            except Exception as exc:
                logger.warning("Brief interpretation by LLM failed (%s); using rules.", exc)
        if directives is None:
            directives = self._brief_rules(brief)
        _rehome_presenter_notes(directives)
        _reconcile_terms(directives, brief)
        directives.source_brief = brief
        if directives.is_empty():
            directives.notes = [brief]  # never drop the professor's words
        return directives

    @staticmethod
    def _brief_prompt(brief: str) -> str:
        return (
            "A professor wrote this brief to steer an explainer video generated from their "
            "lecture notes. Compile it into JSON with exactly these keys:\n"
            '{"concepts": [{"concept": "...", "depth": "skip|brief|standard|deep|null", '
            '"analogy_brief": "their own analogy, verbatim", "avoid_analogies": ["..."], "notes": "..."}],\n'
            ' "scope": {"skip_sections": ["4.3"], "skip_pages": [7], "only_pages": []},\n'
            ' "notation": [{"use": "j", "instead_of": "i", "note": ""}],\n'
            ' "global": {"target_minutes": 10, "audience": "high-school|undergraduate|graduate|null", '
            '"verbosity": "low|medium|high|null", "tone": "", '
            '"terminology": {"term to avoid": "term to use instead"}},\n'
            ' "presenter": {"bridges": "on|off|null", "layout": "full|pip|null", "notes": ""},\n'
            ' "notes": ["anything that fits no field, verbatim"]}\n'
            "Rules: terminology maps the word the professor does NOT want to the word they DO "
            'want ("Say eigenvector rather than characteristic vector" -> '
            '{"characteristic vector": "eigenvector"}). avoid_analogies lists rejected analogies '
            'or metaphors (e.g. "clock", "pizza"), never vocabulary or notation. presenter.notes is '
            "only about how the on-camera presenter looks or appears; content rules (skip the "
            "proofs, no theorem numbers) go in notes.\n"
            "Use null for anything the brief does not say. Never invent directives. Copy any "
            "sentence you cannot map into notes word for word.\n\nBRIEF:\n" + brief
        )

    def _brief_rules(self, brief: str) -> ProfessorDirectives:
        scope, notation = ScopeDirective(), []
        concepts: List[ConceptDirective] = []
        global_ = GlobalDirective()
        notes: List[str] = []
        for sentence in _sentences(brief):
            low = sentence.lower()
            matched = False
            for label in re.findall(r"\bskip\s+(?:section\s+|§\s*)?(\d+(?:\.\d+)+|\d+)\b", low):
                scope.skip_sections.append(label)
                matched = True
            pages = re.search(r"\bonly\s+pages?\s+(\d+)\s*(?:-|–|to)\s*(\d+)", low)
            if pages:
                scope.only_pages = list(range(int(pages.group(1)), int(pages.group(2)) + 1))
                matched = True
            minutes = re.search(r"\b(?:under|at most|max(?:imum)?|no more than)\s+(\d+(?:\.\d+)?)\s*min", low)
            if minutes:
                global_.target_minutes = float(minutes.group(1))
                matched = True
            for use, instead in re.findall(r"\b(?:i\s+)?(?:write|use)\s+([a-z\\]+)\s*,?\s+not\s+([a-z\\]+)\b", sentence, re.I):
                if len(use) <= 3 and len(instead) <= 3:  # symbols, not whole words
                    notation.append(NotationDirective(use=use, instead_of=instead))
                    matched = True
            analogy = re.search(
                r"\buse\s+the\s+(.+?)\s+(?:picture|analogy|metaphor|model)\s*,?\s+not\s+the\s+(.+?)\s+(?:analogy|picture|metaphor|model)",
                sentence, re.I,
            )
            if analogy:
                concepts.append(ConceptDirective(
                    concept="", analogy_brief=f"the {analogy.group(1)} picture",
                    avoid_analogies=[analogy.group(2).strip()],
                ))
                matched = True
            deeper = re.search(r"\b(?:spend more time on|go deeper (?:on|into)|more depth on|emphasi[sz]e)\s+(.+?)[.,;]?$", sentence, re.I)
            if deeper:
                concepts.append(ConceptDirective(concept=deeper.group(1).strip(), depth="deep"))
                matched = True
            briefly = re.search(r"\b(?:briefly|quickly)\s+(?:cover|mention|touch on)\s+(.+?)[.,;]?$", sentence, re.I)
            if briefly:
                concepts.append(ConceptDirective(concept=briefly.group(1).strip(), depth="brief"))
                matched = True
            if re.search(r"\b(\d)(?:st|nd|rd|th)[- ]year\b|\bundergrad", low):
                global_.audience = "undergraduate"
                notes.append(sentence)  # the rest of the sentence still informs the script
                matched = True
            elif re.search(r"\bgraduate students\b|\bphd\b|\bmasters?\b", low):
                global_.audience = "graduate"
                notes.append(sentence)
                matched = True
            elif re.search(r"\bhigh[- ]school\b", low):
                global_.audience = "high-school"
                notes.append(sentence)
                matched = True
            if not matched:
                notes.append(sentence)
        return ProfessorDirectives(
            concepts=concepts, scope=scope, notation=notation,
            global_=global_, notes=notes,
        )
