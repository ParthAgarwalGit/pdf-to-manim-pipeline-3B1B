"""Reading a professor's brief into directives (``src.agents.professor_input_interpreter``)."""


from src.agents.professor_input_interpreter import ProfessorInputInterpreter


class FakeLLM:
    """Returns canned JSON; records every prompt."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


BRIEF = (
    "My students are 2nd-year EE and struggle with phasors. Use the rotating-arm picture, "
    "not the clock analogy. Skip 4.3. Spend more time on resonance. Under 10 minutes. "
    "I write j, not i."
)


class TestBriefInterpretation:
    def test_rules_cover_the_spec_example(self):
        d = ProfessorInputInterpreter().interpret_brief(BRIEF)
        assert d.scope.skip_sections == ["4.3"]
        assert d.global_.target_minutes == 10 and d.global_.audience == "undergraduate"
        assert [(n.use, n.instead_of) for n in d.notation] == [("j", "i")]
        assert d.avoided_analogies() == ["clock"]
        assert any(c.concept == "resonance" and c.depth == "deep" for c in d.concepts)
        assert any("struggle with phasors" in n for n in d.notes)  # never dropped
        readback = d.readback()
        assert "Leave out section(s): 4.3" in readback and "Never use the clock analogy." in readback
        assert "Use the professor's analogy: the rotating-arm picture" in readback

    def test_llm_reading_is_validated(self):
        llm = FakeLLM({"scope": {"skip_sections": ["2"]}, "global": {"target_minutes": 5}, "notes": ["Be kind."]})
        d = ProfessorInputInterpreter(llm=llm).interpret_brief("Skip 2, five minutes, be kind.")
        assert d.scope.skip_sections == ["2"] and d.global_.target_minutes == 5
        assert d.source_brief == "Skip 2, five minutes, be kind."

    def test_unmappable_brief_is_kept_verbatim(self):
        d = ProfessorInputInterpreter().interpret_brief("Make it sparkle.")
        assert d.notes == ["Make it sparkle."]

    def test_reversed_terminology_and_term_as_analogy_are_reconciled(self):
        # What a live LLM returned for this brief: preference backwards, and
        # the avoided term filed as a rejected analogy.
        garbled = {
            "concepts": [{"concept": "singular values", "avoid_analogies": ["sigma values", "clock"]}],
            "notation": [{"use": "singular values", "instead_of": "sigma values"}],
            "global": {"terminology": {"singular values": "sigma values"}},
        }
        d = ProfessorInputInterpreter(llm=FakeLLM(garbled)).interpret_brief(
            'Say "singular values" rather than "sigma values". No clock analogy.'
        )
        assert d.global_.terminology == {"sigma values": "singular values"}
        assert d.avoided_analogies() == ["clock"]
        assert "Say 'singular values' rather than 'sigma values'." in d.script_instructions()

    def test_vocabulary_never_becomes_formula_notation(self):
        # A live SVD run wrote "singular value_{k+1}" instead of σ_{k+1}.
        llm = FakeLLM({
            "notation": [
                {"use": "singular values", "instead_of": "sigma values"},
                {"use": "j", "instead_of": "i"},
            ],
        })
        d = ProfessorInputInterpreter(llm=llm).interpret_brief(
            'Say "singular values" rather than "sigma values". Write j, not i.'
        )
        assert [(n.use, n.instead_of) for n in d.notation] == [("j", "i")]
        assert d.global_.terminology == {"sigma values": "singular values"}

    def test_reversal_detected_from_the_brief_alone(self):
        llm = FakeLLM({"global": {"terminology": {"eigenvector": "characteristic vector"}}})
        d = ProfessorInputInterpreter(llm=llm).interpret_brief("Say eigenvector instead of characteristic vector.")
        assert d.global_.terminology == {"characteristic vector": "eigenvector"}

    def test_invented_run_settings_are_dropped(self):
        # A live LLM added verbosity "medium" to a brief that never mentions
        # it, overriding the command line's -v low.
        llm = FakeLLM({"global": {"verbosity": "medium", "audience": "undergraduate", "target_minutes": 1}})
        d = ProfessorInputInterpreter(llm=llm).interpret_brief(
            "Audience: first-year undergraduates. Keep it to about one minute."
        )
        assert d.global_.verbosity is None
        assert d.global_.audience == "undergraduate" and d.global_.target_minutes == 1
        llm = FakeLLM({"global": {"verbosity": "low"}})
        kept = ProfessorInputInterpreter(llm=llm).interpret_brief("Keep the narration concise.")
        assert kept.global_.verbosity == "low"

    def test_correct_terminology_is_left_alone(self):
        llm = FakeLLM({"global": {"terminology": {"characteristic vector": "eigenvector"}}})
        d = ProfessorInputInterpreter(llm=llm).interpret_brief("Say eigenvector rather than characteristic vector.")
        assert d.global_.terminology == {"characteristic vector": "eigenvector"}


class TestBriefRehoming:
    def test_content_rule_filed_as_presenter_note_reaches_the_script(self):
        from src.agents.professor_input_interpreter import ProfessorInputInterpreter

        def llm(prompt):
            return {"presenter": {"notes": "Skip the proofs and any theorem numbering."}, "notes": []}
        directives = ProfessorInputInterpreter(llm=llm).interpret_brief("Skip the proofs and any theorem numbering.")
        assert directives.presenter.notes == ""
        assert "Skip the proofs and any theorem numbering." in directives.script_instructions()

    def test_real_presenter_note_stays(self):
        from src.agents.professor_input_interpreter import ProfessorInputInterpreter

        def llm(prompt):
            return {"presenter": {"notes": "Keep the presenter small in the corner."}}
        directives = ProfessorInputInterpreter(llm=llm).interpret_brief("Keep the presenter small in the corner.")
        assert directives.presenter.notes == "Keep the presenter small in the corner."
