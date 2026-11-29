"""The Gemini Omni presenter engine (``src.agents.gemini_presenter``) and spoken math.

Hermetic: Gemini and Whisper are faked; clips are made locally with ffmpeg
(skipped without it). The V2 orchestration of presenter bridges is covered
by tests/test_v2_gemini_presenter.py.
"""

import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agents.gemini_presenter import (
    MAX_CLIP_SECONDS,
    GeminiOmniPresenter,
    clip_seconds,
    split_for_clips,
)
from src.utils.speech_text import speakable
from tests.media_helpers import LINE, ffmpeg_path, needs_ffmpeg, padded_clip

WORDS = " ".join(["word"] * 40)


class TestSpeakable:
    @pytest.mark.parametrize("text,spoken", [
        ("In symbols, A = U D V^T.", "In symbols, A equals U D V transpose."),
        ("So σ_1 = ||Av_1||.", "So sigma one equals the norm of Av one."),
        ("The error is σ_{k+1}.", "The error is sigma sub k plus one."),
        ("A^{-1} undoes A, and x^2 grows.", "A inverse undoes A, and x squared grows."),
        ("u_1 v_1^T + u_2 v_2^T", "u one v one transpose plus u two v two transpose"),
    ])
    def test_math_is_read_as_words(self, text, spoken):
        assert speakable(text) == spoken

    def test_plain_prose_is_untouched(self):
        prose = "Each singular value measures how far the sheet stretches - in one direction."
        assert speakable(prose) == prose

    def test_tts_speaks_the_speakable_text(self):
        from src.agents.tts_agent import TTSAgent

        agent = TTSAgent.__new__(TTSAgent)
        heard = []
        agent.provider = SimpleNamespace(synthesize=lambda text: heard.append(text) or b"mp3")
        agent._speech_bytes("A = U D V^T", "tts-1", "nova")
        assert heard == ["A equals U D V transpose"]


class FakeOmni:
    """Stands in for client.interactions.create; returns a real local clip."""

    def __init__(self, clip_bytes):
        self.calls = []
        self.interactions = SimpleNamespace(create=self.create)
        self.clip_bytes = clip_bytes

    def create(self, model, input, response_format):
        self.calls.append({"model": model, "input": input, "format": response_format})
        return SimpleNamespace(output_video=SimpleNamespace(data=base64.b64encode(self.clip_bytes).decode()))


@pytest.fixture(scope="module")
def speech_clip(tmp_path_factory):
    if ffmpeg_path() is None:
        pytest.skip("ffmpeg is not installed")
    # Speech that ends before the clip does, as in a complete Omni take.
    return padded_clip(tmp_path_factory.mktemp("omni") / "talk.mp4", lead=0.0, speech=1.6, tail=0.4).read_bytes()


class TestGeminiPresenterUnits:
    def test_long_text_splits_at_sentences_within_one_clip(self):
        text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(12))
        chunks = split_for_clips(text)
        assert len(chunks) > 1 and all(c.endswith(".") for c in chunks)
        assert all(clip_seconds(c) <= MAX_CLIP_SECONDS for c in chunks)
        assert " ".join(chunks) == text

    def test_clip_length_covers_words_and_tts_timing(self):
        assert clip_seconds("one two three") == 3
        assert clip_seconds(LINE, target=9.2) == 11
        assert clip_seconds(WORDS + WORDS) == MAX_CLIP_SECONDS

    def test_needs_a_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError):
            GeminiOmniPresenter(use_default_transcriber=False)


@needs_ffmpeg
class TestGeminiPresenterClips:
    def test_speaks_the_line_with_a_fictional_persona(self, tmp_path, speech_clip):
        fake = FakeOmni(speech_clip)
        presenter = GeminiOmniPresenter(client=fake, use_default_transcriber=False)
        path, seconds = presenter.speak("So A = U D V^T.", str(tmp_path / "s1.mp4"), target_seconds=4.0)
        assert Path(path).is_file() and seconds == pytest.approx(2.0, abs=0.2)
        call = fake.calls[0]
        assert call["model"] == "gemini-omni-1.2-flash" and call["format"]["duration"] == "5s"  # sized by words
        assert 'says exactly these words, nothing more and nothing less: "So A equals U D V transpose."' in call["input"]
        assert "fictional" in call["input"] and "#0B0B0B" in call["input"]
        assert presenter.reference_image is not None and presenter.reference_image.is_file()

    def test_later_clips_keep_the_same_lecturer(self, tmp_path, speech_clip):
        fake = FakeOmni(speech_clip)
        presenter = GeminiOmniPresenter(client=fake, use_default_transcriber=False)
        presenter.speak(LINE, str(tmp_path / "a.mp4"))
        presenter.speak(LINE, str(tmp_path / "b.mp4"))
        second = fake.calls[1]["input"]
        assert isinstance(second, list) and second[0]["type"] == "image"
        assert second[1]["text"].startswith("The same woman as in the reference image")

    def test_long_narration_becomes_several_joined_clips(self, tmp_path, speech_clip):
        from src.utils.media_probe import probe

        fake = FakeOmni(speech_clip)
        presenter = GeminiOmniPresenter(client=fake, use_default_transcriber=False)
        text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(12))
        path, seconds = presenter.speak(text, str(tmp_path / "long.mp4"))
        assert len(fake.calls) == len(split_for_clips(text)) > 1
        info = probe(path)
        assert info.audio is not None and seconds == pytest.approx(2.0 * len(fake.calls), abs=0.5)

    def test_a_take_that_says_something_else_is_redone_once(self, tmp_path, speech_clip):
        heard = iter(["completely different words here", LINE])
        fake = FakeOmni(speech_clip)
        presenter = GeminiOmniPresenter(client=fake, transcriber=lambda path: next(heard))
        presenter.speak(LINE, str(tmp_path / "c.mp4"))
        assert len(fake.calls) == 2
        assert "Say every word of the quoted text" in fake.calls[1]["input"]
        assert [c["word_error"] for c in presenter.clips][1] == 0.0


class TestClipAssembly:
    def test_chunks_are_balanced_not_greedy(self):
        text = ("So now we can see the pattern. Once you know how each singular direction contributes, "
                "the next question is what happens when you keep only the first few of them, and why "
                "that gives the best rank k version of the matrix, which is what we want to understand next.")
        chunks = split_for_clips(text)
        sizes = [len(c.split()) for c in chunks]
        assert len(chunks) == 2 and min(sizes) >= 0.5 * max(sizes)
        assert " ".join(chunks) == text

    def test_short_text_is_one_chunk(self):
        assert split_for_clips(LINE) == [LINE]

    @needs_ffmpeg
    def test_clip_is_trimmed_to_its_speech(self, tmp_path):
        from src.agents.gemini_presenter import trim_to_speech
        from src.utils.media_probe import probe

        clip = padded_clip(tmp_path / "padded.mp4", lead=1.2, speech=2.0, tail=3.0)
        trim_to_speech(clip)
        assert probe(str(clip)).duration == pytest.approx(2.0 + 0.15 + 0.3, abs=0.3)
        assert probe(str(clip)).audio is not None

    @needs_ffmpeg
    def test_silent_clip_is_left_alone(self, tmp_path):
        from src.agents.gemini_presenter import trim_to_speech
        from src.utils.media_probe import probe

        clip = padded_clip(tmp_path / "quiet.mp4", lead=0.0, speech=0.2, tail=3.0)
        before = clip.read_bytes()
        trim_to_speech(clip)
        assert clip.read_bytes() == before and probe(str(clip)).duration == pytest.approx(3.2, abs=0.2)

    @needs_ffmpeg
    def test_cached_lines_are_not_generated_twice(self, tmp_path, speech_clip):
        fake = FakeOmni(speech_clip)
        cache = tmp_path / "cache"
        GeminiOmniPresenter(client=fake, use_default_transcriber=False, cache_dir=cache).speak(
            LINE, str(tmp_path / "a.mp4"))
        again = GeminiOmniPresenter(client=fake, use_default_transcriber=False, cache_dir=cache)
        path, seconds = again.speak(LINE, str(tmp_path / "b.mp4"))
        assert len(fake.calls) == 1 and Path(path).is_file() and seconds > 0
        assert again.clips[0]["cached"] is True


@needs_ffmpeg
class TestStalledRequests:
    def test_a_failed_retake_keeps_the_first_take(self, tmp_path, speech_clip):
        fake = FakeOmni(speech_clip)
        calls = {"n": 0}

        def create(model, input, response_format):
            calls["n"] += 1
            if calls["n"] == 2:
                raise TimeoutError("read timed out")
            return fake.create(model, input, response_format)

        client = SimpleNamespace(interactions=SimpleNamespace(create=create))
        heard = iter(["completely different words here"])
        presenter = GeminiOmniPresenter(client=client, transcriber=lambda path: next(heard))
        path, seconds = presenter.speak(LINE, str(tmp_path / "keep.mp4"))
        assert calls["n"] == 2 and Path(path).is_file() and seconds > 0

    def test_two_failed_requests_raise_instead_of_hanging(self, tmp_path):
        def create(model, input, response_format):
            raise TimeoutError("read timed out")

        presenter = GeminiOmniPresenter(
            client=SimpleNamespace(interactions=SimpleNamespace(create=create)), use_default_transcriber=False,
        )
        with pytest.raises(RuntimeError):
            presenter.speak(LINE, str(tmp_path / "none.mp4"))
