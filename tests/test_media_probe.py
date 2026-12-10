"""Parsers for ffmpeg's loudness and silence reports (``src.utils.media_probe``)."""

from src.utils import media_probe


class TestProbeParsers:
    def test_loudnorm_and_silence_parsers(self):
        stderr = (
            'noise\n{\n\t"input_i" : "-23.40",\n\t"input_tp" : "-7.10",\n\t"input_lra" : "3.0",\n'
            '\t"input_thresh" : "-33.5",\n\t"output_i" : "-16.0"\n}\n'
        )
        loud = media_probe.parse_loudnorm_json(stderr)
        assert (loud.integrated, loud.true_peak, loud.lra, loud.threshold) == (-23.4, -7.1, 3.0, -33.5)
        silences = media_probe.parse_silencedetect(
            "[x] silence_start: 1.5\n[x] silence_end: 4 | silence_duration: 2.5\n[x] silence_start: 9\n",
            total=10.0,
        )
        assert silences == [(1.5, 4.0), (9.0, 10.0)]
