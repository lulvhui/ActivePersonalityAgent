import unittest

import torch
from torchaudio.pipelines import MMS_FA

from scripts.align_riiv_transcripts import align_transcript, emissions, normalize, review_reasons


class RiivAlignmentTests(unittest.TestCase):
    def test_normalization_and_expansion_audit(self):
        words, expanded = normalize("Dr. Éva’s U.S. visit: 1998, 21st, 3.05%, 007 & 2,100.")
        self.assertEqual(" ".join(words), "doctor eva's u s visit nineteen ninety eight twenty first "
                         "three point zero five percent zero zero seven and two thousand one hundred")
        self.assertEqual([item["rule"] for item in expanded],
                         ["abbreviation", "initialism", "year_1901_to_1999", "ordinal",
                          "decimal", "symbol", "digits", "symbol", "cardinal"])
        self.assertTrue(set("".join(words)) <= MMS_FA.get_dict().keys())

    def test_short_ctc_fixture_ignores_extra_audio_and_keeps_times_monotonic(self):
        dictionary = MMS_FA.get_dict()
        # Two rounds. The extra 'z' has no transcript counterpart, while
        # 'ffff' is transcribed but absent from the recording fixture.
        labels = [0] * 4
        for char in "hizgoyesno":
            labels.extend([dictionary[char]] * 2 + [0] * 3)
        scores = torch.full((len(labels), len(dictionary)), -14.0)
        scores[torch.arange(len(labels)), labels] = -0.001
        duration = len(labels) * 0.02 - 0.04
        result = align_transcript(scores, [("hi", "ffff go"), ("yes", "no")], dictionary, 0.05, duration)

        previous = 0.0
        for turn in result:
            for key in ("question", "answer"):
                segment = turn[key]
                self.assertGreaterEqual(segment["start"], previous)
                self.assertLess(segment["start"], segment["end"])
                self.assertLessEqual(segment["end"], duration)
                for word in segment["words"]:
                    if word["start"] is not None:
                        self.assertLessEqual(segment["start"], word["start"])
                        self.assertLessEqual(word["end"], segment["end"])
                previous = segment["end"]
        self.assertIsNone(result[0]["answer"]["words"][0]["start"])
        self.assertTrue(result[0]["needs_review"])
        self.assertFalse(result[1]["needs_review"])

    def test_low_frame_confidence_with_full_coverage(self):
        segment = {"words": [{"start": 1.0, "end": 2.0}], "word_coverage": 1.0,
                   "mean_frame_log_probability": -2.51}
        self.assertEqual(review_reasons(segment), ["low_frame_confidence"])
        segment["mean_frame_log_probability"] = -2.5
        self.assertEqual(review_reasons(segment), [])

    def test_overlapping_acoustic_chunks_preserve_the_sample_grid(self):
        class FrameStarts:
            def __call__(self, wave):
                return wave.unfold(1, 400, 320)[..., :1], None

        waveform = torch.arange(25 * 16_000 + 100, dtype=torch.float32)
        torch.testing.assert_close(emissions(FrameStarts(), waveform, "cpu")[:, 0], waveform[::320])


if __name__ == "__main__":
    unittest.main()
