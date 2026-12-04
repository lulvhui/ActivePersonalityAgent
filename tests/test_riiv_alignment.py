import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torchaudio.pipelines import MMS_FA

from scripts.align_riiv_transcripts import (
    RATE, align_transcript, align_window, align_with_subtitles, emissions, normalize,
    match_transcript_words, refine_whisper_segment, review_reasons, subtitle_windows,
)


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


    def test_subtitles_match_monotonically_without_crossing_rounds(self):
        turns = [
            ("Where do you live these days?", "I live in a small apartment."),
            ("Do you enjoy walking to work?", "I take the train every morning."),
        ]
        lines = [
            {"text": text, "start": i, "end": i + 1}
            for i, text in enumerate([
                turns[0][0], "I live in a small", "in a small apartment",
                turns[1][0], turns[1][1], turns[0][1],
            ])
        ]
        windows = subtitle_windows(turns, lines)
        self.assertEqual(windows, [
            {"start": 0, "end": 3, "question_lines": [0], "answer_lines": [1, 2]},
            {"start": 3, "end": 5, "question_lines": [3], "answer_lines": [4]},
        ])
        self.assertEqual(subtitle_windows(turns, lines[:1]), [None, None])

    def test_no_subtitles_reuses_global_fallback_and_marks_every_round(self):
        base = [{"turn": i, "needs_review": False, "answer": {"start": i}} for i in (1, 2)]
        fallback = Mock(return_value=base)
        result = align_with_subtitles(None, None, [("hi", "yes")] * 2, [], {},
                                      0, 10, "cpu", fallback)
        fallback.assert_called_once_with()
        self.assertTrue(all(row["needs_review"] for row in result))
        self.assertTrue(all(row["fallback_reason"] == "no_subtitles" for row in result))
        self.assertEqual([row["answer"] for row in result], [row["answer"] for row in base])
        self.assertFalse(any(row["needs_review"] for row in base))

    def test_window_uses_absolute_audio_offset_and_clamps_to_recording(self):
        dictionary = MMS_FA.get_dict()
        wave = torch.arange(6 * RATE)
        scores = torch.full((150, len(dictionary)), -10.0)
        labels = [0] * 150
        labels[50:52] = [dictionary[char] for char in "hi"]
        labels[60:63] = [dictionary[char] for char in "yes"]
        scores[range(len(labels)), labels] = 0
        with patch("scripts.align_riiv_transcripts.emissions", return_value=scores) as infer:
            actual, clip = align_window(None, wave, ("hi", "yes"), {"start": 1.5, "end": 1.75},
                                        dictionary, 0.75, 3.75, "cpu")
        torch.testing.assert_close(infer.call_args.args[1], wave[:3 * RATE])
        self.assertEqual(clip, [0.75, 3.75])
        self.assertEqual(actual["question"]["start"], 1.75)
        self.assertEqual(actual["answer"]["end"], 2.01)
        self.assertEqual(actual["answer"]["words"][0]["matched_character_frames"], 3)
        self.assertGreater(actual["answer"]["mean_frame_log_probability"], -1)


    def test_retranscription_matches_globally_with_insertions_and_deleted_words(self):
        turns = [("Hi there?", "I live by the sea."), ("And now?", "Nothing matched.")]
        heard = "intro hi there i live uh by sea and now other".split()
        words = [dict(word=word, start=float(i), end=i + 0.5) for i, word in enumerate(heard)]
        segments = [dict(id=1, source="mms_fa", words=words[:5]),
                    dict(id=2, source="whisper", words=words[5:])]
        first, second = match_transcript_words(turns, segments)
        self.assertEqual((first["question"]["start"], first["question"]["end"]), (1, 2.5))
        self.assertEqual((first["answer"]["start"], first["answer"]["end"]), (3, 7.5))
        self.assertEqual(first["answer"]["word_coverage"], 0.8)
        self.assertIsNone(first["answer"]["words"][3]["start"])
        self.assertEqual(first["answer"]["words"][-1]["source"], "whisper")
        self.assertFalse(first["needs_review"])
        self.assertTrue(second["needs_review"])
        self.assertIsNone(second["answer"]["end"])

    def test_mms_segment_refines_on_absolute_timeline_or_preserves_whisper_words(self):
        dictionary = MMS_FA.get_dict()
        waveform = torch.arange(3 * RATE)
        segment = SimpleNamespace(
            id=4, start=1.0, end=2.0, text="Hi", words=[
                SimpleNamespace(word=" Hi", start=1.0, end=2.0, probability=0.9),
            ],
        )
        scores = torch.full((50, len(dictionary)), -10.0)
        scores[:, 0] = 0
        scores[12:16, 0] = -10
        scores[12:14, dictionary["h"]] = 0
        scores[14:16, dictionary["i"]] = 0
        with patch("scripts.align_riiv_transcripts.emissions", return_value=scores) as infer:
            refined = refine_whisper_segment(segment, None, waveform, dictionary, -0.25, 3, "cpu")
        torch.testing.assert_close(infer.call_args.args[1], waveform[RATE:2 * RATE])
        self.assertEqual(refined["source"], "mms_fa")
        self.assertIsNone(refined["fallback_reason"])
        self.assertEqual((refined["words"][0]["start"], refined["words"][0]["end"]), (0.99, 1.07))
        self.assertEqual(refined["whisper_words"][0]["start"], 1.0)

        with patch("scripts.align_riiv_transcripts.emissions", side_effect=RuntimeError("CTC failed")):
            fallback = refine_whisper_segment(segment, None, waveform, dictionary, -0.25, 3, "cpu")
        self.assertEqual(fallback["source"], "whisper")
        self.assertIn("CTC failed", fallback["fallback_reason"])
        self.assertEqual((fallback["words"][0]["start"], fallback["words"][0]["end"]), (0.75, 1.75))


if __name__ == "__main__":
    unittest.main()
