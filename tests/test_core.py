import math, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from amp.common import TRAITS, read_json, read_jsonl
from amp.data import split_lookup, transcript_segments
from amp.teca import advantages, clipped_grpo
from amp.evaluate import spearman
from amp.smoke import smoke
from test_record_training import trajectory as record_trajectory

ROOT = Path(__file__).resolve().parents[1]
CFG = read_json(ROOT / "configs/default.json")


def trajectory(*args, **kwargs):
    t = record_trajectory()
    t.update(sample_id="fixture", dataset="IELTS")
    return t


class DataAndEvidenceTests(unittest.TestCase):
    def test_person_overlap_rejected(self):
        with self.assertRaises(ValueError):
            split_lookup(dict(splits=dict(train=["01"], dev=["1"], test=[])))

    def test_asr_timing_not_promoted_to_truth(self):
        rows = transcript_segments("[00:01 - 00:11] Hello\n[00:12 - 00:18] World")
        self.assertEqual(rows[1]["start"], 12)
        self.assertEqual(rows[1]["timing"], "unverified_asr")
        self.assertIsNone(transcript_segments("No timestamp")[0]["start"])

    def test_raw_manifests_no_leakage_or_generated_annotations(self):
        directory = ROOT / "runs/data"
        if not directory.exists():
            self.skipTest("Run prepare first")
        rows = [
            r for split in ["train", "dev", "test"] for r in read_jsonl(directory / f"{split}.jsonl")
        ]
        owners = {}
        for row in rows:
            key = (row["dataset"], row["person_id"])
            self.assertEqual(owners.setdefault(key, row["split"]), row["split"])
            self.assertTrue(Path(row["video"]).is_file())
            self.assertNotIn("emotion_response", str(row))
            self.assertNotIn("gemini_summary", str(row))
            self.assertTrue(all(0 <= y < 5 for y in row["labels"].values()))
        self.assertEqual(sum(r["dataset"] == "IELTS" for r in rows), 218)
        self.assertEqual(sum(r["dataset"] == "RecruitView" for r in rows), 1965)
        self.assertEqual(sum(len(r["segments"]) for r in rows if r["dataset"] == "IELTS"), 2322)


class CreditTests(unittest.TestCase):
    def test_group_must_share_initial_sample(self):
        a, b = trajectory(), trajectory()
        b["sample_id"] = "other"
        with self.assertRaises(ValueError):
            advantages([a, b], {t: 4 for t in TRAITS}, CFG)


class FlowTests(unittest.TestCase):
    def test_three_stages_stop_budget_no_label_leakage(self):
        t = smoke(CFG)
        self.assertTrue(t["stopped"])
        self.assertEqual([d["kind"] for d in t["decisions"]], ["candidate_scan", "memory", "final"])
        self.assertTrue(CFG["max_seconds"] is None or t["cost"]["active_seconds"] <= CFG["max_seconds"])
        for d in t["decisions"]:
            self.assertNotIn("labels", str(d["messages"]))

    def test_rank_correlation(self):
        self.assertAlmostEqual(spearman([1, 2, 2, 4], [3, 4, 4, 7]), 1.0)
        self.assertIsNone(spearman([1, 1], [1, 2]))

    def test_observed_interval_uses_actual_source_pts_offset(self):
        from amp.media import MediaTools

        with tempfile.TemporaryDirectory() as tmp:
            tools = MediaTools(tmp)
            import numpy as np, soundfile as sf

            sf.write(
                Path(tmp) / "source.full.wav", np.zeros(32000, dtype="int16"), 16000, subtype="PCM_16"
            )
            info = dict(
                source_key="source",
                start_pts=10.0,
                duration=2.0,
                raw=dict(streams=[dict(codec_type="audio", start_time=10.0)]),
            )
            with (
                patch.object(tools, "probe", return_value=info),
                patch("amp.media.run", return_value=""),
            ):
                obs = tools.observe(
                    dict(video="fixture.mp4", segments=[]), dict(time=[0.8, 1.2], modality="audio")
                )
            self.assertEqual(obs["time"], [0.8, 1.2])
            self.assertEqual(obs["source_pts"], [10.8, 11.2])


class TensorLossTests(unittest.TestCase):
    def test_clipping_and_kl_gradient(self):
        import torch

        p = torch.tensor([math.log(0.5)], requires_grad=True)
        old = p.detach().clone()
        loss = clipped_grpo(p, old, old, 1.0, beta=0)
        loss.backward()
        self.assertAlmostEqual(float(loss), -1.0)
        self.assertLess(float(p.grad), 0.0)
        p = torch.tensor([0.0], requires_grad=True)
        old = torch.tensor([-math.log(2)])
        loss = clipped_grpo(p, old, p.detach(), 1.0, epsilon=0.2, beta=0)
        self.assertAlmostEqual(float(loss), -1.2, places=6)
        loss.backward()
        self.assertEqual(float(p.grad), 0.0)
