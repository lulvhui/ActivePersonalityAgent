"""Exercise timing, holdout, shuffle and paired analysis without model calls."""

import random
import unittest
from unittest.mock import patch

from offline import map_memory
from report import pair
from run import derange, fold_plan


class Attempt6aTests(unittest.TestCase):
    def test_mapping_requires_agreement_and_unique_containment(self):
        turns = [dict(turn=1, answer=dict(start=1, end=9)),
                 dict(turn=2, answer=dict(start=8, end=14))]
        windows = {"ok": [2, 4], "crossing": [6, 11], "ambiguous": [8, 9],
                   "disagrees": [10, 12]}
        records = [dict(id=key, observation_id=key, retrieval_window=value,
                        modality="text", content=key) for key, value in windows.items()]
        trajectory = dict(memory=dict(observations=records), observations={
            **{key: dict(time=value) for key, value in windows.items()},
            "disagrees": dict(time=[10, 13])})
        with patch("offline.decode_observation", return_value={"observations": "Candidate pauses."}):
            mapping, findings = map_memory(trajectory, turns)
        self.assertEqual([row["mapped_turn"] for row in mapping], [1, None, None, None])
        self.assertEqual([row["record_id"] for row in findings[1]], ["ok"])

    def test_held_out_scripted_and_unmapped_records_are_removed(self):
        audits = [dict(person_id="12", source="fixture", turns=[dict(turn=n) for n in (1, 3, 4)],
                       mapping=[dict(record_id=key, mapped_turn=n)
                                for key, n in zip("abcd", (1, 3, 4, None))])]
        annotations = [dict(person_id="12", turn=1, guidance_type="follow_up"),
                       dict(person_id="12", turn=3, guidance_type="scripted"),
                       dict(person_id="12", turn=4, guidance_type="scripted")]
        [fold] = fold_plan(audits, annotations)
        self.assertEqual(fold["held_out_turns"], [1, 3])
        self.assertEqual(fold["removed_record_ids"], ["a", "b", "d"])

    def test_derangement_moves_performance_and_preserves_all_content(self):
        entries = [dict(context="while speaking", trait="E", expression="Pauses"),
                   dict(context="while speaking", trait="N", expression="Hedges"),
                   dict(context="when thinking", trait="O", expression="Pauses")]
        belief = dict(levels=dict(O="medium"), contextual=entries)
        shuffled, order, reason = derange(belief, random.Random(20261211))
        self.assertIsNone(reason)
        self.assertEqual(shuffled["levels"], belief["levels"])
        self.assertEqual(sorted(order), [0, 1, 2])
        self.assertTrue(all(i != j for i, j in enumerate(order)))
        self.assertCountEqual([(r["trait"], r["expression"]) for r in entries],
                              [(r["trait"], r["expression"]) for r in shuffled["contextual"]])
        self.assertEqual([r["context"] for r in shuffled["contextual"]],
                         [r["context"] for r in entries])
        _, _, reason = derange(dict(contextual=[entries[0], entries[1]]), random.Random(20261211))
        self.assertEqual(reason, "no_distinct_context_expression_association")

    def test_paired_bootstrap_uses_complete_pairs_and_whole_people(self):
        rows = [dict(person_id="1", outcomes=dict(C2=1, C2x=0)),
                dict(person_id="1", outcomes=dict(C2=1, C2x=0)),
                dict(person_id="2", outcomes=dict(C2=0, C2x=1)),
                dict(person_id="3", outcomes=dict(C2=1, C2x=None))]
        effect = pair(rows, "C2", "C2x")
        self.assertEqual((effect["people"], effect["turns"]), (2, 3))
        self.assertAlmostEqual(effect["difference"], 1 / 3)
        self.assertEqual(effect["ci95"], [-1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
