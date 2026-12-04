#!/usr/bin/env python3
"""Evaluate the frozen RIIV CPU cohort against Memory and subtitle references."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

from subtitles import DATA, OUT, ROOT, anchor, cohort, read_transcripts, write_json

ALIGNMENT1 = ROOT / "runs/riiv_alignment_20261208/published"
spec = importlib.util.spec_from_file_location("validate_alignment1", ALIGNMENT1 / "validate_alignment.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def test_reference(reference, prediction):
    point = reference["reference_seconds"]
    interval = [prediction["answer"][key] for key in ("start", "end")] if prediction else [None, None]
    start, end = interval
    valid = start is not None and end is not None and start < end
    midpoint_error = abs((start + end) / 2 - point) if valid else None
    return dict(**reference, answer_seconds=interval,
                within_answer_plus_one_second=valid and start - 1 <= point <= end + 1,
                midpoint_error_seconds=midpoint_error,
                over_three_seconds=midpoint_error > 3 if valid else None,
                alignment_source=prediction["alignment_source"] if prediction else None)


def share(num, den):
    return num / den if den else None


def evaluate_group(people, world, predictions, references, anchors, alignment_dir, footage):
    rows = {(person, row["turn"]): row for person in people for row in predictions.get(person, [])}
    rounds = sum(len(world[person]["turns"]) for person in people)
    no_subtitle_rounds = sum(len(world[person]["turns"]) for person in people if not footage[person])
    windows = sum(row["subtitle_window"] is not None for row in rows.values())
    local = sum(row["alignment_source"] == "subtitle_window" for row in rows.values())
    reviewed = sum(row["needs_review"] for row in rows.values())
    fallbacks = Counter(row["fallback_reason"] for row in rows.values() if "fallback_reason" in row)
    memory_rows = [test_reference(ref, rows.get((ref["person_id"], ref["turn"])))
                   for ref in references if ref["person_id"] in people]
    ref_count = len(memory_rows)
    hits = sum(row["within_answer_plus_one_second"] for row in memory_rows)
    large = sum(row["over_three_seconds"] is True for row in memory_rows)
    missing = sum(row["over_three_seconds"] is None for row in memory_rows)
    complete = len(rows) == rounds
    criteria = {
        "subtitle_window_coverage": dict(numerator=windows, denominator=rounds, fraction=share(windows, rounds),
                                         passed=100 * windows >= 95 * rounds if rounds else None),
        "memory_point_in_answer_plus_one_second": dict(numerator=hits, denominator=ref_count,
                                                      fraction=share(hits, ref_count),
                                                      passed=100 * hits >= 95 * ref_count if ref_count else None),
        "memory_midpoint_over_three_seconds": dict(numerator=large, denominator=ref_count,
                                                   missing_predictions=missing, fraction=share(large, ref_count),
                                                   gate_fraction=share(large + missing, ref_count),
                                                   passed=100 * (large + missing) <= 2 * ref_count if ref_count else None),
    }
    return dict(people=people, round_count=rounds, completed_rounds=len(rows), complete=complete,
                passed=complete and all(entry["passed"] is True for entry in criteria.values()),
                criteria=criteria, window_aligned_rounds=local, fallback_reasons=dict(fallbacks),
                subtitle_people=sum(footage[person] for person in people),
                no_subtitle_rounds=no_subtitle_rounds,
                subtitle_window_upper_bound=share(rounds - no_subtitle_rounds, rounds),
                needs_review_rounds=reviewed, needs_review_fraction=share(reviewed, len(rows)),
                memory_reference_people=len({row["person_id"] for row in memory_rows}),
                memory_reference_rows=memory_rows,
                subtitle_display_reference=legacy.validate(world, anchors, people, alignment_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--alignment-dir", type=Path, default=OUT / "people")
    parser.add_argument("--references", type=Path, default=OUT / "memory_references.json")
    parser.add_argument("--coverage", type=Path, default=OUT / "subtitle_coverage.json")
    parser.add_argument("--output", type=Path, default=OUT / "validation.json")
    args = parser.parse_args()

    source = args.dataset_root / "world_model/world_state_annotated.json"
    transcripts = read_transcripts(source)
    pilot, random_people = cohort(transcripts)
    people = pilot + random_people

    def project(pairs):
        return {key: value for key, value in pairs if key.isdecimal() or key in {"turns", "Q", "A", "time_a"}}

    world = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=project)
    references = anchor.read(args.references)["references"]
    ref_keys = [(row["person_id"], row["turn"]) for row in references]
    if len(set(ref_keys)) != len(ref_keys) or any(
        person not in people or not 1 <= turn <= len(transcripts[person]) for person, turn in ref_keys
    ):
        raise ValueError("Invalid or repeated Memory reference")
    anchors = legacy.load_anchors(ROOT / "runs", world)
    coverage = anchor.read(args.coverage)
    footage = {row["person_id"]: row["has_subtitles"] for row in coverage["people"]}
    if set(footage) != set(transcripts):
        raise ValueError("The subtitle audit must cover the full transcript cohort")
    predictions = {}
    for person in people:
        path = args.alignment_dir / f"{person}.json"
        if path.is_file():
            record = anchor.read(path)
            if record["mode"] != "subtitle-window" or record["device"] != "cpu":
                raise ValueError(f"Expected CPU subtitle-window output: {path}")
            predictions[person] = record["turns"]
            if not footage[person] and any(row["subtitle_window"] is not None for row in record["turns"]):
                raise ValueError(f"Detected subtitle windows on a visually negative recording: {person}")
    groups = {key: evaluate_group(subset, world, predictions, references, anchors, args.alignment_dir, footage)
              for key, subset in (("all_20", people), ("same_5", pilot), ("random_15", random_people))}
    report = dict(preregistration_commit="17c8fe4", reference_freeze_commit="4e4648c",
                  subtitle_coverage={key: coverage[key] for key in (
                      "checked", "with_subtitles", "without_subtitles", "ocr_positive", "visually_reviewed")},
                  reference_sha256=hashlib.sha256(args.references.read_bytes()).hexdigest(),
                  groups=groups,
                  alignment1_same_5_subtitle_display_reference=legacy.validate(
                      world, anchors, pilot, ALIGNMENT1 / "people"))
    write_json(args.output, report)
    print(json.dumps(groups["all_20"]["criteria"], indent=2))


if __name__ == "__main__":
    main()
