#!/usr/bin/env python3
"""Score the frozen RIIV retranscription pilot and compare published subtitle anchors."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from freeze_references import ALIGNMENT2, DATA, OUT, ROOT, anchor, write_json

ALIGNMENT1 = ROOT / "runs/riiv_alignment_20261208/published"
spec = importlib.util.spec_from_file_location("validate_alignment1", ALIGNMENT1 / "validate_alignment.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def assess_point(reference, row):
    point = reference["reference_seconds"]
    start, end = (row["answer"][key] for key in ("start", "end")) if row else (None, None)
    valid = all(value is not None and math.isfinite(value) for value in (start, end)) and start < end
    distance = max(start - point, point - end, 0) if valid else None
    return dict(**reference, answer_seconds=[start, end],
                outside_interval_seconds=distance,
                within_answer_plus_one_second=valid and distance <= 1,
                over_three_seconds=distance > 3 if valid else None)


def criterion(numerator, denominator, percent, *, maximum=False):
    scaled = 100 * numerator
    meets = scaled <= percent * denominator if maximum else scaled >= percent * denominator
    return dict(numerator=numerator, denominator=denominator,
                fraction=numerator / denominator if denominator else None,
                threshold=percent / 100, passed=meets if denominator else None)


def evaluate(people, records, world, references):
    expected = {(person, turn) for person in people
                for turn in range(1, len(world[person]["turns"]) + 1)}
    predictions = {(person, row["turn"]): row
                   for person in people if person in records for row in records[person]["turns"]}
    if predictions.keys() - expected:
        raise ValueError("Alignment contains unexpected turn IDs")
    reviewed = sum(row["needs_review"] for row in predictions.values())
    reference_rows = [assess_point(ref, predictions.get((ref["person_id"], ref["turn"])))
                      for ref in references if ref["person_id"] in people]
    hits = sum(row["within_answer_plus_one_second"] for row in reference_rows)
    missing = sum(row["over_three_seconds"] is None for row in reference_rows)
    large = sum(row["over_three_seconds"] is True for row in reference_rows)
    criteria = dict(
        round_without_review=criterion(len(predictions) - reviewed, len(expected), 90),
        memory_within_answer_plus_one_second=criterion(hits, len(reference_rows), 95),
        memory_outside_answer_over_three_seconds=criterion(large + missing, len(reference_rows), 2, maximum=True),
    )
    criteria["memory_outside_answer_over_three_seconds"].update(
        observed_over_three_seconds=large, missing_predictions=missing)
    complete = predictions.keys() == expected and all(person in records for person in people)
    fallbacks = Counter(segment["fallback_reason"] for person in people if person in records
                        for segment in records[person]["whisper_segments"] if segment["fallback_reason"] is not None)
    total_segments = sum(len(records[person]["whisper_segments"]) for person in people if person in records)
    return dict(people=people, rounds=len(expected), completed_rounds=len(predictions),
                needs_review_rounds=reviewed, complete=complete,
                passed=complete and all(item["passed"] is True for item in criteria.values()),
                criteria=criteria, memory_reference_people=len({row["person_id"] for row in reference_rows}),
                memory_reference_rows=reference_rows, whisper_segments=total_segments,
                whisper_fallback_segments=sum(fallbacks.values()), whisper_fallback_reasons=dict(fallbacks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--alignment-dir", type=Path, default=OUT / "people")
    parser.add_argument("--output", type=Path, default=OUT / "validation.json")
    args = parser.parse_args()
    cohort = anchor.read(OUT / "cohort.json")
    repeated, additional = cohort["repeated_20"], cohort["additional_20"]
    people = repeated + additional
    if len(repeated) != 20 or len(additional) != 20 or len(set(people)) != 40:
        raise ValueError("Invalid 40-person cohort")

    def project(pairs):
        return {key: value for key, value in pairs if key.isdecimal() or key in {"turns", "Q", "A", "time_a"}}

    source = args.dataset_root / "world_model/world_state_annotated.json"
    world = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=project)
    ref_path = OUT / "memory_references.json"
    references = anchor.read(ref_path)["references"]
    ref_keys = {(row["person_id"], row["turn"]) for row in references}
    if len(ref_keys) != len(references) or any(
        person not in people or not 1 <= turn <= len(world[person]["turns"]) for person, turn in ref_keys
    ):
        raise ValueError("Invalid or repeated independent reference")

    records = {}
    for person in people:
        path = args.alignment_dir / f"{person}.json"
        if path.is_file():
            record = anchor.read(path)
            if (record["mode"], record["device"], record["person_id"]) != ("retranscribe", "cpu", person):
                raise ValueError(f"Wrong pilot prediction: {path}")
            records[person] = record

    group_specs = dict(all_40=people, repeated_20=repeated, additional_20=additional, original_5=repeated[:5])
    groups = {key: evaluate(subset, records, world, references) for key, subset in group_specs.items()}

    coverage = {row["person_id"]: row["has_subtitles"]
                for row in anchor.read(ALIGNMENT2 / "subtitle_coverage.json")["people"]}
    anchors = {key: row for key, row in legacy.load_anchors(ROOT / "runs", world).items() if coverage[key[0]]}
    subtitle_reports = {key: legacy.validate(world, anchors, subset, args.alignment_dir)
                        for key, subset in group_specs.items()}
    comparisons = dict(
        alignment1_original_5=legacy.validate(world, anchors, repeated[:5], ALIGNMENT1 / "people"),
        alignment2_original_5=legacy.validate(world, anchors, repeated[:5], ALIGNMENT2 / "people"),
        alignment2_repeated_20=legacy.validate(world, anchors, repeated, ALIGNMENT2 / "people"),
    )
    report = dict(
        preregistration_commit="8207ab3",
        reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        groups=groups, subtitle_display_reference=subtitle_reports, subtitle_display_comparisons=comparisons,
        subtitle_coverage_people={key: sum(coverage[person] for person in subset)
                                  for key, subset in group_specs.items()},
    )
    run_timing_path = args.alignment_dir.parent / "cpu_run.json"
    if run_timing_path.is_file():
        report["cpu_run"] = anchor.read(run_timing_path)
    write_json(args.output, report)
    print(json.dumps(report["groups"]["all_40"]["criteria"], indent=2))


if __name__ == "__main__":
    main()
