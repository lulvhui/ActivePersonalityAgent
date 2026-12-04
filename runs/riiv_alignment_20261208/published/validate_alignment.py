#!/usr/bin/env python3
"""Compare RIIV answer times against the published attempt 2 and 3 anchors."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.align_riiv_transcripts import DATA, write_json

ATTEMPTS = ("world_model_attempt2_20261204", "world_model_attempt3_20261205")
TOLERANCE = 1.0
PASS_RATE = 0.95


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def contains(haystack, phrase):
    return any(haystack[i : i + len(phrase)] == phrase for i in range(len(haystack) - len(phrase) + 1))


def load_anchors(runs_dir, world):
    anchors = {}
    for attempt in ATTEMPTS:
        directory = runs_dir / attempt / "published/anchors"
        paths = sorted(directory.glob("*.json"))
        if not paths:
            raise ValueError(f"No published anchor files in {directory}")
        for path in paths:
            evidence = read(path)
            person = evidence["person_id"].zfill(2)
            for row in evidence["anchored"]:
                frames = row["subtitle_evidence"]
                if not any(frame.get("direct_memory_matches") for frame in frames):
                    continue
                turn = row["turn"]
                source = world[person]["turns"][turn - 1]
                if (source["Q"], source["A"]) != (row["question"], row["answer_anchor"]):
                    raise ValueError(f"Source and anchor transcripts differ: {person}/{turn}")
                start, end = row["answer_seconds"]
                if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                    raise ValueError(f"Invalid anchor: {person}/{turn}")
                answer = words(row["answer_anchor"])
                first = bool(answer) and contains(words(frames[0]["subtitle"]), answer[:4])
                last = bool(answer) and contains(words(frames[-1]["subtitle"]), answer[-4:])
                anchors[person, turn] = dict(
                    person_id=person, turn=turn, reference_seconds=[start, end],
                    source=f"{attempt}/published/anchors/{path.name}",
                    first_words_in_first_subtitle=first, last_words_in_last_subtitle=last,
                )
    return anchors


def endpoint_errors(interval, reference):
    return [abs(value - actual) if value is not None else None for value, actual in zip(interval, reference)]


def percentile(values, percentile_fraction):
    if not values:
        return None
    index = (len(values) - 1) * percentile_fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def distribution(errors):
    observed = sorted(error for error in errors if error is not None)
    passed = sum(error <= TOLERANCE for error in observed)
    return dict(count=len(errors), observed=len(observed), missing=len(errors) - len(observed),
                within_one_second=passed, within_one_second_fraction=passed / len(errors) if errors else None,
                median_seconds=percentile(observed, 0.5), p90_seconds=percentile(observed, 0.9),
                p95_seconds=percentile(observed, 0.95), max_seconds=observed[-1] if observed else None)


def summarize(rows):
    usage = {}
    for method in ("aligned", "old_asr"):
        errors = [row[f"{method}_absolute_error_seconds"] for row in rows]
        usage[method] = dict(
            start=distribution([start for start, _ in errors]),
            end=distribution([end for _, end in errors]),
            pooled_endpoints=distribution([error for pair in errors for error in pair]),
            both_endpoints=distribution([None if None in pair else max(pair) for pair in errors]),
        )
    return usage


def validate(world, anchors, people, alignment_dir):
    rows, timings = [], []
    reviewed = turns = 0
    for person in people:
        path = alignment_dir / f"{person}.json"
        result = read(path) if path.is_file() else None
        old_turns = world[person]["turns"]
        turns += len(old_turns)
        if result:
            if result["person_id"] != person or len(result["turns"]) != len(old_turns):
                raise ValueError(f"Alignment person or round count mismatch: {path}")
            timings.append({key: result[key] for key in (
                "person_id", "device", "cpu_threads", "audio_source", "audio_seconds", "wall_seconds",
                "cpu_seconds", "wall_seconds_per_audio_minute", "cpu_seconds_per_audio_minute",
            )})
        for turn, source in enumerate(old_turns, 1):
            prediction = result["turns"][turn - 1] if result else None
            if prediction:
                if (prediction["turn"], prediction["question"]["text"], prediction["answer"]["text"]) != (
                    turn, source["Q"], source["A"]
                ):
                    raise ValueError(f"Round or alignment transcript mismatch: {person}/{turn}")
                reviewed += prediction["needs_review"]
            if (person, turn) not in anchors:
                continue
            row = anchors[person, turn].copy()
            old = source["time_a"]
            aligned = [prediction["answer"][key] for key in ("start", "end")] if prediction else [None, None]
            reference = row["reference_seconds"]
            row.update(aligned_seconds=aligned, old_asr_seconds=old,
                       needs_review=prediction["needs_review"] if prediction else None,
                       aligned_absolute_error_seconds=endpoint_errors(aligned, reference),
                       old_asr_absolute_error_seconds=endpoint_errors(old, reference))
            rows.append(row)
    both_subtitles = [row for row in rows if row["first_words_in_first_subtitle"] and
                      row["last_words_in_last_subtitle"]]
    primary = summarize(rows)
    share = primary["aligned"]["both_endpoints"]["within_one_second_fraction"]
    completed_turns = sum(len(world[entry["person_id"]]["turns"]) for entry in timings)
    total_audio = sum(entry["audio_seconds"] for entry in timings)
    return dict(
        people=people, completed_people=len(timings), rounds=turns, completed_rounds=completed_turns,
        needs_review_rounds=reviewed, needs_review_fraction=reviewed / completed_turns if completed_turns else None,
        tolerance_seconds=TOLERANCE, required_fraction=PASS_RATE,
        anchor_passes_threshold=share >= PASS_RATE if share is not None else None,
        full_cohort_complete=len(timings) == len(people),
        summary=primary, both_boundary_subtitles=summarize(both_subtitles),
        audio_seconds=total_audio,
        wall_seconds_per_audio_minute=sum(entry["wall_seconds"] for entry in timings) * 60 / total_audio if total_audio else None,
        cpu_seconds_per_audio_minute=sum(entry["cpu_seconds"] for entry in timings) * 60 / total_audio if total_audio else None,
        timings=timings, anchors=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="directory with published anchor runs")
    parser.add_argument("--alignment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--people", nargs="+", help="explicit RIIV person IDs")
    cohort.add_argument("--pilot", action="store_true", help="derive the frozen five-person cohort from the anchor files")
    args = parser.parse_args()
    def project_world(pairs):
        return {key: value for key, value in pairs
                if key.isdecimal() or key in {"turns", "Q", "A", "time_a"}}

    source = args.dataset_root / "world_model/world_state_annotated.json"
    world = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=project_world)
    anchors = load_anchors(args.runs_dir, world)
    counts = Counter(person for person, _ in anchors)
    pilot = sorted(counts, key=lambda person: (-counts[person], int(person)))[:5]
    people = pilot if args.pilot else list(dict.fromkeys(person.zfill(2) for person in args.people)) if args.people else sorted(world, key=int)
    if set(people) - world.keys():
        parser.error("Unknown RIIV person IDs")
    report = validate(world, anchors, people, args.alignment_dir)
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in (
        "completed_people", "completed_rounds", "needs_review_fraction", "anchor_passes_threshold",
        "wall_seconds_per_audio_minute", "cpu_seconds_per_audio_minute",
    )}, indent=2))


if __name__ == "__main__":
    main()
