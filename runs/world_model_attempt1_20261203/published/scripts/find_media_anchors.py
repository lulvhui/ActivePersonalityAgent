"""Flag transcript phrases in recording-timed Memory for independent review."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from amp.perception import decode_observation

from check_timeline import audit_all_turns, load_trajectories, load_world_state, normalized

# Four quotes were independently checked against original video subtitles.
# Person 183 has no such subtitle at these times, so use the explicit audio
# transcript and local timing in the media findings as that case's evidence.
VIDEO_SUBTITLES = {
    "13": (7, "M5", [92.8, 95.1], "my favorite color was brown / but then it changed to purple"),
    "56": (9, "M9", [199.1, 200.6], "there's a bunch of open fields and parks"),
    "105": (11, "M19", [333.0, 334.6], "and what that item means to someone is what matters"),
    "144": (12, "M19", [333.4, 334.6], "in fact i think i am the navigator amongst my friends"),
}
MEMORY_AUDIO = {
    "183": (8, "M16", [158.0, 163.0], "it's rather medium, somewhere between difficult and easy"),
}

def ngrams(words, width):
    return {tuple(words[index:index + width]) for index in range(len(words) - width + 1)}


def candidate_anchors(trajectory, turns, width):
    phrases = defaultdict(set)
    for index, turn in enumerate(turns, 1):
        for phrase in ngrams(normalized(turn["A"]).split(), width):
            phrases[phrase].add(index)
    unique = {phrase: next(iter(indices)) for phrase, indices in phrases.items() if len(indices) == 1}
    for record in trajectory["memory"]["observations"]:
        if record["modality"] not in {"audio", "audio_video"}:
            continue
        findings = decode_observation(record["content"])["observations"]
        start, end = record["retrieval_window"]
        by_turn = defaultdict(set)
        for phrase in ngrams(normalized(findings).split(), width) & unique.keys():
            by_turn[unique[phrase]].add(" ".join(phrase))
        for index, matches in sorted(by_turn.items()):
            left, right = turns[index - 1]["time_a"]
            separation = max(0, start - right, left - end)
            yield {
                "turn": index, "memory_id": record["id"], "modality": record["modality"],
                "memory_window_seconds": [start, end], "world_state_answer_seconds": [left, right],
                "minimum_separation_seconds": round(separation, 3),
                "unique_shared_phrases": sorted(matches),
            }


def confirm_anchor(candidates, pid, entry, evidence):
    turn, memory_id, recording_times, text = entry
    anchor = next(
        candidate for candidate in candidates[pid]
        if candidate["turn"] == turn and candidate["memory_id"] == memory_id
    )
    if anchor["minimum_separation_seconds"] <= 2:
        raise ValueError(f"Reviewed anchor no longer shows a mismatch for {pid}")
    return {
        "person_id": pid, **anchor, "evidence": evidence,
        "checked_recording_seconds": recording_times, "checked_text": text,
    }


def record_stop(report_path, candidates):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    direct = [
        confirm_anchor(candidates, pid, entry, "original_video_subtitles")
        for pid, entry in VIDEO_SUBTITLES.items()
    ]
    audio = [
        confirm_anchor(candidates, pid, entry, "audio_video_memory_with_local_audio_times")
        for pid, entry in MEMORY_AUDIO.items()
    ]
    eligible = report["timeline_audit"]["amended_full_audit"]["eligible_person_ids"]
    excluded = set(VIDEO_SUBTITLES) | set(MEMORY_AUDIO)
    remaining = [pid for pid in eligible if pid not in excluded]
    if len(eligible) - len(direct) >= 10 or len(remaining) >= 10:
        raise ValueError("Reviewed time mismatches do not trigger the stop threshold")
    report["timeline_audit"]["media_followup"] = {
        "status": "stopped_below_minimum_sample",
        "minimum_people": 10,
        "reviewed_mismatches": direct + audio,
        "maximum_eligible_people_based_on_video_subtitles_alone": len(eligible) - len(direct),
        "people_not_excluded_by_reviewed_mismatches": remaining,
        "unconfirmed_candidates_over_two_seconds": {
            pid: sum(anchor["minimum_separation_seconds"] > 2 for anchor in anchors)
            for pid, anchors in candidates.items() if pid not in excluded
        },
    }

    calls_dir = report_path.parent / "calls"
    counts = Counter()
    final_outcomes = Counter()
    rewrite_outcomes = Counter()
    models = defaultdict(set)
    for path in sorted(calls_dir.glob("*.json")):
        call = json.loads(path.read_text(encoding="utf-8"))
        if call["status"] != "complete":
            raise ValueError(f"Call did not complete: {path.name}")
        kind, output = call["kind"], call["output"]
        counts[kind] += 1
        if kind == "final":
            decision = output["decision"]
            models[kind].add(decision["model"])
            final_outcomes["truncated" if decision.get("finish_reason") == "length" else output["final_status"]] += 1
        else:
            models[kind].add(output["model"])
            if kind == "rewrite":
                response = json.loads(output["text"])
                value = response.get("description", response.get("description_key"))
                rewrite_outcomes["returned_description" if value else "returned_null"] += 1
                rewrite_outcomes["nonstandard_description_key"] += "description_key" in response
    if not counts["final"] or not counts["rewrite"] or report.get("credential_present") is not True:
        raise ValueError("Stop report requires the archived API logs")
    if counts["choice"] or report["choice_requests"] or report["metrics"] is not None:
        raise ValueError("Stop report assumes that no contrastive selections ran")
    report.pop("error_type", None)
    report.update(
        status="stopped_after_independent_recording_mismatches",
        conclusion="未运行对比选择，无法判定可行性",
        api_calls={"text": sum(counts.values()) - counts["final"], "final": counts["final"],
                   "total": sum(counts.values())},
        api_output_audit={
            "by_stage": dict(counts),
            "actual_model_ids": {kind: sorted(names) for kind, names in models.items()},
            "final_outcomes": dict(final_outcomes),
            "rewrite_outcomes": dict(rewrite_outcomes),
            "rewrite_review_completed": False,
            "choice_calls": 0,
        },
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--update-stop-report", type=Path)
    parser.add_argument("--minimum-words", type=int, default=7)
    args = parser.parse_args()
    if not (args.output or args.update_stop_report):
        parser.error("Specify --output, --update-stop-report, or both")
    world = load_world_state()
    candidates = {}
    for trajectory in load_trajectories():
        pid = trajectory["person_id"]
        turns = world[pid]["turns"]
        if pid == "102" or audit_all_turns(trajectory, turns)["failures"]:
            continue
        candidates[pid] = list(candidate_anchors(trajectory, turns, args.minimum_words))
    result = {
        "method": "Exact contiguous n-grams unique among each person's answer turns, searched in audio and audio_video findings. Hits require review for attribution and references to other clips.",
        "minimum_words": args.minimum_words,
        "candidates": candidates,
    }
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.update_stop_report:
        record_stop(args.update_stop_report, candidates)


if __name__ == "__main__":
    main()
