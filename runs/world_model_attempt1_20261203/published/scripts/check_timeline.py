"""Audit the RIIV Part 1 time base without using labels or making API calls."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

SOURCE_RUNS = Path("/tmp/apa-0665451/runs")
TRAJECTORIES = (
    SOURCE_RUNS / "final_validity_check_20261129/trajectories.json",
    SOURCE_RUNS / "perception_acquisition_20261129/complete_trajectories.json",
)
WORLD_STATE = Path("/mnt/r6_hdd4t/lhlu/IELTS_2/world_model/world_state_annotated.json")
VIDEOS = WORLD_STATE.parent.parent / "videos"
TURN_KEYS = {"turns", "Q", "A", "time_q", "time_a"}
BASE_COMMIT = "629cc4ea7585cf259872b2a7e2268fdd5f30b1f2"

# Manually confirmed text matches in footage-derived Memory for the out-of-bounds
# case. A short shared phrase makes each same-utterance comparison reproducible.
MEDIA_ANCHORS = (
    (2, [25.0, 31.0], "register for this test"),
    (5, [60.0, 68.3], "my pleasure activity is model building"),
    (7, [84.0, 89.0], "i love gardening because i'm relaxing"),
    (8, [92.0, 103.0], "gardening only during the weekends"),
    (10, [123.0, 134.0], "every year i planted dozens of tulips"),
    (11, [147.0, 172.0], "like to plant the watermelon"),
)


def load_world_state():
    # The JSON parser traverses the source document. Only these fields and
    # numeric person keys survive decoding and can reach the audit.
    def project(pairs):
        return {key: value for key, value in pairs if key in TURN_KEYS or key.isdecimal()}

    with WORLD_STATE.open() as source:
        return json.load(source, object_pairs_hook=project)


def normalized(text):
    return " ".join(re.findall(r"[\w']+", text.casefold().replace("’", "'")))


def same_interval(left, right):
    return bool(left and right) and all(
        math.isclose(a, b, abs_tol=0.001) for a, b in zip(left, right)
    )


def audit_transcript(trajectory, turns):
    duration = trajectory["global_scan"]["duration"]
    segments = trajectory["observations"]["global_text"]["segments"]
    indices = (0, len(turns) // 2, len(turns) - 1)
    spot_checks = []
    for index in indices:
        turn = turns[index]
        matches = [
            segment for segment in segments
            if normalized(segment["text"]) == normalized(turn["A"])
            and normalized(segment.get("question", "")) == normalized(turn["Q"])
        ]
        spot_checks.append({
            "turn": index + 1,
            "question_and_answer_text_match": bool(matches),
            "answer_interval_matches_asr_source_time": any(
                same_interval(segment["source_time"], turn["time_a"]) for segment in matches
            ),
            "trajectory_transcript_timing": sorted({segment["timing"] for segment in matches}),
        })

    outside = []
    for index, turn in enumerate(turns, 1):
        for field in ("time_q", "time_a"):
            start, end = turn[field]
            if start < 0 or end < start or end > duration + 1:
                outside.append({"turn": index, "field": field, "seconds": [start, end]})
    return {
        "person_id": trajectory["person_id"],
        "recording_duration_seconds": duration,
        "turns": len(turns),
        "transcript_spot_checks": spot_checks,
        "intervals_outside_recording": outside,
    }


def audit_media_anchors(trajectory, turns):
    anchors = []
    for index, window, phrase in MEDIA_ANCHORS:
        turn = turns[index - 1]
        matching_notes = []
        for record in trajectory["memory"]["observations"]:
            if record["modality"] != "audio_video" or not same_interval(record["retrieval_window"], window):
                continue
            notes = json.loads(record["content"])["observations"]
            if any(phrase in normalized(note) for note in notes):
                matching_notes.append(record["id"])
        matching_turns = [
            number for number, candidate in enumerate(turns, 1)
            if phrase in normalized(candidate["A"])
        ]
        start, end = turn["time_a"]
        separation = round(max(0, start - window[1], window[0] - end), 3)
        anchors.append({
            "turn": index,
            "shared_phrase": phrase,
            "unique_transcript_turn": matching_turns == [index],
            "audio_video_memory_record_ids": matching_notes,
            "recording_window_seconds": window,
            "world_state_answer_seconds": turn["time_a"],
            "minimum_separation_seconds": separation,
            "confirmed_mismatch": separation > 2 and bool(matching_notes) and matching_turns == [index],
        })
    return anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()

    world = load_world_state()
    trajectories = []
    for path in TRAJECTORIES:
        with path.open() as source:
            trajectories.extend(json.load(source))

    ids = {entry["person_id"] for entry in trajectories}
    if len(trajectories) != 15 or len(ids) != 15 or any(
        entry["dataset"] != "IELTS" or entry["split"] != "train" for entry in trajectories
    ):
        raise ValueError("Expected 15 distinct IELTS Train trajectories")

    audits = [
        audit_transcript(entry, world[entry["person_id"]]["turns"])
        for entry in trajectories
    ]
    person = next(entry for entry in trajectories if entry["person_id"] == "102")
    anchors = audit_media_anchors(person, world["102"]["turns"])
    video = VIDEOS / person["person_id"] / "part 1.mp4"
    probed_duration = float(subprocess.check_output([
        args.ffprobe, "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(video),
    ], text=True))
    mismatch = (
        any(audit["intervals_outside_recording"] for audit in audits)
        or any(anchor["confirmed_mismatch"] for anchor in anchors)
    )
    report = {
        "date": "2026-12-04",
        "base_commit": BASE_COMMIT,
        "branch": "feature/bounded-refinement",
        "status": "stopped_timeline_mismatch" if mismatch else "timeline_unverified",
        "conclusion": "未运行，无法判定可行性",
        "timeline_audit": {
            "trajectories": audits,
            "person_with_independent_media_anchors": "102",
            "ffprobe_recording_duration_seconds": probed_duration,
            "ffprobe_matches_trajectory_duration": math.isclose(
                probed_duration, person["global_scan"]["duration"], abs_tol=0.001
            ),
            "media_anchors": anchors,
        },
        "api_calls": {"text": 0, "final": 0, "total": 0},
        "choice_requests": [],
        "metrics": None,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
