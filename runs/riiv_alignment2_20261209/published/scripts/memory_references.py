#!/usr/bin/env python3
"""Freeze uniquely attributable, explicitly timed quotes from archived RIIV Memory."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import re

from subtitles import DATA, OUT, ROOT, anchor, cohort, duration_seconds, read_transcripts, write_json
from amp.perception import decode_observation

ATTEMPTS = ("world_model_attempt2_20261204", "world_model_attempt3_20261205")
SPEAKER = re.compile(r"\b(?:candidate|interviewee|test taker|examinee|she|he|her|his)\b", re.I)
VOICE = re.compile(r"\b(?:say\w*|said|states?|speak\w*|spoken|begins?|answers?|respond\w*|"
                   r"repl\w*|utters?|phrase|word|voice|vocal|emphasis|asks?|pronounc\w*|"
                   r"intonation|audib\w*|spee\w*|quot\w*|deliver\w*|articulat\w*)\b", re.I)
SUBTITLE = re.compile(r"\b(?:subtitl\w*|caption\w*|on[- ]screen)\b", re.I)
AMBIGUOUS = re.compile(r"\b(?:before|after|then|follow(?:s|ing|ed)|prior clip|previous clip)\b", re.I)
DURATION = re.compile(r"^\s+(?:of (?:speech|silence|audio)|long|duration)\b", re.I)
QUOTE = re.compile(r"""“([^”]+)”|"([^"]+)"|(?<!\w)‘(.+?)’(?!\w)|(?<!\w)'(.+?)'(?!\w)""")
NUMBER = r"(?:\d{1,2}:\d{2}(?:\.\d+)?|\d{1,3}(?:\.\d+)?)"
TIME = re.compile(
    rf"(?<![\w.:])(?P<first>{NUMBER})\s*(?:s(?:ec(?:onds?)?)?\b\.?\s*)?"
    rf"(?:[-–—]|\bto\b|\band\b)\s*[~≈]?(?P<last>{NUMBER})\s*(?:s(?:ec(?:onds?)?)?\b|(?<=\d)(?=[),:]))"
    rf"|(?<![\w.:])(?P<point>{NUMBER})\s*s(?:ec(?:onds?)?)?\b"
    r"|(?<![\w.:])(?P<clock>\d{1,2}:\d{2}(?:\.\d+)?)(?![\w.:])", re.I,
)


def seconds(text):
    minutes, delimiter, value = text.rpartition(":")
    return (int(minutes) * 60 if delimiter else 0) + float(value)


def quote_candidates(findings, phrases, retrieval_window):
    """Bind a verbatim candidate quote to a timestamp in the same finding."""
    start, end = retrieval_window
    for finding in findings.splitlines():
        if (anchor.ABSENCE.search(finding) or SUBTITLE.search(finding)
                or re.search(r"\b(?:end|start) of the (?:prior|previous|next) clip\b", finding, re.I)
                or not SPEAKER.search(finding) or not VOICE.search(finding)):
            continue
        quoted = list(QUOTE.finditer(finding))
        timings = [match for match in TIME.finditer(finding)
                   if all(not (q.start() <= match.start() < q.end()) for q in quoted)]
        for quote_match in quoted:
            quote = next(group for group in quote_match.groups() if group is not None)
            hits = anchor.ngrams(anchor.tokens(quote), anchor.ANCHOR_WORDS) & phrases.keys()
            targets = {phrases[phrase] for phrase in hits}
            if len(targets) != 1:
                continue
            local = []
            for mention in timings:
                left, right = sorted((mention, quote_match), key=lambda match: match.start())
                between = finding[left.end():right.start()]
                if (len(between) > 85 or re.search(r"[;.!?]", between) or AMBIGUOUS.search(between)
                        or DURATION.search(finding[mention.end():])):
                    continue
                if any(left.end() <= q.start() < right.start() for q in quoted):
                    continue
                if any(left.end() <= t.start() < right.start() for t in timings):
                    continue
                first = seconds(mention["first"] or mention["point"] or mention["clock"])
                last = seconds(mention["last"]) if mention["last"] else first
                if 0 <= first <= last <= end - start and last - first <= 2:
                    local.append((first, last, mention.group().strip()))
            if len(local) == 1:
                first, last, time_text = local[0]
            elif not timings and end - start <= 2:
                first, last, time_text = 0, end - start, None
            else:
                continue
            yield dict(turn=next(iter(targets)) + 1, quote=quote, finding=finding,
                       matched_fourgrams=sorted(" ".join(phrase) for phrase in hits),
                       local_time_text=time_text, location_seconds=[start + first, start + last],
                       reference_seconds=start + (first + last) / 2)


def anchor_source(path, person):
    """Verify the historical recording identity using only anchor metadata."""
    def project(pairs):
        return {key: value for key, value in pairs if key in {"person_id", "video"}}

    doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=project)
    video = Path(doc["video"])
    if doc["person_id"].zfill(2) != person or video.parent.name.zfill(2) != person or video.name != "part 1.mp4":
        raise ValueError(f"Anchor archive does not identify this Part 1 recording: {path}")
    return str(path.relative_to(ROOT))


def collect(people, transcripts, dataset_root):
    by_person = {person: {} for person in people}
    manifests = {}
    for attempt in ATTEMPTS:
        published = ROOT / "runs" / attempt / "published"
        manifest = published / "sample.json"
        manifests[attempt] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for row in anchor.read(manifest)["sampled"]:
            person = row["person_id"].zfill(2)
            if person not in by_person:
                continue
            archive = published / "anchors" / f"{row['person_id']}.json"
            by_person[person].setdefault(row["source"], []).append(
                {"attempt": attempt, "sample_manifest": str(manifest.relative_to(ROOT)),
                 "historical_anchor_file": anchor_source(archive, person)})
    report = {"manifest_sha256": manifests, "people": {}, "references": []}
    for person, sources in by_person.items():
        turns = [dict(Q=q, A=a) for q, a in transcripts[person]]
        phrases = anchor.unique_phrases(turns, anchor.ANCHOR_WORDS)
        records_seen = Counter()
        shortlisted = {}
        duration = duration_seconds(dataset_root / "videos" / person / "part 1.mp4")
        for source, provenance in sources.items():
            trajectory = anchor.projected_trajectory(source)
            if trajectory["dataset"] != "IELTS" or str(trajectory["person_id"]).zfill(2) != person:
                raise ValueError(f"Wrong recording trajectory: {source}")
            for record in anchor.media_records(trajectory):
                if record["modality"] not in ("audio", "audio_video"):
                    continue
                records_seen["audio_records"] += 1
                window = record["retrieval_window"]
                if not 0 <= window[0] < window[1] <= duration + 0.05:
                    records_seen["outside_part1"] += 1
                    continue
                findings = decode_observation(record["content"])["observations"]
                for item in quote_candidates(findings, phrases, window):
                    records_seen["timed_quote_candidates"] += 1
                    item.update(person_id=person, trajectory=str(source) + "/trajectories.json",
                                source_attempts=provenance, record_id=record["id"],
                                observation_id=record["observation_id"], modality=record["modality"],
                                media_id=trajectory["observations"][record["observation_id"]].get("media_id"),
                                retrieval_window_seconds=window,
                                memory_content_sha256=hashlib.sha256(record["content"].encode()).hexdigest())
                    key = (window[1] - window[0], window[0], record["id"], item["reference_seconds"], item["quote"])
                    current = shortlisted.get(item["turn"])
                    if current is None or key < current[0]:
                        shortlisted[item["turn"]] = key, item
        report["people"][person] = dict(source_count=len(sources), references=len(shortlisted), **records_seen)
        report["references"].extend(item for _, item in (shortlisted[turn] for turn in sorted(shortlisted)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT / "memory_references.json")
    args = parser.parse_args()
    transcripts = read_transcripts(args.dataset_root / "world_model/world_state_annotated.json")
    pilot, random_people = cohort(transcripts)
    report = collect(pilot + random_people, transcripts, args.dataset_root)
    write_json(args.output, report)
    print(f"Froze {len(report['references'])} independent Memory points")


if __name__ == "__main__":
    main()
