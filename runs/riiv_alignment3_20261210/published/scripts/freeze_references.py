#!/usr/bin/env python3
"""Freeze the CPU cohort and identify independently timed Memory quotes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
ALIGNMENT2 = ROOT / "runs/riiv_alignment2_20261209/published"
sys.path.insert(0, str(ALIGNMENT2 / "scripts"))
from memory_references import quote_candidates
from subtitles import DATA, anchor, duration_seconds, read_transcripts, write_json
from amp.common import digest
from amp.perception import decode_observation

ACQUISITION = DATA.parent / "teacher_perception_acquisition_20261130"
PIPELINE_VIDEOS = DATA.parent / "WWW/TraitEvidenceGraphAgent/data/IELTS/raw/videos"
SEED = 20261210


def freeze_cohort(transcripts):
    prior = anchor.read(ALIGNMENT2 / "cohort.json")
    repeated = prior["alignment1"] + prior["random"]
    pool = sorted(transcripts.keys() - set(repeated), key=int)
    return dict(seed=SEED, repeated_20=repeated, additional_20=random.Random(SEED).sample(pool, 20))


def collect(people, transcripts, dataset_root):
    sources = {person: {} for person in people}
    manifests = {}
    for directory in (ACQUISITION, ACQUISITION / "recovery_20261201", ACQUISITION / "recovery_20261202"):
        manifest = directory / "progress.json"
        content = manifest.read_bytes()
        manifests[str(manifest)] = hashlib.sha256(content).hexdigest()
        for row in json.loads(content)["samples"]:
            family, raw_id = row["sample_id"].split(":", 1)
            person = raw_id.zfill(2)
            if family == "IELTS" and person in sources:
                sources[person].setdefault(row["source"], []).append(
                    dict(manifest=str(manifest), status=row["status"], sample_id=row["sample_id"])
                )

    report = dict(manifest_sha256=manifests, people={}, references=[])
    for person in people:
        turns = [dict(Q=q, A=a) for q, a in transcripts[person]]
        phrases = anchor.unique_phrases(turns, anchor.ANCHOR_WORDS)
        video = dataset_root / "videos" / person / "part 1.mp4"
        pipeline = PIPELINE_VIDEOS / person / "part 1.mp4"
        stat = pipeline.stat()
        duration = duration_seconds(video)
        if stat.st_size != video.stat().st_size or abs(duration_seconds(pipeline) - duration) > 0.001:
            raise ValueError(f"Part 1 recordings differ for {person}")
        media_id = digest([str(pipeline), stat.st_size, stat.st_mtime_ns])
        counters = Counter()
        shortlisted = {}
        for source, provenance in sorted(sources[person].items()):
            trajectory_path = Path(source) / "trajectories.json"
            if not trajectory_path.is_file():
                counters["missing_trajectory"] += 1
                continue
            def project(pairs):
                return {key: value for key, value in pairs if key in anchor.FIELDS or key.startswith(("active_", "global_"))}

            trajectories = json.loads(trajectory_path.read_text(encoding="utf-8"), object_pairs_hook=project)
            if not trajectories:
                counters["empty_trajectory"] += 1
                continue
            trajectory, = trajectories
            if trajectory["dataset"] != "IELTS" or str(trajectory["person_id"]).zfill(2) != person:
                raise ValueError(f"Wrong trajectory: {trajectory_path}")
            counters["trajectories"] += 1
            for record in anchor.media_records(trajectory):
                if record["modality"] not in ("audio", "audio_video"):
                    continue
                counters["audio_records"] += 1
                window = record["retrieval_window"]
                observation = trajectory["observations"][record["observation_id"]]
                if observation.get("media_id") != media_id or not 0 <= window[0] < window[1] <= duration + 0.05:
                    counters["recording_or_window_mismatch"] += 1
                    continue
                findings = decode_observation(record["content"])["observations"] or ""
                for item in quote_candidates(findings, phrases, window):
                    counters["timed_quote_candidates"] += 1
                    item.update(person_id=person, trajectory=str(trajectory_path), source_manifests=provenance,
                                record_id=record["id"], observation_id=record["observation_id"], media_id=media_id,
                                modality=record["modality"], retrieval_window_seconds=window,
                                memory_content_sha256=hashlib.sha256(record["content"].encode()).hexdigest())
                    key = (window[1] - window[0], window[0], record["id"],
                           item["reference_seconds"], item["quote"], source)
                    current = shortlisted.get(item["turn"])
                    if current is None or key < current[0]:
                        shortlisted[item["turn"]] = key, item
        report["people"][person] = dict(pipeline_video=str(pipeline), dataset_video=str(video),
                                        media_id=media_id, video_size_bytes=stat.st_size,
                                        video_seconds=duration, references=len(shortlisted), **counters)
        report["references"].extend(shortlisted[turn][1] for turn in sorted(shortlisted))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    transcripts = read_transcripts(args.dataset_root / "world_model/world_state_annotated.json")
    cohort = freeze_cohort(transcripts)
    people = cohort["repeated_20"] + cohort["additional_20"]
    report = collect(people, transcripts, args.dataset_root)
    write_json(args.output_dir / "cohort.json", cohort)
    write_json(args.output_dir / "memory_references.json", report)
    print(f"Froze {len(report['references'])} Memory points across "
          f"{sum(bool(row['references']) for row in report['people'].values())} people")


if __name__ == "__main__":
    main()
