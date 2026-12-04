#!/usr/bin/env python3
"""Compare Part 1 pipeline videos with the alignment videos and WAVs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from freeze_references import DATA, OUT, PIPELINE_VIDEOS, anchor, write_json


def probe(path):
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,duration",
         "-of", "json", str(path)]
    ))
    return dict(path=str(path), bytes=path.stat().st_size,
                container_seconds=float(info["format"]["duration"]),
                stream_seconds={row["codec_type"]: float(row["duration"]) for row in info["streams"]})


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(data)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT / "media_check.json")
    args = parser.parse_args()
    people = anchor.read(OUT / "cohort.json")["repeated_20"][:9]
    rows = []
    for person in people:
        pipeline_path = PIPELINE_VIDEOS / person / "part 1.mp4"
        dataset_path = args.dataset_root / "videos" / person / "part 1.mp4"
        pipeline, video, wav = (probe(path) for path in (
            pipeline_path, dataset_path, args.dataset_root / "wav_data" / person / "part 1.wav"
        ))
        pipeline["sha256"], video["sha256"] = checksum(pipeline_path), checksum(dataset_path)
        rows.append(dict(person_id=person, pipeline=pipeline, video=video, wav=wav,
                         video_sha256_equal=pipeline["sha256"] == video["sha256"],
                         wav_minus_mp4_audio_seconds=round(
                             wav["stream_seconds"]["audio"] - video["stream_seconds"]["audio"], 6
                         )))
    write_json(args.output, dict(people=rows,
                               video_sha256_equal_count=sum(row["video_sha256_equal"] for row in rows),
                               max_absolute_wav_minus_mp4_audio_seconds=max(
                                   abs(row["wav_minus_mp4_audio_seconds"]) for row in rows)))


if __name__ == "__main__":
    main()
