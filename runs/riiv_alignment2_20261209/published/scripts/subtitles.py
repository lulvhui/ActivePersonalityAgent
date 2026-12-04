#!/usr/bin/env python3
"""Audit RIIV subtitle coverage and extract sampled display timelines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.align_riiv_transcripts import DATA, read_transcripts, write_json

ATTEMPT3 = ROOT / "runs/world_model_attempt3_20261205/published/scripts/anchor.py"
spec = importlib.util.spec_from_file_location("attempt3_anchor", ATTEMPT3)
anchor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(anchor)

FPS, WIDTH, HEIGHT = anchor.FPS, anchor.WIDTH, anchor.HEIGHT
PILOT = ["39", "64", "93", "142", "113"]
SEED = 20261209
CROP = f"crop=iw:ih*0.3:0:ih*0.7,scale={WIDTH}:{HEIGHT}"
FRAME_SIZE = WIDTH * HEIGHT * 3


def cohort(transcripts):
    ordered = sorted(set(transcripts) - set(PILOT), key=int)
    return PILOT, random.Random(SEED).sample(ordered, 15)


def rasters(frame, include_gray):
    """Use the Attempt 3 color masks and English OCR page modes."""
    red, green, blue = (frame[:, :, channel] for channel in range(3))
    yellow = (red > 150) & (green > 105) & (blue < 105)
    white = (red > 170) & (green > 170) & (blue > 170)
    dark = green < 105
    near_dark = np.zeros_like(dark)
    for shift in (-5, -3, 3, 5):
        near_dark |= np.roll(dark, shift, axis=0) | np.roll(dark, shift, axis=1)
    white &= near_dark
    found = False
    for name, mask in (("yellow", yellow), ("white", white)):
        rows = np.flatnonzero(mask.sum(axis=1) >= 12)
        for _, group in itertools.groupby(enumerate(rows), lambda pair: pair[0] - pair[1]):
            segment = [row for _, row in group]
            if not 6 <= len(segment) <= 40:
                continue
            crop = mask[segment[0]:segment[-1] + 1]
            inks = np.flatnonzero(crop.sum(axis=0) > 0)
            if len(inks) < 35:
                continue
            found = True
            crop = crop[:, inks[0]:inks[-1] + 1]
            raster = np.pad(np.where(crop, 0, 255).astype(np.uint8), 8, constant_values=255)
            yield f"{name}_{segment[0] // 5}", raster, 7
    if include_gray or not found:
        yield "gray", green[20:], 11


def recognize(raw, ocr, cache, include_gray):
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    result = []
    for name, raster, mode in rasters(frame, include_gray):
        digest = hashlib.blake2s(raster.tobytes(), digest_size=12).digest()
        previous = cache.get(name)
        if previous is None or previous[0] != digest:
            cache[name] = digest, ocr.read(raster, mode)
        text = cache[name][1]
        if text and anchor.tokens(text):
            result.append((name, text))
    return result


def ffmpeg(video, filters, seek=None):
    before_input = [] if seek is None else ["-ss", f"{seek:.3f}"]
    frame_limit = [] if seek is None else ["-frames:v", "1"]
    return ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", *before_input,
            "-i", str(video), "-map", "0:v:0", "-an", "-filter_threads", "1",
            "-vf", filters, *frame_limit, "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]


def duration_seconds(video):
    duration = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=duration:format=duration", "-of", "json", str(video)]
    )
    metadata = json.loads(duration)
    return float(metadata["streams"][0].get("duration") or metadata["format"]["duration"])


def transcript_ngrams(turns):
    sequences = [anchor.tokens(text) for pair in turns for text in pair]
    return set().union(*(anchor.ngrams(tokens, 4) for tokens in sequences))


def coverage(job):
    person, path, turns = job
    duration = duration_seconds(path)
    phrases = transcript_ngrams(turns)
    ocr, cache = anchor.OCR(), {}
    samples = []
    try:
        for count in (12, 31):
            for index in range(count):
                seconds = duration * (index + 0.5) / count
                raw = subprocess.check_output(ffmpeg(path, CROP, seconds))
                choices = recognize(raw, ocr, cache, True)
                evidence = [
                    {"text": text, "raster": name, "matched_fourgrams": sorted(" ".join(phrase) for phrase in matches)}
                    for name, text in choices
                    if (matches := anchor.ngrams(anchor.tokens(text), 4) & phrases)
                ]
                samples.append({"seconds": round(seconds, 3), "evidence": evidence, "ocr": choices})
            if any(sample["evidence"] for sample in samples):
                break
    finally:
        ocr.close()
    return {"person_id": person, "duration_seconds": duration, "samples": samples,
            "has_subtitles": any(sample["evidence"] for sample in samples)}


def choose_text(choices, phrases):
    """Keep the best OCR reading while allowing unquoted subtitle text."""
    masked = [(name, text) for name, text in choices if name != "gray"]
    candidates = [text for _, text in choices]
    if len(masked) > 1:
        candidates.append(" ".join(text for _, text in sorted(masked, key=lambda row: int(row[0].split("_")[1]))))
    if not candidates:
        return ""
    def rank(text):
        tokens = anchor.tokens(text)
        matches = anchor.ngrams(tokens, 4) & phrases
        return (len(matches), len(matches) / max(1, len(tokens) - 3),
                sum(len(word) >= 3 for word in tokens))
    return max(candidates, key=rank)


def merge_frames(frames, duration):
    lines = []
    for index, text in enumerate(frames):
        if not text:
            continue
        start, end = index / FPS, min((index + 1) / FPS, duration)
        if start >= end:
            break
        if lines and lines[-1]["end"] == start and anchor.tokens(lines[-1]["text"]) == anchor.tokens(text):
            lines[-1]["end"] = end
        else:
            lines.append({"text": text, "start": start, "end": end})
    return lines


def timeline(job):
    person, path, turns, directory = job
    output = directory / f"{person}.json"
    duration = duration_seconds(path)
    phrases = transcript_ngrams(turns)
    ocr, cache = anchor.OCR(), {}
    frames = []
    try:
        with subprocess.Popen(ffmpeg(path, f"fps={FPS},{CROP}"), stdout=subprocess.PIPE) as process:
            for index in itertools.count():
                raw = process.stdout.read(FRAME_SIZE)
                if not raw:
                    break
                choices = recognize(raw, ocr, cache, index % 2 == 0)
                frames.append(choose_text(choices, phrases))
            if process.wait():
                raise RuntimeError(f"Subtitle decode failed for {path}")
    finally:
        ocr.close()
    lines = merge_frames(frames, duration)
    write_json(output, {"person_id": person, "fps": FPS, "frames": len(frames), "lines": lines})
    return person, len(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--all", action="store_true", help="extract timelines for all people")
    parser.add_argument("--coverage-file", type=Path, help="skip timeline OCR for audited negatives")
    parser.add_argument("mode", choices=("coverage", "timeline"))
    args = parser.parse_args()
    transcripts = read_transcripts(args.dataset_root / "world_model/world_state_annotated.json")
    pilot, random_people = cohort(transcripts)
    write_json(args.output_dir / "cohort.json", {"seed": SEED, "alignment1": pilot, "random": random_people})
    people = sorted(transcripts, key=int) if args.mode == "coverage" or args.all else pilot + random_people
    if args.mode == "timeline" and args.coverage_file:
        coverage = {row["person_id"]: row["has_subtitles"] for row in anchor.read(args.coverage_file)["people"]}
        people = [person for person in people if coverage[person]]
    jobs = [(person, args.dataset_root / "videos" / person / "part 1.mp4", transcripts[person])
            for person in people]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.mode == "coverage":
            rows = []
            for row in executor.map(coverage, jobs):
                rows.append(row)
                print(row["person_id"], row["has_subtitles"], flush=True)
            count = sum(row["has_subtitles"] for row in rows)
            write_json(args.output_dir / "subtitle_coverage_ocr.json",
                       {"checked": len(rows), "with_subtitles": count,
                        "without_subtitles": len(rows) - count, "people": rows})
        else:
            for person, count in executor.map(timeline, [(*job, args.output_dir / "subtitles") for job in jobs]):
                print(person, count, flush=True)


if __name__ == "__main__":
    main()
