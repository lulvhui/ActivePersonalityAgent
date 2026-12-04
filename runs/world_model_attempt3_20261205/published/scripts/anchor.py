"""Sample the label-blind cohort and locate unique answer text in original subtitles."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes as C
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from amp.perception import decode_observation

SEED = 20261205
PRIOR = ROOT / "runs/world_model_attempt2_20261204/published"
MOUNT = Path("/mnt/r6_hdd4t/lhlu")
ACQUISITION = MOUNT / "teacher_perception_acquisition_20261130"
IELTS = MOUNT / "IELTS_2"
WORLD = IELTS / "world_model/world_state_annotated.json"
EXCLUDED = {102, 13, 56, 105, 144, 183, 106}
FINDING_WORDS = re.compile(
    r"\b(?:answer\w*|respond\w*|speak\w*|deliver\w*|explain\w*|elaborat\w*|"
    r"smil\w*|gestur\w*|paus\w*|hesitat\w*|facial|express\w*|gaze|laugh\w*|"
    r"voic\w*|posture|tone|pace|fluency|articulat\w*|nod\w*|glanc\w*|describ\w*|hand[s]?|lean\w*|cadence|pitch|enumerat\w*)\b", re.I)
CANDIDATE_WORDS = re.compile(r"\b(?:candidat\w*|interviewee|speaker|woman|female|she|her|man|male|he|his|examinee|test taker)\b", re.I)
FIELDS = {"person_id", "sample_id", "dataset", "split", "run_status", "stop_reason",
          "memory", "observations", "id", "observation_id", "content", "modality",
          "retrieval_window", "steps", "pool", "status", "media_id", "time", "question"}
FPS = 2
WIDTH = 960
HEIGHT = 158
ANCHOR_WORDS = 4
FRAME_SECONDS = 1 / FPS
ABSENCE = re.compile(r"^\s*(?:no (?:utterance|words|phrase|mention)|(?:the )?goal\b)", re.I)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def projected_trajectory(source):
    def project(pairs):
        return {k:v for k,v in pairs if k in FIELDS or k.startswith(("active_", "global_"))}

    doc = json.loads((Path(source) / "trajectories.json").read_text(), object_pairs_hook=project)
    assert len(doc) == 1
    return doc[0]


def world_text():
    def project(pairs):
        return {k:v for k,v in pairs if k.isdecimal() or k in {"turns", "Q", "A"}}

    return json.loads(WORLD.read_text(), object_pairs_hook=project)


def freeze():
    path = OUT / "sample.json"
    if path.exists():
        return read(path)
    progress = (ACQUISITION / "progress.json").read_bytes()
    pool = {}
    for row in json.loads(progress)["samples"]:
        family, pid = row["sample_id"].split(":")
        if family != "IELTS" or row["status"] not in ("complete", "reused_complete"):
            continue
        if int(pid) in EXCLUDED:
            continue
        source = row["source"]
        trajectory = projected_trajectory(source)
        if (trajectory["dataset"] == "IELTS" and trajectory["split"] == "train"
                and trajectory["run_status"] == "complete" and trajectory["memory"]["observations"]):
            pool[int(pid)] = {"person_id": pid, "source": source, "acquisition_status": row["status"]}
    ordered = sorted(pool)
    prior = read(PRIOR / "sample.json")
    if ordered != prior["eligible_pool"] or hashlib.sha256(progress).hexdigest() != prior["progress_sha256"]:
        raise ValueError("Acquisition manifest does not match the frozen attempt 2 pool")
    chosen = ordered
    sample = dict(seed=SEED, progress_sha256=hashlib.sha256(progress).hexdigest(),
                  excluded_person_ids=sorted(EXCLUDED), eligible_pool=ordered,
                  sampled=[pool[pid] for pid in chosen])
    write(path, sample)
    return sample


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def ngrams(words, width):
    return {tuple(words[i:i + width]) for i in range(len(words) - width + 1)}


def unique_phrases(turns, width):
    index = defaultdict(set)
    for i, turn in enumerate(turns):
        for phrase in ngrams(tokens(turn["A"]), width):
            index[phrase].add(i)
        for phrase in ngrams(tokens(turn["Q"]), width):
            index[phrase].add(None)
    return {phrase: next(iter(ids)) for phrase, ids in index.items()
            if len(ids) == 1 and None not in ids and sum(len(w) >= 4 for w in phrase) >= 2}


def overlap(first, second):
    return max(first[0], second[0]) < min(first[1], second[1])


def media_records(trajectory):
    records = trajectory["memory"]["observations"]
    observations = trajectory["observations"]
    return [r for r in records if r["modality"] in ("audio", "audio_video", "video")
            and isinstance(r.get("retrieval_window"), list)
            and observations.get(r["observation_id"], {}).get("time") == r["retrieval_window"]]


def match_records(records, phrases):
    hits = {}
    for record in records:
        findings = decode_observation(record["content"])["observations"] or ""
        matches = set()
        for line in findings.splitlines():
            if not ABSENCE.search(line):
                matches.update(ngrams(tokens(line), ANCHOR_WORDS).intersection(phrases))
        hits[record["id"]] = matches
    return hits


class OCR:
    def __init__(self):
        self.lib = C.CDLL("libtesseract.so.4")
        for name, result, args in (
            ("Create", C.c_void_p, []),
            ("Init3", C.c_int, [C.c_void_p, C.c_char_p, C.c_char_p]),
            ("SetPageSegMode", None, [C.c_void_p, C.c_int]),
            ("SetImage", None, [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]),
            ("GetUTF8Text", C.c_void_p, [C.c_void_p]),
            ("Delete", None, [C.c_void_p]),
        ):
            function = getattr(self.lib, "TessBaseAPI" + name)
            function.restype, function.argtypes = result, args
        self.lib.TessDeleteText.argtypes = [C.c_void_p]
        self.handle = self.lib.TessBaseAPICreate()
        if self.lib.TessBaseAPIInit3(self.handle, os.fsencode(os.environ["TESSDATA_PREFIX"]), b"eng"):
            raise RuntimeError("Could not load English OCR data")

    def read(self, array, mode):
        array = np.ascontiguousarray(array)
        height, width = array.shape
        self.lib.TessBaseAPISetPageSegMode(self.handle, mode)
        self.lib.TessBaseAPISetImage(self.handle, array.ctypes.data, width, height, 1, width)
        result = self.lib.TessBaseAPIGetUTF8Text(self.handle)
        if not result:
            return ""
        result_text = C.string_at(result).decode(errors="replace")
        self.lib.TessDeleteText(result)
        return " ".join(result_text.split())

    def close(self):
        self.lib.TessBaseAPIDelete(self.handle)


def subtitle_frames(video, needed, phrases):
    ocr = OCR()
    command = ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(video), "-an",
               "-filter_threads", "1", "-vf", f"fps={FPS},crop=iw:ih*0.3:0:ih*0.7,scale={WIDTH}:{HEIGHT}",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        previous = {}
        try:
            for i in itertools.count():
                raw = process.stdout.read(WIDTH * HEIGHT * 3)
                if not raw:
                    break
                time = (i + 0.5) / FPS
                if len(raw) != WIDTH * HEIGHT * 3:
                    raise ValueError("Incomplete decoded subtitle frame")
                if not any(start <= time <= end for start, end in needed):
                    continue
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
                red, green, blue = (frame[:, :, channel] for channel in range(3))
                yellow = (red > 150) & (green > 105) & (blue < 105)
                white = (red > 170) & (green > 170) & (blue > 170)
                dark = green < 105
                near_dark = np.zeros_like(dark)
                for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-5, 0), (5, 0), (0, -5), (0, 5)):
                    near_dark |= np.roll(dark, (dy, dx), axis=(0, 1))
                white &= near_dark
                raster_choices = []
                for name, mask in (("yellow", yellow), ("white", white)):
                    rows = np.flatnonzero(mask.sum(axis=1) >= 12)
                    for _, group in itertools.groupby(enumerate(rows), lambda pair: pair[0] - pair[1]):
                        segment = [row for _, row in group]
                        if 6 <= len(segment) <= 40:
                            crop = mask[segment[0]:segment[-1] + 1]
                            inks = np.flatnonzero(crop.sum(axis=0) > 0)
                            if len(inks) < 35:
                                continue
                            crop = crop[:, inks[0]:inks[-1] + 1]
                            raster_choices.append((f"{name}_{segment[0] // 5}",
                                                   np.pad(np.where(crop, 0, 255).astype(np.uint8),
                                                          ((8, 8), (8, 8)), constant_values=255), 7))
                if not raster_choices or (i % 2 == 0):
                    raster_choices.append(("gray", green[20:], 11))
                for name, raster, mode in raster_choices:
                    digest = hashlib.blake2s(raster.tobytes(), digest_size=12).digest()
                    cached = previous.get(name)
                    if cached and digest == cached[0]:
                        text = cached[1]
                    else:
                        text = ocr.read(raster, mode)
                        previous[name] = digest, text
                    if ngrams(tokens(text), ANCHOR_WORDS).intersection(phrases):
                        yield time, text
        finally:
            ocr.close()
        if process.wait():
            raise RuntimeError(f"ffmpeg failed for {video.parent.name}")


def audit(person, turns):
    pid = person["person_id"]
    trajectory = projected_trajectory(person["source"])
    records = media_records(trajectory)
    phrases = unique_phrases(turns, ANCHOR_WORDS)
    media_hits = match_records(records, phrases)
    paths = sorted((IELTS / "videos" / pid.zfill(2)).glob("part 1.mp4"))
    if not paths:
        paths = sorted((IELTS / "videos" / pid).glob("part 1.mp4"))
    if len(paths) != 1:
        return dict(person_id=pid, error="missing_unique_part1_video", anchored=[], held_out=[])
    windows = {record["id"]: record["retrieval_window"] for record in records}
    needed = [(windows[key][0] - 3, windows[key][1] + 3) for key, hits in media_hits.items() if hits]
    matches, frames = defaultdict(list), []
    manual_path = PRIOR / "visual_subtitles.json"
    manual = read(manual_path).get(pid, []) if manual_path.is_file() else []
    automatic = subtitle_frames(paths[0], needed, phrases) if needed else []
    for time, subtitle, source in sorted(itertools.chain(
            ((t, text, "ocr") for t, text in automatic),
            ((t, text, "visual") for t, text in manual))):
        words = tokens(subtitle)
        strong = ngrams(words, ANCHOR_WORDS).intersection(phrases)
        if not strong:
            continue
        frame = dict(seconds=time, subtitle=subtitle, source=source)
        frames.append(frame)
        for turn in {phrases[phrase] for phrase in strong}:
            tag = {
                key: sorted(" ".join(p) for p in strong.intersection(hits) if phrases[p] == turn)
                for key, hits in media_hits.items() if windows[key][0] <= time <= windows[key][1]
            }
            tag = {key: value for key, value in tag.items() if value}
            matches[turn].append(dict(**frame, direct_memory_matches=tag))
    anchored = []
    rejected = {}
    for index, turn in enumerate(turns):
        rows = matches[index]
        direct = [row for row in rows if row["direct_memory_matches"]]
        if not direct:
            rejected[str(index + 1)] = "no_shared_unique_phrase_in_timed_memory_and_subtitle"
            continue
        if any(b["seconds"] - a["seconds"] > 15 for a, b in zip(rows, rows[1:])):
            rejected[str(index + 1)] = "disjoint_subtitle_locations"
            continue
        start, end = rows[0]["seconds"] - 0.25, rows[-1]["seconds"] + 0.25
        anchored.append(dict(turn=index + 1, question=turn["Q"], answer_anchor=turn["A"],
                             answer_seconds=[start, end], subtitle_evidence=rows, records=[]))
    anchored.sort(key=lambda item: item["answer_seconds"])
    conflicts = {turn["turn"] for left, right in zip(anchored, anchored[1:])
                 if left["turn"] >= right["turn"] or overlap(left["answer_seconds"], right["answer_seconds"])
                 for turn in (left, right)}
    for turn in conflicts:
        rejected[str(turn)] = "conflicting_recording_order_or_interval"
    anchored = [turn for turn in anchored if turn["turn"] not in conflicts]
    mapping = {}
    for record in records:
        key = record["id"]
        spoken = {phrases[p] + 1 for p in media_hits[key]}
        covered = set()
        for turn in anchored:
            interval = turn["answer_seconds"]
            shared = min(windows[key][1], interval[1]) - max(windows[key][0], interval[0])
            turn_id = turn["turn"]
            if shared > FRAME_SECONDS or (shared > 0 and (turn_id in spoken or not spoken)):
                covered.add(turn_id)
        combined = spoken | covered
        if len(combined) != 1 or not covered:
            mapping[key] = dict(mapped_turn=None, subtitle_turns=sorted(covered), memory_turns=sorted(spoken))
            continue
        turn = next(item for item in anchored if item["turn"] in covered)
        findings = decode_observation(record["content"])["observations"] or ""
        description_found = any(FINDING_WORDS.search(line) and CANDIDATE_WORDS.search(line)
                                for line in findings.splitlines())
        mapping[key] = dict(mapped_turn=turn["turn"], has_candidate_behavior=description_found)
        turn["records"].append(dict(record_id=key, modality=record["modality"],
                                    window_seconds=windows[key], findings=findings,
                                    has_candidate_behavior=description_found))
    selected = anchored[-max(3, math.ceil(len(anchored) / 3)):]
    held_out = [turn["turn"] for turn in selected
                if any(record["has_candidate_behavior"] for record in turn["records"])]
    return dict(person_id=pid, video=str(paths[0]), anchored=anchored, rejected_turns=rejected,
                subtitle_frame_count=len(frames), mapping=mapping, selected=[t["turn"] for t in selected],
                held_out=held_out, eligible=len(held_out) >= 3)


def run_person(person, turns, refresh=False):
    path = OUT / "anchors" / f"{person['person_id']}.json"
    if refresh or not path.exists():
        write(path, audit(person, turns))
    result = read(path)
    available = sum(any(r["has_candidate_behavior"] for r in turn["records"]) for turn in result["anchored"])
    return result["person_id"], len(result["anchored"]), available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--refresh", nargs="+", default=[])
    args = parser.parse_args()
    cohort = freeze()["sampled"]
    print("Sample:", " ".join(person["person_id"] for person in cohort), flush=True)
    if args.sample_only:
        return
    if args.refresh:
        cohort = [person for person in cohort if person["person_id"] in args.refresh]
    world = world_text()
    (OUT / "anchors").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for pid, anchored, available in executor.map(run_person, cohort,
                                                 [world[p["person_id"].zfill(2)]["turns"] for p in cohort],
                                                 [bool(args.refresh)] * len(cohort)):
            print(f"{pid}: {anchored} anchored, {available} with attributable descriptions", flush=True)


if __name__ == "__main__":
    main()
