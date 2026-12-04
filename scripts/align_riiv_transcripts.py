#!/usr/bin/env python3
"""Align ordered RIIV Part 1 questions and answers to their full recordings."""

import argparse
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import accumulate
import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
import unicodedata
from pathlib import Path
import numpy as np

DATA = Path("/mnt/r6_hdd4t/lhlu/IELTS_2")
MEDIA_CACHE = DATA.parent / "ActivePersonalityAgent/cache/media"
MODEL_DIR = DATA.parent / "models/mms_fa"
WHISPER_MODEL = DATA.parent / "models/medium"
WORD_COVERAGE = 0.70
WHISPER_OPTIONS = dict(
    language="en", task="transcribe", beam_size=5, temperature=0.0,
    condition_on_previous_text=False, word_timestamps=True, vad_filter=True,
    vad_parameters=dict(threshold=0.5, min_speech_duration_ms=0, min_silence_duration_ms=500,
                        speech_pad_ms=400, max_speech_duration_s=30),
)
MODEL_URL = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt"
RATE = 16_000
STRIDE = 320
FRAME_SECONDS = STRIDE / RATE
CORE_FRAMES = 1_200
CONTEXT_FRAMES = 100
SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINALS = dict(zip(
    SMALL[:13] + ["twenty", "thirty", "forty", "fifty", "sixty", "seventy",
                  "eighty", "ninety", "hundred", "thousand", "million", "billion", "trillion"],
    ("zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
     "twelfth twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth "
     "ninetieth hundredth thousandth millionth billionth trillionth").split(),
))
ABBREVIATIONS = {
    "mr": "mister", "mrs": "missus", "ms": "miz", "dr": "doctor", "prof": "professor",
    "e.g.": "for example", "i.e.": "that is", "etc": "et cetera", "ielts": "ielts",
    "nasa": "nasa", "unesco": "unesco", "covid": "covid",
}
TOKEN = re.compile(
    r"(?:[A-Za-z]\.){2,}|\d+(?:,\d{3})*(?:\.\d+|st\b|nd\b|rd\b|th\b)?"
    r"|[A-Za-z]+(?:'[A-Za-z]+)*|[%&]",
    re.IGNORECASE,
)


def cardinal(value):
    if value < 20:
        return SMALL[value]
    if value < 100:
        tens, rest = divmod(value, 10)
        return TENS[tens] + (" " + cardinal(rest) if rest else "")
    for scale, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"),
                        (1_000, "thousand"), (100, "hundred")):
        if value >= scale:
            leading, rest = divmod(value, scale)
            return f"{cardinal(leading)} {name}" + (" " + cardinal(rest) if rest else "")


def normalize(text):
    """Return model words and an audit of spoken-form expansions."""
    folded = unicodedata.normalize("NFKD", text.replace("’", "'").replace("‘", "'"))
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    words, expansions = [], []
    for match in TOKEN.finditer(folded):
        source = match.group()
        lower = source.lower()
        spoken, rule = lower, None
        if source[0].isdigit():
            digits = lower.replace(",", "")
            if "." in digits:
                whole, fraction = digits.split(".")
                spoken = cardinal(int(whole)) + " point " + " ".join(SMALL[int(d)] for d in fraction)
                rule = "decimal"
            elif digits[-2:] in ("st", "nd", "rd", "th"):
                leading, _, last = cardinal(int(digits[:-2])).rpartition(" ")
                spoken = (leading + " " if leading else "") + ORDINALS.get(last, last + "th")
                rule = "ordinal"
            elif len(digits) > 13 or (len(digits) > 1 and digits.startswith("0")):
                spoken = " ".join(SMALL[int(d)] for d in digits)
                rule = "digits"
            elif len(digits) == 4 and 1900 < int(digits) < 2000:
                spoken = "nineteen " + ("oh " if digits[2] == "0" else "") + cardinal(int(digits[2:]))
                rule = "year_1901_to_1999"
            else:
                spoken, rule = cardinal(int(digits)), "cardinal"
        elif lower in ABBREVIATIONS:
            spoken = ABBREVIATIONS[lower]
            if spoken != lower:
                rule = "abbreviation"
        elif "." in lower or (source.isupper() and 2 <= len(source) <= 6 and source not in {"OK", "YES", "NO"}):
            spoken, rule = " ".join(lower.replace(".", "")), "initialism"
        elif source in "%&":
            spoken, rule = {"%": "percent", "&": "and"}[source], "symbol"
        if rule:
            expansions.append({"source": source, "spoken": spoken, "rule": rule})
        words.extend(spoken.split())
    return words, expansions


def read_transcripts(path):
    def project(pairs):
        return {key: value for key, value in pairs if key.isdecimal() or key in {"turns", "Q", "A"}}

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=project)
    return {person: [(row["Q"], row["A"]) for row in data[person]["turns"]] for person in data}


def load_audio(video, media_cache):
    import soundfile as sf
    import torch

    streams = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)]
    ))
    picture = next(stream for stream in streams["streams"] if stream["codec_type"] == "video")
    sound = next(stream for stream in streams["streams"] if stream["codec_type"] == "audio")
    duration = float(picture.get("duration") or streams["format"]["duration"])
    offset = float(sound.get("start_time", 0)) - float(picture.get("start_time", 0))
    stat = video.stat()
    key = hashlib.sha256(json.dumps([str(video), stat.st_size, stat.st_mtime_ns]).encode()).hexdigest()[:24]
    cached = media_cache / f"{key}.full.wav"
    if cached.is_file():
        try:
            samples, rate = sf.read(cached, dtype="float32")
        except (RuntimeError, OSError):
            samples, rate = np.empty(0), 0
        expected = float(sound.get("duration") or duration)
        if samples.ndim == 1 and rate == RATE and abs(len(samples) / RATE - expected) < 0.15:
            return torch.from_numpy(samples), offset, duration, "media_cache"

    decoded = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:a:0",
        "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1",
    ])
    samples = np.frombuffer(decoded, dtype="<f4").copy()
    if not len(samples):
        raise ValueError(f"Empty audio: {video}")
    return torch.from_numpy(samples), offset, duration, "ffmpeg"


def emissions(model, waveform, device):
    """Keep central frames on a common 20 ms sample grid, with edge context."""
    import torch

    count = math.ceil(waveform.numel() / STRIDE)
    pieces = []
    with torch.inference_mode():
        for start in range(0, count, CORE_FRAMES):
            end = min(count, start + CORE_FRAMES)
            left = max(0, start - CONTEXT_FRAMES)
            right = min(count, end + CONTEXT_FRAMES)
            audio = waveform[left * STRIDE : right * STRIDE]
            if right == count:
                required = (right - left - 1) * STRIDE + 400
                audio = torch.nn.functional.pad(audio, (0, max(0, required - audio.numel())))
            prediction, _ = model(audio.unsqueeze(0).to(device))
            pieces.append(prediction[0, start - left : end - left].cpu())
    result = torch.cat(pieces)
    if len(result) != count:
        raise RuntimeError("MMS_FA emitted an unexpected number of frames")
    return result


def edit_matches(reference, hypothesis):
    """Match equal tokens in a global minimum-edit path."""
    run_edit = compiled_edit_matches()
    return run_edit(np.asarray(reference, dtype=np.int32), np.asarray(hypothesis, dtype=np.int32))


@lru_cache(maxsize=1)
def compiled_edit_matches():
    from numba import njit

    return njit(_edit_matches)


def _edit_matches(reference, hypothesis):

    n, m = len(reference), len(hypothesis)
    directions = np.empty((n + 1, m + 1), dtype=np.uint8)
    previous = np.arange(m + 1, dtype=np.int32) * 2
    current = np.empty_like(previous)
    directions[0, :] = 2
    directions[:, 0] = 1
    for i in range(1, n + 1):
        current[0] = 2 * i
        for j in range(1, m + 1):
            substitution = previous[j - 1] + (0 if reference[i - 1] == hypothesis[j - 1] else 3)
            deletion = previous[j] + 2
            insertion = current[j - 1] + 2
            if substitution <= min(deletion, insertion):
                current[j], directions[i, j] = substitution, 0
            elif deletion <= insertion:
                current[j], directions[i, j] = deletion, 1
            else:
                current[j], directions[i, j] = insertion, 2
        previous, current = current, previous

    mapping = np.full(n, -1, dtype=np.int32)
    i, j = n, m
    while i or j:
        direction = directions[i, j]
        if direction == 0:
            i, j = i - 1, j - 1
            if reference[i] == hypothesis[j]:
                mapping[i] = j
        elif direction == 1:
            i -= 1
        else:
            j -= 1
    return mapping


def align_segment(scores, words, word_matches, window, dictionary, offset, duration, *, use_star=True, include_frame_counts=False):
    """Force the supported words in one window and preserve omitted words in output."""
    import torch
    from torchaudio.functional import forced_align, merge_tokens

    star = dictionary["*"]
    entries = [dict(word=word, start=None, end=None, mean_frame_log_probability=None) for word in words]
    targets = [star] if use_star else []
    ranges = []
    for index, (word, hits) in enumerate(zip(words, word_matches)):
        if len(hits) * 2 < len(word):
            if use_star and targets[-1] != star:
                targets.append(star)
            continue
        start = len(targets)
        targets.extend(dictionary[char] for char in word)
        ranges.append((index, start, len(targets)))
    if use_star and targets[-1] != star:
        targets.append(star)

    left, right = window
    total_log_probability = frame_count = 0
    if ranges and right - left >= len(targets) + sum(a == b for a, b in zip(targets, targets[1:])):
        window_scores = scores[left:right]
        if use_star:
            window_scores = window_scores.clone()
            window_scores[:, star] = window_scores[:, :star].amax(dim=-1) - 0.15
        else:
            window_scores = window_scores[:, :star]
        path, probabilities = forced_align(
            window_scores.unsqueeze(0).contiguous(),
            torch.tensor([targets], dtype=torch.int32, device=scores.device),
        )
        spans = merge_tokens(path[0], probabilities[0])
        if [span.token for span in spans] != targets:
            raise RuntimeError("CTC path changed the target sequence")
        for index, start, end in ranges:
            aligned = spans[start:end]
            first = min(duration, max(0.0, offset + (left + aligned[0].start) * FRAME_SECONDS))
            last = min(duration, max(0.0, offset + (left + aligned[-1].end) * FRAME_SECONDS))
            if first >= last:
                continue
            frames = sum(len(span) for span in aligned)
            log_probability = sum(span.score * len(span) for span in aligned)
            entries[index].update(start=round(first, 6), end=round(last, 6),
                                  mean_frame_log_probability=round(log_probability / frames, 6))
            if include_frame_counts:
                entries[index]["matched_character_frames"] = frames
            total_log_probability += log_probability
            frame_count += frames

    aligned_words = [word for word in entries if word["start"] is not None]
    return dict(start=aligned_words[0]["start"] if aligned_words else None,
                end=aligned_words[-1]["end"] if aligned_words else None,
                word_coverage=len(aligned_words) / len(entries) if entries else 0.0,
                mean_frame_log_probability=total_log_probability / frame_count if frame_count else None,
                words=entries)


def review_reasons(segment):
    reasons = []
    words = segment["words"]
    if not words or words[0]["start"] is None or words[-1]["end"] is None:
        reasons.append("missing_boundary_word")
    if segment["word_coverage"] < 0.85:
        reasons.append("low_word_coverage")
    confidence = segment["mean_frame_log_probability"]
    if confidence is None or confidence < -2.5:
        reasons.append("low_frame_confidence")
    return reasons


def align_transcript(scores, turns, dictionary, offset, duration, alignment_device="cpu"):
    import torch

    texts = [text for turn in turns for text in turn]
    normalized = [normalize(text) for text in texts]
    reference = [dictionary[char] for words, _ in normalized for word in words for char in word]
    greedy = scores[:, :dictionary["*"]].argmax(dim=-1)
    starts = torch.cat((torch.ones(1, dtype=torch.bool), greedy[1:] != greedy[:-1]))
    nonblank = torch.where(starts & (greedy != 0))[0].numpy()
    matched = edit_matches(reference, greedy[nonblank].tolist())
    locations = np.full(len(matched), -1, dtype=np.int32)
    locations[matched >= 0] = nonblank[matched[matched >= 0]]

    cursor = 0
    segment_matches, bounds = [], []
    for words, _ in normalized:
        hits = []
        for word in words:
            positions = locations[cursor : cursor + len(word)]
            hits.append(positions[positions >= 0])
            cursor += len(word)
        segment_matches.append(hits)
        grounded = [item for word, item in zip(words, hits) if len(item) * 2 >= len(word)]
        bounds.append((int(grounded[0][0]), int(grounded[-1][-1])) if grounded else None)

    active = [(index, bound) for index, bound in enumerate(bounds) if bound is not None]
    windows = [(0, 0)] * len(texts)
    for pos, (index, (first, last)) in enumerate(active):
        lower = (active[pos - 1][1][1] + first + 1) // 2 if pos else 0
        upper = (last + active[pos + 1][1][0] + 1) // 2 if pos + 1 < len(active) else len(scores)
        windows[index] = (max(lower, first - 100), min(upper, last + 101))

    scores = scores.to(alignment_device)
    segments = []
    for text, (words, expansions), hits, window in zip(texts, normalized, segment_matches, windows):
        segment = align_segment(scores, words, hits, window, dictionary, offset, duration)
        segment.update(text=text, expansions=expansions)
        segments.append(segment)

    results = []
    for index, (question, answer) in enumerate(zip(segments[::2], segments[1::2]), 1):
        reasons = {key: review_reasons(segment) for key, segment in (("question", question), ("answer", answer))}
        results.append(dict(turn=index, question=question, answer=answer,
                            needs_review=any(reasons.values()), review_reasons=reasons))
    return results


def subtitle_tokens(text):
    return tuple(normalize(text.lower())[0])


def subtitle_candidates(subtitle, segments):
    """Score a display line by the ordered transcript words it contains."""
    for index, segment in enumerate(segments):
        if not segment:
            continue
        if len(segment) < 4:
            if any(subtitle[i : i + len(segment)] == segment
                   for i in range(len(subtitle) - len(segment) + 1)):
                yield index, len(segment)
            continue
        matcher = SequenceMatcher(None, segment, subtitle, autojunk=False)
        blocks = matcher.get_matching_blocks()
        longest = max(block.size for block in blocks)
        hits = sum(block.size for block in blocks)
        if longest >= 3 and hits >= 4 and hits >= 0.4 * len(subtitle):
            yield index, hits + longest / 2


def subtitle_windows(turns, lines):
    """Find a maximum-weight monotone path of display lines through Q/A segments."""
    segments = [subtitle_tokens(text) for turn in turns for text in turn]
    scores = [0.0] * len(segments)
    paths = [None] * len(segments)
    for line_i, line in enumerate(lines):
        # Snapshot prefix optima so one display line cannot satisfy two segments.
        prefixes = list(accumulate(range(len(segments)), lambda a, b: a if scores[a] >= scores[b] else b))
        updates = []
        for segment_i, weight in subtitle_candidates(subtitle_tokens(line["text"]), segments):
            previous = prefixes[segment_i]
            updates.append((segment_i, scores[previous] + weight, paths[previous]))
        for segment_i, score, previous_path in updates:
            if score > scores[segment_i]:
                scores[segment_i], paths[segment_i] = score, (line_i, segment_i, previous_path)

    matches = [[] for _ in segments]
    path = paths[max(range(len(scores)), key=scores.__getitem__)] if scores else None
    while path is not None:
        line_i, segment_i, path = path
        matches[segment_i].append(line_i)
    results = []
    for question, answer in zip(matches[::2], matches[1::2]):
        if question and answer:
            results.append(dict(start=lines[question[-1]]["start"], end=lines[answer[0]]["end"],
                                question_lines=question[::-1], answer_lines=answer[::-1]))
        else:
            results.append(None)
    return results


def align_window(model, waveform, turn, window, dictionary, offset, duration, device):
    """Decode one subtitle-scoped audio clip and force its complete Q/A text."""
    start = max(0.0, window["start"] - 2)
    end = min(duration, window["end"] + 2)
    left = max(0, math.ceil((start - offset) * RATE))
    right = min(waveform.numel(), math.floor((end - offset) * RATE))
    normalized = [normalize(text) for text in turn]
    words = [word for part, _ in normalized for word in part]
    if right - left < STRIDE or not all(part for part, _ in normalized):
        return None
    scores = emissions(model, waveform[left:right], device).to(device)
    local_offset = offset + left / RATE
    local_end = min(duration, offset + right / RATE)
    full = align_segment(scores, words, [range(len(word)) for word in words],
                         (0, len(scores)), dictionary, local_offset, local_end,
                         use_star=False, include_frame_counts=True)
    if full["word_coverage"] < 1:
        return None

    split = len(normalized[0][0])
    boundaries = [full["words"][:split], full["words"][split:]]
    result = {}
    for key, entries, text, (_, expansions) in zip(("question", "answer"), boundaries, turn, normalized):
        # Each word's aggregate score is weighted by its matching character frames.
        frames = [entry["matched_character_frames"] for entry in entries]
        confidence = sum(entry["mean_frame_log_probability"] * count
                         for entry, count in zip(entries, frames)) / sum(frames)
        result[key] = dict(start=entries[0]["start"], end=entries[-1]["end"],
                           words=entries, word_coverage=1.0, mean_frame_log_probability=confidence,
                           text=text, expansions=expansions)
    return result, [max(0.0, local_offset), local_end]


def align_with_subtitles(model, waveform, turns, lines, dictionary, offset, duration, device, global_rows):
    windows = subtitle_windows(turns, lines)
    global_results = None
    output = []
    for index, (turn, window) in enumerate(zip(turns, windows), 1):
        local = align_window(model, waveform, turn, window, dictionary, offset, duration, device) if window else None
        if local is None:
            if global_results is None:
                global_results = global_rows()
            row = global_results[index - 1].copy()
            if window is None:
                reason = "subtitle_match_failed" if lines else "no_subtitles"
            else:
                reason = "window_alignment_failed"
            row.update(alignment_source="global", subtitle_window=window,
                       fallback_reason=reason, needs_review=True)
        else:
            segments, audio_window = local
            reasons = {key: review_reasons(segment) for key, segment in segments.items()}
            row = dict(turn=index, **segments, subtitle_window=window, audio_window_seconds=audio_window,
                       alignment_source="subtitle_window", needs_review=any(reasons.values()),
                       review_reasons=reasons)
        output.append(row)
    return output


def refine_whisper_segment(segment, model, waveform, dictionary, offset, duration, device):
    """Refine one Whisper segment on its original audio timeline."""
    raw_words = [dict(text=word.word, start=word.start, end=word.end,
                      probability=word.probability) for word in segment.words or ()]
    words = [word for raw in raw_words for word in normalize(raw["text"])[0]]
    left = max(0, round(segment.start * RATE))
    right = min(waveform.numel(), round(segment.end * RATE))
    clip_start = offset + left / RATE
    clip_end = min(duration, offset + right / RATE)
    fallback = None
    if not words:
        fallback = "no_normalized_words"
    elif right - left < STRIDE or clip_end <= max(0, clip_start):
        fallback = "invalid_segment_window"
    else:
        try:
            scores = emissions(model, waveform[left:right], device).to(device)
            aligned = align_segment(scores, words, [range(len(word)) for word in words],
                                    (0, len(scores)), dictionary, clip_start, clip_end, use_star=False)
            if aligned["word_coverage"] < 1 or any(
                not math.isfinite(word["mean_frame_log_probability"]) for word in aligned["words"]
            ):
                fallback = "incomplete_ctc_alignment"
        except (RuntimeError, ValueError, KeyError) as exc:
            fallback = f"{type(exc).__name__}: {exc}"

    if fallback is not None:
        entries = []
        for raw in raw_words:
            start, end = (max(0.0, min(duration, raw[key] + offset)) for key in ("start", "end"))
            entries.extend(dict(word=word, start=start, end=end) for word in normalize(raw["text"])[0])
    else:
        entries = aligned["words"]
    return dict(id=segment.id, audio_seconds=[segment.start, segment.end], text=segment.text,
                whisper_words=raw_words, words=entries, fallback_reason=fallback,
                source="whisper" if fallback is not None else "mms_fa")


def match_transcript_words(turns, segments):
    """Project the ordered question and answer text onto one global word path."""
    parts = [(text, *normalize(text)) for turn in turns for text in turn]
    reference = [word for _, words, _ in parts for word in words]
    hypothesis = [(segment, word) for segment in segments for word in segment["words"]]
    vocabulary = {word: i for i, word in enumerate(dict.fromkeys(
        reference + [word["word"] for _, word in hypothesis]
    ))}
    mapping = edit_matches([vocabulary[word] for word in reference],
                           [vocabulary[word["word"]] for _, word in hypothesis])
    matched = []
    for word, index in zip(reference, mapping):
        entry = dict(word=word, start=None, end=None)
        if index >= 0:
            segment, hypothesis_word = hypothesis[index]
            if hypothesis_word["start"] < hypothesis_word["end"]:
                entry.update(hypothesis_word, whisper_segment=segment["id"], source=segment["source"])
        matched.append(entry)

    results = []
    cursor = 0
    for text, words, expansions in parts:
        entries = matched[cursor:cursor + len(words)]
        cursor += len(words)
        timed = [word for word in entries if word["start"] is not None]
        start, end = (timed[0]["start"], timed[-1]["end"]) if timed else (None, None)
        coverage = len(timed) / len(words) if words else 0.0
        reasons = []
        if coverage < WORD_COVERAGE:
            reasons.append("low_word_coverage")
        if start is None or start >= end:
            start = end = None
            reasons.append("invalid_interval")
        results.append((dict(text=text, start=start, end=end, words=entries,
                             word_coverage=coverage, expansions=expansions), reasons))

    return [
        dict(turn=index, question=question, answer=answer, alignment_source="retranscribe",
             needs_review=bool(question_reasons or answer_reasons),
             review_reasons=dict(question=question_reasons, answer=answer_reasons))
        for index, ((question, question_reasons), (answer, answer_reasons))
        in enumerate(zip(results[::2], results[1::2]), 1)
    ]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staging = Path(temp.name)
    try:
        with temp:
            json.dump(data, temp, indent=2, ensure_ascii=False, allow_nan=False)
            temp.write("\n")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA, help="RIIV/IELTS directory")
    parser.add_argument("--media-cache", type=Path, default=MEDIA_CACHE, help="read-only cache of full WAVs")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="directory containing MMS_FA model.pt")
    parser.add_argument("--output-dir", type=Path, required=True, help="write one JSON file per person")
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--people", nargs="+", help="RIIV person IDs")
    cohort.add_argument("--all", action="store_true", help="all RIIV people with transcripts")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--mode", choices=["global", "subtitle-window", "retranscribe"], default="global")
    parser.add_argument("--whisper-model", type=Path, default=WHISPER_MODEL)
    parser.add_argument("--subtitle-dir", type=Path, help="directory of person-level OCR timelines")
    parser.add_argument("--subtitle-coverage", type=Path, help="optional visual/OCR audit of subtitle coverage")
    args = parser.parse_args()
    if args.mode == "subtitle-window" and args.subtitle_dir is None:
        parser.error("--subtitle-dir is required for subtitle-window mode")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")

    transcripts = read_transcripts(args.dataset_root / "world_model/world_state_annotated.json")
    people = sorted(transcripts, key=int) if args.all else list(dict.fromkeys(person.zfill(2) for person in args.people))
    if missing := set(people) - transcripts.keys():
        parser.error(f"Unknown RIIV person IDs: {sorted(missing)}")
    coverage = {}
    if args.mode == "subtitle-window" and args.subtitle_coverage:
        audit = json.loads(args.subtitle_coverage.read_text(encoding="utf-8"))
        coverage = {row["person_id"]: row["has_subtitles"] for row in audit["people"]}
        if uncovered := set(people) - coverage.keys():
            parser.error(f"Missing subtitle audit for: {sorted(uncovered, key=int)}")

    model_path = args.model_dir / "model.pt"
    if not model_path.is_file():
        parser.error(f"Missing {model_path}. Download from {MODEL_URL}")
    checksum = hashlib.sha256()
    with model_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    model_sha256 = checksum.hexdigest()
    checksum_file = args.model_dir / "model.sha256"
    if checksum_file.is_file() and model_sha256 != checksum_file.read_text().split()[0]:
        parser.error(f"SHA-256 mismatch for {model_path}")

    import torch
    import torchaudio

    if not torchaudio.__version__.startswith("2.6."):
        parser.error(f"TorchAudio 2.6 is required, found {torchaudio.__version__}")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(args.cpu_threads)
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=True, dl_kwargs={"model_dir": str(args.model_dir)}).to(device).eval()
    dictionary = bundle.get_dict()
    if args.mode == "retranscribe":
        from faster_whisper import WhisperModel

        compute_type = "int8" if device == "cpu" else "float16"
        whisper = WhisperModel(str(args.whisper_model), device=device, compute_type=compute_type,
                               cpu_threads=args.cpu_threads, local_files_only=True)
    for person in people:
        started, cpu_started = time.perf_counter(), time.process_time()
        video = args.dataset_root / "videos" / person / "part 1.mp4"
        waveform, offset, duration, audio_source = load_audio(video, args.media_cache)

        def global_rows():
            scores = emissions(model, waveform, device)
            return align_transcript(scores, transcripts[person], dictionary, offset, duration, device)

        metadata = {}
        if args.mode == "subtitle-window":
            subtitle_path = args.subtitle_dir / f"{person}.json"
            lines = []
            if coverage.get(person, True):
                timeline = json.loads(subtitle_path.read_text(encoding="utf-8"))
                if timeline["person_id"] != person:
                    raise ValueError(f"Subtitle timeline person mismatch: {subtitle_path}")
                lines = timeline["lines"]
            rows = align_with_subtitles(model, waveform, transcripts[person], lines,
                                        dictionary, offset, duration, device, global_rows)
            metadata = {"mode": args.mode, "subtitle_timeline": str(subtitle_path) if coverage.get(person, True) else None}
        elif args.mode == "retranscribe":
            began = time.perf_counter()
            decoded, _ = whisper.transcribe(waveform.numpy(), **WHISPER_OPTIONS)
            decoded = list(decoded)
            transcribe_seconds = time.perf_counter() - began
            segments = [refine_whisper_segment(segment, model, waveform, dictionary, offset, duration, device)
                        for segment in decoded]
            rows = match_transcript_words(transcripts[person], segments)
            metadata = dict(mode=args.mode, whisper_model=str(args.whisper_model),
                            whisper_compute_type=compute_type, whisper_options=WHISPER_OPTIONS,
                            transcribe_wall_seconds=transcribe_seconds, word_coverage_threshold=WORD_COVERAGE,
                            whisper_segments=segments)
        else:
            rows = global_rows()
        audio_seconds = waveform.numel() / RATE
        wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
        write_json(args.output_dir / f"{person}.json", dict(
            person_id=person, video=str(video), audio_source=audio_source, audio_seconds=audio_seconds,
            video_seconds=duration, audio_offset_seconds=offset, device=device, cpu_threads=args.cpu_threads,
            model="torchaudio.pipelines.MMS_FA", model_sha256=model_sha256, torchaudio=torchaudio.__version__,
            wall_seconds=wall, cpu_seconds=cpu, wall_seconds_per_audio_minute=wall * 60 / audio_seconds,
            cpu_seconds_per_audio_minute=cpu * 60 / audio_seconds, turns=rows, **metadata,
        ))
        print(f"{person}: {len(rows)} rounds, {audio_seconds:.1f}s audio, {wall:.1f}s elapsed, {cpu:.1f}s CPU", flush=True)


if __name__ == "__main__":
    main()
