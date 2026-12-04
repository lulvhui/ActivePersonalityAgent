#!/usr/bin/env python3
"""Create contact sheets for OCR negatives and merge the visual decisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw

from subtitles import DATA, OUT, anchor, ffmpeg, write_json

FRACTIONS = (0.15, 0.35, 0.55, 0.75)
WIDTH, HEIGHT = 384, 216
ROWS = 6


def contact_row(row, dataset_root):
    person = row["person_id"]
    video = dataset_root / "videos" / person / "part 1.mp4"
    montage = Image.new("RGB", (WIDTH * len(FRACTIONS), HEIGHT + 18))
    draw = ImageDraw.Draw(montage)
    for index, fraction in enumerate(FRACTIONS):
        time = row["duration_seconds"] * fraction
        raw = subprocess.check_output(ffmpeg(video, f"scale={WIDTH}:{HEIGHT}", time))
        montage.paste(Image.frombytes("RGB", (WIDTH, HEIGHT), raw), (index * WIDTH, 18))
        draw.text((index * WIDTH + 4, 2), f"{person}  {time:.2f}s", fill="white")
    return montage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--ocr-report", type=Path, default=OUT / "subtitle_coverage_ocr.json")
    parser.add_argument("--sheets-dir", type=Path)
    parser.add_argument("--visual-decisions", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "subtitle_coverage.json")
    args = parser.parse_args()
    if not args.sheets_dir and not args.visual_decisions:
        parser.error("provide --sheets-dir or --visual-decisions")
    report = anchor.read(args.ocr_report)
    negatives = [row for row in report["people"] if not row["has_subtitles"]]
    if args.sheets_dir:
        args.sheets_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(lambda row: contact_row(row, args.dataset_root), negatives))
        for start in range(0, len(rows), ROWS):
            group = rows[start:start + ROWS]
            sheet = Image.new("RGB", (group[0].width, group[0].height * len(group)))
            for index, row in enumerate(group):
                sheet.paste(row, (0, index * row.height))
            sheet.save(args.sheets_dir / f"coverage-{start // ROWS + 1:02d}.jpg", quality=94)
    if args.visual_decisions:
        decisions = anchor.read(args.visual_decisions)
        if set(decisions) != {row["person_id"] for row in negatives}:
            raise ValueError("Visual decisions must cover exactly the OCR negatives")
        for row in negatives:
            decision = decisions[row["person_id"]]
            seen = decision["subtitle_frame_indices"]
            if not set(seen) <= set(range(len(FRACTIONS))):
                raise ValueError(f"Invalid contact sheet frame indices: {seen}")
            extra = decision.get("extra_ocr_sample_indices", [])
            if not set(extra) <= set(range(len(row["samples"]))):
                raise ValueError(f"Invalid additional frame indices: {extra}")
            row["has_subtitles"] = bool(seen or extra)
            row["visual_review"] = {
                "sample_seconds": [round(row["duration_seconds"] * frac, 3) for frac in FRACTIONS],
                "extra_confirmed_seconds": [row["samples"][i]["seconds"] for i in extra],
                **decision,
            }
        positives = sum(row["has_subtitles"] for row in report["people"])
        report.update(ocr_positive=report["with_subtitles"], visually_reviewed=len(negatives),
                      with_subtitles=positives, without_subtitles=report["checked"] - positives)
        write_json(args.output, report)


if __name__ == "__main__":
    main()
