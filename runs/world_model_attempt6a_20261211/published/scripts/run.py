"""Execute the preregistered RIIV guidance, belief, rewrite and choice stages."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import random

from offline import (FINAL_LIMIT, GUIDED, MIN_GUIDED, OUT, SEED, TEXT_LIMIT,
                     guidance_type, read, summarize, write)
import experiment as prior

prior.OUT = OUT
prior.TEXT_LIMIT = TEXT_LIMIT


class Calls(prior.Calls):
    def __init__(self, stage_first, outstanding):
        super().__init__(FINAL_LIMIT)
        self.stage_first = stage_first
        self.outstanding = outstanding
        self.started = {p.stem.rsplit("_", 1)[0] for p in self.out.glob("*.json")
                        if not p.name.startswith("final_")}
        reserved = len(stage_first - self.started) + outstanding
        if self.text_count + reserved > TEXT_LIMIT:
            raise ValueError("Remaining first attempts exceed the text budget")

    def begin(self, path, data, teacher=False):
        with self.lock:
            if path.exists():
                return read(path)
            if teacher:
                if self.final_count >= FINAL_LIMIT:
                    raise RuntimeError("Teacher budget exhausted")
                self.final_count += 1
            else:
                item = f"{data['stage']}_{data['item']}"
                if item not in self.stage_first:
                    raise ValueError(f"Unplanned text item: {item}")
                reserved = len(self.stage_first - self.started) + self.outstanding
                if data["attempt"] > 1 and self.text_count + reserved >= TEXT_LIMIT:
                    return dict(status="retry_budget_exhausted", request=data["request"])
                if self.text_count >= TEXT_LIMIT:
                    raise RuntimeError("Text budget exhausted")
                self.started.add(item)
                self.text_count += 1
            write(path, {**data, "status": "started"})
        return None


def job_id(row):
    return f"{row['person_id']}_{row['turn']}"


def parallel(function, jobs, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, jobs))


def resolved_annotation(row, calls):
    if row["guidance_type"] is not None:
        return row
    enums = {"question_type": prior.TYPE, "topic": prior.TOPIC}
    dimensions = row["dimensions"]
    missing = {key: prior.schema_enum(enums[key]) for key, value in dimensions.items()
               if value is None}
    questions = row["questions"]
    response = calls.text(
        "guidance", job_id(row),
        "Classify the current examiner question in IELTS Part 1 from these question texts alone. "
        "Scripted means a standalone planned-style question. Follow-up asks for elaboration of the "
        "preceding exchange. Clarification repairs hearing or meaning. Topic continuation stays on "
        "the preceding question's subject. Topic switch begins a different subject. Return only the "
        "requested fields. Honor a dimension already settled by a rule.",
        dict(previous_question=questions["previous"], current_question=questions["current"],
             next_question=questions["following"], known_dimensions={
                 key: value for key, value in dimensions.items() if value is not None},
             requested_dimensions=list(missing)),
        prior.schema_object(missing))
    if response is None:
        return row
    dimensions = dimensions | response
    return {**row, "dimensions": dimensions, "guidance_type": guidance_type(dimensions),
            "sources": row["sources"] | dict.fromkeys(response, "model")}


def annotate(workers):
    rows = read(OUT / "guidance.json")
    offline = read(OUT / "offline_summary.json")
    unresolved = offline["guidance_counts"].get("unresolved", 0)
    if offline["confirmed_guided"] + unresolved < MIN_GUIDED:
        raise ValueError("Fewer than 200 possible guidance rounds")
    folds = offline["possible_guided_folds"]
    targets = (offline["guided_with_memory"]
               + offline["guidance_counts_with_memory"].get("unresolved", 0))
    if folds > FINAL_LIMIT or unresolved + folds + 4 * targets > TEXT_LIMIT:
        raise ValueError("Offline estimate exceeds budget")
    jobs = {f"guidance_{job_id(row)}" for row in rows if row["guidance_type"] is None}
    calls = Calls(jobs, folds + 4 * targets)
    # Check one request through the normal path before fan-out.
    first = next((row for row in rows if row["guidance_type"] is None), None)
    if first is not None:
        resolved_annotation(first, calls)
    resolved = parallel(lambda row: resolved_annotation(row, calls), rows, workers)
    write(OUT / "guidance_final.json", resolved)
    audits = read(OUT / "mapping.json")["people"]
    summary = summarize(audits, resolved)
    write(OUT / "guidance_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("guidance",))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    annotate(args.workers)
