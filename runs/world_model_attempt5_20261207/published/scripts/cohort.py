"""Freeze Train cohorts and audit answer-level Memory attribution without model calls."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
ATTEMPT3 = ROOT / "runs/world_model_attempt3_20261205/published"
ATTEMPT4 = ROOT / "runs/world_model_attempt4_20261206/published"
sys.path.insert(0, str(ATTEMPT3 / "scripts"))
from anchor import (ACQUISITION, ANCHOR_WORDS, CANDIDATE_WORDS, EXCLUDED, FINDING_WORDS,
                    audit as ielts_audit, decode_observation, match_records, projected_trajectory,
                    read, unique_phrases, world_text, write)
from design import folds

SEED = 20261207
TEXT_LIMIT = 6000
MANIFEST = ACQUISITION / "recruitview/person_manifest.jsonl"
PROGRESS = ("progress.json", "recruitview/progress.json", "recovery_20261201/progress.json",
            "recovery_20261202/progress.json")


def discover():
    pools = defaultdict(dict)
    hashes = {}
    for path in PROGRESS:
        source = (ACQUISITION / path).read_bytes()
        hashes[path] = sha256(source).hexdigest()
        for row in json.loads(source)["samples"]:
            if row["status"] not in ("complete", "reused_complete"):
                continue
            dataset, *_, pid = row["sample_id"].split(":")
            if dataset not in ("IELTS", "RecruitView"):
                continue
            trajectory = projected_trajectory(row["source"])
            if (trajectory["dataset"], trajectory["person_id"], trajectory["split"],
                    trajectory["run_status"]) != (dataset, pid, "train", "complete"):
                raise ValueError(f"Inconsistent completed Train trajectory: {row['sample_id']}")
            if trajectory["memory"]["observations"]:
                pools[dataset][int(pid)] = dict(person_id=pid, source=row["source"], progress=path)
    return pools, hashes


def recruit_index():
    def project(pairs):
        return {key: value for key, value in pairs if key in {
            "id", "dataset", "person_id", "split", "turns", "segments", "answer_id", "question",
            "time", "source_duration", "start", "end", "text", "video"}}
    with MANIFEST.open() as lines:
        docs = [json.loads(line, object_pairs_hook=project) for line in lines]
    return {int(row["person_id"]): row for row in docs
            if row["dataset"] == "RecruitView" and row["split"] == "train"}


def project_answers(row):
    segments = defaultdict(list)
    for segment in row["segments"]:
        segments[segment["answer_id"]].append(segment["text"])
    answers = []
    cursor = 0.0
    for number, turn in enumerate(row["turns"], 1):
        left, right = turn["time"]
        if abs(left - cursor) > 1e-6 or not left < right or abs(right-left-turn["source_duration"]) > .034:
            raise ValueError(f"Invalid concatenation index: {row['id']} / {number}")
        cursor = right
        answers.append(dict(turn=number, answer_id=turn["answer_id"], question=turn["question"],
                            answer_anchor=" ".join(segments[turn["answer_id"]]),
                            answer_seconds=turn["time"], video=turn["video"], records=[]))
    return answers


def map_recruit(person, row):
    answers = project_answers(row)
    qa = [dict(Q=t["question"], A=t["answer_anchor"]) for t in answers]
    phrases = unique_phrases(qa, ANCHOR_WORDS)
    trajectory = projected_trajectory(person["source"])
    records = trajectory["memory"]["observations"]
    hits = match_records(records, phrases)
    mapping = {}
    for record in records:
        key = record["id"]
        window = record.get("retrieval_window")
        observation = trajectory["observations"].get(record["observation_id"], {})
        target = None
        time_turns = []
        if isinstance(window, list) and len(window) == 2 and window == observation.get("time"):
            start, end = window
            time_turns = [turn["turn"] for turn in answers
                          if start < end and turn["answer_seconds"][0] - 1e-6 <= start
                          and end <= turn["answer_seconds"][1] + 1e-6]
        text_turns = sorted({phrases[phrase] + 1 for phrase in hits[key]})
        if len(time_turns) != 1:
            status = "no_unique_window"
        elif text_turns and time_turns != text_turns:
            status = "text_conflict"
        else:
            target = time_turns[0]
            status = "text_confirmed" if text_turns else "time_only"
            findings = decode_observation(record["content"])["observations"] or ""
            behavior = any(FINDING_WORDS.search(line) and CANDIDATE_WORDS.search(line)
                           for line in findings.splitlines())
            answers[target - 1]["records"].append(dict(
                record_id=key, modality=record["modality"], window_seconds=window,
                findings=findings, has_candidate_behavior=behavior))
        mapping[key] = dict(mapped_turn=target, status=status, window_seconds=window,
                            time_turns=time_turns, text_turns=text_turns,
                            phrases=sorted(" ".join(phrase) for phrase in hits[key]))
    return dict(person_id=person["person_id"], video=row["video"], anchored=answers, mapping=mapping)


def freeze_folds(person, audit):
    records = projected_trajectory(person["source"])["memory"]["observations"]
    ids = {r["id"] for r in records}
    mapped = {key: row["mapped_turn"] for key, row in audit.get("mapping", {}).items()
              if row["mapped_turn"] is not None}
    if len(ids) != len(records) or not mapped.keys() <= ids:
        raise ValueError(f"Invalid Memory IDs for {person['person_id']}")
    ambiguous = ids - mapped.keys()
    available = [turn["turn"] for turn in audit["anchored"]
                 if any(r["has_candidate_behavior"] for r in turn["records"])]
    held_out = [dict(fold=name, turns=turns, removed_record_ids=sorted(
        ambiguous | {key for key, turn in mapped.items() if turn in turns}))
        for name, turns in folds(available).items()]
    return dict(**person, source_memory_count=len(ids), ambiguous_record_ids=sorted(ambiguous),
                attributable_turns=available, folds=held_out,
                exclusion=None if held_out else "no_fold_with_two_turns")


def budget(people, audit_dir, cohort):
    usable = [p for p in people if p["folds"]]
    finals = sum(len(p["folds"]) for p in usable)
    turns = guidance = 0
    from experiment import examiner_rules
    for person in usable:
        entries = {t["turn"]: t for t in read(audit_dir / f"{person['person_id']}.json")["anchored"]}
        for fold in person["folds"]:
            for number in fold["turns"]:
                turns += 1
                if cohort != "RecruitView" or examiner_rules(entries[number]["question"], None)["requirement"] is None:
                    guidance += 1
    previous = read(ATTEMPT4 / "choices.json")
    counts, conditions = Counter(), Counter()
    for row in previous:
        counts[row["person_id"]] += 1
        conditions[row["person_id"]] += len(row["outcomes"])
    ids = sorted(counts, key=int)
    sizes = np.array([counts[pid] for pid in ids])
    totals = np.array([conditions[pid] for pid in ids])
    draws = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
    upper_rate = np.quantile(totals[draws].sum(axis=1) / sizes[draws].sum(axis=1), .95)
    estimate = finals + guidance + turns + ceil(upper_rate * turns) + ceil(finals * 3 / 16)
    return dict(people=len(usable), turns=turns, final=finals, final_limit=2*len(usable),
                guidance=guidance, rewrite=turns, abstraction=finals,
                first_text_upper=finals + guidance + 9*turns,
                prior_choice_rate_upper95=float(upper_rate), text_estimate=estimate, text_limit=TEXT_LIMIT)


def primary():
    pools, hashes = discover()
    index = recruit_index()
    if pools["RecruitView"].keys() - index.keys():
        raise ValueError("Complete RecruitView trajectories lack a Train answer index")
    # Attempts 1–4 are exclusively IELTS, so the RecruitView exclusion set is empty.
    available = sorted(pools["RecruitView"])
    chosen = random.Random(SEED).sample(available, 90)
    prior_ielts = read(ATTEMPT3 / "sample.json")["eligible_pool"]
    ielts = sorted(pools["IELTS"].keys() - set(prior_ielts) - EXCLUDED)
    sample = dict(seed=SEED, progress_sha256=hashes, recruitview_manifest_sha256=sha256(MANIFEST.read_bytes()).hexdigest(),
                  recruitview_pool=available, recruitview_sampled=[pools["RecruitView"][pid] for pid in chosen],
                  ielts_complete_outside_prior_pool_count=len(ielts),
                  ielts_candidates=[pools["IELTS"][pid] for pid in ielts])
    write(OUT / "sample.json", sample)
    audit_dir = OUT / "mapping"
    audit_dir.mkdir(exist_ok=True)
    people, confirmations = [], []
    statuses = Counter()
    for person in sample["recruitview_sampled"]:
        pid = int(person["person_id"])
        audit = map_recruit(person, index[pid])
        write(audit_dir / f"{pid}.json", audit)
        people.append(freeze_folds(person, audit))
        for key, record in audit["mapping"].items():
            statuses[record["status"]] += 1
            if record["status"] == "text_confirmed":
                turn = audit["anchored"][record["mapped_turn"] - 1]
                findings = next(r["findings"] for r in turn["records"] if r["record_id"] == key)
                confirmations.append(dict(person_id=pid, record_id=key, answer_id=turn["answer_id"],
                                          answer_seconds=turn["answer_seconds"], answer_anchor=turn["answer_anchor"],
                                          memory_findings=findings, **record))
    spotcheck = random.Random(SEED).sample(confirmations, min(10, len(confirmations)))
    write(OUT / "mapping_spotcheck.json", spotcheck)
    estimate = budget(people, audit_dir, "RecruitView")
    write(OUT / "offline_plan.json", dict(cohort="RecruitView", people=people,
                                        mapping_statuses=dict(statuses), budget=estimate))
    print(json.dumps(dict(pool=len(available), sampled=len(chosen), mapping=statuses,
                          ielts_candidates=len(ielts), **estimate), ensure_ascii=False))


def audit_ielts(person, qa):
    return ielts_audit(person, qa)


def secondary():
    sample = read(OUT / "sample.json")
    world = world_text()
    people = sample["ielts_candidates"]
    ielts_dir = OUT / "ielts_mapping"
    ielts_dir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        audits = pool.map(audit_ielts, people, [world[p["person_id"].zfill(2)]["turns"] for p in people])
        count = anchored_count = 0
        for person, audit in zip(people, audits):
            write(ielts_dir / f"{person['person_id']}.json", audit)
            count += bool(audit.get("eligible"))
            anchored_count += len(audit.get("anchored", []))
    result = dict(candidates=len(people), usable_attempt2_anchor_rule=count, anchored_turns=anchored_count,
                  minimum_people=15)
    write(OUT / "ielts_count.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    {"primary": primary, "secondary": secondary}[sys.argv[1]]()
