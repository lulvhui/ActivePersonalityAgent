"""Project RIIV inputs and freeze the offline guidance and budget audit."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
PRIOR = ROOT / "runs/world_model_attempt3_20261205/published"
ALIGNMENT = Path("/tmp/apa-wm/runs/riiv_alignment3_20261210/full_gpu/people")
sys.path.insert(0, str(PRIOR / "scripts"))

from anchor import ACQUISITION, decode_observation, projected_trajectory, read, write
from experiment import examiner_rules

PROGRESS = ("progress.json", "recovery_20261201/progress.json",
            "recovery_20261202/progress.json")
GUIDED = ("follow_up", "clarification", "switch")
SEED = 20261211
FINAL_LIMIT = 300
TEXT_LIMIT = 4000
MIN_GUIDED = 200


def discover():
    people = {}
    digests = {}
    for relative in PROGRESS:
        path = ACQUISITION / relative
        digests[relative] = sha256(path.read_bytes()).hexdigest()
        for row in read(path)["samples"]:
            family, pid = row["sample_id"].split(":")[0], row["sample_id"].split(":")[-1]
            if family != "IELTS" or row["status"] not in ("complete", "reused_complete"):
                continue
            trajectory = projected_trajectory(row["source"])
            if (trajectory["dataset"], trajectory["split"], trajectory["run_status"],
                    int(trajectory["person_id"])) != ("IELTS", "train", "complete", int(pid)):
                raise ValueError(f"Inconsistent Train trajectory for {pid}")
            if trajectory["memory"]["observations"]:
                people[int(pid)] = dict(person_id=trajectory["person_id"], source=row["source"],
                                        progress=relative)
    return people, digests


def context_key(questions):
    return tuple(questions[key] for key in ("previous", "current", "following"))


def guidance_cache():
    cache = defaultdict(dict)
    for path in sorted((PRIOR / "calls").glob("guidance_*.json")):
        row = read(path)
        if row["status"] != "valid":
            continue
        import json
        data = json.loads(row["request"]["messages"][1]["content"])
        key = (data["previous_question"], data["current_question"], data["next_question"])
        for dimension, value in row["parsed"].items():
            cache[key].setdefault(dimension, {}).setdefault(value, []).append(path.name)
    return cache


def guidance(questions, cache):
    previous, current, _ = context_key(questions)
    rules = examiner_rules(current, previous)
    dimensions = {key: rules[key] for key in ("question_type", "topic")}
    if previous is None:
        dimensions["topic"] = "continuation"
    sources = {key: "rule" for key in dimensions if dimensions[key] is not None}
    for key, value in dimensions.items():
        matches = cache.get(context_key(questions), {}).get(key, {})
        if value is None and len(matches) == 1:
            resolved, files = next(iter(matches.items()))
            dimensions[key] = resolved
            sources[key] = files
    return dict(questions=questions, dimensions=dimensions, sources=sources,
                guidance_type=guidance_type(dimensions))


def guidance_type(dimensions):
    kind, topic = dimensions["question_type"], dimensions["topic"]
    if kind in ("clarification", "follow_up"):
        return kind
    if kind == "scripted":
        return "switch" if topic == "switch" else "scripted" if topic else None
    return None


def map_memory(trajectory, turns):
    by_turn = defaultdict(list)
    mapping = []
    for record in trajectory["memory"]["observations"]:
        window = record.get("retrieval_window")
        observation = trajectory["observations"].get(record["observation_id"], {})
        matches = []
        if isinstance(window, list) and len(window) == 2 and window == observation.get("time"):
            start, end = window
            matches = [turn["turn"] for turn in turns
                       if start < end and turn["answer"]["start"] - 1e-6 <= start
                       and end <= turn["answer"]["end"] + 1e-6]
        mapped = matches[0] if len(matches) == 1 else None
        mapping.append(dict(record_id=record["id"], window_seconds=window, mapped_turn=mapped))
        if mapped is not None:
            findings = decode_observation(record["content"])["observations"] or ""
            if findings.strip():
                by_turn[mapped].append(dict(record_id=record["id"], modality=record["modality"],
                                            window_seconds=window, findings=findings))
    return mapping, by_turn


def audit():
    people, progress_digests = discover()
    alignment = {int(path.stem): path for path in ALIGNMENT.glob("*.json")}
    if len(alignment) != 218 or people.keys() - alignment.keys():
        raise ValueError("Incomplete Align 3 input")
    cache = guidance_cache()
    annotations, audits = [], []
    for pid, person in sorted(people.items()):
        path = alignment[pid]
        aligned = read(path)
        assert int(aligned["person_id"]) == pid
        original = aligned["turns"]
        assert [turn["turn"] for turn in original] == list(range(1, len(original) + 1))
        usable = [turn for turn in original if not turn["needs_review"]]
        assert all(0 <= turn["answer"]["start"] < turn["answer"]["end"] for turn in usable)
        mapping, records = map_memory(projected_trajectory(person["source"]), usable)
        assert len({row["record_id"] for row in mapping}) == len(mapping)
        excluded = [turn["turn"] for turn in original if turn["needs_review"]]
        audits.append(dict(**person, alignment_sha256=sha256(path.read_bytes()).hexdigest(),
                           needs_review=excluded, mapping=mapping,
                           turns=[dict(turn=turn["turn"], answer_anchor=turn["answer"]["text"],
                                       answer_seconds=[turn["answer"]["start"], turn["answer"]["end"]],
                                       records=records[turn["turn"]]) for turn in usable]))
        questions = [turn["question"]["text"] for turn in original]
        for turn in usable:
            index = turn["turn"] - 1
            adjacent = dict(previous=questions[index-1] if index else None,
                            current=questions[index],
                            following=questions[index+1] if index+1 < len(questions) else None)
            annotations.append(dict(person_id=person["person_id"], turn=turn["turn"],
                                    has_memory=bool(records[turn["turn"]]), **guidance(adjacent, cache)))
    return audits, annotations, progress_digests


def summarize(audits, annotations):
    all_counts = Counter(r["guidance_type"] or "unresolved" for r in annotations)
    memory_counts = Counter(r["guidance_type"] or "unresolved" for r in annotations if r["has_memory"])
    guided = sum(all_counts[key] for key in GUIDED)
    guided_memory = sum(memory_counts[key] for key in GUIDED)
    folds = {(r["person_id"], r["turn"] % 2) for r in annotations if r["guidance_type"] in GUIDED}
    possible = {(r["person_id"], r["turn"] % 2) for r in annotations if r["guidance_type"] != "scripted"}
    return dict(people=len(audits), needs_review=sum(len(a["needs_review"]) for a in audits),
                mapped_memory=sum(r["mapped_turn"] is not None for a in audits for r in a["mapping"]),
                unmapped_memory=sum(r["mapped_turn"] is None for a in audits for r in a["mapping"]),
                guidance_counts=dict(all_counts), guidance_counts_with_memory=dict(memory_counts),
                confirmed_guided=guided, guided_with_memory=guided_memory,
                confirmed_guided_folds=len(folds), possible_guided_folds=len(possible))


if __name__ == "__main__":
    audits, annotations, digests = audit()
    write(OUT / "guidance.json", annotations)
    write(OUT / "mapping.json", dict(progress_sha256=digests, people=audits))
    summary = summarize(audits, annotations)
    write(OUT / "offline_summary.json", summary)
    print(summary)
