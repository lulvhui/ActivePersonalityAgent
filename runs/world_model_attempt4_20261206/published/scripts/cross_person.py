"""Construct and run the frozen cross-person comparison from attempt 3 artifacts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import random
import sys
from threading import Lock
import os

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
PRIOR = ROOT / "runs/world_model_attempt3_20261205/published"
sys.path.insert(0, str(PRIOR / "scripts"))
from anchor import read, write
from experiment import Calls, CONDITIONS, REVERSE, model_endpoint, schema_enum, schema_object

SEED = 20261206
TEXT_LIMIT = 5000
MATCH_LEVELS = ("exact", "relax_requirement", "relax_topic", "type_only")


def source_turns():
    turns = []
    for fold in read(PRIOR / "prepared.json"):
        if fold["exclusion"]:
            continue
        eligible = [r for r in fold["turns"] if not r["exclusion"]
                    and r["description"] is not None and r["guidance"] is not None]
        if len(eligible) < 2:
            continue
        for turn in eligible:
            guidance = turn["guidance"]
            turns.append(dict(person_id=fold["person_id"], fold=fold["fold"], turn=turn["turn"],
                              question=guidance["questions"]["current"], guidance=guidance["labels"],
                              description=turn["description"], belief=fold["belief"]))
    return sorted(turns, key=lambda r: (int(r["person_id"]), r["turn"], r["fold"]))


def match_level(target, donor):
    same_topic = target["topic"] == donor["topic"]
    same_requirement = target["requirement"] == donor["requirement"]
    if same_topic and same_requirement:
        return 0
    if same_topic:
        return 1
    if same_requirement:
        return 2
    return 3


def draw_distractors(target, turns, rng):
    by_level = [defaultdict(list) for _ in MATCH_LEVELS]
    guidance = target["guidance"]
    for row in turns:
        if (row["person_id"] == target["person_id"]
                or row["guidance"]["question_type"] != guidance["question_type"]):
            continue
        by_level[match_level(guidance, row["guidance"])][row["person_id"]].append(row)
    selected, people = [], set()
    for level, pool in enumerate(by_level):
        ids = sorted(pool.keys() - people, key=int)
        for pid in rng.sample(ids, min(3 - len(selected), len(ids))):
            selected.append((rng.choice(pool[pid]), level))
            people.add(pid)
        if len(selected) == 3:
            break
    return selected


def option_source(turn, level):
    return dict(person_id=turn["person_id"], fold=turn["fold"], turn=turn["turn"],
                guidance=turn["guidance"], match_level=MATCH_LEVELS[level] if level is not None else None)


def plan_options():
    rng = random.Random(SEED)
    turns = source_turns()
    planned, excluded = [], []
    for turn in turns:
        distractors = draw_distractors(turn, turns, rng)
        key = (turn["person_id"], turn["fold"], turn["turn"])
        if len(distractors) < 3:
            excluded.append(dict(person_id=key[0], fold=key[1], turn=key[2],
                                 same_type_other_people=len(distractors)))
            continue
        options = [*distractors, (turn, None)]
        rng.shuffle(options)
        option_text = {str(i): row["description"] for i, (row, _) in enumerate(options, 1)}
        expected = next(str(i) for i, (_, level) in enumerate(options, 1) if level is None)
        sources = {str(i): option_source(row, level) for i, (row, level) in enumerate(options, 1)}
        base = dict(question_text=turn["question"], guidance=turn["guidance"], options=option_text)
        belief = turn["belief"]
        levels = belief["levels"]
        inputs = {"C1": base, "C2": dict(**base, belief=belief),
                  "C2L": dict(**base, belief={"levels": levels})}
        for trait, condition in CONDITIONS.items():
            old = levels[trait]
            if old in REVERSE:
                flipped = {**levels, trait: REVERSE[old]}
                inputs[condition] = dict(**base, belief={"levels": flipped})
        planned.append(dict(person_id=key[0], fold=key[1], turn=key[2], expected=expected,
                            match_level=MATCH_LEVELS[max(level for _, level in distractors)],
                            guidance=turn["guidance"], option_sources=sources, inputs=inputs))
    counts = Counter(condition for row in planned for condition in row["inputs"])
    requests = counts.total()
    plan = dict(seed=SEED, source_people=len({r["person_id"] for r in turns}), source_turns=len(turns),
                people=len({r["person_id"] for r in planned}), trials=len(planned),
                match_levels=dict(Counter(r["match_level"] for r in planned)),
                trials_with_duplicate_description=sum(
                    len(set(r["inputs"]["C1"]["options"].values())) != 4 for r in planned),
                first_attempts_by_condition=dict(counts), initial_text_requests=requests,
                text_limit=TEXT_LIMIT, retry_capacity=max(0, TEXT_LIMIT - requests), excluded=excluded)
    write(OUT / "option_plan.json", dict(summary=plan, trials=planned))
    return plan


class ChoiceCalls(Calls):
    """Reuse the validated text transport with a separate attempt 4 ledger and cap."""

    def __init__(self, initial):
        self.out = OUT / "calls"
        self.out.mkdir(exist_ok=True)
        self.lock = Lock()
        paths = list(self.out.glob("choice_*.json"))
        self.text_count = len(paths)
        started_items = {p.stem.rsplit("_", 1)[0] for p in paths}
        self.choice_retry_allowance = TEXT_LIMIT - self.text_count - initial + len(started_items)
        if self.choice_retry_allowance < 0:
            raise ValueError("First choice attempts exceed the remaining text budget")
        self.base = model_endpoint()
        self.key = os.environ["DASHSCOPE_API_KEY"]

    def begin(self, path, data, teacher=False):
        if teacher:
            raise ValueError("Attempt 4 only makes choices")
        with self.lock:
            if path.exists():
                return read(path)
            if data["attempt"] > 1:
                if not self.choice_retry_allowance:
                    return {"status": "retry_budget_exhausted", "request": data["request"]}
                self.choice_retry_allowance -= 1
            if self.text_count >= TEXT_LIMIT:
                raise ValueError("Attempt 4 text budget exhausted")
            write(path, {**data, "status": "started"})
            self.text_count += 1
        return None


def choose(calls, trial):
    outcomes = {}
    for condition, inputs in trial["inputs"].items():
        item = f"{trial['person_id']}_{trial['fold']}_{trial['turn']}_{condition}"
        answer = calls.text(
            "choice", item,
            "Choose the behavior description most likely to describe the target candidate's answer "
            "to the given examiner question. Exactly one option comes from that target candidate's "
            "answer. The others come from different candidates' answers under similar examiner "
            "guidance. If provided, the personality belief describes the target candidate and is "
            "uncertain evidence. Use the question, guidance and any supplied belief. Select exactly "
            "one option ID.",
            inputs, schema_object(dict(choice=schema_enum(inputs["options"]))))
        outcomes[condition] = int(answer["choice"] == trial["expected"]) if answer else None
    return dict(person_id=trial["person_id"], fold=trial["fold"], turn=trial["turn"],
                match_level=trial["match_level"], guidance=trial["guidance"],
                options=4, outcomes=outcomes)


def run_selection(workers):
    plan_path = OUT / "option_plan.json"
    plan = read(plan_path)
    if plan["summary"]["initial_text_requests"] > TEXT_LIMIT:
        raise ValueError("Offline estimate exceeds the text budget")
    if not plan["trials"]:
        raise ValueError("No complete comparison trials")
    doc = (ROOT / "docs/world_model_integration.md").read_text()
    for path in (plan_path, *sorted((OUT / "scripts").glob("*.py"))):
        digest = sha256(path.read_bytes()).hexdigest()
        if f"`{digest}`" not in doc:
            raise ValueError(f"Preregistration does not identify {path.name}")
    expected_requests = sum(len(r["inputs"]) for r in plan["trials"])
    if expected_requests != plan["summary"]["initial_text_requests"]:
        raise ValueError("Choice plan and request count disagree")
    calls = ChoiceCalls(expected_requests)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda row: choose(calls, row), plan["trials"]))
    write(OUT / "choices.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "select"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.stage == "plan":
        import json
        print(json.dumps(plan_options(), ensure_ascii=False, indent=2))
    else:
        run_selection(args.workers)
