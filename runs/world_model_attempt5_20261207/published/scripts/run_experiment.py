"""Run the preregistered model stages and freeze the cross-person choice ledger."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import chain
import random
import sys

from cohort import ATTEMPT4, OUT, ROOT, SEED, TEXT_LIMIT, read, write
import experiment as prior

sys.path.insert(0, str(ATTEMPT4 / "scripts"))
from cross_person import choose

prior.OUT = OUT
prior.TEXT_LIMIT = TEXT_LIMIT
MATCH_LEVELS = ("requirement_exact", "requirement_relaxed")
GUIDANCE_PROMPT = (
    "Classify the examiner's current RecruitView question using only this question. "
    "Requirement is concrete personal fact, event or habit, or abstract opinion, preference, "
    "reason, comparison, hypothetical or general judgment. Return only the requested JSON "
    "fields about the current question."
)


class Calls(prior.Calls):
    def __init__(self, final_limit, outstanding):
        super().__init__(final_limit)
        self.retry_allowance = TEXT_LIMIT - self.text_count - outstanding
        if self.retry_allowance < 0:
            raise ValueError("First attempts exceed the remaining text budget")

    def begin(self, path, data, teacher=False):
        with self.lock:
            if path.exists():
                return read(path)
            if not teacher and data["attempt"] > 1:
                if self.retry_allowance == 0:
                    return {"status": "retry_budget_exhausted", "request": data["request"]}
                self.retry_allowance -= 1
            if (teacher and self.final_count >= self.final_limit
                    or not teacher and self.text_count >= TEXT_LIMIT):
                raise RuntimeError("Preregistered call budget exhausted")
            write(path, {**data, "status": "started"})
            if teacher:
                self.final_count += 1
            else:
                self.text_count += 1
        return None


def annotate(calls, name, question):
    requirement = prior.examiner_rules(question, None)["requirement"]
    response = {}
    if requirement is None:
        response = calls.text("guidance", name, GUIDANCE_PROMPT,
                              dict(previous_question=None, current_question=question,
                                   next_question=None, requested_dimensions=["requirement"]),
                              prior.schema_object(dict(requirement=prior.schema_enum(prior.REQUIREMENT))))
        if response is None:
            return None
        requirement = response["requirement"]
    return dict(labels=dict(question_type="scripted", requirement=requirement),
                by_rule=["question_type"] if response else ["question_type", "requirement"],
                model_output=response, questions=dict(previous=None, current=question, following=None),
                pressure="unknown", overlap_signal=None)


def prepare_fold(calls, person, fold):
    pid = person["person_id"]
    name = f"{pid}_{fold['fold']}"
    generated = calls.final(person, fold)
    belief = prior.abstract_belief(calls, name, generated)
    failure = "final_failed" if generated is None else "abstract_failed" if belief is None else None
    turns = []
    if belief is not None:
        audit = read(OUT / "mapping" / f"{pid}.json")
        for number in fold["turns"]:
            turn = audit["anchored"][number - 1]
            item = f"{name}_{number}"
            guidance = annotate(calls, item, turn["question"])
            description, error = prior.rewrite(calls, item, turn)
            reasons = [why for why in (error, "guidance_failed" if guidance is None else None) if why]
            turns.append(dict(turn=number, description=description, guidance=guidance, exclusion=reasons))
    return dict(person_id=pid, fold=fold["fold"], planned_turns=fold["turns"],
                belief=belief, exclusion=failure, turns=turns)


def pending_first(stage, items):
    return sum(not (OUT / "calls" / f"{stage}_{item}_1.json").exists() for item in items)


def require_frozen(*paths):
    prereg = (ROOT / "docs/world_model_integration.md").read_text().split("### 尝试 5", 1)[1]
    for path in paths:
        if f"`{sha256(path.read_bytes()).hexdigest()}`" not in prereg:
            raise ValueError(f"Preregistration does not identify {path.name}")


def prepare(workers):
    plan_path = OUT / "offline_plan.json"
    require_frozen(OUT / "sample.json", plan_path, OUT / "mapping_spotcheck.json")
    plan = read(plan_path)
    budget = plan["budget"]
    if max(budget["text_estimate"], budget["first_text_upper"]) > TEXT_LIMIT:
        raise ValueError("Offline estimate exceeds the text budget")
    tasks = [(p, f) for p in plan["people"] for f in p["folds"]]
    names = [f"{person['person_id']}_{fold['fold']}" for person, fold in tasks]
    items = [f"{name}_{turn}" for name, (_, fold) in zip(names, tasks) for turn in fold["turns"]]
    unstarted = pending_first("abstract", names) + sum(
        pending_first(stage, items) for stage in ("guidance", "rewrite"))
    calls = Calls(budget["final_limit"], unstarted + 8 * len(items))
    # Run a registered fold before opening the worker pool so a configuration error fails early.
    first = prepare_fold(calls, *tasks[0])
    first_final = read(calls.out / f"final_{names[0]}.json")
    if first_final["status"] == "api_error":
        logs = [read(OUT / path) for path in first_final["transport_log"]]
        if any(row.get("http_status") in (400, 401, 403, 404) or
               row.get("http_status") is None for row in logs):
            raise RuntimeError("Teacher setup request failed; inspect the archived response")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rest = list(pool.map(lambda task: prepare_fold(calls, *task), tasks[1:]))
    write(OUT / "prepared.json", [first, *rest])


def source_turns(prepared):
    for fold in prepared:
        if fold["exclusion"]:
            continue
        eligible = [turn for turn in fold["turns"] if not turn["exclusion"]]
        if len(eligible) < 2:
            continue
        for turn in eligible:
            yield dict(person_id=fold["person_id"], fold=fold["fold"], turn=turn["turn"],
                       question=turn["guidance"]["questions"]["current"], guidance=turn["guidance"]["labels"],
                       description=turn["description"], belief=fold["belief"])


def draw_distractors(target, turns, rng):
    pools = [defaultdict(list) for _ in MATCH_LEVELS]
    for turn in turns:
        if turn["person_id"] != target["person_id"]:
            level = int(turn["guidance"]["requirement"] != target["guidance"]["requirement"])
            pools[level][turn["person_id"]].append(turn)
    distractors, used = [], set()
    for name, pool in zip(MATCH_LEVELS, pools):
        ids = sorted(pool.keys() - used, key=int)
        for pid in rng.sample(ids, min(3 - len(used), len(ids))):
            distractors.append((rng.choice(pool[pid]), name))
            used.add(pid)
    return distractors


def plan_options():
    prepared = read(OUT / "prepared.json")
    turns = sorted(source_turns(prepared), key=lambda row: (int(row["person_id"]), row["turn"], row["fold"]))
    rng = random.Random(SEED)
    trials, excluded = [], []
    for target in turns:
        distractors = draw_distractors(target, turns, rng)
        identity = {key: target[key] for key in ("person_id", "fold", "turn")}
        if len(distractors) != 3:
            excluded.append(dict(**identity, other_people=len(distractors)))
            continue
        numbered = [*distractors, (target, None)]
        rng.shuffle(numbered)
        sources, descriptions = {}, {}
        for number, (turn, match) in enumerate(numbered, 1):
            option = str(number)
            sources[option] = {key: turn[key] for key in ("person_id", "fold", "turn", "guidance")}
            sources[option]["match_level"] = match
            descriptions[option] = turn["description"]
        expected = next(option for option, row in sources.items() if row["match_level"] is None)
        guidance = target["guidance"]
        base = dict(question_text=target["question"], guidance=guidance, options=descriptions)
        belief = target["belief"]
        levels = belief["levels"]
        inputs = dict(C1=base, C2=dict(**base, belief=belief), C2L=dict(**base, belief=dict(levels=levels)))
        for trait, condition in prior.CONDITIONS.items():
            if levels[trait] in prior.REVERSE:
                flipped = {**levels, trait: prior.REVERSE[levels[trait]]}
                inputs[condition] = dict(**base, belief=dict(levels=flipped))
        trials.append(dict(**identity, expected=expected, guidance=guidance, option_sources=sources, inputs=inputs,
                           match_level=distractors[-1][1]))
    counts = Counter(condition for trial in trials for condition in trial["inputs"])
    prep_text = sum(not path.name.startswith("final_") for path in (OUT / "calls").glob("*.json"))
    summary = dict(seed=SEED, people=len({row["person_id"] for row in trials}), trials=len(trials),
                   match_levels=dict(Counter(row["match_level"] for row in trials)),
                   guidance_distribution=dict(Counter(row["guidance"]["requirement"] for row in trials)),
                   source_people=len({row["person_id"] for row in turns}), source_turns=len(turns),
                   prepared_guidance_distribution=dict(Counter(
                       turn["guidance"]["labels"]["requirement"] for fold in prepared for turn in fold["turns"]
                       if turn["guidance"] is not None)), excluded=excluded,
                   trials_with_duplicate_description=sum(
                       len(set(row["inputs"]["C1"]["options"].values())) != 4 for row in trials),
                   first_attempts_by_condition=dict(counts), initial_text_requests=counts.total(),
                   preparation_text=prep_text, text_limit=TEXT_LIMIT,
                   remaining_after_first_attempts=TEXT_LIMIT-prep_text-counts.total())
    write(OUT / "option_plan.json", dict(summary=summary, trials=trials))


def select(workers):
    path = OUT / "option_plan.json"
    require_frozen(path)
    plan = read(path)
    if plan["summary"]["remaining_after_first_attempts"] < 0 or not plan["trials"]:
        raise ValueError("No affordable complete selection plan")
    items = (f"{row['person_id']}_{row['fold']}_{row['turn']}_{condition}"
             for row in plan["trials"] for condition in row["inputs"])
    calls = Calls(0, pending_first("choice", items))
    first = choose(calls, plan["trials"][0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(chain([first], pool.map(lambda row: choose(calls, row), plan["trials"][1:])))
    write(OUT / "choices.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "plan", "select"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.stage == "plan":
        plan_options()
    else:
        {"prepare": prepare, "select": select}[args.stage](args.workers)
