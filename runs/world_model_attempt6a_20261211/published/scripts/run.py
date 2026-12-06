"""Execute the preregistered RIIV guidance, belief, rewrite and choice stages."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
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


def fold_plan(audits, annotations):
    guided = defaultdict(dict)
    for row in annotations:
        if row["guidance_type"] in GUIDED:
            guided[row["person_id"]][row["turn"]] = row
    plans = []
    for audit in audits:
        person_id = audit["person_id"]
        for parity, name in ((1, "odd"), (0, "even")):
            targets = [dict(**turn, annotation=guided[person_id][turn["turn"]])
                       for turn in audit["turns"] if turn["turn"] % 2 == parity
                       and turn["turn"] in guided[person_id]]
            if not targets:
                continue
            held = [t["turn"] for t in audit["turns"] if t["turn"] % 2 == parity]
            removed = [r["record_id"] for r in audit["mapping"]
                       if r["mapped_turn"] is None or r["mapped_turn"] in held]
            plans.append(dict(person_id=person_id, source=audit["source"], fold=name,
                              held_out_turns=held, removed_record_ids=sorted(removed),
                              retained_record_count=len(audit["mapping"]) - len(removed),
                              targets=targets))
    return plans


def fold_id(plan):
    return f"{plan['person_id']}_{plan['fold']}"


def prepare_fold(plan, calls):
    name = fold_id(plan)
    generated = calls.final(plan, plan)
    belief = prior.abstract_belief(calls, name, generated)
    turns = []
    for turn in plan["targets"]:
        if turn["records"]:
            description, failure = prior.rewrite(calls, f"{name}_{turn['turn']}", turn)
        else:
            description, failure = None, "no_mapped_memory_findings"
        turns.append(dict(turn=turn["turn"], annotation=turn["annotation"],
                          description=description, exclusion=failure))
    return dict(person_id=plan["person_id"], fold=plan["fold"], belief=belief, turns=turns,
                exclusion="final_failed" if generated is None else
                "abstract_failed" if belief is None else None)


def prepare(workers):
    audits = read(OUT / "mapping.json")["people"]
    annotations = read(OUT / "guidance_final.json")
    summary = summarize(audits, annotations)
    if summary["confirmed_guided"] < MIN_GUIDED:
        raise ValueError("Fewer than 200 resolved guidance rounds")
    plans = fold_plan(audits, annotations)
    if len(plans) > FINAL_LIMIT:
        raise ValueError("Teacher Final estimate exceeds budget")
    first = {f"abstract_{fold_id(plan)}" for plan in plans}
    rewrites = {f"rewrite_{fold_id(plan)}_{turn['turn']}" for plan in plans
                for turn in plan["targets"] if turn["records"]}
    first.update(rewrites)
    write(OUT / "fold_plan.json", plans)
    calls = Calls(first, 3 * len(rewrites))
    first_plan = next((p for p in plans if p["retained_record_count"] and
                       any(t["records"] for t in p["targets"])), plans[0])
    first_result = prepare_fold(first_plan, calls)
    first_final = read(calls.out / f"final_{fold_id(first_plan)}.json")
    if first_final["status"] == "api_error":
        raise RuntimeError("Teacher trial request failed; see the archived response")
    remaining = [p for p in plans if p is not first_plan]
    results = [first_result, *parallel(lambda p: prepare_fold(p, calls), remaining, workers)]
    results.sort(key=lambda p: (int(p["person_id"]), p["fold"]))
    write(OUT / "prepared.json", results)


def derange(belief, rng):
    """Keep each context in place and move the entire (trait, expression) unit."""
    if belief is None:
        return None, None, "no_belief"
    entries = belief["contextual"]
    if len(entries) < 2:
        return None, None, "fewer_than_two_contextual_items"
    contexts = [x["context"] for x in entries]
    performances = [(x["trait"], x["expression"]) for x in entries]
    if len(set(contexts)) < 2 or len({x[1] for x in performances}) < 2:
        return None, None, "no_distinct_context_expression_association"
    original = Counter(zip(contexts, (expression for _, expression in performances)))

    def changes_association(order):
        return (all(i != j for i, j in enumerate(order))
                and Counter(zip(contexts, (performances[j][1] for j in order))) != original)

    indices = list(range(len(entries)))
    for _ in range(256):
        rng.shuffle(indices)
        if changes_association(indices):
            break
    else:
        found = next((order for order in permutations(indices) if changes_association(order)), None)
        if found is None:
            return None, None, "no_distinct_context_expression_association"
        indices = list(found)
    contextual = [dict(context=context, trait=performances[j][0], expression=performances[j][1])
                  for context, j in zip(contexts, indices)]
    return {**belief, "contextual": contextual}, indices, None


def construct_options():
    prepared = read(OUT / "prepared.json")
    rng = random.Random(SEED)
    shuffled = {}
    for plan in prepared:
        belief, order, reason = derange(plan["belief"], rng)
        shuffled[fold_id(plan)] = dict(belief=belief, performance_indices=order, exclusion=reason)

    targets = sorted((dict(**t, person_id=p["person_id"], fold=p["fold"], belief=p["belief"])
                      for p in prepared for t in p["turns"]),
                     key=lambda t: (int(t["person_id"]), t["turn"]))
    donors = defaultdict(lambda: defaultdict(list))
    for target in targets:
        if target["description"] is not None:
            kind = target["annotation"]["guidance_type"]
            donors[kind][target["person_id"]].append(target)

    rng = random.Random(SEED)
    trials, exclusions = [], []
    for target in targets:
        pid, turn = target["person_id"], target["turn"]
        fold = target["fold"]
        kind = target["annotation"]["guidance_type"]
        shuffle = shuffled[fold_id(target)]
        by_person = donors[kind]
        candidates = sorted(by_person.keys() - {pid}, key=int)
        exclusion = target["exclusion"]
        if exclusion is None and len(candidates) < 3:
            exclusion = "fewer_than_three_same_type_donors"
        if exclusion is not None:
            exclusions.append(dict(person_id=pid, fold=fold, turn=turn, guidance_type=kind,
                                   exclusion=exclusion, derangement_exclusion=shuffle["exclusion"]))
            continue
        sources = [target, *(rng.choice(by_person[other]) for other in rng.sample(candidates, 3))]
        rng.shuffle(sources)
        ids = ("A", "B", "C", "D")
        options = {option: source["description"] for option, source in zip(ids, sources)}
        option_sources = {option: {key: source[key] for key in ("person_id", "fold", "turn")}
                          for option, source in zip(ids, sources)}
        situation = dict(question=target["annotation"]["questions"]["current"],
                         guidance=kind, options=options)
        inputs = {"C1": situation}
        if target["belief"] is not None:
            inputs["C2"] = dict(**situation, belief=target["belief"])
        if shuffle["belief"] is not None:
            inputs["C2x"] = dict(**situation, belief=shuffle["belief"])
        expected = next(option for option, source in option_sources.items()
                        if source["person_id"] == pid)
        trials.append(dict(person_id=pid, fold=fold, turn=turn, guidance_type=kind,
                           expected=expected, option_sources=option_sources, inputs=inputs,
                           derangement_exclusion=shuffle["exclusion"]))
    plan = dict(seed=SEED, trials=trials, exclusions=exclusions, derangements=shuffled,
                first_choice_requests=sum(len(t["inputs"]) for t in trials))
    write(OUT / "option_plan.json", plan)
    print({key: len(plan[key]) for key in ("trials", "exclusions")}, flush=True)


def choice_id(trial, condition):
    return f"{fold_id(trial)}_{trial['turn']}_{condition}"


def choose(trial, calls):
    outcomes = {}
    for condition, inputs in trial["inputs"].items():
        answer = calls.text(
            "choice", choice_id(trial, condition),
            "Choose the behavior description most likely to describe the target candidate's answer "
            "to the given examiner question. Exactly one option comes from that target candidate's "
            "answer. The others come from different candidates' answers under similar examiner "
            "guidance. If provided, the personality belief describes the target candidate and is "
            "uncertain evidence. Use the question, guidance and any supplied belief. Select exactly "
            "one option ID.",
            inputs, prior.schema_object(dict(choice=prior.schema_enum(inputs["options"]))))
        outcomes[condition] = int(answer["choice"] == trial["expected"]) if answer else None
    return {key: trial[key] for key in ("person_id", "fold", "turn", "guidance_type")} | dict(outcomes=outcomes)


def select(workers):
    plan = read(OUT / "option_plan.json")
    trials = plan["trials"]
    planned = {f"choice_{choice_id(trial, condition)}" for trial in trials
               for condition in trial["inputs"]}
    calls = Calls(planned, 0)
    rows = parallel(lambda trial: choose(trial, calls), trials, workers)
    write(OUT / "choices.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("guidance", "prepare", "options", "select"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.stage == "options":
        construct_options()
    else:
        {"guidance": annotate, "prepare": prepare, "select": select}[args.stage](args.workers)
