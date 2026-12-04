"""Summarize data gates, actual calls, and the preregistered paired comparisons."""

from collections import Counter, defaultdict
from statistics import mean
import re

import numpy as np

from anchor import OUT, SEED, read, write
from design import MINIMUM_PEOPLE
from experiment import CONDITIONS


def paired(rows, treatment, reference="C2"):
    pairs = [r for r in rows if r["outcomes"].get(treatment) is not None
             and r["outcomes"].get(reference) is not None]
    if not pairs:
        return dict(people=0, turns=0, difference=None, ci95=None)
    clusters = defaultdict(list)
    for row in pairs:
        clusters[row["person_id"]].append(row["outcomes"][treatment] - row["outcomes"][reference])
    ids = sorted(clusters, key=int)
    sums = np.array([sum(clusters[pid]) for pid in ids])
    counts = np.array([len(clusters[pid]) for pid in ids])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    bootstrap = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(people=len(ids), turns=len(pairs),
                treatment_accuracy=mean(r["outcomes"][treatment] for r in pairs),
                reference_accuracy=mean(r["outcomes"][reference] for r in pairs),
                difference=float(sums.sum() / counts.sum()),
                ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist())


def group_metrics(rows):
    results = {}
    for condition in ("C1", "C2", *CONDITIONS.values()):
        values = [r["outcomes"][condition] for r in rows if r["outcomes"].get(condition) is not None]
        results[condition] = dict(accuracy=mean(values) if values else None, turns=len(values))
    random_level = mean(1 / r["options"] for r in rows) if rows else None
    c1_baseline_diffs = [r["outcomes"]["C1"] - 1 / r["options"] for r in rows
                         if r["outcomes"].get("C1") is not None]
    n_eligible = [r for r in rows if r["outcomes"].get(CONDITIONS["N"]) is not None
                  and r["outcomes"].get("C2") is not None]
    return dict(turns=len(rows), people=len({r["person_id"] for r in rows}),
                n_reversal_comparison={
                    "C3e_minus_C2": paired(n_eligible, CONDITIONS["N"]),
                    "C3e_minus_C1": paired(n_eligible, CONDITIONS["N"], "C1"),
                    "C2_minus_C1": paired(n_eligible, "C2", "C1"),
                },
                accuracy=results, random_accuracy=random_level,
                c1_minus_random=mean(c1_baseline_diffs) if c1_baseline_diffs else None,
                c2_minus_c1=paired(rows, "C2", reference="C1"),
                reversals_minus_c2={t: paired(rows, c) for t, c in CONDITIONS.items()})


def metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        for dimension, level in row["guidance"].items():
            groups[dimension, level].append(row)
        groups["pressure", row["pressure"]].append(row)
    overall = group_metrics(rows)
    stratified = defaultdict(dict)
    for (dimension, level), entries in sorted(groups.items()):
        stratified[dimension][level] = group_metrics(entries)
    return dict(overall=overall, strata=dict(stratified),
                n_reversal=dict(overall=overall["n_reversal_comparison"], strata={
                    dimension: {level: values["n_reversal_comparison"] for level, values in levels.items()}
                    for dimension, levels in stratified.items()}))


def audit_calls():
    rows = [read(path) for path in sorted((OUT / "calls").glob("*.json"))]
    final_rows = []
    rows = [row for row in rows if row.get("request")]
    stages = Counter(c["stage"] for c in rows)
    status_by_stage = defaultdict(Counter)
    models = defaultdict(set)
    for row in rows:
        stage = row["stage"]
        status = row["status"]
        if stage == "final" and row.get("generated"):
            decision = row["generated"]["decision"]
            models[stage].add(decision["model"])
            if decision.get("finish_reason") == "length":
                status = "truncated"
            usage = decision.get("usage", {})
            final_rows.append(dict(person_id=row["person_id"], fold=row["fold"], finish_reason=decision.get("finish_reason"),
                                   input_tokens=decision.get("prompt_tokens"),
                                   output_tokens=usage.get("completion_tokens_details", {}).get("text_tokens"),
                                   reasoning_tokens=usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
                                   retained_memory=row["retained_memory_size"]))
        elif isinstance(row.get("response"), dict) and row["response"].get("model"):
            models[stage].add(row["response"]["model"])
        status_by_stage[stage][status] += 1
    return dict(final=stages["final"], text=len(rows) - stages["final"], total=len(rows),
                stages=dict(stages), status={k: dict(v) for k, v in status_by_stage.items()},
                models={k: sorted(v) for k, v in models.items()}, final_usage=final_rows)


def read_optional(name, default):
    path = OUT / name
    return read(path) if path.exists() else default


def exclusions(plan, prepared, selection):
    planned = {(p["person_id"], f["fold"], t)
               for p in plan["people"] for f in p["folds"] for t in f["turns"]}
    targeted = {(r["person_id"], r["fold"], r["turn"]) for r in selection["turns"]}
    fold_reasons, turn_reasons = defaultdict(dict), defaultdict(dict)
    for fold in prepared:
        key = (fold["person_id"], fold["fold"])
        if fold["exclusion"]:
            fold_reasons[key][fold["exclusion"]] = fold["planned_turns"]
        for turn in fold["turns"]:
            for reason in turn["exclusion"]:
                turn_reasons[(*key, turn["turn"])][reason] = True
    for fold in selection["excluded_folds"]:
        key = (fold["person_id"], fold["fold"])
        fold_reasons[key].update({reason: fold["planned_turns"] for reason in fold["reasons"]})
    for turn in selection["excluded_turns"]:
        key = (turn["person_id"], turn["fold"], turn["turn"])
        turn_reasons[key].update({reason: True for reason in turn["reasons"]})
    fold_counts = Counter(reason for reasons in fold_reasons.values() for reason in reasons)
    turn_counts = Counter(reason for reasons in turn_reasons.values() for reason in reasons)
    lost_by_reason = defaultdict(set)
    for (pid, fold), reasons in fold_reasons.items():
        for reason, turn_ids in reasons.items():
            lost_by_reason[reason].update((pid, fold, turn_id) for turn_id in turn_ids)
    for key, reasons in turn_reasons.items():
        for reason in reasons:
            lost_by_reason[reason].add(key)
    return dict(folds_by_reason=dict(fold_counts), direct_turns_by_reason=dict(turn_counts),
                affected_people_by_reason={r: len({k[0] for k in keys}) for r, keys in lost_by_reason.items()},
                affected_turns_by_reason={r: len(keys) for r, keys in lost_by_reason.items()},
                planned_turns=len(planned), choice_turns=len(targeted),
                planned_turns_without_choice=len(planned - targeted),
                planned_people=len({k[0] for k in planned}),
                choice_people=len({k[0] for k in targeted}))


SPECIFIC_CLUES = re.compile(r"\b(?:interviewers?|examiners?|proctors?|invigilators?|cameras?|microphones?)\b", re.I)


def audit_specific_clues(prepared, selection):
    main_folds = {(r["person_id"], r["fold"]) for r in selection["turns"]}
    matches = []
    for fold in prepared:
        if fold["belief"] is None:
            continue
        items = fold["belief"]["contextual"]
        terms = sorted({match[0].lower() for item in items for field in ("context", "expression")
                        for match in SPECIFIC_CLUES.finditer(item[field])})
        if terms:
            key = (fold["person_id"], fold["fold"])
            matches.append(dict(person_id=key[0], fold=key[1], terms=terms, in_main=key in main_folds))
    main_matches = [entry for entry in matches if entry["in_main"]]
    return dict(pattern=SPECIFIC_CLUES.pattern, prepared_folds=sum(f["belief"] is not None for f in prepared),
                main_folds=len(main_folds), prepared_flagged_folds=len(matches),
                main_flagged_folds=len(main_matches),
                main_folds_per_term=dict(Counter(term for f in main_matches for term in f["terms"])),
                matches=matches)


def sensitivity_results(rows, screening, review):
    screened = read(OUT / "choice_plan_screened.json")
    kept = {(r["person_id"], r["fold"], r["turn"]) for r in screened["turns"]}
    flagged_beliefs = {(f["person_id"], f["fold"]) for f in screening if f["belief_flags"]}
    flagged_beliefs.update((r["person_id"], r["fold"]) for r in review if r["belief_leak"])
    restricted = [r for r in rows if (r["person_id"], r["fold"], r["turn"]) in kept]
    without_flagged = [r for r in rows if (r["person_id"], r["fold"]) not in flagged_beliefs]
    return dict(exploratory=True, reuse_main_choice_responses_and_options=True,
                original_screened_turns=metrics(restricted),
                excluding_flagged_belief_folds=metrics(without_flagged),
                flagged_belief_folds=len(flagged_beliefs))


def main():
    plan = read(OUT / "anchor_summary.json")
    prepared = read_optional("prepared.json", [])
    selection = read_optional("choice_plan.json", dict(turns=[], excluded_folds=[], excluded_turns=[]))
    review = read_optional("review.json", [])
    screening = read_optional("leakage_screen.json", [])
    choices = read_optional("choices.json", None)
    call_audit = audit_calls()
    final_logs = [read(path) for path in (OUT / "calls").glob("final_*.json")]
    case_ids = {(r["person_id"], r["fold"]) for r in final_logs if r.get("request")}
    actual_ambiguous = sum(len(p["ambiguous_record_ids"]) * sum(
        (p["person_id"], fold["fold"]) in case_ids for fold in p["folds"]) for p in plan["people"])
    result = dict(base_commit="251eefe", seed=SEED, dataset="RIIV (IELTS Train), Part 1",
                  minimum_people=MINIMUM_PEOPLE, offline=plan["totals"], budget=plan["budget"],
                  precision=plan["precision"], api_calls=call_audit, metrics=None,
                  deletion_audit=dict(ambiguous_removed_across_actual_final_requests=actual_ambiguous,
                                      all_removed_across_actual_final_requests=sum(
                                          len(r["removed_records"]) for r in final_logs if r.get("request"))),
                  exclusions=exclusions(plan, prepared, selection),
                  leakage_audit=dict(
                      automatically_flagged_contextual_items=sum(len(f["belief_flags"]) for f in screening),
                      automatically_flagged_belief_folds=sum(bool(f["belief_flags"]) for f in screening),
                      automatically_flagged_descriptions=sum(len(f["turn_flags"]) for f in screening),
                      spotcheck_records=len(review),
                      spotcheck_description_flags=sum(row["description_leak"] for row in review),
                      spotcheck_belief_flags=sum(row["belief_leak"] for row in review)))
    if selection.get("analysis") == "main_unscreened":
        result["analysis"] = selection["analysis"]
        result["specific_belief_clues"] = audit_specific_clues(prepared, selection)
        result["selection_budget"] = read(OUT / "selection_budget.json")
    if plan["budget"]["text_estimate"] > plan["budget"]["text_limit"]:
        status = "stopped_offline_budget"
        result["stop_reason"] = "offline_text_estimate_exceeded_cap"
    elif plan["totals"]["usable_people"] < MINIMUM_PEOPLE:
        status = "stopped_below_anchor_threshold"
    elif choices is None:
        status = "stopped_before_completed_selection"
        if result.get("selection_budget", {}).get("exceeds_remaining"):
            result["stop_reason"] = "exact_choice_count_exceeds_remaining_text_budget"
    else:
        status = "completed_selection"
    conclusion = ("未运行对比选择，无法判定可行性。" if call_audit["stages"].get("choice", 0) == 0
                  else "未完成对比选择，无法判定可行性。")
    if choices is not None:
        result["metrics"] = metrics(choices)
        if selection.get("analysis") == "main_unscreened":
            result["sensitivity"] = sensitivity_results(choices, screening, review)
        primary = result["metrics"]["overall"]["c2_minus_c1"]
        result["choice_response_failures"] = dict(Counter(
            name for row in choices for name, outcome in row["outcomes"].items() if outcome is None))
        result["missing_primary_pairs"] = len(choices) - primary["turns"]
        if primary["people"] < MINIMUM_PEOPLE:
            status = "inadequate_pairs"
            conclusion = "有效配对人数不足，无法判定可行性。"
        elif primary["difference"] > 0 and primary["ci95"][0] > 0:
            conclusion = "世界模型检验在 RIIV Part 1 上可行。"
        else:
            conclusion = "RIIV Part 1 上未显示世界模型检验可行。"
    result.update(status=status, conclusion=conclusion)
    write(OUT / "report.json", result)


if __name__ == "__main__":
    main()
