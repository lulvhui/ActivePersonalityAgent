"""Evaluate the frozen replication and both preregistered bootstrap extensions."""

from collections import Counter, defaultdict
import importlib.util
import re

import numpy as np

from run_experiment import ATTEMPT4, OUT, SEED, prior, read, write

DRAWS = 10000
TRAITS = tuple(prior.CONDITIONS)
SPECIFIC_CLUES = re.compile(r"\b(?:interviewers?|examiners?|proctors?|invigilators?|cameras?|microphones?)\b", re.I)

spec = importlib.util.spec_from_file_location("attempt4_report", ATTEMPT4 / "scripts/report.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
original.SEED = SEED


def primary_pairs(rows):
    return [row for row in rows if all(row["outcomes"].get(k) is not None for k in ("C1", "C2L"))]


def two_way(rows, trials):
    pairs = primary_pairs(rows)
    result = dict(target_people=0, donor_people=0, turns=0, difference=None, ci95=None)
    if not pairs:
        return result
    keys = ("person_id", "fold", "turn")
    trial_index = {tuple(trial[k] for k in keys): trial for trial in trials}
    sources = [trial_index[tuple(row[k] for k in keys)]["option_sources"] for row in pairs]
    donor_lists = [[source["person_id"] for source in options.values() if source["match_level"] is not None]
                   for options in sources]
    target_ids = sorted({row["person_id"] for row in pairs}, key=int)
    donor_ids = sorted({pid for donors in donor_lists for pid in donors}, key=int)
    target_index = {pid: i for i, pid in enumerate(target_ids)}
    donor_index = {pid: i for i, pid in enumerate(donor_ids)}
    target = np.array([target_index[row["person_id"]] for row in pairs])
    donors = np.array([[donor_index[pid] for pid in group] for group in donor_lists])
    effects = np.array([row["outcomes"]["C2L"] - row["outcomes"]["C1"] for row in pairs])
    rng = np.random.default_rng(SEED)
    boot, accepted, rejected = [], 0, 0
    while accepted < DRAWS:
        size = min(512, DRAWS - accepted)
        t = rng.multinomial(len(target_ids), np.full(len(target_ids), 1/len(target_ids)), size=size)
        d = rng.multinomial(len(donor_ids), np.full(len(donor_ids), 1/len(donor_ids)), size=size)
        weights = t[:, target] * d[:, donors].sum(axis=2)
        denominators = weights.sum(axis=1)
        valid = denominators > 0
        boot.append((weights[valid] * effects).sum(axis=1) / denominators[valid])
        accepted += int(valid.sum())
        rejected += int((~valid).sum())
    return dict(target_people=len(target_ids), donor_people=len(donor_ids), turns=len(pairs),
                difference=float(effects.mean()), ci95=np.quantile(np.concatenate(boot), [.025, .975]).tolist(),
                rejected_draws=rejected, bootstrap_draws=DRAWS, resampling="independent_target_and_donor_clusters")


def pooled_reversal(rows):
    by_person = defaultdict(lambda: [Counter(), Counter()])
    for row in rows:
        if row["outcomes"].get("C2L") is None:
            continue
        for trait, condition in prior.CONDITIONS.items():
            flipped = row["outcomes"].get(condition)
            if flipped is not None:
                sums, counts = by_person[row["person_id"]]
                sums[trait] += flipped - row["outcomes"]["C2L"]
                counts[trait] += 1
    ids = sorted(by_person, key=int)
    if not ids:
        return dict(people=0, pairs_by_trait=dict.fromkeys(TRAITS, 0), difference=None, ci95=None)
    sums = np.array([[by_person[pid][0][trait] for trait in TRAITS] for pid in ids])
    counts = np.array([[by_person[pid][1][trait] for trait in TRAITS] for pid in ids])
    pairs = counts.sum(axis=0)
    result = dict(people=len(ids), pairs_by_trait=dict(zip(TRAITS, pairs.tolist())), difference=None, ci95=None)
    if (pairs == 0).any():
        return result
    rng = np.random.default_rng(SEED)
    boot, accepted, rejected = [], 0, 0
    while accepted < DRAWS:
        draws = rng.integers(len(ids), size=(min(512, DRAWS - accepted), len(ids)))
        denominators = counts[draws].sum(axis=1)
        valid = (denominators > 0).all(axis=1)
        boot.append((sums[draws[valid]].sum(axis=1) / denominators[valid]).mean(axis=1))
        accepted += int(valid.sum())
        rejected += int((~valid).sum())
    point = sums.sum(axis=0) / pairs
    return dict(**{**result, "difference": float(point.mean()),
                   "ci95": np.quantile(np.concatenate(boot), [.025, .975]).tolist()},
                differences_by_trait=dict(zip(TRAITS, point.tolist())), rejected_draws=rejected,
                bootstrap_draws=DRAWS, weighting="equal_trait_weight")


def metrics(rows, trials):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups["match_level"][row["match_level"]].append(row)
        for dimension, level in row["guidance"].items():
            groups[dimension][level].append(row)
    return dict(overall=original.summarize(rows), strata={
        dimension: {key: original.summarize(part) for key, part in sorted(levels.items())}
        for dimension, levels in sorted(groups.items())},
        two_way_c2l_minus_c1=two_way(rows, trials), pooled_reversal_minus_c2l=pooled_reversal(rows))


def audit_calls():
    counts = defaultdict(Counter)
    models = defaultdict(set)
    for path in sorted((OUT / "calls").glob("*.json")):
        row = read(path)
        counts[row["stage"]][row["status"]] += 1
        response = row.get("response")
        if isinstance(response, dict) and response.get("model"):
            models[row["stage"]].add(response["model"])
        for raw_path in row.get("transport_log", []):
            response = read(OUT / raw_path).get("response")
            if isinstance(response, dict) and response.get("model"):
                models[row["stage"]].add(response["model"])
    final = counts["final"].total()
    text = sum(count.total() for stage, count in counts.items() if stage != "final")
    return dict(final=final, text=text, total=final+text,
                stages={stage: dict(count) for stage, count in sorted(counts.items())},
                models={stage: sorted(names) for stage, names in sorted(models.items())})


def prep_summary():
    path = OUT / "prepared.json"
    if not path.exists():
        return None
    folds = read(path)
    examined = [row for row in folds if not row["exclusion"]]
    return dict(fold_exclusions=dict(Counter(row["exclusion"] for row in folds if row["exclusion"])),
                turn_exclusions=dict(Counter(reason for row in folds
                                             for t in row["turns"] for reason in t["exclusion"])),
                folds_with_specific_clue=sum(any(SPECIFIC_CLUES.search(item["context"] + " " + item["expression"])
                                                for item in row["belief"]["contextual"]) for row in examined))


def main():
    offline = read(OUT / "offline_plan.json")
    sample = read(OUT / "sample.json")
    folds_per_person = Counter(len(row["folds"]) for row in offline["people"])
    planned_removals = sum(len(fold["removed_record_ids"]) for row in offline["people"] for fold in row["folds"])
    ambiguous_removals = sum(len(row["ambiguous_record_ids"]) * len(row["folds"]) for row in offline["people"])
    ielts_path = OUT / "ielts_count.json"
    ielts = ({"usable_attempt2_anchor_rule": read(ielts_path)["usable_attempt2_anchor_rule"]}
             if ielts_path.exists() else None)
    result = dict(base_commit="ccd69af", dataset="RecruitView Train", seed=SEED, bootstrap_draws=DRAWS,
                  sample=dict(pool_people=len(sample["recruitview_pool"]),
                              sampled_people=len(sample["recruitview_sampled"]),
                              folds_per_person=dict(sorted(folds_per_person.items()))),
                  offline_budget=offline["budget"], mapping_statuses=offline["mapping_statuses"],
                  planned_memory_removals=dict(total=planned_removals, ambiguous=ambiguous_removals),
                  ielts=ielts,
                  api_calls=audit_calls(), preparation=prep_summary(), option_plan=None, metrics=None)
    plan_path = OUT / "option_plan.json"
    choice_path = OUT / "choices.json"
    if plan_path.exists():
        plan = read(plan_path)
        result["option_plan"] = plan["summary"]
    if not choice_path.exists():
        result.update(status="no_completed_selection", conclusion="未完成对比选择，无法判定是否复现。")
    else:
        rows = read(choice_path)
        result["metrics"] = metrics(rows, plan["trials"])
        result["missing_outcomes"] = dict(Counter(k for row in rows for k, v in row["outcomes"].items() if v is None))
        primary = result["metrics"]["overall"]["c2l_minus_c1"]
        if primary["ci95"] is None:
            result.update(status="no_primary_pairs", conclusion="缺少有效主分析配对，无法判定是否复现。")
        elif primary["difference"] > 0 and primary["ci95"][0] > 0:
            result.update(status="completed", replicated=True, conclusion="RecruitView 主样本通过预登记复现判据。")
        else:
            result.update(status="completed", replicated=False, conclusion="RecruitView 主样本未通过预登记复现判据。")
    write(OUT / "report.json", result)


if __name__ == "__main__":
    main()
