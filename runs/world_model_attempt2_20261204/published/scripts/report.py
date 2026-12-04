"""Summarize data gates, actual calls, and the preregistered paired comparisons."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from anchor import OUT, SEED, read, write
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
    random_level = mean(1 / r["options"] for r in rows)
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
            final_rows.append(dict(person_id=row["item"], finish_reason=decision.get("finish_reason"),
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


def main():
    summary = read(OUT / "anchor_summary.json")
    eligible = sum(row["eligible"] for row in summary)
    held_out = sum(len(row["held_out"]) for row in summary if row["eligible"])
    result = dict(base_commit="ab8c8e3912baab92b0a4913b9866cb530d8bc4f3", seed=SEED,
                  dataset="RIIV (IELTS Train), Part 1", sampled=len(summary), minimum_people=15,
                  eligible_people=eligible, eligible_held_out_turns=held_out,
                  total_anchored_turns=sum(row["anchored"] for row in summary),
                  people=summary, final_limits="final_limits.json",
                  audit_files={"sample":"sample.json", "anchor_spotcheck":"visual_anchor_spotcheck.json",
                               "review":"review.json" if (OUT / "review.json").exists() else None},
                  api_calls=audit_calls(), metrics=None)
    if (OUT / "review.json").is_file():
        review = read(OUT / "review.json")
        result["review"] = dict(sampled=len(review),
                                guidance_corrections=sum("corrected_guidance" in r for r in review),
                                leakage_corrections=sum("corrected_description" in r for r in review))
    if eligible < 15:
        result.update(status="stopped_below_anchor_threshold",
                      conclusion="未运行对比选择，无法判定可行性。")
    elif not (OUT / "choices.json").is_file():
        if (OUT / "choice_plan.json").is_file():
            plan = read(OUT / "choice_plan.json")
            result["usable_for_selection"] = len({r["person_id"] for r in plan["turns"]})
            result["selection_exclusions"] = plan["excluded"]
        result.update(status="stopped_before_completed_selection",
                      conclusion="未完成对比选择，无法判定可行性。")
    else:
        result["metrics"] = metrics(read(OUT / "choices.json"))
        primary = result["metrics"]["overall"]["c2_minus_c1"]
        feasible = primary["difference"] is not None and primary["difference"] > 0 and primary["ci95"][0] > 0
        adequate = primary["people"] >= result["minimum_people"]
        conclusion = ("世界模型检验在 RIIV Part 1 上可行。" if feasible else "未显示可行。") if adequate else "有效配对人数不足，无法判定可行性。"
        result.update(status="completed_selection" if adequate else "inadequate_pairs",
                      conclusion=conclusion)
    write(OUT / "report.json", result)


if __name__ == "__main__":
    main()
