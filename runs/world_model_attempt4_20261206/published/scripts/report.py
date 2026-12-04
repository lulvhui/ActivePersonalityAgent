"""Evaluate preregistered paired differences, with target-person cluster bootstrap."""

from collections import Counter, defaultdict

import numpy as np

from cross_person import CONDITIONS, OUT, SEED, read, write

RANDOM = .25
BASE_CONDITIONS = ("C1", "C2", "C2L")


def paired(rows, treatment, reference):
    pairs = [r for r in rows if r["outcomes"].get(treatment) is not None
             and r["outcomes"].get(reference) is not None]
    clusters = defaultdict(list)
    for row in pairs:
        outcomes = row["outcomes"]
        clusters[row["person_id"]].append(outcomes[treatment] - outcomes[reference])
    if not clusters:
        return dict(people=0, turns=0, difference=None, ci95=None,
                    treatment_accuracy=None, reference_accuracy=None)
    ids = sorted(clusters, key=int)
    sums = np.array([sum(clusters[pid]) for pid in ids])
    counts = np.array([len(clusters[pid]) for pid in ids])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    effects = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(people=len(ids), turns=len(pairs), difference=float(sums.sum() / counts.sum()),
                ci95=np.quantile(effects, [.025, .975]).tolist(),
                treatment_accuracy=sum(r["outcomes"][treatment] for r in pairs) / len(pairs),
                reference_accuracy=sum(r["outcomes"][reference] for r in pairs) / len(pairs))


def trait_assessment(comparison):
    ci = comparison["ci95"]
    if ci is not None and ci[1] < 0:
        return "该特质等级得到支持"
    if ci is not None and ci[0] > 0:
        return "与证据相反"
    return "未能检验/不支持"


def summarize(rows):
    scores = {}
    for condition in (*BASE_CONDITIONS, *CONDITIONS.values()):
        values = [r["outcomes"][condition] for r in rows if r["outcomes"].get(condition) is not None]
        scores[condition] = dict(correct=sum(values), turns=len(values),
                                 accuracy=sum(values) / len(values) if values else None)
    baseline = scores["C1"]["accuracy"]
    reversals = {}
    for trait, condition in CONDITIONS.items():
        effect = paired(rows, condition, "C2L")
        reversals[trait] = dict(condition=condition, **effect, assessment=trait_assessment(effect))
    return dict(people=len({r["person_id"] for r in rows}), turns=len(rows), accuracy=scores,
                random_accuracy=RANDOM, c1_minus_random=None if baseline is None else baseline - RANDOM,
                c2l_minus_c1=paired(rows, "C2L", "C1"), c2_minus_c1=paired(rows, "C2", "C1"),
                reversals_minus_c2l=reversals)


def metrics(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        guidance = row["guidance"]
        groups["match_level"][row["match_level"]].append(row)
        for dimension, level in guidance.items():
            groups[dimension][level].append(row)
        combined = " × ".join(guidance[k] for k in ("question_type", "topic", "requirement"))
        groups["guidance_combination"][combined].append(row)
    strata = {dim: {key: summarize(part) for key, part in sorted(levels.items())}
              for dim, levels in sorted(groups.items())}
    return dict(overall=summarize(rows), strata=strata)


def audit_calls():
    rows = [read(path) for path in (OUT / "calls").glob("choice_*.json")]
    return dict(text=len(rows), final=0, total=len(rows),
                statuses=dict(Counter(r["status"] for r in rows)),
                models=sorted({r["response"]["model"] for r in rows
                               if isinstance(r.get("response"), dict) and r["response"].get("model")}))


def main():
    plan = read(OUT / "option_plan.json")["summary"]
    calls = audit_calls()
    result = dict(base_commit="7f70539", seed=SEED, bootstrap_draws=10000, option_plan=plan,
                  api_calls=calls, metrics=None)
    if not (OUT / "choices.json").is_file():
        result.update(status="stopped_offline_budget" if plan["initial_text_requests"] > plan["text_limit"]
                      else "no_completed_selection", conclusion="未完成对比选择，无法判定。")
    else:
        rows = read(OUT / "choices.json")
        result["metrics"] = metrics(rows)
        result["missing_outcomes_by_condition"] = dict(Counter(
            condition for row in rows for condition, outcome in row["outcomes"].items() if outcome is None))
        primary = result["metrics"]["overall"]["c2l_minus_c1"]
        if primary["ci95"] is None:
            result.update(status="no_primary_pairs", conclusion="缺少有效主分析配对，无法判定。")
        elif primary["difference"] > 0 and primary["ci95"][0] > 0:
            result.update(status="completed", conclusion="五维等级能通过跨人世界模型检验。")
        else:
            result.update(status="completed", conclusion="未显示五维等级能通过跨人世界模型检验。")
    write(OUT / "report.json", result)


if __name__ == "__main__":
    main()
