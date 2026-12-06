"""Verify the archived selection and summarize the paired RIIV effects."""

from collections import Counter, defaultdict
import json

import numpy as np

from offline import FINAL_LIMIT, GUIDED, OUT, SEED, TEXT_LIMIT, read, write
from run import choice_id, fold_id

NAMES = {"follow_up": "追问", "clarification": "澄清", "switch": "转换"}
CONDITIONS = ("C1", "C2", "C2x")
TRIALS = 10000


def pair(rows, treatment, control):
    pairs = [r for r in rows if r["outcomes"].get(treatment) is not None
             and r["outcomes"].get(control) is not None]
    clusters = defaultdict(list)
    for row in pairs:
        outcome = row["outcomes"]
        clusters[row["person_id"]].append(outcome[treatment] - outcome[control])
    if not clusters:
        return dict(people=0, turns=0, difference=None, ci95=None)
    people = sorted(clusters, key=int)
    sums = np.array([sum(clusters[person]) for person in people])
    counts = np.array([len(clusters[person]) for person in people])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(people), size=(TRIALS, len(people)))
    effects = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(people=len(people), turns=len(pairs), difference=float(sums.sum() / counts.sum()),
                ci95=np.quantile(effects, [.025, .975]).tolist(),
                treatment_accuracy=sum(r["outcomes"][treatment] for r in pairs) / len(pairs),
                control_accuracy=sum(r["outcomes"][control] for r in pairs) / len(pairs))


def summarize(rows):
    accuracy = {}
    for condition in CONDITIONS:
        results = [r["outcomes"][condition] for r in rows
                   if r["outcomes"].get(condition) is not None]
        accuracy[condition] = dict(correct=sum(results), turns=len(results),
                                   rate=sum(results) / len(results) if results else None)
    h3_pairs = [r for r in rows if r["outcomes"].get("C2") is not None
                and r["outcomes"].get("C2x") is not None]
    return dict(people=len({r["person_id"] for r in rows}), turns=len(rows), accuracy=accuracy,
                c2_minus_c2x=pair(rows, "C2", "C2x"), c2_minus_c1=pair(rows, "C2", "C1"),
                c2_minus_c1_on_h3_rounds=pair(h3_pairs, "C2", "C1"))


def audit_calls():
    calls = defaultdict(Counter)
    for path in sorted((OUT / "calls").glob("*.json")):
        row = read(path)
        assert row["status"] != "started", path
        assert "request" in row, path
        if row["stage"] == "final":
            assert len(row["transport_log"]) == 1, path
            transport = read(OUT / row["transport_log"][0])
            assert "response" in transport or transport["status"] == "api_error", path
        elif row["status"] in ("valid", "schema_failure"):
            assert "response" in row, path
        calls[row["stage"]][row["status"]] += 1
    final = calls["final"].total()
    text = sum(counts.total() for stage, counts in calls.items() if stage != "final")
    assert final <= FINAL_LIMIT and text <= TEXT_LIMIT
    return dict(teacher_final=final, text=text, total=final + text,
                by_stage={key: dict(counter) for key, counter in sorted(calls.items())})


def validate_plan(plan, prepared, choices, guidance):
    source = {(p["person_id"], p["fold"], t["turn"]): (p, t)
              for p in prepared for t in p["turns"]}
    assert len(source) == guidance["confirmed_guided"]
    ids = [(r["person_id"], r["fold"], r["turn"])
           for r in plan["trials"] + plan["exclusions"]]
    assert len(ids) == len(set(ids)) and set(ids) == source.keys()
    assert len(plan["trials"]) == len(choices)
    assert plan["first_choice_requests"] == sum(len(t["inputs"]) for t in plan["trials"])

    for trial, scored in zip(plan["trials"], choices):
        inputs = trial["inputs"]
        turn_id = (trial["person_id"], trial["fold"], trial["turn"])
        assert turn_id == (scored["person_id"], scored["fold"], scored["turn"])
        assert trial["guidance_type"] == scored["guidance_type"]
        assert set(inputs) == set(scored["outcomes"])
        assert set(inputs["C1"]) == {"question", "guidance", "options"}
        target, turn = source[turn_id]
        derangement = plan["derangements"][fold_id(target)]
        assert inputs["C1"]["question"] == turn["annotation"]["questions"]["current"]
        assert inputs["C1"]["guidance"] == turn["annotation"]["guidance_type"]
        assert inputs.get("C2", {}).get("belief") == target["belief"]
        assert inputs.get("C2x", {}).get("belief") == derangement["belief"]
        people = {r["person_id"] for r in trial["option_sources"].values()}
        assert len(people) == len(trial["option_sources"]) == 4
        expected_source = trial["option_sources"][trial["expected"]]
        assert tuple(expected_source[key] for key in ("person_id", "fold", "turn")) == turn_id
        for option, row in trial["option_sources"].items():
            _, donor = source[(row["person_id"], row["fold"], row["turn"])]
            assert donor["annotation"]["guidance_type"] == trial["guidance_type"]
            assert donor["description"] == inputs["C1"]["options"][option]
        for condition, data in inputs.items():
            first_stage = {key: value for key, value in data.items() if key != "belief"}
            assert first_stage == inputs["C1"]
            assert list(data["options"]) == list(inputs["C1"]["options"]) == ["A", "B", "C", "D"]
            item = choice_id(trial, condition)
            requests = [read(path) for path in sorted((OUT / "calls").glob(f"choice_{item}_*.json"))]
            assert requests
            assert all(json.loads(r["request"]["messages"][1]["content"]) == data for r in requests)
            valid = [r for r in requests if r["status"] == "valid"]
            assert len(valid) <= 1
            expected = int(valid[0]["parsed"]["choice"] == trial["expected"]) if valid else None
            assert scored["outcomes"][condition] == expected

    for fold in prepared:
        derangement = plan["derangements"][fold_id(fold)]
        order = derangement["performance_indices"]
        if order is None:
            assert derangement["belief"] is None and derangement["exclusion"]
            continue
        original, shuffled = fold["belief"], derangement["belief"]
        old, new = original["contextual"], shuffled["contextual"]
        assert original["levels"] == shuffled["levels"]
        assert sorted(order) == list(range(len(old))) and all(i != j for i, j in enumerate(order))
        assert [x["context"] for x in old] == [x["context"] for x in new]
        assert all((new[i]["trait"], new[i]["expression"]) == (old[j]["trait"], old[j]["expression"])
                   for i, j in enumerate(order))
        assert Counter((x["context"], x["expression"]) for x in old) != Counter(
            (x["context"], x["expression"]) for x in new)


def validate_holdouts():
    audits = {r["person_id"]: r for r in read(OUT / "mapping.json")["people"]}
    for fold in read(OUT / "fold_plan.json"):
        audit = audits[fold["person_id"]]
        parity = {"odd": 1, "even": 0}[fold["fold"]]
        held = {t["turn"] for t in audit["turns"] if t["turn"] % 2 == parity}
        assert set(fold["held_out_turns"]) == held
        assert not held.intersection(audit["needs_review"])
        assert all(t["turn"] in held for t in fold["targets"])
        removed = {r["record_id"] for r in audit["mapping"]
                   if r["mapped_turn"] in held or r["mapped_turn"] is None}
        assert removed == set(fold["removed_record_ids"])
        teacher_call = read(OUT / "calls" / f"final_{fold_id(fold)}.json")
        assert set(teacher_call["removed_records"]) == removed
        assert teacher_call["retained_memory_size"] == len(audit["mapping"]) - len(removed)
        request = teacher_call["request"]
        payload = json.loads(request["messages"][-1]["content"][-1]["text"])
        assert set(payload) == {"perception_end", "question", "traits", "levels", "memory"}
        retained = {r["id"] for r in payload["memory"]["observations"]}
        assert retained == {r["record_id"] for r in audit["mapping"]} - removed


def coverage(plan, guidance):
    result = {}
    for kind in ("all", *GUIDED):
        trials = [r for r in plan["trials"] if kind in ("all", r["guidance_type"])]
        excluded = [r for r in plan["exclusions"] if kind in ("all", r["guidance_type"])]
        guided_rounds = (guidance["confirmed_guided"] if kind == "all"
                         else guidance["guidance_counts"].get(kind, 0))
        derangeable = sum("C2x" in r["inputs"] for r in trials)
        fold_derangeable = sum(r["derangement_exclusion"] is None for r in trials + excluded)
        result[kind] = dict(
            guided_rounds=guided_rounds, with_options=len(trials),
            with_final_and_options=sum("C2" in r["inputs"] for r in trials),
            rounds_with_derangeable_belief=fold_derangeable,
            derangeable_trials=derangeable,
            proportion_derangeable_among_trials=derangeable / len(trials) if trials else None,
            proportion_with_derangeable_belief_among_guided=(
                fold_derangeable / guided_rounds if guided_rounds else None),
            proportion_h3_eligible_among_guided=derangeable / guided_rounds if guided_rounds else None,
            derangement_exclusions=dict(Counter(r["derangement_exclusion"] for r in trials + excluded
                                                if r["derangement_exclusion"] is not None)),
            derangement_exclusions_among_trials=dict(
                Counter(r["derangement_exclusion"] for r in trials if r["derangement_exclusion"] is not None)),
            option_exclusions=dict(Counter(r["exclusion"] for r in excluded)))
    return result


def display(effect):
    if effect["difference"] is None:
        return "无有效配对"
    lower, upper = effect["ci95"]
    return (f"{effect['difference'] * 100:+.2f} 个百分点，95% CI "
            f"[{lower * 100:+.2f}, {upper * 100:+.2f}]，"
            f"{effect['people']} 人、{effect['turns']} 轮")


def fraction(count, total):
    return f"{count}/{total}（{count / total:.1%}）" if total else "无分母"


def render(report):
    headline = {"supported": "H3 获得预登记判据支持。",
                "not_supported": "H3 未达到预登记支持判据。",
                "not_evaluable": "H3 无有效配对，无法检验。"}
    overall = report["overall"]
    coverage_all = report["coverage"]["all"]
    calls = report["calls"]
    all_guided = coverage_all["guided_rounds"]
    derangeable = coverage_all["derangeable_trials"]
    lines = [
        headline[report["h3"]],
        "主结果 C2 − C2x 为 " + display(overall["c2_minus_c2x"]) + "。",
        "次要结果 C2 − C1 为 " + display(overall["c2_minus_c1"]) + "。",
        "在 H3 有效轮集上，C2 − C1 为 " + display(overall["c2_minus_c1_on_h3_rounds"]) + "。",
        "",
        f"RIIV Train {report['guidance']['people']} 人，{all_guided} 个引导轮。"
        f"其中 {fraction(coverage_all['rounds_with_derangeable_belief'], all_guided)} 有可错排信念。"
        f"在能构造选项的轮次中，可错排 {fraction(derangeable, coverage_all['with_options'])}。",
        "各引导类型的差值与 95% CI",
    ]
    for key, name in NAMES.items():
        stratum = report["strata"][key]
        lines.append(f"{name}  C2 − C2x {display(stratum['c2_minus_c2x'])}。"
                     f" C2 − C1 {display(stratum['c2_minus_c1'])}。")
    lines += [
        "",
        f"共 {calls['total']} 次 API 请求，教师 Final {calls['teacher_final']} 次，"
        f"文本 {calls['text']} 次，含失败和重试。",
        "report.json 包含请求状态、轮次排除、覆盖率及分层结果。",
        "guidance.json 为离线标注，guidance_final.json 为解析后的最终标注。",
        "mapping.json 与 fold_plan.json 记录对齐、Memory 归属及持出计划。",
        "prepared.json 与 option_plan.json 记录泛化、改写、错排、干扰人物及共同选项次序。",
        "calls/ 与 final_responses/ 记录逐次请求和模型响应。scripts/ 保存复算程序。",
    ]
    return "\n".join(lines) + "\n"


def main():
    choices = read(OUT / "choices.json")
    plan = read(OUT / "option_plan.json")
    guidance = read(OUT / "guidance_summary.json")
    prepared = read(OUT / "prepared.json")
    validate_holdouts()
    validate_plan(plan, prepared, choices, guidance)
    overall = summarize(choices)
    primary = overall["c2_minus_c2x"]
    status = "not_evaluable"
    if primary["turns"]:
        status = "supported" if primary["difference"] > 0 and primary["ci95"][0] > 0 else "not_supported"
    report = dict(h3=status, seed=SEED, bootstrap_trials=TRIALS, chance_accuracy=.25,
                  guidance=guidance, offline=read(OUT / "offline_summary.json"),
                  calls=audit_calls(), overall=overall, coverage=coverage(plan, guidance),
                  folds=dict(total=len(prepared), belief_failures=dict(
                      Counter(p["exclusion"] for p in prepared if p["exclusion"] is not None))),
                  duplicate_option_text_trials=sum(len(set(t["inputs"]["C1"]["options"].values())) < 4
                                                   for t in plan["trials"]),
                  missing_condition_results=sum(result is None for r in choices
                                                for result in r["outcomes"].values()),
                  strata={kind: summarize([r for r in choices if r["guidance_type"] == kind])
                          for kind in GUIDED})
    write(OUT / "report.json", report)
    (OUT / "README.txt").write_text(render(report), encoding="utf-8")


if __name__ == "__main__":
    main()
