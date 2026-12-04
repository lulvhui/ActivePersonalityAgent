"""Cross-check the frozen design, provider requests and scored responses."""

from collections import Counter
import json
import random
import sys

from cohort import OUT, SEED, TEXT_LIMIT, read
from run_experiment import prior

KEYS = ("person_id", "fold", "turn")


def key(row):
    return tuple(row[field] for field in KEYS)


def check_design(report):
    sample = read(OUT / "sample.json")
    drawn = random.Random(SEED).sample(sorted(sample["recruitview_pool"]), 90)
    assert drawn == [int(row["person_id"]) for row in sample["recruitview_sampled"]]
    plan = read(OUT / "offline_plan.json")
    calls = list((OUT / "calls").glob("final_*.json"))
    assert len(calls) <= plan["budget"]["final_limit"]
    assert report["api_calls"]["text"] <= TEXT_LIMIT
    for person in plan["people"]:
        pid = person["person_id"]
        mapping = read(OUT / "mapping" / f"{pid}.json")["mapping"]
        assert set(person["ambiguous_record_ids"]) == {
            record_id for record_id, row in mapping.items() if row["mapped_turn"] is None}
        for fold in person["folds"]:
            expected = {record_id for record_id, row in mapping.items()
                        if row["mapped_turn"] is None or row["mapped_turn"] in fold["turns"]}
            assert expected == set(fold["removed_record_ids"])
            path = OUT / "calls" / f"final_{pid}_{fold['fold']}.json"
            if not path.exists():
                continue
            call = read(path)
            assert call["status"] != "started"
            assert call["max_tokens"] == 8192 and call["reasoning_effort"] == "medium"
            assert call["model"] == prior.TEACHER and len(call["transport_log"]) == 1
            assert (OUT / call["transport_log"][0]).is_file()
            content = call["request"]["messages"][-1]["content"]
            payload = next(json.loads(part["text"]) for part in content if part["text"].lstrip().startswith("{"))
            assert set(payload) == {"perception_end", "question", "traits", "levels", "memory"}
            assert {row["id"] for row in payload["memory"]["observations"]} == mapping.keys() - expected


def check_choices(plan, choices_path):
    prepared = read(OUT / "prepared.json")
    behavior = {(fold["person_id"], fold["fold"], turn["turn"]): turn["description"]
                for fold in prepared if not fold["exclusion"] for turn in fold["turns"] if not turn["exclusion"]}
    outcomes = {key(row): row["outcomes"] for row in read(choices_path)} if choices_path.exists() else None
    assert sum(len(row["inputs"]) for row in plan["trials"]) == plan["summary"]["initial_text_requests"]
    if outcomes is not None:
        assert len(outcomes) == len(plan["trials"])
    for row in plan["trials"]:
        sources = row["option_sources"]
        assert set(sources) == {"1", "2", "3", "4"}
        assert len({value["person_id"] for value in sources.values()}) == 4
        assert key(sources[row["expected"]]) == key(row)
        assert sources[row["expected"]]["match_level"] is None
        base = row["inputs"]["C1"]
        for option, source in sources.items():
            assert base["options"][option] == behavior[key(source)]
            if option != row["expected"]:
                assert source["person_id"] != row["person_id"]
                matches = source["guidance"]["requirement"] == row["guidance"]["requirement"]
                assert matches == (source["match_level"] == "requirement_exact")
        assert row["inputs"]["C2"]["belief"]["levels"] == row["inputs"]["C2L"]["belief"]["levels"]
        levels = row["inputs"]["C2L"]["belief"]["levels"]
        for trait, condition in prior.CONDITIONS.items():
            assert (condition in row["inputs"]) == (levels[trait] in prior.REVERSE)
            if condition in row["inputs"]:
                assert row["inputs"][condition]["belief"]["levels"] == {
                    **levels, trait: prior.REVERSE[levels[trait]]}
        for condition, payload in row["inputs"].items():
            assert set(payload) == ({"question_text", "guidance", "options"} if condition == "C1" else
                                    {"question_text", "guidance", "options", "belief"})
            assert {field: payload[field] for field in base} == base
            if outcomes is None:
                continue
            item = "_".join(map(str, (*key(row), condition)))
            records = [read(path) for path in sorted((OUT / "calls").glob(f"choice_{item}_*.json"))]
            assert 1 <= len(records) <= 3
            for call in records:
                assert json.loads(call["request"]["messages"][-1]["content"]) == payload
                assert call["request"]["model"] == prior.TEXT_MODEL and not call["request"]["enable_thinking"]
                assert call["request"]["response_format"]["json_schema"]["strict"]
            valid = [call["parsed"]["choice"] for call in records if call["status"] == "valid"]
            assert len(valid) <= 1
            assert outcomes[key(row)][condition] == (int(valid[0] == row["expected"]) if valid else None)


def main():
    option_path = OUT / "option_plan.json"
    if option_path.exists():
        check_choices(read(option_path), OUT / "choices.json")
    if "--plan-only" in sys.argv:
        return
    report = read(OUT / "report.json")
    check_design(report)
    expected = Counter(read(path)["stage"] for path in (OUT / "calls").glob("*.json"))
    assert expected == {stage: sum(statuses.values()) for stage, statuses in report["api_calls"]["stages"].items()}
    print("Frozen cohort, held-out Memory, request counts, options, condition inputs, and response scoring verified.")


if __name__ == "__main__":
    main()
