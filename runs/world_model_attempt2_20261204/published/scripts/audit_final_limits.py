"""Compare archived Final inputs and response token accounting, without API calls."""

from collections import Counter
import json
from pathlib import Path
from statistics import median
import tarfile

RUNS = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]


def usage_row(decision, memory, name):
    usage = decision["usage"]
    details = usage["completion_tokens_details"]
    records = memory["observations"]
    return dict(call=name, model=decision["model"], finish=decision["finish_reason"],
                prompt_tokens=usage["prompt_tokens"], output_tokens=details["text_tokens"],
                reasoning_tokens=details["reasoning_tokens"], memory_records=len(records),
                memory_content_chars=sum(len(record["content"]) for record in records),
                response_id=decision["response_id"])


def summary(rows):
    keys = ("prompt_tokens", "output_tokens", "reasoning_tokens", "memory_records", "memory_content_chars")
    return dict(calls=len(rows), finish=dict(Counter(row["finish"] for row in rows)),
                min_median_max={k: [min(v), median(v), max(v)] for k in keys
                                if (v := [row[k] for row in rows])})


def main():
    first = []
    limits = set()
    for path in sorted((RUNS / "world_model_attempt1_20261203/published/calls").glob("final_*.json")):
        call = json.loads(path.read_text())
        inputs = call["input"]
        limits.add((inputs["max_tokens"], inputs["reasoning_effort"]))
        first.append(usage_row(call["output"]["decision"], inputs["memory"], path.stem))
    archived = RUNS / "final_validity_check_20261129/published"
    baseline_config = json.loads((archived / "config.json").read_text())
    with tarfile.open(archived / "archives/final_validation.tar.xz") as source:
        candidates = json.load(source.extractfile("final/final_candidates.json"))
        second = [usage_row(c["decision"], item["memory"], f"{item['sample_id']}/{c['index']}")
                  for item in candidates for c in item["candidates"]]
    assert len(first) == 9 and len(second) == 24
    assert limits == {(1600, "medium")}
    assert all(row["finish"] == "stop" for row in second)
    assert sum(row["finish"] == "length" for row in first) == 5
    assert all(abs(row["output_tokens"] - 1600) <= 3 for row in first if row["finish"] == "length")
    result = dict(attempt1=dict(max_new_tokens=1600, reasoning_effort="medium",
                                summary=summary(first), rows=first),
                  curate_final=dict(max_new_tokens=baseline_config["max_new_tokens"], reasoning_effort="medium",
                                    summary=summary(second), rows=second))
    (OUT / "final_limits.json").write_text(json.dumps(result, indent=2) + "\n")
    for batch, data in result.items():
        print(batch, data["summary"])


if __name__ == "__main__":
    main()
