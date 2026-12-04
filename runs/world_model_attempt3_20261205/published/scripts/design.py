"""Freeze the offline cohort, cross-fitted Memory, and call budget."""

from collections import Counter
from hashlib import sha256
from math import ceil, sqrt
from statistics import NormalDist

import numpy as np

from anchor import OUT, PRIOR, SEED, projected_trajectory, read, write

MINIMUM_PEOPLE = 15
TEXT_LIMIT = 4000


def folds(turn_ids):
    return {name: turns for name, turns in (("odd", turn_ids[::2]), ("even", turn_ids[1::2]))
            if len(turns) >= 2}


def effective_people(counts):
    return sum(counts) ** 2 / sum(count * count for count in counts)


def precision_estimate(people):
    prior_sums, prior_sizes = Counter(), Counter()
    for row in read(PRIOR / "choices.json"):
        outcomes = row["outcomes"]
        if outcomes.get("C1") is not None and outcomes.get("C2") is not None:
            pid = row["person_id"]
            prior_sizes[pid] += 1
            prior_sums[pid] += outcomes["C2"] - outcomes["C1"]
    n = len(prior_sizes)
    total = prior_sizes.total()
    effect = prior_sums.total() / total
    cluster_variance = n / (n - 1) * sum(
        (prior_sums[pid] - effect * size) ** 2 for pid, size in prior_sizes.items()
    ) / total ** 2
    prior_effective = effective_people(prior_sizes.values())
    current_counts = [sum(len(fold["turns"]) for fold in p["folds"]) for p in people]
    current_effective = effective_people(current_counts) if current_counts else None
    result = dict(prior_people=n, prior_paired_turns=total, effect=effect,
                  prior_cluster_variance=cluster_variance, prior_effective_people=prior_effective,
                  projected_effective_people=current_effective, projected_ci95_half_width=None)
    if current_effective:
        se = sqrt(cluster_variance * prior_effective / current_effective)
        normal = NormalDist()
        half_width = normal.inv_cdf(.975) * se
        result.update(projected_standard_error=se, projected_ci95_half_width=half_width,
                      projected_interval=[effect - half_width, effect + half_width],
                      approximate_power_for_positive_interval=normal.cdf(effect / se - normal.inv_cdf(.975)))
    return result


def budget(people, turn_count, fold_count):
    sizes, conditions = Counter(), Counter()
    for row in read(PRIOR / "choices.json"):
        pid = row["person_id"]
        sizes[pid] += 1
        conditions[pid] += len(row["outcomes"])
    ids = sorted(sizes, key=int)
    counts = np.array([sizes[pid] for pid in ids])
    totals = np.array([conditions[pid] for pid in ids])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    rates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    upper_rate = float(np.quantile(rates, .95))
    request_counts = dict(guidance=turn_count, rewrite=turn_count,
                          abstract=fold_count, choice=ceil(upper_rate * turn_count))
    # The corrected abstract endpoint made 19 schema attempts for 16 items.
    # The other retained stages had no schema retry in attempt 2.
    retry_allowance = ceil(fold_count * 3 / 16)
    initial_upper = 9 * turn_count + fold_count
    return dict(final=fold_count, final_limit=2 * len(people),
                prior_conditions_per_turn=float(totals.sum() / counts.sum()),
                prior_conditions_per_turn_upper95=upper_rate,
                text_initial_upper_bound=initial_upper,
                text_retry_allowance=retry_allowance,
                text_estimate=sum(request_counts.values()) + retry_allowance,
                text_prior_mean_sensitivity=2 * turn_count + fold_count + retry_allowance
                + ceil(float(totals.sum() / counts.sum()) * turn_count),
                text_all_items_three_attempt_bound=3 * initial_upper, text_limit=TEXT_LIMIT,
                text_estimated_by_stage=request_counts)


def freeze_design():
    sample = read(OUT / "sample.json")["sampled"]
    people = []
    for person in sample:
        pid = person["person_id"]
        audit = read(OUT / "anchors" / f"{pid}.json")
        observations = projected_trajectory(person["source"])["memory"]["observations"]
        record_ids = {r["id"] for r in observations}
        unique = {key: value["mapped_turn"] for key, value in audit.get("mapping", {}).items()
                  if value["mapped_turn"] is not None}
        if len(record_ids) != len(observations) or not unique.keys() <= record_ids:
            raise ValueError(f"Unexpected Memory identities for person {pid}")
        unmapped = sorted(record_ids - unique.keys())
        anchored = [t["turn"] for t in audit["anchored"]]
        available = [t["turn"] for t in audit["anchored"]
                     if any(r["has_candidate_behavior"] for r in t["records"])]
        held_out = [dict(fold=name, turns=turns, removed_record_ids=sorted(
            set(unmapped) | {key for key, turn in unique.items() if turn in turns}))
                    for name, turns in folds(available).items()]
        tested = {turn for fold in held_out for turn in fold["turns"]}
        people.append(dict(**person, anchored_turns=anchored, attributable_turns=available,
                           omitted_attributable_turns=[turn for turn in available if turn not in tested],
                           source_memory_count=len(observations), ambiguous_record_ids=unmapped,
                           unique_mapping_count=len(unique), folds=held_out,
                           exclusion=None if held_out else audit.get("error", "no_fold_with_two_turns")))
    usable = [p for p in people if p["folds"]]
    fold_count = sum(len(p["folds"]) for p in usable)
    turn_count = sum(len(f["turns"]) for p in usable for f in p["folds"])
    totals = dict(pool_people=len(people), usable_people=len(usable), folds=fold_count,
                  anchored_turns_total=sum(len(p["anchored_turns"]) for p in people),
                  anchored_people=sum(bool(p["anchored_turns"]) for p in people),
                  attributable_turns_total=sum(len(p["attributable_turns"]) for p in people),
                  attributable_turns_usable_people=sum(len(p["attributable_turns"]) for p in usable),
                  eligible_held_out_turns=turn_count,
                  ambiguous_records_pool=sum(len(p["ambiguous_record_ids"]) for p in people),
                  ambiguous_records_usable_people=sum(len(p["ambiguous_record_ids"]) for p in usable),
                  ambiguous_removals_across_finals=sum(
                      len(p["ambiguous_record_ids"]) * len(p["folds"]) for p in usable),
                  total_removals_across_finals=sum(
                      len(f["removed_record_ids"]) for p in usable for f in p["folds"]))
    plan = dict(seed=SEED, totals=totals, budget=budget(usable, turn_count, fold_count),
                precision=precision_estimate(usable), people=people)
    write(OUT / "anchor_summary.json", plan)
    return plan


def ready_plan():
    plan = read(OUT / "anchor_summary.json")
    if plan["budget"]["text_estimate"] > TEXT_LIMIT:
        raise ValueError("Offline text call estimate exceeds the preregistered cap")
    if plan["totals"]["usable_people"] < MINIMUM_PEOPLE:
        raise ValueError("Offline cohort is below the preregistered minimum")
    preregistration = (OUT / "preregistration.md").read_text()
    frozen_paths = [OUT / "anchor_summary.json", *sorted((OUT / "scripts").glob("*.py"))]
    for path in frozen_paths:
        fingerprint = sha256(path.read_bytes()).hexdigest()
        if f"`{fingerprint}`" not in preregistration:
            raise ValueError(f"Preregistration does not identify {path.name}")
    return plan


if __name__ == "__main__":
    from pprint import pprint

    frozen_plan = freeze_design()
    pprint({key: frozen_plan[key] for key in ("totals", "budget", "precision")})
