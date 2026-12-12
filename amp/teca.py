"""TECA group credit and clipped token-level policy objective."""

from .common import TRAITS, LEVELS, standardize, digest
from .state import memory_changes, record_source
from .perception import decode_observation


def final_trait_loss(labels, final):
    # Label-supervised ordinal loss of the agent's own final categories.
    return (
        sum(
            (1.0 if final[t]["level"] is None else abs(labels[t] - LEVELS.index(final[t]["level"])) / 4)
            for t in TRAITS
        )
        / 5
    )


def reward(trajectory, labels, cfg):
    judge = trajectory.get("judge")
    ground = judge["final"]["faithfulness"] if judge else 0.0
    # Account for all generated text as well as active/coarse sensing; normalized units documented.
    cost = (
        (trajectory["cost"]["active_seconds"] + trajectory["cost"]["coarse_audio_seconds"])
        / (cfg.get("max_seconds") or cfg.get("cost_scale_seconds", 300.0))
        + trajectory["cost"]["coarse_frames"] / 100
        + trajectory["cost"]["generated_tokens"] / 10000
        + trajectory["cost"].get("input_tokens", 0) / 50000
    )
    return (
        -final_trait_loss(labels, trajectory["final"])
        + cfg["beta_ground"] * ground
        - cfg["lambda_cost"] * cost
    )


def step_changes(trajectory, step_index):
    before = (
        trajectory["initial"]["memory"]
        if step_index == 0
        else trajectory["steps"][step_index - 1]["memory"]
    )
    return memory_changes(before, trajectory["steps"][step_index]["memory"])


def record_support(trajectory, record):
    try:
        source = record_source(record, trajectory["observations"])
    except (ValueError, KeyError, TypeError):
        return False, "invalid_observation_source"
    decoded = decode_observation(record["content"])
    if decoded["errors"]:
        return False, "invalid_observation_protocol"
    if not decoded["observations"]:
        return None, "no_recorded_findings"
    check = trajectory.get("judge", {}).get("records", {}).get(record["id"], {})
    if check.get("record_fingerprint") != digest(record) or check.get("source_fingerprint") != digest(
        source
    ):
        return None, "missing_or_stale_independent_check"
    if not isinstance(check.get("supported"), bool):
        return None, "unverified_support_type"
    return check["supported"], "independent_source_check"


def memory_quality_credit(trajectory, step_index):
    terms = []
    details = []
    step = trajectory["steps"][step_index]
    for change in step_changes(trajectory, step_index):
        record = change["after"]
        value = 0.0
        if (
            record is None
            or change["before"] is not None
            or record.get("observation_id") != step["observation_id"]
        ):
            value = -1.0
            reason = "not_a_new_current_observation_record"
        else:
            support, reason = record_support(trajectory, record)
            if support is not None:
                value = 1.0 if support else -1.0
        terms.append(value)
        details.append(
            dict(
                operation="STORE",
                record_id=(record or change["before"])["id"],
                value=value,
                reason=reason,
            )
        )
    return (sum(terms) / len(terms) if terms else 0.0), details


def memory_outcomes(trajectory, labels, cfg):
    """Observed downstream associations only; U remains unestimated, never causal."""
    result = []
    for index, step in enumerate(trajectory["steps"]):
        value, details = memory_quality_credit(trajectory, index)
        next_action = (
            trajectory["steps"][index + 1]["action"] if index + 1 < len(trajectory["steps"]) else None
        )
        result.append(
            dict(
                step=index,
                F_memory=value,
                F_details=details,
                U_memory=None,
                U_status="not_estimated_no_counterfactual",
                memory_changes=step_changes(trajectory, index),
                next_action=next_action,
                subsequent_observation_cost=sum(s["cost"] for s in trajectory["steps"][index + 1 :]),
                trajectory_reward=reward(trajectory, labels, cfg),
                final_citations={
                    t: list(
                        dict.fromkeys(
                            ref
                            for item in trajectory.get("contextual", [])
                            if item["trait"] == t
                            for ref in item["citations"]
                        )
                    )
                    for t in TRAITS
                },
            )
        )
    return result


def advantages(trajectories, labels, cfg):
    if len(trajectories) < 2:
        raise ValueError("GRPO needs at least two trajectories from the SAME initial sample")
    if len({t["sample_id"] for t in trajectories}) != 1:
        raise ValueError("GRPO group contains different initial samples")
    terminal = standardize([reward(t, labels, cfg) for t in trajectories])
    result = []
    for trajectory, base in zip(trajectories, terminal):
        per_decision = []
        for decision in trajectory["decisions"]:
            value = base
            if (
                decision["kind"] == "memory"
                and not decision.get("proposal_repair")
                and decision.get("candidate_output_valid") is not False
            ):
                quality, _ = memory_quality_credit(trajectory, decision["step"])
                value += cfg["memory_quality_beta"] * quality
            per_decision.append(value)
        result.append(per_decision)
    return result


def clipped_grpo(logp, old_logp, ref_logp, advantage, epsilon=0.2, beta=0.04):
    import torch

    ratio = torch.exp(logp - old_logp)
    adv = torch.as_tensor(advantage, device=logp.device)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * adv)
    # Positive k3 estimator of reverse KL, with a fixed reference policy.
    delta = ref_logp - logp
    kl = torch.exp(delta) - delta - 1
    return (-surrogate + beta * kl).mean()
