"""Transfer diagnostics at the policy snapshot, before asynchronous evaluation."""
import torch

from core.provenance import learner_parameter_counts


@torch.no_grad()
def adaptation_metrics(agent, base, progress, seconds):
    actor = agent.actor
    counts = learner_parameter_counts(agent)
    device = agent.device
    state = actor.state_dict()
    metrics = dict(**counts, critic_total=counts["learner_total"] - counts["actor_total"],
        actor_trainable_pct=100 * counts["actor_trainable"] / counts["actor_total"],
        total_trainable_pct=100 * counts["learner_trainable"] / counts["learner_total"],
        adapter_bytes=sum(t.nbytes for k, t in state.items() if k.startswith("adapters.")),
        backbone_bytes=sum(t.nbytes for t in base.values()),
        optimizer_state_bytes=sum(t.nbytes for group in agent.optimizer.state.values()
                                  for t in group.values() if torch.is_tensor(t)),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
        training_seconds=seconds, steps_per_second=progress["environment_steps"]/seconds,
        updates_per_second=progress["updates"]/seconds, optimizer_steps_per_second=progress["optimizer_steps"]/seconds)
    total = 0.
    for name, original in base.items():
        if name == "log_std":
            continue
        change = state[name].cpu() - original
        if agent.lora_config:
            if change.count_nonzero():
                raise RuntimeError(f"Frozen actor tensor changed: {name}")
            layer = name.removesuffix(".weight").removeprefix("net.")
            if layer in actor._adapter_keys:
                residual = actor.adapters[0][actor._adapter_keys[layer]]
                change = (residual.B.cpu() @ residual.A.cpu()) * residual.scale
        norm = change.norm().item()
        total += norm**2
        if name.endswith(".weight"):
            metrics[f"{name}/change_norm"] = norm
            metrics[f"{name}/relative_change"] = norm / max(original.norm().item(), 1e-12)
    if not progress["updates"] and total:
        raise RuntimeError("Initial deterministic actor differs from source checkpoint")
    metrics["deterministic_change_norm"] = total**.5
    return metrics


def transfer_metrics(previous, score, best, steps, cadence):
    result = dict(cadence_steps=cadence)
    for key, value, winner in zip(("clean_completion_rate", "earned_normalized_progress"), score, best):
        initial = previous.get("initial_"+key, value)
        result["initial_"+key] = initial
        result["current_"+key] = value
        result["best_"+key] = winner
        result["improvement_"+key] = value - initial
    for threshold in (50, 75, 90, 95):
        key = f"steps_to_{threshold}"
        if key in previous or score[0] >= threshold / 100:
            result[key] = previous.get(key, steps)
    return result
