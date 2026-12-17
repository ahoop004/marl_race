"""Validate native artifacts against the frozen Ray trial."""
import json

from .ray_tune_sources import configuration_digest
from .ray_tune_sweeps import sampled_value


def checkpoint_payload(path, identity):
    # Reuse native schema validation; full model/task/optimizer validation occurs
    # in run.py before any training. Never fall back after a loading failure.
    from agents.common.checkpoints import read_checkpoint, RESUME_BOUNDARY
    payload = read_checkpoint(path)
    metadata, state = payload["metadata"], payload["training"]
    if not state or state.get("boundary") != RESUME_BOUNDARY:
        raise ValueError(f"Not a resumable native checkpoint: {path}")
    expected = (identity["algorithm"], identity["run_id"], identity["wandb_id"])
    actual = (metadata["algorithm"], metadata["provenance"].get("run_id"),
              metadata["provenance"].get("wandb_run_id"))
    enabled = identity["settings"]["wandb"]["mode"] != "disabled"
    if actual[:2] != expected[:2] or (enabled and actual[2] != expected[2]):
        raise ValueError(f"Checkpoint belongs to a different trial: {path}")
    if state["budget"]["total_steps"] != identity["settings"]["total_steps"]:
        raise ValueError("Checkpoint training budget differs from the original trial")
    entry = identity["settings"].get("sweep_trial")
    if entry:
        configuration = metadata["configuration"]
        if configuration["experiment"]["seed"] != entry["seed"]:
            raise ValueError("Checkpoint training seed differs from the sweep trial")
        for path, value in entry["parameters"].items():
            if sampled_value(configuration, path, entry) != value:
                raise ValueError(f"Checkpoint hyperparameter differs: {path}")
        if entry.get("config_digest") and configuration_digest(configuration) != entry["config_digest"]:
            raise ValueError("Checkpoint frozen architecture/adaptation configuration differs")
        source = metadata["adaptation"]["source_checkpoint"]
        expected_source = entry.get("source") or entry.get("benchmark_source")
        if expected_source and (not source or source.get("sha256") != expected_source["sha256"]):
            raise ValueError("Checkpoint PPO source identity differs from frozen trial")
    return payload


def verify_native_completion(out, identity):
    from agents.common.checkpoints import read_checkpoint

    summary = json.loads((out / "run_summary.json").read_text())
    latest = checkpoint_payload(out / "latest.pt", identity)
    final = read_checkpoint(out / "final.pt")["metadata"]
    entry = identity["settings"]["sweep_trial"]
    budget = identity["settings"]["total_steps"]
    if identity["settings"].get("sweep", {}).get("continual", False):
        state = latest["training"]["hooks"]["ContinualHook"]
        if state["task_index"] != len(state["task_protocol"]):
            raise ValueError(f"Continual protocol is incomplete: {out}")
    if (summary["environment_steps"] < budget or latest["training"]["progress"]["environment_steps"] < budget
            or final["progress"]["environment_steps"] < budget):
        raise ValueError(f"Actual native budget not reached: {out}")
    if (final["provenance"].get("run_id") != identity["run_id"]
            or configuration_digest(final["configuration"]) != entry["config_digest"]
            or final["adaptation"] != latest["metadata"]["adaptation"]):
        raise ValueError(f"Final checkpoint identity/configuration/source differs: {out}")
    return summary, final
