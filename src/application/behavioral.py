"""Publish and verify one shared, selected circle PPO backbone."""

import json
from pathlib import Path

from agents.common.checkpoints import read_checkpoint
from utils.artifacts import atomic_json, file_sha256


def describe_p0(payload):
    meta = payload["metadata"]
    config = meta["configuration"]
    env = config["environment"]
    preview = meta["contracts"]["observations"]["car_0"]["contract"].get("track_preview")
    if preview != env.get("track_preview") or preview != {
        "points": 20, "spacing": 0.5, "geometry_spacing": 0.3,
    }:
        raise ValueError("Expected a behavioral P0 with the 10 m preview contract")
    if (
        meta["algorithm"] != "ppo"
        or meta["adaptation"]["method"] != "scratch"
        or config["maps"]["train"] != ["circle_map"]
        or not env["lap_counting"].get("relative")
        or env["max_speed"] != 9.28
        or meta["contracts"]["observations"]["car_0"]["dim"] != 158
        or meta["selection"]["selection_strategy"] != "clean_progress_time"
    ):
        raise ValueError("Expected a selected behavioral P0 checkpoint")
    details = {
        "run_id": meta["provenance"]["run_id"],
        "environment_steps": meta["progress"]["environment_steps"],
        "network": meta["network"],
        "contracts": meta["contracts"],
        "environment": env,
        "experiment": config["experiment"],
        "algorithm": config["algorithm"],
        "reward": config["reward"],
        "evaluation": config["evaluation"],
        "git": meta["provenance"]["git"],
    }
    return json.loads(json.dumps(details, default=lambda tensor: tensor.tolist()))


def pin_p0(run, destination):
    from training.selection import verify_selected_checkpoint

    source = (run / "best.pt").resolve()
    payload = read_checkpoint(source)
    meta = payload["metadata"]
    verify_selected_checkpoint(
        run,
        {**meta["configuration"], "_launch": {"run_id": meta["provenance"]["run_id"]}},
    )
    summary = json.loads((run / "run_summary.json").read_text())
    if summary["environment_steps"] != meta["configuration"]["experiment"]["total_steps"]:
        raise ValueError("Finish the configured P0 budget before pinning")
    record = dict(payload["_identity"], **describe_p0(payload))
    destination.parent.mkdir(parents=True, exist_ok=True)
    # A hard link survives atomic replacement of best.pt without a second model copy.
    if destination.with_suffix(".json").exists():
        raise FileExistsError("P0 already pinned")
    destination.hardlink_to(source)
    try:
        if file_sha256(destination) != record["sha256"]:
            raise ValueError("Source changed during pinning")
        atomic_json(destination.with_suffix(".json"), record, freeze=True)
    except BaseException:
        destination.unlink()
        raise
    return record["sha256"]


def verify_p0(path, scenario, *, training=True):
    path = Path(path)
    record = json.loads(path.with_suffix(".json").read_text())
    payload = read_checkpoint(path, expected_sha256=record["sha256"])
    details = describe_p0(payload)
    if any(record[k] != v for k, v in details.items()):
        raise ValueError("P0 manifest differs from the selected model")
    source = payload["metadata"]["configuration"]
    if training and source["experiment"]["seed"] != scenario["experiment"]["seed"]:
        raise ValueError("P0 and specialist seeds must match")
    for field in ("network", "observation", "action"):
        if source[field] != scenario[field]:
            raise ValueError(f"Incompatible P0 {field}")
    for field in (
        "vehicle_params",
        "max_speed",
        "timestep",
        "action_repeat",
        "track_preview",
        "lidar_beams",
        "lidar_range",
        "lidar_dist",
        "friction",
    ):
        if source["environment"][field] != scenario["environment"][field]:
            raise ValueError(f"Incompatible P0 {field}")
    return record["sha256"]


def extend_p1(scenario, output_dir):
    """Fork a completed constant-rate baseline into a new, longer experiment."""
    from application.checkpoints import validate_resume_experiment

    exp = scenario["experiment"]
    path = Path(exp["extend_from"]).resolve()
    if not exp["extend_sha256"] or path.parent == Path(output_dir).resolve():
        raise ValueError("Experiment extension requires the original SHA-256 and a separate output directory")
    payload = read_checkpoint(path, expected_sha256=exp["extend_sha256"])
    validate_resume_experiment(payload["metadata"], scenario)
    state = payload["training"]
    if (
        not state
        or not exp["restore_workers"]
        or not (exp.get("group_map_metrics") or exp.get("require_p0_pin"))
        or scenario["training_defaults"]["lr_schedule"] != "constant"
        or state["progress"]["environment_steps"] != state["budget"]["total_steps"]
        or exp["total_steps"] <= state["budget"]["total_steps"]
    ):
        raise ValueError("Extend only a completed constant-rate behavioral run with a larger budget")
    # Keep the original selection history intact. The new run selects among
    # additional updates and owns its own dashboard, best model and journal.
    selection = state["hooks"]["EvaluationCheckpointHook"]
    if selection.get("pending_evaluations"):
        raise ValueError("Wait for evaluation to drain before extending")
    selection.update(best_score=None, evaluation_count=0, evaluation_seconds=0.0)
    state["budget"]["total_steps"] = exp["total_steps"]
    state["schedule_progress"] = state["progress"]["environment_steps"] / exp["total_steps"]
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(pin_p0(args.run, args.destination))
