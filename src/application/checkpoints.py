"""Resolve checkpoint paths and validate stateful recovery settings."""
from pathlib import Path


def resolve_scenario_relative_path(value: str, scenario_dir: Path) -> Path:
    """Resolve checkpoint/config paths relative to the declaring scenario."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (scenario_dir / path).resolve()


def resolve_checkpoint_path(value: str, *, operation="evaluation", base_dir=None) -> Path:
    """Use latest.pt for recovery and prefer best.pt over final.pt for model reuse."""
    if operation not in {"evaluation", "transfer", "resume"}:
        raise ValueError(f"Unsupported checkpoint operation: {operation!r}")
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    path = path.resolve()
    if path.is_dir():
        choices = ("latest.pt",) if operation == "resume" else ("best.pt", "final.pt")
        path = next((path / name for name in choices if (path / name).is_file()), path / choices[0])
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def validate_resume_experiment(metadata, scenario):
    """Check stateful recovery settings. Model and optimizer checks live with the learner."""
    from hierarchical import high_level_reward_contract
    from utils.torch_io import validate_checkpoint_compatibility

    stored = metadata.get("configuration") or {}
    saved_reward = (metadata.get("provenance") or {}).get("high_level_reward")
    if saved_reward != high_level_reward_contract(scenario.get("hierarchical", {})):
        raise ValueError("Recovery requires the same high_level_reward regularization costs and convention")
    if not stored:
        return
    previous, current = stored.get("experiment", {}), scenario["experiment"]
    workers = current.get("restore_workers", False)
    if previous.get("restore_workers", False) != workers:
        raise ValueError("Recovery requires the same worker restoration setting")
    if workers or scenario.get("continual"):
        validate_checkpoint_compatibility(previous, {
            key: current.get(key) for key in ("seed", "parallel_envs", "envs_per_worker", "collection_backend")})
    if workers:
        # Serialized vehicle and episode state must refer to the same environment.
        validate_checkpoint_compatibility(stored, {"environment": scenario["environment"]})
    if stored.get("continual") or scenario.get("continual"):
        def curriculum(config):
            return {k: v for k, v in (config.get("continual") or {}).items()
                    if k not in ("stop_after_task", "fingerprint")}
        validate_checkpoint_compatibility({"continual": curriculum(stored)}, {"continual": curriculum(scenario)})


def extend_training(scenario, output_dir):
    """Fork a completed constant-rate baseline into a new, longer experiment."""
    from agents.common.checkpoints import WORKER_RESUME_BOUNDARY, read_checkpoint

    exp = scenario["experiment"]
    path = resolve_checkpoint_path(exp["extend_from"], operation="resume")
    if path.parent == Path(output_dir).resolve():
        raise ValueError("Experiment extension requires a separate output directory")
    payload = read_checkpoint(path)
    validate_resume_experiment(payload["metadata"], scenario)
    state = payload["training"]
    if (
        not state
        or state.get("boundary") != WORKER_RESUME_BOUNDARY
        or not exp.get("restore_workers")
        or scenario["training_defaults"]["lr_schedule"] != "constant"
        or state["progress"]["environment_steps"] != state["budget"]["total_steps"]
        or exp["total_steps"] <= state["budget"]["total_steps"]
    ):
        raise ValueError("Extension requires a completed constant-rate run, saved worker streams and a larger budget")
    # Keep the original selection history intact. The new run selects among
    # additional updates and owns its own dashboard, best model and journal.
    selection = state["hooks"].get("EvaluationCheckpointHook")
    if selection:
        if selection.get("pending_evaluations"):
            raise ValueError("Wait for evaluation to drain before extending")
        selection.update(best_score=None, evaluation_count=0, evaluation_seconds=0.0)
    state["budget"]["total_steps"] = exp["total_steps"]
    state["schedule_progress"] = state["progress"]["environment_steps"] / exp["total_steps"]
    return payload


if __name__ == "__main__":
    import argparse
    from agents.common.inference import export_inference

    parser = argparse.ArgumentParser(description="Create an evaluation-only export at a new path.")
    parser.add_argument("checkpoint", help="Training checkpoint or run directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", choices=("actor", "adapter", "reference"), default="actor")
    parser.add_argument("--backbone", type=Path, help="Relocated frozen PPO checkpoint for an adapter")
    args = parser.parse_args()
    export_inference(resolve_checkpoint_path(args.checkpoint), args.output, kind=args.kind, backbone=args.backbone)
