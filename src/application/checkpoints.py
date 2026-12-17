"""Checkpoint path resolution at the application boundary."""
from pathlib import Path


def resolve_scenario_relative_path(value: str, scenario_dir: Path) -> Path:
    """Resolve checkpoint/config paths relative to the declaring scenario."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (scenario_dir / path).resolve()


def resolve_checkpoint_path(value: str, *, operation="evaluation", base_dir=None) -> Path:
    """Evaluation prefers best.pt and falls back to final.pt.

    Directory-based transfer requires best.pt. Recovery selects latest.pt.
    Relative paths use base_dir when supplied and the current directory otherwise.
    """
    if operation not in {"evaluation", "transfer", "resume"}:
        raise ValueError(f"Unsupported checkpoint operation: {operation!r}")
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    path = path.resolve()
    if path.is_dir():
        directory = path
        path = directory / ("latest.pt" if operation == "resume" else "best.pt")
        if operation == "evaluation" and not path.is_file():
            final = directory / "final.pt"
            if final.is_file():
                path = final
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def normalize_resume_budget(budget, saved_config):
    """Correct the unused episode field in older async step-based runs."""
    from training.evaluation_config import resolve_evaluation_protocol

    experiment = saved_config["experiment"]
    if (not isinstance(budget, dict) or not budget.get("n_episodes")
            or budget.get("total_steps") is None or budget["total_steps"] != experiment.get("total_steps")
            or not experiment.get("async_evaluation") or not (saved_config.get("evaluation") or {}).get("enabled")
            or saved_config.get("phase2") or saved_config.get("pipeline")):
        return budget
    if budget["n_episodes"] == resolve_evaluation_protocol(saved_config, "selection")["episodes"]:
        return {**budget, "n_episodes": 0}
    return budget


def validate_resume_experiment(metadata, scenario):
    """Recovery must retain task, reward, opponent and evaluation protocols."""
    from core.provenance import behavior_contracts, collect_map_protocols
    from hierarchical import high_level_reward_contract
    from utils.torch_io import validate_checkpoint_compatibility
    from copy import deepcopy
    stored = deepcopy(metadata["configuration"])
    if stored.get("phase2") != scenario.get("phase2"):
        raise ValueError("Recovery requires the same Phase 2 experiment, family and P0 hash")
    if not stored:
        raise ValueError("Application resume requires a fully resolved experiment configuration")
    # Legacy snapshots predate behavior versioning. Check every recorded
    # contract before restoring any model, optimizer or logging state.
    if "behavior_contracts" in metadata["provenance"]:
        recorded = metadata["provenance"]["behavior_contracts"]
        if not isinstance(recorded, dict):
            raise ValueError("Invalid checkpoint behavior_contracts")
        for key, expected_version in behavior_contracts(scenario).items():
            if recorded.get(key) != expected_version:
                raise ValueError(
                    f"Incompatible behavior_contracts.{key} (checkpoint={recorded.get(key)!r}, "
                    f"current={expected_version!r}). Use transfer for a new experiment."
                )
    saved_reward = metadata["provenance"].get("high_level_reward")
    if saved_reward != high_level_reward_contract(scenario.get("hierarchical", {})):
        raise ValueError("Recovery requires the same high_level_reward regularization costs and convention")
    # The original schema implied empty kwargs. Add only these unambiguous
    # defaults; learner recovery separately validates the optimization contract.
    if "algorithm" in stored:
        stored["algorithm"].setdefault("optimizer_kwargs", {})
        stored["algorithm"]["params"].setdefault("lr_scheduler_kwargs", {})
        if stored["algorithm"]["name"] == "mappo":
            stored["algorithm"]["params"].setdefault("lr_schedule", "constant")
            stored["algorithm"]["params"].setdefault("learning_rate_end", None)
    if bool(stored.get("continual")) != bool(scenario.get("continual")):
        raise ValueError("Recovery must retain continual-learning mode; use transfer for a new experiment")
    fields = ("algorithm", "network", "environment", "agents", "controllers", "maps", "evaluation", "mappo", "continual")
    expected = {key: deepcopy(scenario[key]) for key in fields if key in scenario}
    saved_evaluation = stored.get("evaluation", {})
    current_evaluation = expected.get("evaluation", {})
    if (isinstance(saved_evaluation, dict) and isinstance(current_evaluation, dict)
            and saved_evaluation.get("final_test") is not None
            and current_evaluation.get("final_test") is not None
            and saved_evaluation["final_test"] != current_evaluation["final_test"]):
        from training.evaluation_config import resolve_evaluation_protocol

        # Legacy composition checkpoints used per-map evaluation implicitly.
        saved_evaluation["final_test"] = resolve_evaluation_protocol(stored, "final")
        current_evaluation["final_test"] = resolve_evaluation_protocol(scenario, "final")
    if scenario.get("continual"):
        # This execution limit may change after a task-boundary pilot; the
        # ordered task protocol and every learning parameter remain immutable.
        stored["continual"].pop("stop_after_task", None)
        expected["continual"].pop("stop_after_task", None)
    validate_checkpoint_compatibility(stored, expected)
    validate_checkpoint_compatibility(stored["experiment"], {"seed": scenario["experiment"].get("seed")})
    if scenario.get("continual"):
        validate_checkpoint_compatibility(stored["experiment"], {
            key: scenario["experiment"].get(key) for key in
            ("total_steps", "parallel_envs", "envs_per_worker", "collection_backend")})
    if scenario.get("protocol") == "ppo-unified-v1":
        validate_checkpoint_compatibility(stored["experiment"], {
            k: scenario["experiment"][k] for k in ("parallel_envs", "envs_per_worker", "collection_backend")})
    current_maps = collect_map_protocols(scenario["environment"])
    stored_provenance = metadata["provenance"]
    # Older provenance only recorded YAML. Retain those checks without making
    # additive geometry metadata invalidate otherwise compatible recovery.
    if stored_provenance.get("version") in (None, "1.0"):
        for name, details in stored_provenance.get("map_protocols", {}).items():
            if "assets" not in details and name in current_maps:
                current_maps[name].pop("assets", None)
    validate_checkpoint_compatibility(stored_provenance, {"map_protocols": current_maps})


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
