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
    recorded = metadata["provenance"].get("behavior_contracts")
    if not isinstance(recorded, dict):
        raise ValueError("Recovery requires checkpoint behavior_contracts. Use transfer for older weights.")
    validate_checkpoint_compatibility(recorded, behavior_contracts(scenario))
    saved_reward = metadata["provenance"].get("high_level_reward")
    if saved_reward != high_level_reward_contract(scenario.get("hierarchical", {})):
        raise ValueError("Recovery requires the same high_level_reward regularization costs and convention")
    if bool(stored.get("continual")) != bool(scenario.get("continual")):
        raise ValueError("Recovery must retain continual-learning mode; use transfer for a new experiment")
    fields = ("algorithm", "network", "environment", "agents", "controllers", "maps", "evaluation", "mappo", "continual")
    expected = {key: deepcopy(scenario[key]) for key in fields if key in scenario}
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
    validate_checkpoint_compatibility(metadata["provenance"], {"map_protocols": current_maps})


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
