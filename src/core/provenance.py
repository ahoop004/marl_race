"""Local run provenance shared by checkpoints, metrics, and datasets."""
from __future__ import annotations

import json
import subprocess
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

from utils.cpu_affinity import slurm_allocation


PROVENANCE_VERSION = "1.1"


def learner_parameter_counts(policy):
    """Extend native accounting for reporting across independent actor banks."""
    from agents.common.lora import parameter_accounting
    counts = parameter_accounting(policy)
    actors = getattr(policy.actor, "actors", None)
    if actors is not None:
        neighbors = [getattr(actor.encoder, "neighbors", None) for actor in actors.values()]
        counts["neighbor_encoder_trainable"] = sum(
            p.numel() for branch in neighbors if branch is not None
            for p in branch.parameters() if p.requires_grad)
        counts["exploration_trainable"] = sum(
            p.numel() for actor in actors.values() for name, p in actor.named_parameters()
            if p.requires_grad and name == "log_std")
    counts["learner_trainable"] = counts["actor_trainable"] + counts["critic_trainable"]
    critic = policy.critic
    counts["learner_total"] = counts["actor_total"] + (sum(p.numel() for p in critic.parameters()) if critic is not None else 0)
    counts["learner_frozen"] = counts["learner_total"] - counts["learner_trainable"]
    bank = getattr(policy, "frozen_bank_accounting", None)
    if bank:
        counts["frozen_skill_bank_total"] = bank["parameters"]
        counts["frozen_skill_bank_tensor_bytes"] = bank["tensor_bytes"]
        counts["total_with_frozen_skill_bank"] = counts["actor_total"] + counts["critic_trainable"] + bank["parameters"]
    return counts


def physics_contract(environment: Mapping[str, Any]) -> dict | None:
    """Record the selected dynamics, physical commands and decision timing."""
    params = environment.get("vehicle_params", environment.get("params", {})) or {}
    if not params:
        return None
    from physics.dynamic_models import validate_vehicle_params
    if params.get("model", "legacy_st") == "legacy_st":
        return {
            "version": 1,
            "vehicle_params": validate_vehicle_params({"model": "legacy_st", "model_version": 1, **params}),
            "state_layout": ["x", "y", "delta", "speed", "psi", "r", "slip_angle"],
            "action_units": ["rad", "m/s"],
            "timestep": float(environment.get("timestep", .01)),
            "action_repeat": int(environment.get("action_repeat", 1)),
        }
    from env.friction import validate_friction_protocol
    friction = validate_friction_protocol(environment.get("friction"), nonlinear=True)
    return {
        "version": 1,
        "vehicle_params": validate_vehicle_params(params),
        "state_layout": ["x", "y", "psi", "vx", "vy", "r", "delta", "omega"],
        "action_units": ["rad", "rad/s"],
        "timestep": float(environment.get("timestep", .01)),
        "action_repeat": int(environment.get("action_repeat", 1)),
        **({"friction_protocol": friction} if friction is not None else {}),
    }


def source_revision(repo_root: Path) -> dict:
    """Best-effort label for a checkout or packaged image. Never scan the worktree."""
    try:
        if (repo_root / ".git").exists():
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True,
                stderr=subprocess.DEVNULL, timeout=2).strip()
        else:
            commit = (repo_root / ".marl-revision").read_text().strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        commit = None
    return {"commit": commit or None}


def behavior_contracts(scenario: Mapping[str, Any]) -> dict:
    """Simulation and learning semantics for reports."""
    likelihood, entropy = "stored_pre_tanh_v1", "squashed_gaussian_quadrature32_v1"
    hierarchy = scenario.get("hierarchical", {})
    if hierarchy.get("enabled", False):
        from hierarchical.composition import hierarchical_action_spec
        distribution = hierarchical_action_spec(hierarchy)
        likelihood, entropy = distribution.likelihood, distribution.entropy
    from physics.collision_models import GEOMETRY_COLLISION_VERSION, SWEPT_COLLISION_VERSION
    from physics.laser_models import MAP_LIDAR_VERSION
    environment = scenario.get("environment", {})
    section = environment.get("section")
    contracts = {}
    if (environment.get("lap_counting") or {}).get("relative"):
        from env.rolling import RELATIVE_LAP_VERSION
        contracts["relative_lap_version"] = RELATIVE_LAP_VERSION
    if section:
        from env.sections import inventory
        contracts["section"] = dict(section, manifest_sha256=inventory(section["manifest"]).digest)
    return {
        **contracts,
        "vehicle_geometry_collision": GEOMETRY_COLLISION_VERSION,
        "swept_collision": SWEPT_COLLISION_VERSION,
        "map_lidar": MAP_LIDAR_VERSION,
        "fixed_opponent_episode_reset": "1.0",
        "hybrid_traffic_braking": "2.0",
        "seeded_map_schedule": "1.0",
        "evaluation_action_repeat_boundary": "1.0",
        "net_finish_line_crossings": "2.0",
        "resolved_simulation_state": "2.0",
        "completion_progress_finish_time_selection": "1.0",
        "policy_likelihood": likelihood,
        "policy_entropy": entropy,
        "ppo_fragment_pooling": "1.0",
    }


def build_run_provenance(
    scenario: Mapping[str, Any],
    *,
    scenario_path: str | Path,
    run_id: str,
    algorithm: str,
    trainable_agents: Iterable[str],
    observation_contracts=None,
    devices=None,
) -> Dict[str, Any]:
    """Build one JSON-safe provenance block after CLI overrides are applied."""
    source = Path(scenario_path).expanduser().resolve()
    environment = scenario.get("environment", {}) or {}
    experiment = scenario.get("experiment", {}) or {}
    from hierarchical import high_level_reward_contract

    high_level_reward = high_level_reward_contract(scenario.get("hierarchical", {}))
    repo_root = Path(__file__).resolve().parents[2]
    import torch
    trainable_agents = list(trainable_agents)
    if devices is None:
        defaults = scenario.get("training_defaults", {})
        devices = [defaults.get("device", "cpu"), defaults.get("collection_device")]
        devices.extend(cfg.get("params", {}).get("device")
                       for cfg in scenario.get("agents", {}).values())
    inspect_cuda = any(str(device).startswith("cuda") or device == "gpu" for device in devices)
    cuda_available = torch.cuda.is_available() if inspect_cuda else None
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in ("torch", "torchrl", "tensordict", "numba"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return {
        "version": PROVENANCE_VERSION,
        **({"high_level_reward": high_level_reward} if high_level_reward else {}),
        "physics_contract": physics_contract(environment),
        "observation_contracts": observation_contracts or {
            aid: scenario.get("agents", {}).get(aid, {}).get("observation", {}) for aid in trainable_agents},
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "container_digest": os.getenv("MARL_CONTAINER_DIGEST"), "execution_runtime": os.getenv("MARL_RUNTIME"),
            "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "resources": {"slurm": slurm_allocation()}, "packages": packages,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "cuda": {"inspected": inspect_cuda, "available": cuda_available, "runtime": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version() if inspect_cuda else None, "devices": [
                    {"index": index, "name": torch.cuda.get_device_name(index),
                     "capability": list(torch.cuda.get_device_capability(index)),
                     "total_memory": torch.cuda.get_device_properties(index).total_memory}
                    for index in range(torch.cuda.device_count() if cuda_available else 0)]},
        },
        "behavior_contracts": behavior_contracts(scenario),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "algorithm": algorithm,
        "scenario_name": experiment.get("name"),
        "scenario_path": str(source),
        "seed": experiment.get("seed"),
        "trainable_agents": trainable_agents,
        "target_laps": environment.get("target_laps", 1),
        "max_steps": environment.get("max_steps"),
        "training_total_steps": experiment.get("total_steps"),
        "track_limits": environment.get("track_limits"),
        "episode_termination": environment.get("episode_termination"),
        "map_split": {
            "train": list(environment.get("map_bundles_train") or []),
            "eval": list(environment.get("map_bundles_eval") or []),
        },
        "git": source_revision(repo_root),
    }


class PhysicsEpisodeLog:
    """One shared grip record per episode, without changing transition arrays."""

    def __init__(self, output_dir) -> None:
        self.path = Path(output_dir) / 'physics_episodes.jsonl'
        self._seen = {}

    def write(self, episode_id, map_id, physics) -> None:
        if physics is None:
            return
        payload = {'episode_id': episode_id, 'map_id': map_id, 'physics': physics}
        serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
        previous = self._seen.get(episode_id)
        if previous is not None:
            if previous != serialized:
                raise ValueError('Physics changed within an episode or episode identity was reused')
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(serialized + '\n')
        self._seen[episode_id] = serialized
