"""Resolve physical configuration before constructing physics or task composers."""
from copy import deepcopy
from pathlib import Path

from core.agent_roles import resolve_agent_roles
from core.feature_requirements import derive_environment_feature_requirements
from core.map_selection import apply_map_split


def resolve_environment_config(scenario, *, mode="train", scenario_dir=None, roles=None):
    """Return a detached config shared by environment and composer construction."""
    experiment_config = scenario['experiment']
    env_config = deepcopy(scenario['environment'])
    env_config = apply_map_split(env_config, experiment_config, mode)
    env_config["physics_phase"] = "eval" if mode in {"eval", "evaluation", "test"} else "train"
    evaluation = scenario.get("evaluation", {}) or {}
    if env_config["physics_phase"] == "eval":
        for key in ("no_progress", "terminate_on_collision"):
            if key in evaluation:
                env_config[key] = evaluation[key]
        for key in ("target_laps", "max_steps"):
            if evaluation.get(key) is not None:
                env_config[key] = int(evaluation[key])
        for key, section, field in (("terminate_on_track_limit", "track_limits", "terminate"),
                                    ("lap_completion", "episode_termination", "lap_completion"),
                                    ("episode_termination_mode", "episode_termination", "mode")):
            if key in evaluation:
                env_config.setdefault(section, {})[field] = evaluation[key]
    agent_configs = scenario['agents']
    roles = roles or resolve_agent_roles(agent_configs)
    if (set(roles.policy_agents) & set(roles.fixed_agents)
            or set(roles.policy_agents) | set(roles.fixed_agents) != set(agent_configs)):
        raise ValueError("Every physical agent needs exactly one action owner")
    env_config.setdefault("trainable_agents", list(roles.policy_agents))
    env_config.setdefault("fixed_policy_agents", list(roles.fixed_agents))
    if scenario_dir is not None:
        requirements = derive_environment_feature_requirements(
            agent_configs,
            scenario_dir=Path(scenario_dir),
            centerline_render=bool(env_config.get("centerline_render", False)),
        )
        env_config["feature_requirements"] = requirements.as_dict()
        hierarchy = scenario.get("hierarchical", {})
        selector_preview = (hierarchy.get("enabled", False)
                            and hierarchy.get("selector", {}).get("type") == "preview_geometry")
        if selector_preview:
            env_config["feature_requirements"]["track_preview_geometry"] = True
        geometry_required = bool(
            requirements.requires_centerline_facts
            or requirements.requires_track_preview
            or requirements.requires_frenet_neighbors
            or requirements.centerline_render
            or selector_preview
        )
        if geometry_required:
            env_config["centerline_autoload"] = True
        if (
            requirements.requires_centerline_facts
            or requirements.requires_track_preview
            or requirements.requires_frenet_neighbors
        ):
            env_config["centerline_features"] = True

    return env_config
