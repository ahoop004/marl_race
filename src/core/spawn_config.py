"""Translate environment.spawn into RaceEnv constructor arguments."""
from collections.abc import Mapping

import numpy as np

from env.spawn import load_spawn_points_from_map


_SPAWN_FIELDS = {key: f"spawn_{key}" for key in ("policy", "centerline", "offsets", "target", "ego")}
_RANDOM_FIELDS = {"enabled", "allow_reuse"}
_FLAT_KEYS = {*_SPAWN_FIELDS.values(), "random_spawn", "random_spawn_allow_reuse", "spawn_points", "start_poses"}


def normalize_spawn_config(env_config: Mapping) -> dict:
    flat = _FLAT_KEYS.intersection(env_config)
    if flat:
        raise ValueError(f"Move flat spawn settings {sorted(flat)} into environment.spawn")
    spawn = env_config.get("spawn", {})
    if not isinstance(spawn, Mapping):
        raise ValueError("environment.spawn must be a mapping")
    unknown = set(spawn) - _SPAWN_FIELDS.keys() - _RANDOM_FIELDS - {"points", "start_poses"}
    if unknown:
        raise ValueError(f"Unknown environment.spawn settings: {sorted(unknown)}")
    kwargs = {arg: spawn[key] for key, arg in _SPAWN_FIELDS.items() if key in spawn}
    random = {key: spawn[key] for key in _RANDOM_FIELDS if key in spawn}
    if random:
        if not all(isinstance(value, bool) for value in random.values()):
            raise ValueError("environment.spawn.enabled and allow_reuse must be boolean")
        kwargs["random_spawn"] = random
    if "points" in spawn:
        if "start_poses" in spawn:
            raise ValueError("Choose either environment.spawn.points or environment.spawn.start_poses")
        kwargs["start_poses"] = load_spawn_points_from_map(env_config["map"], spawn["points"])
    elif "start_poses" in spawn:
        kwargs["start_poses"] = np.asarray(spawn["start_poses"], dtype=np.float64)
    return kwargs
