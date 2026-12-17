"""Render observations, relative-position settings and callbacks for RaceEnv."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np


@dataclass
class RenderRuntimeState:
    render_obs: dict[str, dict[str, Any]] | None = None
    wrapped_obs: dict[str, np.ndarray] = field(default_factory=dict)
    lidar_skip_default: int = 0
    callbacks: list[Callable[[Any], None]] = field(default_factory=list)
    reward_ring_config: dict[str, Any] | None = None

    def reset_episode(self) -> None:
        self.wrapped_obs.clear()

    def set_wrapped_observations(self, wrapped: Mapping[str, np.ndarray]) -> None:
        if not wrapped:
            return
        store: dict[str, np.ndarray] = {}
        for agent_id, vector in wrapped.items():
            if vector is None:
                continue
            try:
                array = np.asarray(vector, dtype=np.float32)
            except Exception:
                continue
            store[str(agent_id)] = array.copy()
        if store:
            self.wrapped_obs = store

    def add_callback(self, callback: Callable[[Any], None]) -> None:
        if callback not in self.callbacks:
            self.callbacks.append(callback)

    def configure_reward_ring(self, config: Mapping[str, Any] | None) -> None:
        """Keep only values used by the per-agent relative observations."""
        if config is None:
            self.reward_ring_config = None
            return
        settings: dict[str, Any] = {
            key: max(float(config.get(key, 0.0)), 0.0)
            for key in ("preferred_radius", "inner_tolerance", "outer_tolerance")
        }
        weights = config.get("weights")
        if isinstance(weights, Mapping):
            settings["weights"] = {}
            for name, value in weights.items():
                try:
                    settings["weights"][str(name)] = float(value)
                except (ValueError, TypeError):
                    continue
        if config.get("falloff") is not None:
            settings["falloff"] = str(config["falloff"]).lower()
        self.reward_ring_config = settings
