"""Build and deliver per-agent observations without importing the graphics backend."""
from __future__ import annotations

from functools import cache
import logging
import os
import math
from typing import Any, Dict

import numpy as np

from render.render_state import RenderRuntimeState

# Sector/radial helpers shared with wrappers
from wrappers.common import _SECTOR_NAMES, _radial_gain, _sector_from_angle

logger = logging.getLogger(__name__)


@cache
def _load_pyglet():
    """Import the optional graphics backend only when rendering is requested."""
    try:
        import pyglet
        pyglet.options["debug_gl"] = False
        return pyglet
    except ImportError as exc:
        logger.warning("Rendering disabled because pyglet is unavailable: %s", exc)
        return None



def configure_rendering(env, cfg):
    env.render_mode = cfg.get("render_mode", "human")
    env.renderer = None
    env._headless = os.environ.get("PYGLET_HEADLESS", "").strip().lower() in {"1", "true", "yes", "on"}
    if env.render_mode == "human" and not env._headless:
        backend = _load_pyglet()
        env._headless = backend is None or backend.options["headless"]
    env._collect_render_data = env.render_mode == "rgb_array" or (env.render_mode == "human" and not env._headless)
    env._render_state = RenderRuntimeState(lidar_skip_default=max(0, int(cfg.get("lidar_beams", 1080))))
    env._vehicle_colors = {}
    colors = (cfg.get("rendering") or {}).get("vehicle_colors") or {}
    for aid, raw in colors.items():
        try:
            env._vehicle_colors[str(aid)] = _color_to_rgba(raw)
        except (ValueError, TypeError) as exc:
            logger.warning("vehicle_colors: skipping agent %r — %s", aid, exc)


def _color_to_rgba(raw):
    """Accept hex or numeric RGB and RGBA colors."""
    if isinstance(raw, str):
        value = raw.strip().lstrip("#")
        if len(value) not in (6, 8):
            raise ValueError(f"Invalid hex color {raw!r}")
        raw = [int(value[i:i + 2], 16) / 255 for i in range(0, len(value), 2)]
    if not isinstance(raw, (tuple, list)) or len(raw) not in (3, 4):
        raise ValueError(f"Invalid RGB or RGBA color {raw!r}")
    color = tuple(map(float, raw))
    return color if len(color) == 4 else (*color, 1.0)


def render_frame(env, pyglet):
    if pyglet is None:
        return
    env._collect_render_data = True
    if env.renderer is None:
        from render import EnvRenderer
        env.renderer = EnvRenderer(1000, 800, lidar_fov=4.7, max_range=30.0, lidar_offset=env.lidar_dist)
        if env._vehicle_colors:
            env.renderer.set_agent_colors(env._vehicle_colors)
        env.renderer.update_map(
            str(env.map_path.with_suffix("")), env.map_ext, map_meta=env.map_meta,
            map_image_path=env.map_image_path, centerline_connect=env.centerline_render_connect,
            centerline_points=env._centerline_state.render_points if env.centerline_render_enabled else None)
    # Process resizes before the camera follows the vehicle.
    env.renderer.dispatch_events()
    flush_render_state(env.renderer, env._render_state)
    env.renderer.on_draw()
    env.renderer.flip()
    if env.render_mode == "rgb_array":
        buf = pyglet.image.get_buffer_manager().get_color_buffer()
        data = buf.get_image_data().get_data("RGBA", buf.width * 4)
        # OpenGL stores rows bottom up. Detach the RGB frame from the window.
        return np.frombuffer(data, np.uint8).reshape(buf.height, buf.width, 4)[::-1, :, :3].copy()


def _relative_snapshot(env, aid, idx):
    target = env._agent_target_index.get(aid)
    if target is None:
        return None
    dx = float(env.poses_x[target]) - float(env.poses_x[idx])
    dy = float(env.poses_y[target]) - float(env.poses_y[idx])
    distance = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx) - float(env.poses_theta[idx]))
    sector = _sector_from_angle(angle) if distance else "front"
    cfg = env._render_state.reward_ring_config or {}
    preferred = float(cfg.get("preferred_radius", 0.0) or 0.0)
    inner = float(cfg.get("inner_tolerance", 0.0) or 0.0)
    outer = float(cfg.get("outer_tolerance", 0.0) or 0.0)
    falloff = str(cfg.get("falloff", "linear") or "linear").lower()

    active = _radial_gain(distance, preferred, inner, outer, falloff) > 0.
    in_ring = (max(preferred - inner, 0.) <= distance <= preferred + outer
               if max(preferred, inner, outer) > 0 else active)
    weights = cfg.get("weights")
    try:
        weight = float(weights.get(sector, 0.)) if isinstance(weights, dict) else 0.
    except (TypeError, ValueError):
        weight = 0.
    return dict(distance=distance, sector=sector, sector_active=bool(active),
                sector_code="".join(w[0].upper() for w in sector.split("_")) if sector else "--",
                in_ring=bool(in_ring), sector_weight=weight, reward_sector=bool(active and weight > 0))


def refresh_render_observations(env, obs):
    render_state = env._render_state
    if not env._collect_render_data:
        render_state.render_obs = None
        return
    render_obs = {}
    for aid in env.agents:
        idx = env._agent_id_to_index[aid]
        if not env.sim.collidable_mask[idx]:
            continue
        entry: Dict[str, Any] = {
            "poses_x": float(env.poses_x[idx]),
            "poses_y": float(env.poses_y[idx]),
            "poses_theta": float(env.poses_theta[idx]),
            "pose": np.array(
                [float(env.poses_x[idx]), float(env.poses_y[idx]), float(env.poses_theta[idx])],
                dtype=np.float32,
            ),
            "linear_vels_x": float(env.linear_vels_x_curr[idx]),
            "linear_vels_y": float(env.linear_vels_y_curr[idx]),
            "lap_time": float(env.lap_times[idx]),
            "lap_count": int(env.lap_counts[idx]),
            "collision": bool(env.collisions[idx]),
        }

        agent_obs = obs.get(aid) if obs is not None else None
        if agent_obs is not None:
            scan_entry = agent_obs.get("scans")
            if scan_entry is not None:
                entry["scans"] = scan_entry

            target_collision_val = agent_obs.get("target_collision")
            if target_collision_val is not None:
                try:
                    entry["target_collision"] = bool(target_collision_val)
                except Exception:
                    entry["target_collision"] = False

            components: Dict[str, Any] = {}
            for key, value in agent_obs.items():
                if key in {"scans", "lidar", "state"}:
                    continue
                if key in entry and key not in {"collision", "target_collision"}:
                    continue
                cleaned: Any
                if key == "relative_sector":
                    arr = np.asarray(value, dtype=np.float32).flatten()
                    sector_flags: Dict[str, bool] = {}
                    for i, name in enumerate(_SECTOR_NAMES):
                        flag = bool(arr[i] > 0.5) if i < arr.size else False
                        sector_flags[name] = flag
                    cleaned = sector_flags
                elif isinstance(value, np.ndarray):
                    cleaned = value.astype(np.float32, copy=False).flatten()
                    if cleaned.size > 6:
                        cleaned = cleaned[:6]
                    cleaned = cleaned.tolist()
                elif isinstance(value, (np.bool_, bool)):
                    cleaned = bool(value)
                elif isinstance(value, (np.floating, np.integer)):
                    cleaned = float(value)
                else:
                    cleaned = value
                components[key] = cleaned
            if components:
                entry["obs_components"] = components

        snapshot = _relative_snapshot(env, aid, idx)
        if snapshot is not None:
            entry["relative"] = snapshot

        wrapped_vector = render_state.wrapped_obs.get(aid)
        if wrapped_vector is not None:
            entry["wrapped_obs"] = np.asarray(wrapped_vector, dtype=np.float32)
            entry["wrapped_skip"] = render_state.lidar_skip_default

        render_obs[aid] = entry

    render_state.render_obs = render_obs


def flush_render_state(renderer: Any, rs: RenderRuntimeState) -> None:
    """Update the renderer before invoking a snapshot of the registered callbacks."""
    if renderer is None:
        return
    if rs.render_obs:
        renderer.update_obs(rs.render_obs)
    for callback in list(rs.callbacks):
        try:
            callback(renderer)
        except Exception:
            logger.exception("Render callback failed")
