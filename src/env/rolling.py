"""Shared closed-track rolling spawn and projection helpers."""

import math

import numpy as np

from physics.collision_models import map_motion_trace, swept_map_contact


def rolling_pose(geometry, s, lateral, heading):
    s %= geometry.total_length
    i = min(
        len(geometry.segment_lengths) - 1,
        np.searchsorted(geometry.arc_lengths, s, side="right") - 1,
    )
    tangent = geometry.segment_vectors[i] / geometry.segment_lengths[i]
    xy = geometry.segment_starts[i] + (s - geometry.arc_lengths[i]) * tangent
    xy += lateral * np.array([-tangent[1], tangent[0]])
    yaw = math.atan2(tangent[1], tangent[0]) + heading
    return [*xy.tolist(), yaw]


def footprint_contact(car, pose):
    scanner, g = car.scan_simulator, car.geometry
    trace = np.zeros((1, 4, 3))
    trace[0, 0] = pose
    contact = swept_map_contact(
        map_motion_trace(trace, scanner.origin),
        np.array([g.front, g.rear, g.left, g.right]),
        scanner.map_img,
        scanner.map_resolution,
    )
    return math.isfinite(contact)


def signed_delta(current, previous, length):
    return (current - previous + length / 2) % length - length / 2


class RelativeLap:
    """One signed circuit from the measured reset projection, independent of timing gates."""

    def __init__(self, cfg):
        self.cfg = cfg
        if not (
            0 <= cfg["lateral_fraction"] <= 1
            and 0 <= cfg["heading_deg"] < 90
            and cfg["attempts"] > 0
            and min(cfg["speed"], cfg["minimum_s"], cfg["timeout_speed"]) > 0
        ):
            raise ValueError("Invalid rolling lap settings")

    def reset(self, env):
        cfg, params, rng = self.cfg, env.params, env.rng
        actuator = params["wheel_actuators"]
        geometry = env._centerline_progress_tracker.prepare_geometry(env.centerline_points)
        preview = env._track_preview_geometry
        self.length = geometry.total_length
        if not geometry.closed or not preview.closed or not self.length > 0:
            raise ValueError("Relative lap requires a closed centerline")
        speed = cfg["speed"]
        self.timeout = max(cfg["minimum_s"], self.length / cfg["timeout_speed"])
        for _ in range(cfg["attempts"]):
            s = rng.uniform(0, self.length)
            center = rolling_pose(geometry, s, 0, 0)
            i = preview.nearest_index(np.asarray(center[:2]))
            curvature = preview.curvature[i]
            steer = math.atan((params["lf"] + params["lr"]) * curvature)
            width = (preview.width[i] - params["width"]) / 2
            if width <= 0 or not actuator["steering_min"] <= steer <= actuator["steering_max"]:
                continue
            pose = rolling_pose(
                geometry,
                s,
                width * cfg["lateral_fraction"] * rng.uniform(-1, 1),
                math.radians(cfg["heading_deg"]) * rng.uniform(-1, 1),
            )
            state = {
                "velocity": (speed, 0.0),
                "steering_angle": steer,
                "yaw_rate": speed * curvature,
                "wheel_speed": speed / actuator["wheel_radius"],
            }
            obs, infos = env._reset_episode({"poses": [pose], "rolling": [state]})
            aid = env.possible_agents[0]
            car = env.sim.agents[0]
            facts = infos[aid]["centerline"]
            if (
                car.in_collision
                or env.collisions[0]
                or footprint_contact(car, car.physics_state[:3])
                or infos[aid]["track_limits"]["exceeded"]
                or not facts["vs"] > 0
                or not abs(signed_delta(facts["s"], s, self.length)) <= 0.05
            ):
                continue
            self.spawn_s = self.s = facts["s"]
            self.xy = tuple(car.physics_state[:2])
            self.speed = speed
            self.distance = 0.0
            # The first completed tick has lifecycle index zero.
            env.lifecycle.records[aid].lap_start_step = -1
            return obs, infos
        raise RuntimeError(f"Exhausted relative lap starts on {env.yaml_path}")

    def advance(self, facts, car, dt):
        xy = tuple(car.physics_state[:2])
        motion = math.dist(xy, self.xy)
        speed = math.hypot(*car.body_velocity)
        ds = signed_delta(facts["s"], self.s, self.length)
        # Keep the last trusted anchor on a jump. Rebasing at the new pose
        # would let a backward teleport earn the same road a second time.
        if (
            math.isfinite(speed)
            and motion <= max(speed, self.speed) * dt + 0.1
            and abs(ds) <= 2 * motion + 0.03
        ):
            self.xy, self.speed, self.s = xy, speed, facts["s"]
        else:
            ds = 0.0
        # Credit only the remaining distance on the terminal tick. This also
        # keeps higher crossing speed from winning progress ties.
        ds = min(ds, self.length - self.distance)
        self.distance += ds
        facts["progress_delta"] = ds / self.length
        facts["normalized_progress"] = self.distance / self.length
        return self.distance >= self.length
