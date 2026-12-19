"""Indexed map-edit sections and periodic reference profiles for solo racing."""

import json
import math
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from env.rolling import footprint_contact, rolling_pose, signed_delta
from utils.characteristics import load_characteristics
from utils.map_loader import MapLoader


def verify(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Fingerprint mismatch for {path}")
    return data


@lru_cache(maxsize=4)
def inventory(path):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if (data["schema_version"], data["dataset_id"], data["extraction_version"]) != (
        1,
        "skill_balanced",
        "skill_inventory.v1",
    ):
        raise ValueError("Unsupported behavioral manifest")
    verify(path.parent / "curriculum.csv", data["curriculum_sha256"])
    return Inventory(path.parent, sha256(raw).hexdigest(), data["maps"])


class Inventory:
    def __init__(self, root, digest, maps):
        self.root, self.digest = root, digest
        self.assets = lru_cache(maxsize=8)(self._load_assets)
        self.maps, self.ids, self.index = {}, {}, {}
        for m in maps:
            path, split, lap = m["map_path"], m["split"], m["length_m"]
            if path in self.maps or split not in ("train", "selection", "final_test"):
                raise ValueError(f"Invalid map or split: {path}")
            self.maps[path] = m
            for s in m["sections"]:
                key, skill = s["section_id"], s["skill"]
                start, end, size = s["start_m"], s["end_m"], s["length_m"]
                if not (
                    key not in self.ids
                    and skill in ("A", "B", "S", "T", "R")
                    and s["severity_bin"] in ("low", "medium", "high")
                    and s["direction"] in (None, "left", "right")
                    and 0 <= start < lap
                    and 0 <= end <= lap
                    and 0 < size < lap
                    and math.isclose(size, end - start + lap * s["crosses_seam"], abs_tol=1e-7)
                ):
                    raise ValueError(f"Invalid section {key}")
                self.ids[key] = (m, s)
                bins = self.index.setdefault((split, skill), {})
                directions = bins.setdefault(s["severity_bin"], {})
                paths = directions.setdefault(s["direction"], {})
                paths.setdefault(path, []).append(key)
        # Freeze each level into tuples so every draw is constant time.
        for k, bins in self.index.items():
            self.index[k] = tuple(
                tuple(tuple(paths.values()) for paths in directions.values()) for directions in bins.values()
            )

    def sample(self, rng, split, skill, fixed=None):
        if fixed is None:
            # Uniform over available bins, directions, maps, then sections.
            choices = self.index[split, skill]
            for _ in range(4):
                choices = choices[rng.integers(len(choices))]
            fixed = choices
        m, s = self.ids[fixed]
        if m["split"] != split or s["skill"] != skill:
            raise ValueError(f"{fixed} outside {split}/{skill}")
        return m, s

    def _load_assets(self, bundle):
        m = self.maps[bundle]
        path = self.root / bundle
        for suffix, key in (
            ("_characteristics.json", "characteristics_sha256"),
            ("_difficulty.json", "difficulty_json_sha256"),
        ):
            verify(path.with_name(path.stem + suffix), m[key])
        csv = verify(self.root / m["difficulty_csv_path"], m["difficulty_csv_sha256"])
        track = load_characteristics(path)  # verifies the actual frame, XY and walls
        if track.provenance["source_geometry_sha256"] != m["geometry_sha256"] or not math.isclose(
            track.length, m["length_m"], abs_tol=1e-5
        ):
            raise ValueError(f"Geometry mismatch for {bundle}")
        data = MapLoader().load(
            {"map_dir": self.root, "map_yaml": bundle, "centerline_autoload": True, "walls_autoload": True}
        )
        if not np.array_equal(track.points, data.centerline[:, :2]):
            raise ValueError(f"Wrong runtime centerline for {bundle}")
        rows = np.loadtxt(csv.splitlines(), delimiter=",", skiprows=1, usecols=(0, 3, 4, 5))
        return data, Profile(track.length, rows)


class Profile:
    def __init__(self, lap, rows):
        self.lap = lap
        if not (
            np.isfinite(rows).all()
            and np.all(np.diff(rows[:, 0]) > 0)
            and rows[0, 0] == 0
            and rows[-1, 0] <= lap
            and np.all(rows[:, 2:] > 0)
        ):
            raise ValueError("Invalid difficulty profile")
        self.s, self.curvature, self.width, self.speed = np.vstack((rows, [lap, *rows[0, 1:]])).T.copy()
        self._braking = {}

    def at(self, s, values):
        return np.interp(s % self.lap, self.s, values)

    def interval(self, start, distance):
        if not 0 < distance <= self.lap:
            raise ValueError("Section interval must be positive and at most one lap")
        start %= self.lap
        offsets = (self.s[:-1] - start) % self.lap
        x = np.r_[0.0, np.sort(offsets[(offsets > 0) & (offsets < distance)]), distance]
        return x, self.at(start + x, self.speed)

    def duration(self, start, distance):
        x, speeds = self.interval(start, distance)
        inv = 1 / np.maximum(speeds, 1e-3)
        return float(np.diff(x) @ ((inv[1:] + inv[:-1]) / 2))

    def braking_envelope(self, decel):
        """Suffix minima of v_j² + 2 a s_j, including restrictions across the seam."""
        if decel not in self._braking:
            costs = self.speed**2 + 2 * decel * self.s
            suffix = np.minimum.accumulate(costs[::-1])[::-1]
            self._braking[decel] = np.minimum(suffix, suffix[0] + 2 * decel * self.lap)
        return self._braking[decel]


def attainment(value, target):
    return min(1.0, max(0.0, value / max(target, 1e-6)))


def tracking(error, scale):
    return 1 - min(1.0, abs(error) / scale) ** 2


def extension(m, target, requested):
    """Keep the core intact. Overlap at most the first half of a new maneuver."""
    if requested < 0:
        raise ValueError("Negative exit distance")
    for other in m["sections"]:
        if other["section_id"] == target["section_id"]:
            continue
        onset = (other["start_m"] - target["start_m"]) % m["length_m"]
        gap = onset - target["length_m"]
        if gap < -1e-7:
            return 0.0
        overlap = 0.0 if target["skill"] == "A" and other["skill"] == "B" else other["length_m"] / 2
        requested = min(requested, max(0.0, gap) + overlap)
    return requested


def handoff(cfg, skill, heading, vx, vy, reference, limit):
    slip = math.atan2(vy, max(vx, 1e-9))
    ratio = vx / max(reference, 1e-3)
    checks = {
        "heading": abs(math.degrees(heading)) <= cfg["heading_deg"],
        "sideslip": abs(math.degrees(slip)) <= cfg["sideslip_deg"],
        "speed": cfg["min_speed_mps"] <= vx <= limit + 1e-6,
        "minimum_ratio": ratio >= cfg["min_ratio"][skill],
        "maximum_ratio": ratio <= cfg["max_ratio"],
    }
    return {
        "heading_deg": math.degrees(heading),
        "sideslip_deg": math.degrees(slip),
        "speed_mps": vx,
        "reference_mps": reference,
        "ratio": ratio,
        "checks": {k: bool(v) for k, v in checks.items()},
    }


class SectionEpisode:
    """Signed distance x is relative to target entry, unwrapped across the seam."""

    def __init__(self, env):
        cfg = self.cfg = env["section"]
        self.inventory = inventory(cfg["manifest"])
        self.skill = cfg["skill"]
        training = env.get("map_split_mode", "train") == "train"
        self.split = cfg.get("split", "train" if training else "selection")
        if (
            (self.split == "train") != training
            or (self.split, self.skill) not in self.inventory.index
            or env["vehicle_params"]["model"] != "combined_slip_st"
            or env["n_agents"] != 1
            or env["episode_termination"]["lap_completion"]
            or not env["track_limits"]["enabled"]
            or env.get("no_progress")
        ):
            raise ValueError("Invalid section skill, split or solo termination configuration")
        bundles = env["map_bundles_train" if training else "map_bundles_eval"]
        if set(bundles) != {k for k, m in self.inventory.maps.items() if m["split"] == self.split}:
            raise ValueError(f"Map membership differs from manifest split {self.split}")
        self.fixed = cfg["fixed_ids"][self.split]
        if self.split == "selection" and "selection_seed" in cfg and not self.fixed:
            # One ordered panel, independent of the policy and requested prefix length.
            ids = sorted(k for k, (m, s) in self.inventory.ids.items()
                         if m["split"] == self.split and s["skill"] == self.skill)
            self.fixed = np.random.default_rng(cfg["selection_seed"]).permutation(ids)[:100].tolist()
        rolling = cfg["rolling"]
        low, high = rolling["speed_ratio"]
        near, far = cfg["approach_m"][self.skill]
        if not (
            0 < low <= high
            and 0 < near <= far
            and rolling["deceleration_mps2"] > 0
            and 0 <= rolling["lateral_fraction"] <= 1
            and 0 <= rolling["heading_deg"] < 90
            and cfg["timeout"]["minimum_s"] > 0
            and cfg["timeout"]["multiplier"] > 0
        ):
            raise ValueError("Invalid section initialization or timeout settings")

    def reset(self, env, options):
        index = options.get("map_episode_index", 0)
        fixed = options.get("section_id")
        if fixed is None and self.fixed:
            fixed = (
                self.fixed[index % len(self.fixed)] if "map_episode_index" in options else env.rng.choice(self.fixed)
            )
        m, target = self.inventory.sample(env.rng, self.split, self.skill, fixed)
        self.target = target
        data, self.profile = self.inventory.assets(m["map_path"])
        self.prepare_quality()
        if env._map_data is not data:
            env._apply_map_data(data, m["map_path"])
        geometry = env._centerline_progress_tracker.prepare_geometry(env.centerline_points)
        self.end = target["length_m"]
        self.goal = self.end + extension(m, target, self.cfg["exit_m"][self.skill])
        self.rejected = Counter()
        rolling = self.cfg["rolling"]
        for _ in range(rolling["attempts"]):
            result = self._start(env, geometry, rolling)
            if isinstance(result, str):
                self.rejected[result] += 1
            else:
                return result
        raise RuntimeError(f"Exhausted rolling starts for {target['section_id']}: {dict(self.rejected)}")

    def prepare_quality(self):
        if self.skill in ("B", "T") and self.cfg["reward"].get("quality_weight"):
            self.decel = self.cfg["rolling"]["deceleration_mps2"]
            self.envelope = self.profile.braking_envelope(self.decel)

    def _start(self, env, geometry, cfg):
        rng, params = env.rng, env.params
        actuator = params["wheel_actuators"]
        radius = actuator["wheel_radius"]
        self.limit = actuator["wheel_speed_max"] * radius
        approach = rng.uniform(*self.cfg["approach_m"][self.skill])
        start = self.target["start_m"] - approach
        p = self.profile
        if approach <= 0 or approach + self.goal > p.lap:
            return "interval"
        width = (p.at(start, p.width) - params["width"]) / 2
        curvature = p.at(start, p.curvature)
        steer = math.atan((params["lf"] + params["lr"]) * curvature)
        if width <= 0 or not actuator["steering_min"] <= steer <= actuator["steering_max"]:
            return "geometry"
        # Check the braking envelope through the next stopping distance, even
        # when its limiting bend lies beyond the handoff.
        decel = cfg["deceleration_mps2"]
        x, speeds = p.interval(start, min(p.lap, self.limit**2 / (2 * decel)))
        low, high = np.asarray(cfg["speed_ratio"]) * speeds[0]
        # Check slower upcoming samples and the local lateral grip separately.
        if low > self.limit:
            return "speed_limit"
        speed = rng.uniform(low, min(high, self.limit))
        slower = speeds < speeds[0]
        if np.any(speed**2 > speeds[slower] ** 2 + 2 * decel * x[slower]):
            return "braking"
        if speed**2 * abs(curvature) > params["mu"] * 9.81:
            return "grip"
        lateral = width * cfg["lateral_fraction"] * rng.uniform(-1, 1)
        heading = math.radians(cfg["heading_deg"]) * rng.uniform(-1, 1)
        poses = [rolling_pose(geometry, start, lateral, heading)]
        state = {
            "velocity": (speed, 0.0),
            "steering_angle": steer,
            "yaw_rate": speed * curvature,
            "wheel_speed": speed / radius,
        }
        obs, infos = env._reset_episode({"poses": poses, "rolling": [state]})
        car = env.sim.agents[0]
        info = infos[env.possible_agents[0]]
        facts = info["centerline"]
        if car.in_collision or env.collisions[0] or footprint_contact(car, car.physics_state[:3]):
            return "collision"
        if info.get("track_limits", {}).get("exceeded"):
            return "track_boundary"
        error = signed_delta(facts["s"], start, p.lap)
        if (
            not np.isfinite(car.physics_state).all()
            or not facts["vs"] > 0
            or not abs(error) <= 0.05
            or error >= approach
        ):
            return "projection"
        self.spawn_s = start
        self.s = facts["s"]
        self.peak = self.x = self.initial = error - approach
        self.distance = self.goal - self.initial
        self.reference = p.duration(self.s, self.distance)
        timeout = self.cfg["timeout"]
        self.timeout = max(timeout["minimum_s"], timeout["multiplier"] * self.reference)
        self.elapsed = self.progress = 0.0
        self.steer = car.physics_state[6]
        self.previous = (*car.physics_state[:2], *car.body_velocity, facts["heading_error"])
        self.entry = self.exit = self.arrival = self.criteria = self.reason = None
        return obs, infos

    def quality(self, facts, car, normalized_rate):
        weights = self.cfg["reward"]["weights"]
        p, skill = self.profile, self.skill
        forward = facts["vs"]
        if skill == "A":
            a, b = weights[skill]
            target = min(self.limit, p.at(self.s, p.speed))
            return a * attainment(forward, target) + b * tracking(facts["heading_error"], math.radians(25))

        vx, vy = car.body_velocity
        slip = tracking(math.atan2(vy, vx), math.radians(15))
        if skill in ("B", "T"):
            s = self.s % p.lap
            j = p.s.searchsorted(s)
            target = min(self.limit, math.sqrt(self.envelope[j] - 2 * self.decel * s))
            error = (math.hypot(vx, vy) - target) / max(target, 1e-6)
            brake = tracking(error, 0.20 if error > 0 else 0.40)
            if skill == "B":
                a, b = weights[skill]
                return a * brake + b * slip
            a, b = weights["T_entry"]
            entry = a * brake + b * slip
            blend = min(1.0, max(0.0, 2 * self.x / self.end - 1))
            a, b = weights["T_exit"]
            exit_quality = a * attainment(forward, p.at(self.s, p.speed)) + b * tracking(
                facts["heading_error"], math.radians(25)
            )
            return (1 - blend) * entry + blend * exit_quality

        a, b, c = weights[skill]
        speed = attainment(forward, p.at(self.s, p.speed))
        if skill == "S":
            return a * speed + b * slip + c * tracking(normalized_rate, 1.0)
        yaw_error = car.physics_state[5] - forward * p.at(self.s, p.curvature)
        return a * speed + b * tracking(yaw_error, 2.0) + c * slip

    def advance(self, env, info, collision):
        facts = info["centerline"]
        car = env.sim.agents[0]
        x, y, vx, vy, heading = self.previous
        current = (*car.physics_state[:2], *car.body_velocity, facts["heading_error"])
        dt = env.timestep
        ds = signed_delta(facts["s"], self.s, self.profile.lap)
        motion = math.hypot(current[0] - x, current[1] - y)
        if (
            not math.isfinite(ds)
            or abs(ds) > 2 * motion + 0.03
            or motion > max(math.hypot(vx, vy), math.hypot(*current[2:4])) * dt + 0.1
        ):
            ds = 0.0
            self.reason = "reverse"
        old = self.x
        previous_peak = self.peak
        self.x += ds
        self.peak = max(self.peak, self.x)
        if self.x < self.peak - 0.01:
            self.reason = "reverse"
        self.s = facts["s"]
        for name, boundary in (("entry", 0.0), ("exit", self.end), ("arrival", self.goal)):
            if getattr(self, name) is None and old < boundary <= self.x:
                fraction = (boundary - old) / ds
                setattr(self, name, self.elapsed + fraction * dt)
        self.elapsed += dt
        if collision:
            self.reason = "collision"
        elif info.get("track_limits", {}).get("exceeded"):
            self.reason = "track_boundary"
        elif self.arrival is not None and self.arrival <= self.timeout + 1e-9:
            # Interpolate body state to the goal, wrapping heading differences.
            fraction = (self.goal - old) / ds
            p = self.profile
            ref = p.at(self.target["start_m"] + self.goal, p.speed)
            self.criteria = handoff(
                self.cfg["handoff"],
                self.skill,
                heading + fraction * signed_delta(current[4], heading, math.tau),
                vx + fraction * (current[2] - vx),
                vy + fraction * (current[3] - vy),
                ref,
                self.limit,
            )
            self.reason = "success" if all(self.criteria["checks"].values()) else "invalid_handoff"
        elif not self.reason and self.elapsed + 1e-9 >= self.timeout:
            self.reason = "timeout"
        self.previous = current
        previous = self.progress
        self.progress = min(1.0, max(0.0, (self.x - self.initial) / self.distance))
        weights = self.cfg["reward"]
        terminal = weights[self.reason] if self.reason else 0.0
        reward = terminal - weights["time_weight"] * dt / self.reference
        if not weights.get("quality_weight"):
            return reward + self.progress - previous

        # Keep the signed setback even when it falls behind the rolling start.
        reward += (min(self.goal, self.x) - old) / self.distance
        rate = 0.0
        if self.skill == "S":
            steer = car.physics_state[6]
            rate = (steer - self.steer) / (dt * env.params["wheel_actuators"]["steering_rate_max"])
            self.steer = steer
        new_progress = (min(self.goal, self.peak) - previous_peak) / self.distance
        if new_progress > 0:
            reward += weights["quality_weight"] * new_progress * self.quality(facts, car, rate)
        return reward

    def result(self):
        return {
            "section_id": self.target["section_id"],
            "spawn_s_m": self.spawn_s,
            "goal_s_m": self.target["start_m"] + self.goal,
            "signed_progress_m": self.x - self.initial,
            "timeout_s": self.timeout,
            "entry_s": self.entry,
            "exit_s": self.exit,
            "handoff_s": self.arrival,
            "criteria": self.criteria,
            "elapsed_s": self.elapsed,
            "distance_m": self.distance,
            "reference_s": self.reference,
            "normalized_progress": self.progress,
            "terminal_reason": self.reason or "truncated",
            "invalid_spawn_count": sum(self.rejected.values()),
        }
