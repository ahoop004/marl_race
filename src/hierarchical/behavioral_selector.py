"""Observation-only routing for the 20 Hz behavioral solo contract."""

from dataclasses import dataclass
from itertools import groupby, pairwise

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    maximum: float = 9.28
    lateral: float = 8.0
    braking: float = 5.0
    acceleration: float = 4.0
    buffer: float = 0.3
    activate: float = 0.5
    release: float = 0.2
    reversal: float = 0.06
    separation: float = 3.0
    bend_samples: int = 2
    heading: float = 0.12
    tight: float = 0.20
    broad_heading: float = 0.9
    sustained: float = 0.04
    sustained_samples: int = 3
    lateral_horizon: float = 6.0
    max_heading: float = 0.20
    max_slip: float = 0.12
    max_offset_fraction: float = 0.25
    max_steering: float = 0.15
    max_yaw: float = 1.0


def bends(curvature, threshold, samples, heading):
    """Half-open sample ranges of coherent signed turns."""
    signs = np.where(abs(curvature) >= threshold, np.sign(curvature), 0)
    i = 0
    for sign, group in groupby(signs):
        j = i + len(list(group))
        if sign and j - i >= samples and abs(sum(curvature[i:j])) * 0.5 >= heading:
            yield i, j, sign
        i = j


class BehavioralSelector:
    def __init__(self, **settings):
        self.cfg = Thresholds(**settings)
        self.previous = None

    def select(self, *, observation):
        self.previous = self._route(np.asarray(observation, dtype=float))
        return self.previous

    def _route(self, obs):
        if obs.shape != (158,) or not np.isfinite(obs).all():
            raise ValueError("G1 needs a finite 158-value behavioral observation")
        c = self.cfg
        v, vy, heading, offset, yaw, steering = obs[108:114] * [20, 20, np.pi, 5, 10, 0.5]
        v = max(0.0, v)
        curvature, width = obs[118:138], obs[138:]
        distances = np.arange(1, 21) * 0.5
        limit = np.minimum(c.maximum, np.sqrt(c.lateral / np.maximum(abs(curvature), 1e-8)))
        restrictive = (limit < c.maximum) & (v - limit > (c.release if self.previous == 2 else c.activate))
        margin = np.where(restrictive, distances - (v * v - limit**2) / (2 * c.braking), np.inf)
        index = margin.argmin()
        self.margin = margin[index]
        self.braking_distance = distances[index] if restrictive.any() else None
        dt = 5 * 0.05
        if self.margin <= v * dt + c.buffer:
            return 2
        local = curvature[distances <= c.lateral_horizon]
        turns = list(bends(local, c.reversal, c.bend_samples, c.heading))
        if any(
            a != b and (start - end) * 0.5 <= c.separation for (_, end, a), (start, _, b) in pairwise(turns)
        ):
            return 5
        if any(bends(local, c.tight, c.bend_samples, 0)) or any(
            bends(local, c.sustained, c.sustained_samples, c.broad_heading)
        ):
            return 4
        if any(bends(local, c.sustained, c.sustained_samples, c.heading)):
            return 3
        future = min(c.maximum, v + dt * c.acceleration)
        travel = (future + v) * dt / 2
        feasible = np.all(
            (future <= limit) | (travel + c.buffer + (future**2 - limit**2) / (2 * c.braking) <= distances)
        )
        stable = (
            abs(heading) <= c.max_heading
            and abs(np.arctan2(vy, v)) <= c.max_slip
            and abs(offset) <= c.max_offset_fraction * min(width[:6])
            and abs(yaw) <= c.max_yaw
            and abs(steering) <= c.max_steering
        )
        return 1 if stable and feasible and future - v >= c.activate else 0
