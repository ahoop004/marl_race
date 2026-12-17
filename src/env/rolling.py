"""Shared closed-track rolling spawn and projection helpers."""

import math

import numpy as np

from physics.collision_models import map_motion_trace, swept_map_contact


def rolling_pose(geometry, s, lateral, heading):
    s %= geometry.total_length
    i = min(len(geometry.segment_lengths) - 1, np.searchsorted(geometry.arc_lengths, s, side="right") - 1)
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
