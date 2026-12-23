"""CPU-only regressions for spawn-relative scoring. No policy checkpoints required."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from env.rolling import RelativeLap
from utils.centerline import prepare_centerline_geometry, project_to_centerline

DT = 0.05


def start(xy, s, speed, length=40.0):
    lap = RelativeLap(
        dict(lateral_fraction=0.2, heading_deg=5, attempts=32, speed=speed, minimum_s=15, reference_multiplier=5)
    )
    lap.xy, lap.speed, lap.length = xy, speed, length
    lap.spawn_s = lap.s = s
    lap.distance = 0.0
    lap.reference = length / 8
    lap.profile = (np.array([0, length]), np.array([0, lap.reference]))
    lap.tau = lap.time_at(s)
    return lap


def step(lap, xy, s):
    car = SimpleNamespace(physics_state=xy, body_velocity=(lap.speed, 0.0))
    facts = {"s": s}
    return lap.advance(facts, car, DT), facts


@pytest.mark.parametrize("speed,ticks", [(4.0, 200), (2.5, 320)])
@pytest.mark.parametrize("glitch", [False, True])
def test_one_circuit_with_projection_dropout(speed, ticks, glitch):
    lap = start((0.0, 0.0), 0.0, speed)
    radius = lap.length / (2 * math.pi)
    elapsed_reference = 0.0
    for i in range(1, ticks + 1):
        # Cross slightly beyond the finish to exercise terminal clipping.
        distance = speed * DT * i + (0.01 if i == ticks else 0.0)
        angle = distance / radius
        xy = (radius * math.sin(angle), radius * (1 - math.cos(angle)))
        error = 1.0 if glitch and i == 20 else 0.0
        done, facts = step(lap, xy, (distance + error) % lap.length)
        if error:
            assert facts["progress_delta"] == facts["reference_delta_s"] == 0
        elapsed_reference += facts["reference_delta_s"]
        assert done == (i == ticks)
    assert facts["normalized_progress"] == 1.0
    assert elapsed_reference == pytest.approx(lap.reference)


def test_silverstone_projection_recovers_while_moving():
    path = Path(__file__).resolve().parents[1] / "maps/Silverstone_map/Silverstone_map_centerline.csv"
    geometry = prepare_centerline_geometry(np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1)))
    origin = np.array([57.441468, 28.831330])
    yaw = 2.32527582
    stride = 3 * DT * np.array([math.cos(yaw), math.sin(yaw)])
    projection = project_to_centerline(geometry, origin, yaw)
    lap = start(origin, projection.arc_length, 3.0, geometry.total_length)
    for i in range(1, 6):
        xy = origin + i * stride
        projection = project_to_centerline(geometry, xy, yaw, last_index=projection.segment_index)
        done, facts = step(lap, xy, projection.arc_length)
        assert not done
        if i <= 2:
            assert facts["progress_delta"] == facts["reference_delta_s"] == 0
        else:
            assert lap.distance == pytest.approx(projection.arc_length - lap.spawn_s)
            assert facts["progress_delta"] > 0


def test_reverse_across_seam_and_recover_on_finish():
    lap = start((0.0, 0.0), 0.1, 4.0)
    step(lap, (-0.2, 0.0), 5.0)
    _, facts = step(lap, (-0.4, 0.0), 39.7)
    assert lap.distance == pytest.approx(-0.4)
    assert facts["reference_delta_s"] == pytest.approx(-0.05)
    lap.distance += lap.length
    lap.tau = lap.time_at(lap.spawn_s + lap.distance)
    assert not step(lap, (-0.2, 0.0), 5.0)[0]
    done, facts = step(lap, (0.1, 0.0), 0.2)
    assert done and lap.distance == lap.length
    assert facts["reference_delta_s"] == pytest.approx(0.05)


def test_rejection_does_not_bank_motion_or_replay_road():
    lap = start((0.0, 0.0), 10.0, 4.0)
    # Oscillating during a failed projection must not accumulate a jump allowance.
    for x in [0.2, 0.0] * 10:
        step(lap, (x, 0.0), 11.0)
        assert lap.distance == 0.0
    # A backward teleport and several credible ticks at the new location
    # must never rebase the counter, even if the reported s looks plausible.
    for x in (-3.0, -2.8, -2.6, -2.4):
        step(lap, (x, 0.0), 10 + x)
        assert lap.distance == 0.0
    step(lap, (3.0, 0.0), 10.1)
    assert lap.distance == 0.0
    step(lap, (0.2, 0.0), 10.2)
    assert lap.distance == pytest.approx(0.2)
