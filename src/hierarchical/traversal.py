"""Evaluation-only rolling starts and signed, unwrapped target crossings."""
import math

import numpy as np

from physics.collision_models import map_motion_trace, swept_map_contact
from utils.centerline import prepare_centerline_geometry


class InvalidStart(ValueError):
    pass


def spawn(track, s, lateral, heading, speed):
    geometry = prepare_centerline_geometry(track.points)
    s %= track.length
    i = min(len(geometry.segment_lengths)-1, np.searchsorted(geometry.arc_lengths, s, side='right')-1)
    tangent = geometry.segment_vectors[i] / geometry.segment_lengths[i]
    xy = geometry.segment_starts[i] + (s-geometry.arc_lengths[i])*tangent
    xy += lateral * np.array([-tangent[1], tangent[0]])
    yaw = math.atan2(tangent[1], tangent[0]) + heading
    return dict(poses=[[*xy.tolist(), yaw]], velocities=[speed])


def initial_state(task, snapshot, speed):
    car = task.env.sim.agents[0]
    scanner, g = car.scan_simulator, car.geometry
    aid = task.possible_agents[0]
    state = task.env.get_agent_state(aid)
    trace = np.zeros((1, 4, 3))
    trace[0, 0] = state.pose
    contact = swept_map_contact(map_motion_trace(trace, scanner.origin),
                                np.array([g.front, g.rear, g.left, g.right]),
                                scanner.map_img, scanner.map_resolution)
    if math.isfinite(contact) or state.collision:
        raise InvalidStart('footprint_contact')
    if not math.isclose(state.velocity[0], speed, abs_tol=1e-5):
        raise InvalidStart('speed_out_of_range')
    return dict(pose=state.pose.tolist(), velocity=state.velocity.tolist(),
                s_m=snapshot.infos[aid]['centerline']['s'],
                physics_state=car.physics_state.tolist(), controls=car.control_reference.tolist())


def signed_delta(current, previous, length):
    return (current - previous + length/2) % length - length/2


class Traversal:
    """Entry is zero. Never accumulate positive-only progress or count a reverse wrap."""
    def __init__(self, target, length, approach, beyond, initial):
        self.length = length
        self.end = target['length_m']
        self.goal = self.end + beyond
        self.s = initial['s_m']
        self.xy = np.array(initial['pose'][:2])
        self.speed = math.hypot(*initial['velocity'])
        error = signed_delta(self.s, target['start_m']-approach, length)
        if abs(error) > .05 or (approach and error >= approach):
            raise InvalidStart('projection_mismatch')
        if approach + self.goal >= length:
            raise InvalidStart('interval_exceeds_lap')
        self.x = error - approach if approach else 0.
        self.time = 0.
        self.entry = (0., self.speed) if not approach else None
        self.exit = None
        self.reason = None
        self.minimum = self.speed if self.entry else None
        self.deviation = self.effort = self.exposure = 0.

    def advance(self, row):
        ds = signed_delta(row['s'], self.s, self.length)
        xy = np.array([row['x'], row['y']])
        motion = np.linalg.norm(xy-self.xy)
        dt, speed = row['decision_dt'], row['speed']
        previous = self.x
        self.s, self.xy = row['s'], xy
        # Reject implausible changes of projection, even across the seam.
        if row['collision']:
            self.reason = 'collision'
        elif row['terminated']:
            self.reason = 'terminated'
        elif not math.isfinite(ds) or abs(ds) > 2*motion + .03 or motion > max(speed, self.speed)*dt + .1:
            self.reason = 'projection_jump'
        elif ds < -.01:
            self.reason = 'reverse'
        if self.reason:
            return True
        self.x += ds

        def crossing(boundary):
            fraction = (boundary-previous)/ds
            return self.time + fraction*dt, self.speed + fraction*(speed-self.speed)

        if self.entry is None and previous < 0 <= self.x:
            self.entry = crossing(0.)
            self.minimum = self.entry[1]
        if self.entry and self.exit is None:
            if previous < self.end <= self.x:
                self.exit = crossing(self.end)
            duration = (self.exit[0] if self.exit else self.time+dt) - max(self.time, self.entry[0])
            self.minimum = min(self.minimum, self.exit[1] if self.exit else speed)
            self.deviation += abs(row['lateral_error'])*duration
            self.effort += abs(row['steering'])*duration
            self.exposure += duration
        self.time += dt
        self.speed = speed
        if self.x >= self.goal:
            return True
        if row['truncated']:
            self.reason = 'timeout'
        return bool(self.reason)

    def result(self):
        success = self.x >= self.goal and not self.reason
        phase = 'approach' if not self.entry else 'maneuver' if not self.exit else 'post_exit'
        return dict(approach_success=bool(self.entry), entry_reached=bool(self.entry),
                    traversal_success=bool(self.exit), post_exit_success=success,
                    conditional_success=bool(self.exit) if self.entry else None,
                    failure_phase=None if success else phase, failure_reason=self.reason,
                    failure_s_m=None if success else self.s,
                    entry_speed_m_s=self.entry[1] if self.entry else None,
                    exit_speed_m_s=self.exit[1] if self.exit else None, minimum_speed_m_s=self.minimum,
                    traversal_time_s=self.exit[0]-self.entry[0] if self.exit else None,
                    mean_abs_lateral_m=self.deviation/self.exposure if self.exposure else None,
                    mean_abs_steering_rad=self.effort/self.exposure if self.exposure else None,
                    target_progress=min(1., max(0., self.x/self.end)))
