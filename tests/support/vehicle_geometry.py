import numpy as np
from physics.vehicle import RaceCar


class WallScanner:
    """Exact ranges to a plane, using the scanner's existing scan API."""

    def __init__(self, beams=17, fov=2 * np.pi):
        self.angles = np.linspace(-fov / 2, fov / 2, beams)
        self.wall_point = None
        self.normal = None
        self.pose = None

    def get_increment(self):
        return self.angles[1] - self.angles[0]

    def scan(self, pose, rng):
        self.pose = pose.copy()
        result = np.full(len(self.angles), 30.0)
        if self.wall_point is not None:
            angles = self.angles + pose[2]
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            denom = directions @ self.normal
            valid = denom > 1e-12
            result[valid] = ((self.wall_point - pose[:2]) @ self.normal) / denom[valid]
        return result


def make_car(params, offset=0.0):
    scanner = WallScanner()
    car = RaceCar(params, seed=7, num_beams=17, fov=2 * np.pi,
                  lidar_dist=offset, scan_simulator=scanner, integrator="RK4")
    return car, scanner
