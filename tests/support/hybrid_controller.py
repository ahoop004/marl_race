from types import SimpleNamespace
import numpy as np
import pytest
from core.agent_builder import create_fixed_controller


@pytest.fixture
def fixture():
    angles = np.linspace(-2.35, 2.35, 108)
    actuators = dict(steering_min=-.4189, steering_max=.4189, wheel_speed_min=0.,
                     wheel_speed_max=160., wheel_radius=.05, steering_time_constant=0.)
    env = SimpleNamespace(
        params=dict(model="combined_slip_st", lf=.16, lr=.17, width=.31,
                    length=.58, mu=1., wheel_actuators=actuators),
        timestep=.05, lidar_range=10., lidar_dist=0., possible_agents=["car_0"],
        centerline_points=np.column_stack((np.linspace(0, 100, 501), np.zeros(501))),
        sim=SimpleNamespace(agents=[SimpleNamespace(scan_angles=angles)]),
        get_global_state=lambda: SimpleNamespace(metadata={"physics": {"mu": 1.}}))
    controller = create_fixed_controller("hybrid_pp_ftg", dict(agent_id="car_0", max_speed=8.))
    controller.set_env(env)
    obs = dict(pose=np.array([1., 0., 0.]), velocity=np.array([3., 0.]),
               angular_velocity=0., steering_angle=0., lidar=np.full(108, 10.))
    return SimpleNamespace(controller=controller, env=env, obs=obs, angles=angles)
