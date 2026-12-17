import numpy as np
from physics.simulation import Simulator
from utils.map_loader import MapLoader
from support.map_lidar import load_map, write_map


def linear_trace(start, end):
    trace = np.zeros((1, 4, 3))
    trace[0, 0] = start
    trace[0, 1] = np.asarray(end) - start
    return trace


def finish_env(tmp_path, params, *, finish_x=2.05, wall=True, **settings):
    from env.RaceEnv import RaceEnv
    pixels = np.full((120, 120), 255, dtype=np.uint8)
    if wall:
        pixels[:, 48] = 0  # x=2.4, reached by either configured footprint at 5 m/s.
    path = write_map(tmp_path, pixels, resolution=.05)
    env = RaceEnv(map=path.name, map_dir=str(tmp_path), vehicle_params=params,
                  n_agents=1, timestep=.05, lidar_beams=17, render_mode=None,
                  finish_line={"version": 1, "start": [finish_x, 1.], "end": [finish_x, 5.],
                               "direction": [1., 0.], "hysteresis": .01, "padding": 0.,
                               "trigger_speed": .5}, **settings)
    env.reset(seed=42, options={"poses": np.array([[2., 3., 0.]])})
    env.sim.set_agent_speed(0, 5.)
    env._update_state(env.sim.current_observation())
    return env


def rolling_speed(agent, velocity):
    wheels = agent.params["wheel_actuators"]
    return np.clip(velocity / wheels["wheel_radius"], wheels["wheel_speed_min"], wheels["wheel_speed_max"])


def make_sim(tmp_path, params, poses, velocities, pixels=None, **kwargs):
    pixels = np.full((120, 120), 255, dtype=np.uint8) if pixels is None else pixels
    path = write_map(tmp_path, pixels, resolution=.05)
    sim = Simulator(params, num_agents=len(poses), seed=42, time_step=.05, num_beams=17, **kwargs)
    sim.set_map(str(path), ".png", map_data=load_map(MapLoader(), path))
    sim.reset(np.asarray(poses, dtype=np.float64))
    for agent, velocity in zip(sim.agents, velocities):
        if agent.nonlinear:
            agent._physics.reset(pose=agent.state[[0, 1, 4]], velocity=velocity,
                                 wheel_speed=rolling_speed(agent, velocity[0]))
            agent._sync_physics_view()
        else:
            agent.state[3] = velocity[0]
    return sim


def actions_for(sim):
    return np.array([[0., rolling_speed(agent, agent.body_velocity[0])
                     if agent.nonlinear else agent.state[3]] for agent in sim.agents])
