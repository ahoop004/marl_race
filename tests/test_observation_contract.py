"""Check declared spaces against real racing observations."""
from pathlib import Path

import numpy as np
import pytest

from core.env_builder import create_environment
from core.map_selection import apply_map_split
from core.scenario import load_and_expand_scenario


ROOT = Path(__file__).resolve().parents[1]
ALL_SENSORS = (
    "lidar", "pose", "velocity", "acceleration", "angular_velocity",
    "target_pose", "target_collision", "lap", "collision",
)


def test_composer_retains_ownership_and_survives_worker_serialization():
    import pickle
    from wrappers.observations.composer import ObservationComposer
    from wrappers.observations.track import FrenetVehicleTrackComponent

    composer = ObservationComposer([FrenetVehicleTrackComponent(points=2, wheel_radius=.05)])
    raw = {"velocity": np.array([2., -1.], dtype=np.float32)}
    info = {"track_preview": {"curvature": np.array([.1, .2], dtype=np.float32),
                              "width": np.array([2., 3.], dtype=np.float32)}}
    observation = composer.wrap(raw, info)
    expected = observation.copy()
    for features, values in (("ego", expected[:10]), ("preview", expected[10:])):
        partial = ObservationComposer([FrenetVehicleTrackComponent(
            points=2, wheel_radius=.05, features=features)])
        np.testing.assert_array_equal(partial.wrap(raw, info), values, strict=True)
    restored = pickle.loads(pickle.dumps(composer))
    np.testing.assert_array_equal(restored.wrap(raw, info), expected, strict=True)
    raw["velocity"].fill(9)
    info["track_preview"]["width"].fill(8)
    composer.wrap(raw, info)
    np.testing.assert_array_equal(observation, expected, strict=True)


@pytest.fixture(params=["legacy_st", "combined_slip_st"])
def race_env(request, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PYGLET_HEADLESS", "true")
    scenario = load_and_expand_scenario(
        str(ROOT / "configs/scenarios/mappo_2v2_completion_scratch.yaml")
    )
    config = apply_map_split(scenario["environment"], scenario["experiment"], "train")
    if request.param == "legacy_st":
        config["vehicle_params"] = {"model": "legacy_st"}
        config.pop("friction", None)
    config["max_steps"] = 3
    env = create_environment(config, scenario["agents"], seed=42)
    try:
        yield env
    finally:
        env.close()


def assert_observation_contract(env, observations):
    for agent, observation in observations.items():
        space = env.observation_space(agent)
        assert space is env.observation_spaces[agent]
        assert observation.keys() == space.spaces.keys()
        for key, spec in space.spaces.items():
            value = np.asarray(observation[key])
            assert value.shape == spec.shape, key
            assert value.dtype == spec.dtype, key
            assert np.isfinite(value).all(), key
            assert (value >= spec.low).all(), key
            assert (value <= spec.high).all(), key
        if "lidar" in observation:
            assert observation["lidar"] is observation["scans"]
        np.testing.assert_array_equal(observation["state"], env.get_global_state().vector)


@pytest.mark.parametrize("sensors", [None, ALL_SENSORS, ()], ids=["default", "all", "none"])
def test_reset_and_step_observation_contract(race_env, sensors):
    env = race_env
    if sensors is not None:
        env._agent_sensor_spec = {agent: sensors for agent in env.possible_agents}
        pose_space = env.observation_space("car_0").spaces["pose"]
        env._build_observation_spaces(
            pose_space.low[0], pose_space.high[0],
            pose_space.low[1], pose_space.high[1],
        )
    env.configure_agent_targets({"car_0": "car_1"})
    observations, _ = env.reset(seed=42)
    assert_observation_contract(env, observations)
    for _ in range(3):
        actions = {
            agent: np.asarray([0.05, 1.0], dtype=np.float32)
            for agent in env.agents
        }
        observations, _, _, truncations, _ = env.step(actions)
        assert_observation_contract(env, observations)
        for agent in actions:
            observation = observations[agent]
            assert observation["steering_reference"] == actions[agent][0]
            speed_key = "wheel_speed_reference" if env.sim.agents[0].nonlinear else "speed_reference"
            assert observation[speed_key] == actions[agent][1]
    assert not env.agents
    assert all(truncations.values())
    # The newly declared scalar spaces also support sampling.
    sample = env.observation_space("car_0").spaces["steering_reference"].sample()
    assert sample.shape == ()
    assert sample.dtype == np.float32


def test_lidar_alias_after_terminal_vehicle_removal(race_env):
    env = race_env
    # Use the supported terminal-car removal path, which refreshes scans
    # after observation assembly when a collision removes an obstacle.
    from env.state_buffer import TerminalAgentConfig

    env._terminal_controller.config = TerminalAgentConfig.from_mapping({
        "remove_after_clearance": True,
        "finish_clearance_steps": 0,
        "crash_clearance_steps": 0,
    })
    env.reset(seed=42)
    poses = np.stack([env.get_agent_state(agent).pose for agent in env.possible_agents])
    poses[2] = poses[0]
    env.reset(seed=42, options={"poses": poses})
    observations, _, terminations, _, infos = env.step({
        agent: np.zeros(2, dtype=np.float32) for agent in env.agents
    })
    assert terminations["car_0"] and terminations["car_2"]
    assert not env.sim.collidable_mask[0]
    assert_observation_contract(env, observations)
    for aid, info in infos.items():
        for neighbor in info.get("frenet_neighbors", []):
            assert env.sim.collidable_mask[env.possible_agents.index(neighbor["agent_id"])]
        np.testing.assert_allclose(observations[aid]["velocity"], env.get_agent_state(aid).velocity)


def test_render_frame_handles_resize_before_following_agents(race_env, monkeypatch):
    from importlib import import_module
    from unittest.mock import Mock

    env = race_env
    env.render_mode = "human"
    assert env.render() is None and env.renderer is None  # headless
    env._headless = False
    env._collect_render_data = True
    env.configure_agent_targets({"car_0": "car_1"})
    env.configure_reward_ring({"preferred_radius": 5, "outer_tolerance": 5, "inner_tolerance": 5},
                              agent_id="car_0")
    env.reset(seed=42)
    calls = []
    renderer = Mock(spec=["dispatch_events", "update_obs", "on_draw", "flip", "close"])
    renderer.dispatch_events.side_effect = lambda: calls.append("resize")
    renderer.update_obs.side_effect = lambda obs: calls.append(obs["car_0"]["relative"]["in_ring"])
    renderer.on_draw.side_effect = lambda: calls.append("draw")
    env.renderer = renderer
    monkeypatch.setattr(import_module("env.RaceEnv"), "_load_pyglet", lambda: object())

    def callback(window):
        calls.append(window)

    env.add_render_callback(callback)
    env.add_render_callback(callback)
    env.render()
    assert calls == ["resize", True, renderer, "draw"]
    env.clear_render_callbacks()
    calls.clear()
    env.render()
    assert calls == ["resize", True, "draw"]
