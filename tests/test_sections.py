"""Behavioral section inventory, combined-slip starts and episode accounting."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from core.scenario import load_and_expand_scenario
from core.task_builder import create_race_task
from env.sections import Profile, extension, handoff, inventory

SCENARIO = "configs/scenarios/ppo_section_lora.yaml"
SKILLS = "ABSTR"


def test_inventory_and_sampling():
    cfg = load_and_expand_scenario(SCENARIO)
    bank = inventory(cfg["environment"]["section"]["manifest"])
    counts = Counter((m["split"], s["skill"]) for m, s in bank.ids.values())
    for split, n, expected in (
        ("train", 364, [3362, 2866, 367, 417, 641]),
        ("selection", 92, [826, 712, 112, 108, 147]),
        ("final_test", 89, [782, 670, 96, 91, 151]),
    ):
        paths = {k for k, m in bank.maps.items() if m["split"] == split}
        assert paths == set(cfg["maps"][split]) and len(paths) == n
        assert [counts[split, skill] for skill in SKILLS] == expected

    def draw(seed):
        rng = np.random.default_rng(seed)
        return [bank.sample(rng, "train", "R")[1]["section_id"] for _ in range(20)]

    assert draw(42) == draw(42) != draw(43)
    with pytest.raises(ValueError):
        bank.sample(None, "selection", "R", draw(42)[0])


@pytest.mark.slow
def test_installed_assets():
    bank = inventory(Path("maps/skills/behavioral_sections.json"))
    for path in bank.maps:
        bank.assets(path)


@pytest.mark.slow
@pytest.mark.parametrize("skill", SKILLS)
@pytest.mark.parametrize("scenario", [SCENARIO, "configs/scenarios/ppo_behavioral_section.yaml"])
def test_rolling_starts(skill, scenario):
    cfg = load_and_expand_scenario(scenario, overrides=[f"environment.section.skill={skill}"])
    task = create_race_task(cfg)
    env = task.env
    car, episode = env.sim.agents[0], env.section
    coverage, rejected, changes = set(), Counter(), []
    resampled = 0
    try:
        for seed in range(100):
            snap = task.reset(seed=seed)
            assert np.isfinite(snap.observations["car_0"]).all()
            assert not env.collisions[0]
            rejected.update(episode.rejected)
            resampled += bool(episode.rejected)
            m, s = episode.inventory.ids[episode.target["section_id"]]
            coverage.update([m["winding"], s["direction"], s["severity_bin"]])
            state = car.physics_state.copy()
            speed, lateral, yaw, steer, wheel = state[3:]
            a = env.params["wheel_actuators"]
            curvature = np.tan(steer) / (env.params["lf"] + env.params["lr"])
            assert curvature == pytest.approx(episode.profile.at(episode.spawn_s, episode.profile.curvature))
            assert episode.timeout == max(2.0, 3 * episode.reference)
            np.testing.assert_allclose([speed, lateral, yaw], [wheel * a["wheel_radius"], 0, speed * curvature])
            np.testing.assert_allclose(car.control_reference, [steer, wheel])
            np.testing.assert_allclose(env._last_control_commands[0], [steer, wheel])
            np.testing.assert_allclose([env.linear_vels_x_prev[0], env.angular_vels_prev[0]], [speed, yaw])
            action = np.array([steer / a["steering_max"], 0], dtype=np.float32)
            step = task.step({"car_0": action})
            np.testing.assert_allclose(car.control_reference, [steer, wheel], atol=1e-6)
            assert np.isfinite(step.decisions["car_0"].individual_reward)
            changes.append(abs(car.physics_state[3:6] - state[3:6]))
        print(
            skill,
            len(changes),
            rejected,
            resampled,
            coverage,
            "p95/max |Δvx, Δvy, Δyaw_rate|",
            np.percentile(changes, [95, 100], axis=0),
        )
        assert {"cw", "ccw", "low", "medium", "high"} <= coverage
        if skill in "STR":
            assert {"left", "right"} <= coverage
    finally:
        task.close()


def test_periodic_profile_and_neighbor_clipping():
    p = Profile(10.0, np.array([[0, 0, 2, 2], [5, 0, 2, 4]]))
    assert p.at(-1.0, p.speed) == pytest.approx(2.4)
    assert p.duration(9.0, 2.0) == pytest.approx(1 / 2 + 1 / 2.4)
    with pytest.raises(ValueError):
        p.duration(0, 11)
    target = {"section_id": "a", "skill": "A", "start_m": 9.0, "length_m": 2.0}
    following = {"section_id": "b", "skill": "B", "start_m": 1.4, "length_m": 0.6}
    m = {"length_m": 10.0, "sections": [target, following]}
    assert extension(m, target, 1.0) == pytest.approx(0.4)
    target["skill"] = "R"
    assert extension(m, target, 2.0) == pytest.approx(0.7)
    following["start_m"] = 0.5
    assert extension(m, target, 2.0) == 0


def test_crossings_reward_safety_and_handoff():
    from types import SimpleNamespace

    from env.sections import SectionEpisode
    from training.hooks import EvaluationCheckpointHook

    cfg = load_and_expand_scenario(SCENARIO)["environment"]["section"]
    car = SimpleNamespace(body_velocity=(4.0, 0.0))
    env = SimpleNamespace(timestep=0.1, sim=SimpleNamespace(agents=[car]))

    def episode():
        e = SectionEpisode.__new__(SectionEpisode)
        e.cfg, e.skill, e.limit = cfg, "A", 8.0
        e.target = {"start_m": 9.9}
        e.profile = Profile(10.0, np.array([[0, 0, 2, 4], [5, 0, 2, 4]]))
        e.initial = e.peak = e.x = -0.2
        e.s, e.end, e.goal, e.distance = 9.7, 0.4, 0.6, 0.8
        e.previous = (0.0, 0.0, 4.0, 0.0, 0.0)
        e.reference, e.timeout, e.progress, e.elapsed = 0.2, 2.0, 0.0, 0.0
        e.entry = e.exit = e.arrival = e.reason = None
        return e

    def move(e, distance, collision=False, boundary=False):
        car.physics_state = [distance, 0.0]
        return e.advance(
            env,
            {
                "centerline": {"s": (9.7 + distance) % 10, "heading_error": 0.0, "vs": car.body_velocity[0]},
                "track_limits": {"exceeded": boundary},
            },
            collision,
        )

    for collision, boundary, reason, bonus in (
        (False, False, "success", 2),
        (True, True, "collision", -2),
        (False, True, "track_boundary", -2),
    ):
        e = episode()
        reward = move(e, 0.4) + move(e, 0.81, collision, boundary)
        assert e.reason == reason and reward == pytest.approx(0.9 + bonus)
        assert (e.entry, e.exit, e.arrival) == pytest.approx((0.05, 0.1 + 0.1 * 0.2 / 0.41, 0.1 + 0.1 * 0.4 / 0.41))
    e = episode()
    move(e, 0.4)
    assert move(e, 0.3) == pytest.approx(-0.1 / 0.8 - 0.05 - 2) and e.reason == "reverse"
    e = episode()
    move(e, 0.4)
    car.body_velocity = (1.0, 0.0)
    assert move(e, 0.81) == pytest.approx(0.5 - 0.05 - 1)
    assert e.exit and e.arrival and e.reason == "invalid_handoff"
    car.body_velocity = (4.0, 0.0)
    e = episode()
    move(e, 3.0)
    assert e.progress == 0 and e.reason == "reverse"
    for vx, vy, heading in ((3.0, 0.0, 0.0), (4.0, 2.0, 0.0), (4.0, 0.0, 0.5), (5.0, 0.0, 0.0)):
        assert not all(handoff(cfg["handoff"], "A", heading, vx, vy, 4.0, 8.0)["checks"].values())
    score = EvaluationCheckpointHook.selection_score
    summary = {"handoff_success_rate": 0.5, "normalized_progress": 0.8, "successful_traversal_time_s": 2.0}
    assert score(summary, "handoff") == (0.5, -2.0, 0.8)
    assert score(dict(summary, successful_traversal_time_s=None), "handoff") == (0.5, -np.inf, 0.8)

    e = episode()
    e.cfg = load_and_expand_scenario("configs/scenarios/ppo_behavioral_section.yaml")["environment"]["section"]
    car.body_velocity = (4.0, 0.0)
    # Revisit 5 mm without triggering the 1 cm reverse termination.
    total = sum(move(e, d) for d in (0.4, 0.395, 0.4, 0.81))
    assert total == pytest.approx(1 - 0.5 * e.elapsed / e.reference + 0.5 + 2)


def test_specialist_objectives_and_periodic_braking():
    from types import SimpleNamespace

    from env.sections import SectionEpisode

    cfg = load_and_expand_scenario("configs/scenarios/ppo_behavioral_section.yaml")
    sec = SectionEpisode(dict(cfg["environment"], n_agents=1))
    # A 2 m/s restriction one metre after the seam limits the speed at s=9.
    sec.profile = Profile(10.0, np.array([[0, -0.5, 2, 8], [1, -0.5, 2, 2], [9, -0.5, 2, 8]]))
    sec.s, sec.limit, sec.x, sec.end = 9.0, 9.28, 0.0, 2.0
    car = SimpleNamespace(body_velocity=(4.0, 0.0), physics_state=[0, 0, 0, 4, 0, -2])
    facts = {"vs": 4.0, "heading_error": 0.0}

    def quality(skill):
        sec.skill = skill
        sec.prepare_quality()
        return sec.quality(facts, car, 1.0)

    assert quality("A") == pytest.approx(0.6)
    brake = 1 - ((4 / np.sqrt(24) - 1) / 0.4) ** 2
    assert quality("B") == pytest.approx(0.85 * brake + 0.15)
    assert quality("S") == pytest.approx(0.75 * 0.5 + 0.15)
    entry = quality("T")
    assert entry == pytest.approx(0.70 * brake + 0.30)
    sec.x = 1.5
    assert quality("T") == pytest.approx((entry + 0.75 * 0.5 + 0.25) / 2)
    assert quality("R") == pytest.approx(0.70)
    car.physics_state[5] = 2
    assert quality("R") == pytest.approx(0.45)


def test_approach_crosses_actual_finish_gate():
    # No installed core crosses the seam. Extend only this trial's approach.
    cfg = load_and_expand_scenario(SCENARIO, overrides=[
        "environment.section.skill=B", "environment.section.approach_m.B=[7,7]",
        "environment.section.rolling.lateral_fraction=0", "environment.section.rolling.heading_deg=0",
    ])
    task = create_race_task(cfg)
    try:
        task.reset(seed=42, options={"section_id": "advanced_composite_18:B:annotation_0011"})
        e = task.env.section
        assert e.spawn_s < 0
        for _ in range(25):
            task.step({"car_0": np.zeros(2, np.float32)})
            if e.entry is not None:
                break
        assert e.entry and e.s < 6 and not task.episode_done
    finally:
        task.close()


def test_fixed_selection_timeout_repeat_and_final_isolation():
    from training.evaluation_config import (
        evaluation_scenario,
        resolve_evaluation_protocol,
    )

    cfg = load_and_expand_scenario(SCENARIO)
    cfg["environment"]["action_repeat"] = 4
    cfg["environment"]["section"]["timeout"] = {"minimum_s": 0.09, "multiplier": 0.01}
    for name, split in (("selection", "selection"), ("final", "final_test")):
        task = create_race_task(evaluation_scenario(cfg, resolve_evaluation_protocol(cfg, name)), mode="eval")
        try:
            e = task.env.section
            key = next(k for k, (m, s) in e.inventory.ids.items() if m["split"] == split and s["skill"] == "A")
            first = task.reset(seed=7, options={"section_id": key})
            again = task.reset(seed=7, options={"section_id": key})
            np.testing.assert_array_equal(first.observations["car_0"], again.observations["car_0"])
            assert e.timeout == 0.09
            step = task.step({"car_0": np.zeros(2, np.float32)})
            d = step.decisions["car_0"]
            assert step.after.physics_steps == 2 and d.terminated and not d.truncated
            assert d.info["terminal_reason"] == "timeout"
            assert d.individual_reward == pytest.approx(e.progress - 0.01 / e.reference - 1)
        finally:
            task.close()


@pytest.mark.slow
@pytest.mark.parametrize("skill", SKILLS)
def test_section_ppo(tmp_path, skill):
    import os
    import subprocess
    import sys

    import torch

    from agents.common.checkpoints import read_checkpoint
    from training.algorithms import create_learner, learner_params
    from training.selection import verify_selected_checkpoint

    overrides = [
        f"environment.section.skill={skill}",
        "execution.params.device=cpu",
        "algorithm.params.n_steps=64",
        "algorithm.params.batch_size=32",
        "algorithm.params.n_epochs=1",
        "evaluation.every_steps=64",
        "evaluation.episodes=3",
    ]
    cmd = [sys.executable, "run.py", "--scenario", SCENARIO, "--quiet", "--total-steps", "64",
           "--run-id", skill, "--output-dir", str(tmp_path), *overrides]
    subprocess.run(cmd, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    cfg = load_and_expand_scenario(SCENARIO, overrides=overrides)
    best = read_checkpoint(tmp_path / "best.pt")
    meta = best["metadata"]
    verify_selected_checkpoint(tmp_path, {**cfg, "_launch": {"run_id": skill}})
    assert meta["provenance"]["behavior_contracts"]["section"]["skill"] == skill
    assert meta["progress"]["optimizer_steps"] == 2
    assert sum(meta["selection"]["terminal_reason_counts"].values()) == 3
    assert "handoff_success_rate" in (tmp_path / "update_metrics.csv").read_text()
    task = create_race_task(cfg)
    try:
        learner = create_learner("ppo", task.spec, learner_params(cfg, task.spec, "ppo"))
        learner.initialize_from_checkpoint(cfg["adaptation"]["checkpoint"], scope="actor_and_critic")
        before = {k: v.clone() for k, v in learner.actor.state_dict().items()}
        learner.resume_training(tmp_path / "latest.pt")
        after = learner.actor.state_dict()
        assert all(torch.isfinite(v).all() and torch.equal(v, best["models"]["actor"][k]) for k, v in after.items())
        assert all(torch.equal(v, before[k]) for k, v in after.items() if not k.startswith("adapters."))
        assert any(not torch.equal(v, before[k]) for k, v in after.items() if k.startswith("adapters."))
        print(
            skill, meta["progress"], meta["selection"]["selection_score"], meta["selection"]["terminal_reason_counts"]
        )
    finally:
        task.close()
