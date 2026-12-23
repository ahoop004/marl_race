"""Behavioral v4 controls, spawn-relative laps and matched selection panels."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from application.configuration import validate_experiment_scenario
from core.scenario import load_and_expand_scenario
from core.task_builder import create_race_task
from env.map_schedule import MapScheduler
from env.rolling import RelativeLap, reference_times, rolling_pose
from marl_race.execution.resources import training_cpus
from metrics.racing_eval import section_means, section_totals
from training.configuration import CollectionConfig
from training.evaluation_config import evaluation_scenario, resolve_evaluation_protocol
from utils.centerline import prepare_centerline_geometry, project_to_centerline
from wrappers.rewards.composer import RewardComposer


def scenario(name, *overrides):
    return load_and_expand_scenario(f"configs/scenarios/ppo_behavioral_{name}.yaml", overrides=list(overrides))


def test_behavioral_run_defaults(monkeypatch):
    monkeypatch.setattr("hierarchical.behavioral.load_bank", lambda path, seed: {"skills": [], "h1_steps": 1597440})
    for name in ("p0", "p1", "p2", "section", "h1"):
        cfg = scenario(name, "experiment.seed=43")
        assert cfg["wandb"]["project"] == "marl-behavioral-v4"
        assert cfg["wandb"]["group"] == cfg["launch"]["wandb_group"] == "ppo-behavioral-v4"
        assert cfg["paths"]["output_root"].endswith("/outputs/ppo-behavioral-v4")
        root = f"{cfg['paths']['output_root']}/seed-43"
        assert cfg["checkpoint"]["milestones"] == ([1843200] if name in ("p0", "p1") else [])
        if name in ("p2", "h1"):
            assert cfg["experiment"]["total_steps"] == (1597440 if name == "h1" else 6144000)
            assert [len(cfg["maps"][k]) for k in ("train", "selection", "final_test")] == [32, 12, 12]
            assert resolve_evaluation_protocol(cfg, "selection")["map_bundles"] == cfg["maps"]["selection"]
            assert resolve_evaluation_protocol(cfg, "final")["episodes"] == 36
        if name == "section":
            assert cfg["paths"]["pretrained_checkpoint"] == f"{root}/P0/train/step_1843200.pt"
        if name == "h1":
            h = cfg["hierarchical"]
            assert h["behavioral_manifest"] == f"{root}/bank-P0/manifest.json"
            assert (h["gamma"], h["interval"], h["rollout_ll_steps"]) == (0.9995, 5, 61440)
            assert cfg["training_defaults"]["minibatches"] == 12
    cfg = scenario("section", "experiment.seed=44", "experiment.backbone=P1")
    assert cfg["experiment"]["checkpoint"].endswith("/seed-44/P1/train/step_1843200.pt")
    cfg = scenario("h1", "experiment.seed=44", "experiment.backbone=P1")
    assert cfg["hierarchical"]["behavioral_manifest"].endswith("/seed-44/bank-P1/manifest.json")


def test_matched_profiles():
    configs = [
        scenario("p0"),
        scenario("p1"),
        *(scenario("section", f"environment.section.skill={s}") for s in "ABSTR"),
    ]
    for i, cfg in enumerate(configs):
        validate_experiment_scenario(cfg)
        env, exp, params = (
            cfg["environment"],
            cfg["experiment"],
            cfg["training_defaults"],
        )
        assert cfg["agents"]["car_0"]["observation"] == configs[0]["agents"]["car_0"]["observation"]
        assert cfg["network"] == configs[0]["network"]
        assert env["lidar_beams"] == 108 and env["track_preview"] == {
            "points": 20,
            "spacing": 0.5,
            "geometry_spacing": 0.3,
        }
        assert not cfg["hierarchical"]["preview"]["enabled"]
        wheel = env["vehicle_params"]["wheel_actuators"]
        assert wheel["wheel_speed_max"] * wheel["wheel_radius"] == pytest.approx(9.28)
        assert params["learning_rate"] == (0.0003 if i < 2 else 0.0001)
        assert params["lr_schedule"] == "constant"
        assert params["ent_coef"] == (0.01 if i < 2 else 0)
        assert params["gamma"] == (0.9995 if i < 2 else 0.999)
        assert params["gae_lambda"] == (0.99 if i < 2 else 0.95)
        layout = CollectionConfig.resolve(exp)
        assert (
            layout.workers,
            layout.slots,
            training_cpus(cfg, layout.workers, layout.envs_per_worker),
        ) == (24, 192, 30)
        assert layout.effective_frames(params["frames_per_batch"]) == 6144
        assert params["n_steps"] == 61440 == 60 * params["batch_size"]
        assert exp["total_steps"] == [100, 100, 10, 10, 4, 14, 6][i] * 61440
        assert cfg["evaluation"]["every_steps"] % 61440 == 0


def test_local_epochs_and_selection_subset():
    cfg = scenario("p1")
    maps = cfg["maps"]
    assert [len(maps[k]) for k in ("train", "selection", "final_test")] == [364, 92, 89]
    assert len(set(maps["train"] + maps["selection"] + maps["final_test"])) == 545
    assert maps["train"] == [b for b in maps["available"] if b in maps["train"]]
    panel = resolve_evaluation_protocol(cfg, "selection")
    selected = panel["map_bundles"]
    assert len(set(selected)) == 24 and set(selected) <= set(maps["selection"])
    assert Counter(b.split("/")[0] for b in selected) == {
        "speed": 2,
        "braking": 2,
        "sweeper": 2,
        "hairpin": 2,
        "chicane": 2,
        "precision": 2,
        "sequence": 2,
        "composite": 2,
        "round3": 4,
        "round4": 4,
    }
    assert resolve_evaluation_protocol(cfg, "final")["episodes"] == 267
    assert not evaluation_scenario(cfg, panel)["environment"]["epoch_shuffle"]

    def stream(seed, state=None):
        scheduler = MapScheduler(cfg["environment"], rng=np.random.default_rng(seed))
        scheduler.training_stream(seed, state=state)
        return scheduler

    def draw(scheduler, n):
        result = []
        for seed in range(n):
            scheduler.reseed(np.random.default_rng(seed))
            result.append(scheduler.select_next_bundle("train"))
        return result

    scheduler = stream(42)
    first = draw(scheduler, 364)
    assert set(first) == set(maps["train"]) and first != draw(stream(43), 364)
    prefix = draw(scheduler, 23)
    restored = stream(42, scheduler.training_state())
    rest = draw(scheduler, 341)
    assert rest == draw(restored, 341) and set(prefix + rest) == set(first)


def test_periodic_reference(tmp_path):
    bundle = tmp_path / "track.yaml"
    (tmp_path / "track_difficulty.csv").write_text(
        "s_m,x,y,k,w,feasible_speed_mps\n0,0,0,0,1,2\n2,0,0,0,1,4\n6,0,0,0,1,4\n"
    )
    lap = RelativeLap(scenario("p0")["environment"]["lap_counting"]["relative"])
    lap.length = 8.0
    lap.profile = reference_times(bundle, lap.length)
    assert lap.profile is reference_times(bundle, lap.length)
    lap.reference = lap.profile[1][-1]
    assert lap.reference == 2.5
    assert lap.time_at(4.0) == 1.25
    assert lap.time_at(9.0) - lap.time_at(7.0) == 0.75
    assert lap.time_at(-1.0) - lap.time_at(1.0) == -0.75


@pytest.mark.parametrize("direction", [-1, 1])
def test_signed_circuit_and_jump_rejection(direction):
    lap = RelativeLap(scenario("p0")["environment"]["lap_counting"]["relative"])
    angles = direction * np.linspace(0, 2 * np.pi, 128, endpoint=False)
    geometry = prepare_centerline_geometry(np.column_stack((np.cos(angles), np.sin(angles))))
    lap.length = geometry.total_length
    tick = lap.length / 40
    lap.distance, lap.s, lap.speed = 0.0, lap.length - tick / 2, tick / 0.05
    lap.profile = (np.array([0, lap.length]), np.array([0, 2.0]))
    lap.reference, lap.spawn_s = 2.0, lap.s
    lap.tau = initial = lap.time_at(lap.spawn_s)
    lap.xy = rolling_pose(geometry, lap.s, 0, 0)[:2]
    car = SimpleNamespace(body_velocity=(lap.speed, 0.0))

    def move(ds, teleport=False):
        pose = rolling_pose(geometry, lap.s + ds, 0, 0)
        projection = project_to_centerline(geometry, pose[:2], pose[2])
        car.physics_state = pose if teleport or abs(ds) <= 2 * tick else lap.xy
        return lap.advance({"s": projection.arc_length}, car, 0.05)

    assert not move(tick) and lap.s < tick
    assert lap.tau - initial == pytest.approx(0.05)
    assert not move(-tick) and lap.distance == pytest.approx(0)
    assert not move(3.0) and not move(3.0, teleport=True) and lap.distance == pytest.approx(0)
    assert lap.tau == pytest.approx(initial)
    assert not any(move(tick) for _ in range(39))
    assert move(tick * 1.1) and lap.distance == lap.length
    assert lap.tau - initial == pytest.approx(lap.reference)


def test_relative_lap_boundaries():
    from core.provenance import behavior_contracts
    from env.rolling import RELATIVE_LAP_VERSION

    cfg = scenario("p0")
    assert behavior_contracts(cfg)["relative_lap_version"] == RELATIVE_LAP_VERSION
    task = create_race_task(cfg)
    try:
        env = task.env
        # Leave a projection gap open before reset. A new spawn must discard it.
        task.reset(seed=11)
        lap = env.relative_lap
        assert not lap.advance({"s": lap.s + 1}, env.sim.agents[0], env.timestep)
        assert lap._projection_xy is not None
        for seed, reason, terminal in [
            (17, "race_complete", 2),
            (22, "timeout", -1),
            (28, "time_limit", 0),
        ]:
            task.reset(seed=seed)
            lap = env.relative_lap
            assert lap._projection_xy is None
            assert lap.spawn_s == env._last_centerline_facts["car_0"]["s"]
            assert lap.timeout == max(15.0, 5 * lap.reference)
            if terminal == 2:
                lap.distance = lap.length - 0.001
                lap.tau = lap.time_at(lap.spawn_s + lap.distance)
            elif terminal == -1:
                lap.timeout = env.timestep
            else:
                env.max_steps = 1
            d = task.step({"car_0": np.zeros(2, np.float32)}).decisions["car_0"]
            assert d.info["terminal_reason"] == reason
            assert d.truncated == (terminal == 0) and d.terminated != d.truncated
            delta = d.info["centerline"]["reference_delta_s"]
            assert delta > 0
            shaping = (2 * delta - 0.75 * 0.05) / np.sqrt(40 * lap.reference)
            assert d.individual_reward == pytest.approx(shaping + terminal + (0.75 if terminal == 2 else 0))
            assert d.info["lap_time_steps"] == (1 if terminal == 2 else None)
    finally:
        task.close()
    for failure in ("boundary_event", "collision_event"):
        reward = RewardComposer.from_config(cfg["reward"])
        info = {
            failure: True,
            "race_completed": True,
            "lap_crossed": True,
            "centerline": {"reference_delta_s": -0.01, "reference_lap_s": 10.0},
        }
        context = {"done": True, "info": info, "timestep": 0.05, "track_length": 100.0}
        shaping = (-0.02 - 0.75 * 0.05) / 20
        assert reward.compute(context)[0] == pytest.approx(-2 + shaping)
        assert reward.compute(context)[0] == pytest.approx(shaping)


@pytest.mark.parametrize("ticks,reason", [(1, "timeout"), (2, "race_complete")])
def test_relative_lap_dropout_at_deadline(monkeypatch, ticks, reason):
    task = create_race_task(scenario("p0"))
    try:
        task.reset(seed=17)
        lap = task.env.relative_lap
        # A rolling start travels about 0.10 m per tick. Only the recovered
        # two-tick displacement can reach this finish before the deadline.
        lap.distance = lap.length - 0.15
        lap.tau = lap.time_at(lap.spawn_s + lap.distance)
        lap.timeout = ticks * task.env.timestep
        advance = lap.advance

        def dropout(facts, car, dt):
            facts["s"] += 1.0
            return advance(facts, car, dt)

        action = {"car_0": np.zeros(2, np.float32)}
        with monkeypatch.context() as patch:
            patch.setattr(lap, "advance", dropout)
            decision = task.step(action).decisions["car_0"]
        assert decision.info["centerline"]["reference_delta_s"] == 0
        if ticks == 2:
            assert not decision.terminated and not decision.truncated
            decision = task.step(action).decisions["car_0"]
            assert lap.distance == lap.length
        assert decision.info["terminal_reason"] == reason
    finally:
        task.close()


@pytest.mark.parametrize("name", ["p0", "p1"])
def test_stalled_lap_penalty_only_in_training(name):
    cfg = scenario(name)
    task = create_race_task(cfg)
    try:
        task.reset(seed=42)
        for _ in range(150):
            d = task.step({"car_0": np.array([0, -1], np.float32)}).decisions["car_0"]
            if d.terminated or d.truncated:
                break
        assert d.truncated and d.info["terminal_reason"] == "no_progress"
        assert d.reward_components["terminal/timeout"] == -1.0
    finally:
        task.close()

    panel = resolve_evaluation_protocol(cfg, "selection")
    task = create_race_task(evaluation_scenario(cfg, panel), mode="eval")
    try:
        assert task.env.lifecycle._no_progress_timeout == 0
    finally:
        task.close()


def test_multiple_handoff_failures():
    row = {
        "exit_s": 1.0,
        "invalid_spawn_count": 2,
        "normalized_progress": 1.0,
        "terminal_reason": "invalid_handoff",
        "criteria": {"checks": {"speed": False, "minimum_ratio": False, "heading": True}},
    }
    totals = section_totals(row)
    totals.update(section_totals(dict(row, terminal_reason="collision", criteria=None)))
    summary = section_means(totals)
    assert summary["handoff_evaluated"] == 1
    assert summary["handoff_failure_counts"] == {
        "speed": 1,
        "minimum_ratio": 1,
        "maximum_ratio": 0,
        "heading": 0,
        "sideslip": 0,
    }


def test_behavioral_preview_geometry_and_contract():
    from hierarchical.selectors import PreviewGeometrySelector
    from utils.track_preview import TrackPreviewGeometry

    cfg = scenario("p1")
    task = create_race_task(cfg)
    try:
        snapshot = task.reset(seed=42)
        env = task.env
        position = env.get_agent_state("car_0").pose[:2]
        geometry = env._track_preview_geometry
        reference = TrackPreviewGeometry.build(env.centerline_points, env.walls, spacing=0.3)
        np.testing.assert_array_equal(geometry.curvature, reference.curvature)
        np.testing.assert_array_equal(geometry.width, reference.width)
        expected = reference.preview(position, 20, spacing=0.5)
        obs = snapshot.observations["car_0"]
        assert obs.shape == (158,)
        np.testing.assert_array_equal(obs[-40:-20], expected["curvature"])
        np.testing.assert_array_equal(obs[-20:], expected["width"])
        contract = task.spec.observation_contracts["car_0"]
        assert contract["track_preview"] == cfg["environment"]["track_preview"]

        for kind in ("learned", "preview_geometry"):
            hierarchy = load_and_expand_scenario(
                "configs/scenarios/ppo_hierarchical.yaml",
                overrides=["+preview=behavioral", f"hierarchical.selector.type={kind}"],
            )
            assert hierarchy["environment"]["track_preview"] == contract["track_preview"]
            assert not hierarchy["hierarchical"]["preview"]["enabled"]
        h = hierarchy["hierarchical"]
        selector = PreviewGeometrySelector(h["bank"]["skills"], h["selector"]["preview_geometry"])
        selector.select(geometry=geometry, position=position, speed=9.28)
        features = selector.last_diagnostics["features"]
        assert features["preview_distance_m"] == 10 and features["sample_spacing_m"] == 0.5
    finally:
        task.close()


def test_behavioral_handoff_plateau(tmp_path):
    from training.hooks import EvaluationCheckpointHook

    cfg = scenario("section")
    cadence = cfg["evaluation"]["every_steps"]
    assert cadence == 61440
    trainer = SimpleNamespace(early_stopping_reason=None)

    def make_hook():
        hook = EvaluationCheckpointHook(None, tmp_path, None, 1, configuration=cfg, selection_strategy="handoff")
        hook.bind_trainer(trainer)
        return hook

    hook = make_hook()

    def observe(update, seconds, success=0.95):
        # The evaluator is one update behind collection.
        hook._environment_steps = (update + 1) * cadence
        hook._check_plateau({
            "environment_steps": update * cadence,
            "handoff_success_rate": success,
            "successful_traversal_time_s": seconds,
        })

    for i in range(1, 5):
        observe(i, 10)
    assert trainer.early_stopping_reason is None
    observe(5, 9.9)  # Exactly 1% improvement.
    assert trainer.early_stopping_reason is None
    observe(6, 9.9, 0.94)
    observe(7, 9.9)
    observe(8, 9.9)
    assert trainer.early_stopping_reason is None
    observe(9, 9.9)
    assert trainer.early_stopping_reason is None  # Last update was already collected.
    hook = make_hook()
    for i in range(3, 6):
        observe(i, 10)
    assert trainer.early_stopping_reason == "handoff_plateau"
    assert hook._environment_steps == 6 * cadence
    cfg["evaluation"]["early_stopping"]["enabled"] = False
    trainer.early_stopping_reason = None
    for i in range(6, 9):
        observe(i, 10)
    assert trainer.early_stopping_reason is None


def test_behavioral_transfer_and_collection_limit():
    from hierarchical.behavioral import bank_budget
    from training.on_policy import OnPolicyTrainer

    budget = scenario("p0")["behavioral"]
    skills = [{"consumed_steps": s} for s in [1843200, 614400, 614400, 245760, 860160, 368640]]
    allocation = bank_budget(budget, skills)
    assert allocation == {"prior_steps": 4546560, "h1_steps": 1597440, "transferred_h1_steps": 0}
    skills[1]["consumed_steps"] = 368640
    allocation = bank_budget(budget, skills)
    assert allocation["transferred_h1_steps"] == 245760
    trainer = SimpleNamespace(continual=None, total_steps=allocation["h1_steps"], early_stopping_reason=None,
                              _max_collection_steps=384 * 5, collected_steps=allocation["h1_steps"] - 1920)
    assert not OnPolicyTrainer.budget_reached(trainer)
    trainer.collected_steps += 1801
    assert OnPolicyTrainer.budget_reached(trainer)
    assert trainer.collected_steps + allocation["prior_steps"] == 6144000 - 119


def test_milestone_and_specialist_source(tmp_path, monkeypatch):
    import json

    from hierarchical.behavioral import short_checkpoint, training_allocation

    cfg = scenario("section", f"paths.output_root={tmp_path}", "experiment.backbone=P1")
    path = tmp_path / "seed-42/P1/train/step_1843200.pt"
    assert training_allocation(cfg, path) == (1843200, 0)
    with pytest.raises(ValueError, match="milestone"):
        training_allocation(cfg, path.with_name("best.pt"))

    path.parent.mkdir(parents=True)
    (path.parent / "config_snapshot.json").write_text(json.dumps({"config": cfg}))
    progress = {"environment_steps": 1843200}

    def read(file, **kwargs):
        assert file == path
        return {"metadata": {"progress": progress}}

    monkeypatch.setattr("agents.common.checkpoints.read_checkpoint", read)
    assert short_checkpoint(path.parent)[0] == path
    progress["environment_steps"] += 61440
    with pytest.raises(ValueError, match="exactly"):
        short_checkpoint(path.parent)


def test_delayed_selection_charges_executed_steps_and_recovers(tmp_path):
    from support.ppo import Capture, trainer

    from agents.common.checkpoints import checkpoint_sha256, read_checkpoint
    from training.hooks import CheckpointHook, EvaluationCheckpointHook

    class Delayed:
        def snapshot(self, version):
            return tmp_path / f"{version}.pt"

        def start(self, version):
            pass

        def result(self, version, *, wait):
            if wait:  # Force two evaluations to queue before reporting the oldest.
                return {
                    "evaluation_started_unix": 0.0,
                    "snapshot_sha256": checkpoint_sha256(self.snapshot(version)),
                    "handoff_success_rate": 1.0,
                    "successful_traversal_time_s": 2.0,
                    "normalized_progress": 1.0,
                }, 1.0

        def prune(self, versions):
            pass

    cfg = scenario("section")
    cfg["experiment"]["total_steps"] = 40
    training, controller = trainer(Capture(False), n_epochs=1)
    recovery = CheckpointHook(training.agent, tmp_path)
    selection = EvaluationCheckpointHook(
        training.agent, tmp_path, None, 1, evaluate_every_steps=4, background=Delayed(),
        configuration=cfg, recovery_checkpoint=recovery, selection_strategy="handoff",
    )
    training.hooks.extend([recovery, selection])
    training.train(total_steps=40)
    assert training.early_stopping_reason == "handoff_plateau"
    assert training.collected_steps == controller.calls == 28  # Snapshot at 20, plus two pending updates.
    assert read_checkpoint(tmp_path / "best.pt")["metadata"]["progress"]["environment_steps"] == 4
    assert read_checkpoint(tmp_path / "final.pt")["metadata"]["progress"]["environment_steps"] == 28
    training.early_stopping_reason = None
    training.restore_training_state(read_checkpoint(tmp_path / "latest.pt")["training"])
    training.train(total_steps=40)
    assert training.early_stopping_reason == "handoff_plateau"
    assert controller.calls == 28
