"""Reporting order and identity contracts, without starting collector workers."""
import csv
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loggers.csv_logger import CSVLogger
from loggers.metric_policy import MetricPolicy, TrainingLogPolicy
from loggers.wandb_logger import WandbLogger
from metrics.racing_eval import create_episode_facts, training_episode_totals
from tasks.specification import EpisodeLimits
from training.hooks import CheckpointHook, ConsoleHook, CSVHook, TrainingLogHook, WandbHook
from training.race_reporting import RaceTrainingReports
from support.ppo import Capture, trainer


def test_attribution_logging_is_opt_in_and_keeps_decision_axis(tmp_path):
    metrics = {"perf/boundaries/steady/replay_population_seconds": 0.1,
               "perf/workload/steady/replay_samples": 10,
               "train/environment_steps": 5, "train/policy_loss": 0.2}
    assert "perf/workload/steady/replay_samples" not in MetricPolicy().filter(metrics)
    policy = MetricPolicy(scenario={"experiment": {"measure_stages": True}})
    assert policy.filter(metrics) == metrics
    assert not MetricPolicy({"groups": {"performance": False}},
                            {"experiment": {"measure_stages": True}}).accepts("perf/workload/steady/replay_samples")
    assert not MetricPolicy({"metrics": {"train/*": True}},
                            {"experiment": {"measure_stages": True}}).accepts("perf/workload/steady/replay_samples")
    logger = CSVLogger(str(tmp_path))
    logger.log_update(metrics)
    logger.flush()
    with (tmp_path / "update_metrics.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["perf/boundaries/steady/replay_population_seconds"]) == 0.1
    assert row["perf/workload/steady/replay_samples"] == "10"
    logger.close()


def queued_episode(episode, steps, *, race=True):
    identity = dict(episode_id=f"run_ep{episode:06d}", environment_id=episode % 512,
                    environment_episode=episode // 512)
    metrics = {**identity, "episode_steps": 3, "lap_time_s": 154.,
               "train/environment_steps": steps,
               "agent_rewards": {"car_0": 3.9},
               "agent_outcomes": {"car_0": "finished"},
               "agent_terminal_reasons": {"car_0": "target_laps"}}
    if race:
        metrics["race_record"] = {
            **identity, "episode": episode, "reported_at_environment_steps": steps,
            "mean_net_progress_laps": 1., "spawn_ids": {"car_0": "spawn"},
            "agents": {"car_0": {"team": "trainable"}},
        }
    return episode, 3.9, {"outcome": "finished", "lap_count": 1}, metrics


def reports_for(hooks, *, completed=0):
    owner = SimpleNamespace(task=SimpleNamespace(possible_agents=["car_0"]),
                            agent=SimpleNamespace(), hooks=hooks,
                            call_hook=lambda hook, method, *args: getattr(hook, method)(*args))
    reports = RaceTrainingReports(owner)
    reports.completed = completed
    return reports


def dispatch(reports, episodes, *, parent=True):
    reports.pending_episodes.extend(episodes)
    reports.completed += len(episodes)
    reports.dispatch({"train/environment_steps": 999999}, parent=parent)


@pytest.mark.parametrize("race", [False, True])
def test_interleaved_ids_keep_identity_and_one_record_per_completion(tmp_path, monkeypatch, race):
    records, definitions, log_steps, messages = [], [], [], []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=lambda **kwargs: SimpleNamespace(id="existing-run", name="test", url="test"),
        define_metric=lambda *args, **kwargs: definitions.append((args, kwargs)),
        log=lambda row, **kwargs: (records.append(row), log_steps.append(kwargs)),
    ))
    wandb = WandbLogger("test", mode="online")
    csv_logger = CSVLogger(tmp_path, scenario_config={"logging": {"csv_exports": True}})
    capture = Capture(False)
    reports = reports_for([ConsoleHook(SimpleNamespace(print_info=messages.append)),
                           WandbHook(wandb), CSVHook(csv_logger), capture])
    ids = [352, 495, 17, 56, 864, 513]
    # Multiple dispatches must not reset numbering. One slot completes twice.
    dispatch(reports, [queued_episode(ep, 100 + i, race=race) for i, ep in enumerate(ids[:4])])
    dispatch(reports, [queued_episode(ep, 104 + i, race=race) for i, ep in enumerate(ids[4:])])
    reports.dispatch({})  # Empty dispatches produce no records or indices.
    csv_logger.close()

    assert reports.completed == 6
    assert [row[0] for row in capture.episodes] == ids
    assert [row[3]["episode/completion_index"] for row in capture.episodes] == list(range(6))
    assert [int(message.split()[1]) for message in messages if message.startswith("ep ")] == list(range(6))
    assert "env=352  reward=+3.90" in messages[0]
    assert [row["episode/number"] for row in records] == ids
    assert [row["episode/completion_index"] for row in records] == list(range(6))
    assert [row["episode/environment_steps"] for row in records] == list(range(100, 106))
    assert [row["episode/environment_id"] for row in records] == [ep % 512 for ep in ids]
    assert [row["episode/environment_episode"] for row in records] == [ep // 512 for ep in ids]
    assert all(row["episode/reward"] == 3.9 and row["episode/steps"] == 3
               and row["episode/completed"] == 1 and row["episode/failed"] == 0
               and row["episode/timeout"] == 0 for row in records)
    if race:
        assert all(row["episode/net_progress_laps"] == 1. for row in records)
    assert log_steps == [{"step": None}] * 6  # Let W&B manage its history step.
    assert (("episode/*",), {"step_metric": "episode/environment_steps"}) in definitions
    assert (("episode/completion_index",), {}) in definitions

    with (tmp_path / "episode_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["episode"]) for row in rows] == ids
    assert [int(row["completion_index"]) for row in rows] == list(range(6))
    assert [int(row["environment_steps"]) for row in rows] == list(range(100, 106))
    assert [int(row["environment_id"]) for row in rows] == [ep % 512 for ep in ids]
    assert [int(row["environment_episode"]) for row in rows] == [ep // 512 for ep in ids]
    assert [row["episode_id"] for row in rows] == [f"run_ep{ep:06d}" for ep in ids]
    with (tmp_path / "agent_metrics.csv").open() as stream:
        agent_rows = list(csv.DictReader(stream))
    assert [int(row["completion_index"]) for row in agent_rows] == list(range(6))
    assert [int(row["reported_at_environment_steps"]) for row in agent_rows] == list(range(100, 106))
    if race:
        races = [json.loads(line) for line in (tmp_path / "race_metrics.jsonl").read_text().splitlines()]
        assert [row["completion_index"] for row in races] == list(range(6))
        assert [row["episode_id"] for row in races] == [f"run_ep{ep:06d}" for ep in ids]


@pytest.mark.parametrize("completed", [0, 24, 9826])
@pytest.mark.parametrize("lap_completion", [False, True])
def test_summary_cadence_uses_global_completions_across_resume(completed, lap_completion):
    messages = []
    hook = ConsoleHook(SimpleNamespace(print_info=messages.append), summary_every=25,
                       lap_completion=lap_completion)
    reports = reports_for([hook], completed=completed)
    summary_indices = []
    for offset in range(50):
        # Every environment-specific ID is divisible by 25: unsuitable cadence.
        episode = queued_episode(offset * 512 * 25, offset + 1)
        episode[3]["agent_rewards"]["car_1"] = 1.
        episode[3]["agent_outcomes"]["car_1"] = "timeout"
        episode[3]["agent_terminal_reasons"]["car_1"] = "time_limit"
        before = len(messages)
        dispatch(reports, [episode])
        if any("outcomes (last" in message for message in messages[before:]):
            summary_indices.append(completed + offset)
    assert summary_indices == [index for index in range(completed, completed + 50)
                               if (index + 1) % 25 == 0]
    assert len(summary_indices) == 2
    if lap_completion:
        assert any("learner outcomes" in message and "timeout" in message for message in messages)
    else:
        assert any("car_1 outcomes" in message for message in messages)


def test_workers_forward_original_identity_without_assigning_global_index():
    capture = Capture(False)
    reports = reports_for([capture], completed=100)
    dispatch(reports, [queued_episode(352, 1), queued_episode(864, 2)], parent=False)
    assert [row[0] for row in capture.episodes] == [352, 864]
    assert all("episode/completion_index" not in row[3]
               and "completion_index" not in row[3]["race_record"] for row in capture.episodes)


def test_serial_environment_callbacks_report_sequential_completions_without_collection():
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from support.environments import zero_policy

    capture = Capture(False)
    training, _ = trainer(capture)
    env = training.env = NativeRaceTorchRLEnv(training.task)
    env.on_reset, env.on_physics_step, env.on_decision = (
        training.reports.reset, training.reports.physics, training.reports.decision)
    try:
        for _ in range(2):
            current = env.reset()
            for _ in range(3):
                result = env.step(zero_policy(current))
                current = result["next"]
            training.reports.dispatch({})
        assert [row[0] for row in capture.episodes] == [0, 1]
        assert [row[3]["episode/completion_index"] for row in capture.episodes] == [0, 1]
        assert [row[3]["environment_id"] for row in capture.episodes] == [0, 0]
        assert [row[3]["environment_episode"] for row in capture.episodes] == [0, 1]
        assert [row[3]["episode_id"] for row in capture.episodes] == ["run_ep000000", "run_ep000001"]
        assert [row[3]["train/environment_steps"] for row in capture.episodes] == [3, 6]
        assert training.reports.completed == 2 and training.reports.next_episode == 2
    finally:
        env.close()


def test_csv_append_expands_old_schema_and_keeps_original_rows(tmp_path):
    path = tmp_path / "episode_metrics.csv"
    path.write_text("episode,reward,environment_steps\n352,3.9,100\n")
    logger = CSVLogger(tmp_path, append=True)
    reports = reports_for([CSVHook(logger)], completed=9826)
    dispatch(reports, [queued_episode(864, 200, race=False)])
    logger.close()
    with path.open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames[:3] == ["episode", "reward", "environment_steps"]
        old, new = list(reader)
    assert old["episode"] == "352" and old["reward"] == "3.9"
    assert old["completion_index"] == ""
    assert new["episode"] == "864" and new["completion_index"] == "9826"


def test_checkpoint_without_completion_index_restores_reporting_progress(tmp_path):
    from agents.common.checkpoints import read_checkpoint

    original, _ = trainer(Capture(False))
    original._environment_steps, original._physics_steps, original._agent_steps = (12288000,) * 3
    original._updates, original._optimizer_steps = 30, 120000
    original.reports.completed, original.reports.next_episode = 9826, 11122
    original.total_steps, original.checkpoint_ready = 120000000, True
    state = original.checkpoint_state()
    assert "completion_index" not in state["progress"]
    path = tmp_path / "latest.pt"
    original.agent.save_checkpoint(path, training_state=state,
                                   provenance={"run_id": "run", "wandb_run_id": "existing-run"})
    saved = read_checkpoint(path)
    assert saved["schema_version"] == 1
    assert saved["metadata"]["provenance"]["wandb_run_id"] == "existing-run"
    capture = Capture(False)
    recovered, _ = trainer(capture)
    restored, _ = recovered.agent.resume_training(path)
    recovered.restore_training_state(restored)
    assert recovered.checkpoint_progress() == original.checkpoint_progress()
    assert recovered.reports.next_episode == 11122
    dispatch(recovered.reports, [queued_episode(11122, 12288001), queued_episode(11634, 12288002)])
    assert [row[3]["episode/completion_index"] for row in capture.episodes] == [9826, 9827]
    assert recovered.reports.completed == 9828
    assert [row[0] for row in capture.episodes] == [11122, 11634]
    assert recovered.agent.optimizer.param_groups[0]["lr"] == original.agent.optimizer.param_groups[0]["lr"]


@pytest.mark.parametrize("config", [{}, {"profile": "lap_completion"}, {"profile": "debug"},
                                    {"metrics": {"episode/reward": True}}])
def test_metric_profiles_keep_new_default_axis_with_episode_values(config):
    policy = MetricPolicy(config)
    fields = {"episode/reward": 3.9, "episode/number": 864,
              "episode/completion_index": 4, "episode/environment_id": 352,
              "episode/environment_episode": 1, "episode/environment_steps": 100}
    selected = policy.filter(fields)
    assert selected["episode/environment_steps"] == 100
    assert selected["episode/reward"] == 3.9
    if "metrics" not in config:
        assert selected == fields
    assert MetricPolicy({"groups": {"train": False}}).filter(fields) == {}


def test_logging_overrides_and_standard_defaults():
    default = TrainingLogPolicy({})
    assert default.aggregate and not (default.episodes or default.physics or default.telemetry)
    scenario = {"logging": {"profile": "standard"},
                "wandb": {"enabled": True, "logging": {"metrics": ["episode/reward"]}}}
    policy = TrainingLogPolicy(scenario)
    assert policy.wandb_episodes and not policy.episodes
    scenario["logging"].update(episodes=False, physics_episodes=True, telemetry=True)
    policy = TrainingLogPolicy(scenario)
    assert policy.physics and policy.telemetry and not policy.details
    scenario["logging"]["profile"] = "off"
    policy = TrainingLogPolicy(scenario)
    assert not (policy.enabled or policy.details or policy.physics or policy.telemetry)


@pytest.mark.parametrize("key,value", [
    ("profile", "unknown"), ("episodes", 1), ("every_updates", 0), ("every_updates", True),
])
def test_invalid_training_logging_options(key, value):
    with pytest.raises(ValueError, match=f"logging.{key}"):
        TrainingLogPolicy({"logging": {key: value}})


def test_interval_uses_eligible_samples_and_publishes_once_per_destination():
    policy = TrainingLogPolicy({"logging": {"profile": "standard", "every_updates": 2}})
    limits = EpisodeLimits(max_steps=20, target_laps=3, termination_mode="all_agents",
                           finish_agents=("a",), finish_on_laps=True)
    local, console, dashboard = Mock(), Mock(), Mock()
    hook = TrainingLogHook(policy, local, console, dashboard)
    for update in (1, 2):
        race = create_episode_facts(episode=update, agent_ids=["a", "b", "opponent"],
                                    trainable_ids=["a", "b"], opponent_ids=["opponent"])
        a, b = race.agents["a"], race.agents["b"]
        a.speed_sum, a.speed_count = (3., 1) if update == 1 else (9., 3)
        b.speed_sum, b.speed_count = 1., 1
        a.progress_delta_samples, a.net_progress = 1, 3.1 if update == 1 else 2.25
        b.timed_out = True
        if update == 1:
            a.finish_step, a.terminal_reason = 20, "race_complete"
            a.valid_lap_times_steps = [20]
        else:
            a.collision_step, a.terminal_reason = 2, "collision"
        totals = training_episode_totals(race, reward=update, timestep=.1, limits=limits)
        hook.on_update({"train/updates": update, "perf/workers/0/steps": 10})
        hook.on_episode_end(update, update, {}, {"_episode_totals": totals})
        hook.on_checkpoint_boundary()
    expected = {"train/updates": 2, "train/episodes/count": 2, "train/episodes/reward": 1.5,
                "train/episodes/completion_rate": .5, "train/episodes/collision_rate": .25,
                "train/episodes/terminations/race_complete": 1, "train/episodes/terminations/collision": 1,
                "train/episodes/terminations/time_limit": 2, "train/episodes/normalized_progress": .875,
                "train/episodes/successful_lap_time_s": 2., "train/episodes/mean_speed": 14 / 6}
    local.log_update.assert_called_once_with(expected)
    console.on_update.assert_called_once_with(expected)
    dashboard.log_metrics.assert_called_once_with(expected)
    assert not hook.totals


def test_interrupted_interval_recovers_progress_and_publishes_only_new_samples(tmp_path, monkeypatch):
    wandb = Mock()
    wandb.init.return_value = SimpleNamespace(name="offline", id="fixture", url=None)
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    scenario = {"logging": {"profile": "standard", "every_updates": 2}}
    policy = TrainingLogPolicy(scenario)
    dashboard = WandbLogger("test", config=scenario, mode="offline")
    messages = []
    csv_logger = CSVLogger(tmp_path)

    def setup():
        console = ConsoleHook(SimpleNamespace(print_info=messages.append))
        logging = TrainingLogHook(policy, csv_logger, console, dashboard)
        owner, _ = trainer(logging)
        recovery = CheckpointHook(owner.agent, tmp_path, save_every_updates=1)
        owner.hooks.append(recovery)
        recovery.bind_trainer(owner)
        owner.total_steps, owner.checkpoint_ready = 12, True
        return owner

    def publish(owner, reward):
        owner._updates += 1
        owner._environment_steps += 4
        owner.reports.completed += 1
        for hook in owner.hooks:
            hook.on_update(owner.counter_metrics())
            hook.on_episode_end(0, reward, {}, {"_episode_totals": {"count": 1, "reward": reward}})
            hook.on_checkpoint_boundary()

    original = setup()
    publish(original, 99.)
    assert not messages and not (tmp_path / "update_metrics.csv").exists()
    wandb.log.assert_not_called()
    resumed = setup()
    state, _ = resumed.agent.resume_training(tmp_path / "latest.pt")
    assert state["hooks"] == {"CheckpointHook": {"latest_update": 1}}
    resumed.restore_training_state(state)
    assert resumed.checkpoint_progress() == original.checkpoint_progress()
    publish(resumed, 3.)
    csv_logger.close()
    expected = {**resumed.counter_metrics(), "train/episodes/count": 1, "train/episodes/reward": 3.}
    assert len(messages) == 1 and "update 2" in messages[0] and "reward=3" in messages[0]
    with (tmp_path / "update_metrics.csv").open() as stream:
        assert list(csv.DictReader(stream)) == [{k: str(v) for k, v in expected.items()}]
    assert wandb.init.call_args.kwargs["mode"] == "offline"
    wandb.log.assert_called_once_with(expected, step=None)
    wandb.save.assert_not_called()
    wandb.log_artifact.assert_not_called()


def test_disabled_dashboard_skips_serialization(monkeypatch):
    def unexpected(*args):
        pytest.fail("disabled dashboard prepared external data")

    monkeypatch.setattr(WandbLogger, "_flatten_config", unexpected)
    monkeypatch.setattr(WandbLogger, "_filter_metrics", unexpected)
    logger = WandbLogger("test", config={"logging": {"profile": "standard"}}, mode="disabled")
    logger.log_metrics({"train/updates": 2})
    assert not logger.should_log("train")


@pytest.mark.slow
def test_logging_profiles_preserve_training_and_flush_partial_interval(tmp_path, monkeypatch):
    from agents.common.checkpoints import read_checkpoint
    from application.train import run_training
    from core.agent_roles import resolve_agent_roles
    from core.configuration import PROJECT_ROOT
    from core.scenario import load_and_expand_scenario
    from loggers.console import ConsoleLogger
    from training.runtime import preserve_random_state
    from utils.torch_io import validate_checkpoint_compatibility

    source = PROJECT_ROOT / "configs/scenarios/ppo_lap_completion_pretrain.yaml"
    config = load_and_expand_scenario(source, overrides=[
        "wandb.enabled=false", "execution.params.device=cpu", "experiment.parallel_envs=1",
        "experiment.envs_per_worker=1", "experiment.total_steps=12", "environment.max_steps=2",
        "evaluation.enabled=false", "algorithm.params.frames_per_batch=4", "algorithm.params.n_steps=4",
        "algorithm.params.batch_size=4", "algorithm.params.n_epochs=1", "network.actor_hidden_dims=[8]",
        "network.critic_hidden_dims=[8]", "logging.every_updates=2"])
    assert config["logging"]["profile"] == "standard"
    monkeypatch.setenv("F110_RUN_SUFFIX", "profiles")
    from adapters.native_torchrl import NativeRaceTorchRLEnv

    original = NativeRaceTorchRLEnv._step
    def capture(env, inputs):
        result = original(env, inputs)
        trace.append(tuple(data["agents", key].clone() for data, key in
                           ((inputs, "action"), (result, "observation"), (result, "reward"))))
        return result

    monkeypatch.setattr(NativeRaceTorchRLEnv, "_step", capture)
    reference = None
    for profile in ("off", "minimal", "standard", "detailed", "debug"):
        trace = []
        directory = tmp_path / profile
        config["logging"]["profile"] = profile
        args = SimpleNamespace(checkpoint=None, output_dir=str(directory), run_id="profiles", scenario=str(source))
        with preserve_random_state():
            run_training(config, args, ConsoleLogger(False), source.parent, resolve_agent_roles(config["agents"]))
        saved = read_checkpoint(directory / "latest.pt")
        state = saved["training"]
        assert trace
        result = dict(trace=trace, models=saved["models"], optimizer=state["optimizer"], scheduler=state["scheduler"],
                      rng=state["rng"], progress=state["progress"])
        if reference is None:
            reference = result
        else:
            validate_checkpoint_compatibility(result, reference)
        assert state["progress"]["updates"] == 3
        assert (directory / "episode_metrics.csv").exists() == (profile in ("detailed", "debug"))
        assert (directory / "physics_episodes.jsonl").exists() == (profile == "debug")
        path = directory / "update_metrics.csv"
        if profile == "off":
            assert not path.exists()
            continue
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        assert [r["train/updates"] for r in rows] == ["2", "3"]
        if profile == "minimal":
            assert "train/episodes/count" not in rows[0]
            continue
        assert [r["train/episodes/count"] for r in rows] == ["4", "2"]
        if profile == "standard":
            expected = [float(r["train/episodes/reward"]) for r in rows]
        else:
            with (directory / "episode_metrics.csv").open() as handle:
                rewards = [float(r["reward"]) for r in csv.DictReader(handle)]
            assert expected == pytest.approx([sum(rewards[:4]) / 4, sum(rewards[4:]) / 2])


def test_compact_laps_keep_valid_denominators_without_histories(monkeypatch):
    from metrics import racing_eval

    def unexpected(*args):
        pytest.fail("aggregate logging requested penalty details")

    monkeypatch.setattr(racing_eval, "terminal_penalty_event", unexpected)
    race = create_episode_facts(episode=0, agent_ids=["a"], trainable_ids=["a"], opponent_ids=[])
    for step in range(1, 8):
        info = dict(track_limits=dict(exceeded=step == 4), lap_start_step=1,
                    lap_crossed=step in (3, 5, 7), lap_time_steps=step)
        racing_eval.update_agent_step_facts(race, step_idx=step, infos={"a": info}, collect_details=False)
    a = race.agents["a"]
    assert not (a.lap_times_steps or a.valid_lap_times_steps or a.lap_boundary_violations or a.lap_offtrack_sums)
    limits = SimpleNamespace(finish_on_laps=False, target_laps=1)
    totals = training_episode_totals(race, 0, .1, limits)
    assert totals["valid_laps"] == 2 and totals["lap_time"] == 1.


@pytest.mark.parametrize("profile,worker_timing", [("standard", False), ("off", True)])
def test_process_worker_keeps_recovery_without_building_races(monkeypatch, profile, worker_timing):
    from core.scenario import load_and_expand_scenario
    from support.environments import zero_policy
    from training import process_collection as collection
    from training.runtime import preserve_random_state

    scenario = load_and_expand_scenario("configs/scenarios/ppo_recoverable_circle.yaml", overrides=[
        "wandb.enabled=false", "environment.max_steps=1", "diagnostics.training_aggregates=false",
        f"logging.profile={profile}", "algorithm.params.frames_per_batch=2", "algorithm.params.n_steps=2"])
    if worker_timing:
        scenario["logging"]["worker_timing"] = True

    def unexpected(*args, **kwargs):
        pytest.fail("disabled diagnostics were collected")

    monkeypatch.setattr(collection, "_worker_reports", {})
    monkeypatch.setattr(collection, "_worker_telemetry", unexpected)
    monkeypatch.setattr(RaceTrainingReports, "_episode_details", unexpected)
    monkeypatch.setattr(RaceTrainingReports, "_record_details", unexpected)
    monkeypatch.setattr("training.race_reporting.for_environment", unexpected)
    factory = collection.RaceEnvFactory(
        scenario, None, "ppo", "fixture", 0, 2, 0, 42,
        dict(reward_mode="individual", team_reward_reduction="mean"), False,
        next(iter(scenario["agents"])), logging_policy=TrainingLogPolicy(scenario))
    with preserve_random_state():
        env = factory._make_env(0, 42)
        try:
            collection.pre_collect_profile()
            env.step(zero_policy(env.reset()))
            packet = collection.worker_collection_report()
            assert "inference" not in packet and "collection_seconds" not in packet
            assert "routing" not in packet
            assert ("process" in packet) == worker_timing
            assert set(packet.get("process", {})) <= {"cpu_seconds", "peak_rss_bytes"}
            assert packet["recovery"]["slots"][0]["actions"].shape[0] == 1
            bundle = scenario["maps"]["train"][0]
            assert packet["exposure"][bundle, "steps"] == packet["exposure"][bundle, "episodes"] == 1
            assert (bundle, "laps") in packet["exposure"]
            start, end = packet["race_events"][0][0][1]
            assert "physics" not in start[1][0]
            metrics = end[1][-1]
            assert set(metrics) == ({"_episode_totals"} if profile == "standard" else set())
        finally:
            env.close()


def test_metric_groups_are_independent_and_use_interval_denominators():
    from collections import Counter
    from metrics.routing import count_macro, count_step

    policy = TrainingLogPolicy({"logging": {"profile": "standard", "every_updates": 2,
        "groups": {"team": True, "agents": True, "specialists": True, "switches": True,
                   "learning_rate": False, "curriculum": False}}})
    assert not policy.details
    local = Mock()
    hook = TrainingLogHook(policy, local, Mock())
    task = SimpleNamespace(hierarchical=True, categorical=True, action_contract=SimpleNamespace(layers=()),
                           bank=SimpleNamespace(manifest=[{"name": "first"}, {"name": "second"}]))
    hook.bind_trainer(SimpleNamespace(task=task))
    limits = SimpleNamespace(finish_on_laps=True, finish_agents=["blue", "green"], target_laps=1)
    for index, duration in enumerate([1, 3]):
        race = create_episode_facts(episode=index, agent_ids=limits.finish_agents,
                                    trainable_ids=limits.finish_agents, opponent_ids=[])
        race.agents["green"].individual_reward_total = 2 * index
        if index:
            race.agents["blue"].collision_step = 1
        totals = training_episode_totals(race, 4, .1, limits, policy.groups)
        counts = Counter()
        for _ in range(duration):
            count_step(counts, None, .1, False)
        count_macro(counts, index, index - 1, 3, duration, .1 * duration, None, None, None, None)
        hook.on_routing_counts(counts)
        hook.on_update({"train/updates": index + 1, "train/learning_rate": .1, "cl/streak": index})
        hook.on_episode_end(index, 4, {}, {"_episode_totals": totals})
        hook.on_checkpoint_boundary()
    local.log_update.assert_called_once()
    row = local.log_update.call_args.args[0]
    assert row["train/team/collision_rate"] == .5
    assert row["train/agents/green/individual_reward"] == 1.
    assert row["train/routing/selection/second/execution_fraction"] == .75
    assert row["train/routing/switch_frequency"] == 1.
    assert "train/learning_rate" not in row and "cl/streak" not in row
    assert "train/routing/selection_entropy" not in row and "train/routing/mean_requested_k" not in row
    assert not any(key.startswith("train/routing/feature/") for key in row)
    assert not hook.routing_counts and not hook.totals
