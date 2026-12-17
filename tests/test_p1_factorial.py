"""V2 design, native wiring and offline recovery, without any live services."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import p1_factorial as sweep
import p1_factorial_analysis as analysis


def row_for(index):
    point = sweep.design()[index]
    params = {f"algorithm.params.{k}": v for k, v in
              {**sweep.SPEC["fixed"], **{key: point[key] for key in sweep.FACTORS}}.items()}
    return dict(**point, index=index, seed=42, budget=9216000, evaluation_workers=8,
                parameters=params, run_id=f"A-{point['configuration_id']}-s42", wandb_id="test",
                sweep_stage="screening", path=f"test{index}/main/s42")


def test_design_and_allocation(monkeypatch, tmp_path):
    points = sweep.design()
    assert points == sweep.design()
    assert len({r["configuration_id"] for r in points}) == 48
    summary = sweep.balance(points)
    assert summary["main"]["reward_variant"] == {"R1": 12, "R3": 12}
    monkeypatch.setattr(sweep, "compose", lambda _: {})
    for profile, hw in sweep.PROFILES.items():
        rows = [row_for(i) for i, r in enumerate(points) if r["profile"] == profile]
        args = SimpleNamespace(profile=profile, limit=None, walltime="24:00:00",
                               exclude=sweep.SPEC["exclude"], resume=False)
        cmd = sweep.array_args(tmp_path, rows, args)
        assert hw["workers"] * hw["envs"] == 192 and hw["workers"] + 14 == hw["cpus"]
        assert ("--gres=gpu:1" in cmd) == ("--exclude=d3-w4140b-05" in cmd) == bool(hw["gpus"])
        assert not any("v100" in item for item in cmd)


def test_frozen_wandb_init(tmp_path, monkeypatch):
    from application import train, training_setup
    from core.agent_roles import resolve_agent_roles
    from loggers.metric_policy import MetricPolicy
    row = row_for(1)
    monkeypatch.setenv("SWEEP_WANDB_PROJECT", "marl-f110-complete")
    config = sweep.compose(row)
    path = tmp_path / "launch_config.yaml"
    sweep.native.atomic_yaml(path, config)
    loaded = sweep.native.load_and_expand_scenario(str(path))
    sweep.native.validate_experiment_scenario(loaded)
    assert loaded["agents"]["car_0"]["reward"] == config["reward"]
    assert loaded["evaluation"]["workers"] == 8
    fake = Mock()
    fake.init.return_value = None
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setattr(training_setup.os, "sched_getaffinity", lambda _: range(38))
    monkeypatch.setattr(training_setup, "set_run_id_env", lambda _: None)
    monkeypatch.setattr(training_setup, "seed_process", Mock(side_effect=StopIteration))
    args = SimpleNamespace(checkpoint=None, run_id=row["run_id"], output_dir=tmp_path)
    with ExitStack() as resources, pytest.raises(StopIteration):
        train._run_training(loaded, args, None, tmp_path, resolve_agent_roles(loaded["agents"]), resources)
    init = fake.init.call_args.kwargs
    assert (init["project"], init["entity"], init["group"], init["job_type"], init["name"]) == (
        "marl-f110-hparam-v2", "ahoop004-old-dominion-university", "p1-factorial-v2", "screening", row["run_id"])
    assert (init["id"], init["resume"]) == ("test", "allow")
    assert init["config"]["initial_action_std"] == pytest.approx(.367879, abs=1e-6)
    assert init["config"]["reward_variant"] == "R3"
    policy = MetricPolicy(loaded["wandb"]["logging"], loaded)
    event = {"train/environment_steps": 100, "eval/environment_steps": 50, "eval/policy_version": 1}
    assert policy.filter(event) == {"eval/environment_steps": 50, "eval/policy_version": 1}
    assert policy.filter({"episode/reward": 10}) == {"episode/reward": 10}
    assert not policy.filter({"train/map/foo/steps": 1, "train/episodes/reward": 3,
                              "perf/workload/foo": 4, "eval/map/foo/clean_completion_rate": 1})


def test_per_episode_dashboard(monkeypatch):
    from loggers.wandb_logger import WandbLogger
    from training.hooks import WandbHook
    fake = Mock()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    logger = WandbLogger("test", config=sweep.compose(row_for(0)))
    hook = WandbHook(logger)
    for index, reason in enumerate(["no_progress", "time_limit"]):
        facts = {"team": "trainable", "mean_speed_m_s": 2.0}
        hook.on_episode_end(index, -1., {}, {
            "episode/completion_index": index, "train/environment_steps": 61440,
            "agent_terminal_reasons": {"car_0": reason},
            "race_record": {"agents": {"car_0": facts}, "mean_net_progress_laps": 0.25}})
    hook.on_update({"train/environment_steps": 61440, "train/entropy": 0.9,
                    "train/map/foo/steps": 10, "perf/update_seconds": 3})
    first, second, update = [call.args[0] for call in fake.log.call_args_list]
    for i, event in enumerate([first, second]):
        assert event["episode/completion_index"] == i
        assert event["episode/environment_steps"] == 61440
        assert event["episode/net_progress_laps"] == 0.25
        assert event["episode/mean_speed_m_s"] == 2.0
        assert event["episode/no_progress"] == 1 - i
        assert event["episode/timeout"] == i
    assert update == {"train/environment_steps": 61440, "optimizer/entropy": 0.9,
                      "perf/update_seconds": 3}


def test_retry_and_recovery(tmp_path, monkeypatch):
    import subprocess
    row = row_for(0)
    config = sweep.compose(row)
    row.update(configuration_hash=config["configuration_hash"], resolved_sha256=sweep.digest(config))
    args = SimpleNamespace(workers=24, envs=8, cpus=38, evaluation_workers=8, resume=False)
    out = tmp_path / row["path"]
    for k, v in dict(SLURM_JOB_PARTITION="main", SLURM_JOB_ID="mock", SLURM_CPUS_PER_TASK="38",
                     WANDB_DIR=str(tmp_path)).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sweep.native, "task_identity", lambda: (0, 1, list(range(38))))
    monkeypatch.setattr(sweep.native, "source_revision", lambda repo: {})
    monkeypatch.setattr(sweep.p1, "check_device", lambda _: None)
    monkeypatch.setattr(sweep.p1, "history", lambda *a: [])
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            (out / "old.csv").touch()
        else:
            (out / "latest.pt").touch()
        return SimpleNamespace(returncode=int(len(calls) < 3))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sweep.native, "completed", lambda *a: len(calls) == 3)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="exit 1"):
            sweep.p1.execute(tmp_path, row, args, resolver=sweep.compose)
        args.resume = True
    for _ in range(2):
        sweep.p1.execute(tmp_path, row, args, resolver=sweep.compose)
    assert len(calls) == 3 and "--resume" not in calls[1]
    assert calls[2][-2:] == ["--resume", str(out / "latest.pt")]
    assert list(out.glob("uncheckpointed_*/old.csv"))
    assert len(json.loads(out.with_suffix(".json").read_text())["attempts"]) == 3
    with pytest.raises(ValueError, match="changed"):
        sweep.compose(dict(row, evaluation_workers=4))


def write_curves(directory, plan):
    for row in plan["trials"]:
        out = directory / row["path"]
        out.mkdir(parents=True)
        attempt = dict(start=0, end=60, cpu="test")
        sweep.atomic_json(out.with_suffix(".json"), dict(status="completed", trial=row, attempts=[attempt]))
        sweep.atomic_json(out / "run_summary.json", dict(environment_steps=row["budget"],
            updates=row["budget"] // 61440, **{"perf/elapsed_seconds": 50, "perf/environment_steps_per_second": 100}))
        with (out / "evaluation_history.jsonl").open("w") as stream:
            for step in range(0, row["budget"] + 1, plan["interval"]):
                event = dict(environment_steps=step, policy_version=step // 61440, run_id=row["run_id"],
                    snapshot_sha256="abc", clean_completion_rate=min(1., step/6144000 + row["index"]/100),
                    earned_normalized_progress=.8, collision_rate=.1, timeout_rate=0, successful_lap_time_s=15,
                    evaluation_protocol=dict(seeds=list(range(10042, 10122)), max_steps=8000),
                    per_map={k: {"episodes": 10} for k in row["validation_maps"]}, evaluation_workers=8,
                    evaluation_seconds=2, evaluation_steps=100, evaluation_steps_per_second=50,
                    evaluation_imbalance=1, evaluation_wall_seconds=3, evaluation_peak_rss_kib=40,
                    evaluation_lag_steps=61440, evaluation_queue_wait_seconds=1, evaluation_queue_depth=1,
                    evaluation_blocked_seconds=.1, evaluation_blocked_fraction=.02)
                print(json.dumps(event), file=stream)


def test_common_budget_and_promotion(tmp_path, monkeypatch):
    rows = [dict(row_for(i), validation_maps=list("abcdefgh")) for i in range(4)]
    plan = dict(trials=rows, interval=614400)
    write_curves(tmp_path, plan)
    monkeypatch.setattr(sweep, "load", lambda _: plan)
    monkeypatch.setattr(sweep, "compose", lambda _: {})
    assert sweep.winners(tmp_path, 4)[0] == rows[3]
    assert len(list(analysis.matched(analysis.results(tmp_path, plan)[1]))) == 2
    out = tmp_path / rows[0]["path"]
    sweep.atomic_json(out.with_suffix(".json"), dict(status="running", trial=rows[0]))
    assert len(analysis.results(tmp_path, plan)[1]) == 3
    _, trials, curves, _ = analysis.results(tmp_path, plan, 1228800)
    assert len(trials) == 4 and len(curves) == 12
    assert all(r["environment_steps"] == 1228800 for r in trials)
    with pytest.raises(ValueError, match="Complete"):
        sweep.winners(tmp_path, 4)


def test_update_metrics_and_training_rate(tmp_path):
    from training.race_reporting import unified_metrics
    facts = dict(collision_dnf=False, boundary_dnf=False, timeout=True, reward=-1.,
                 mean_speed_m_s=.2, mean_valid_lap_time_s=None, net_progress_laps=-.01,
                 reward_components={}, terminal_reason="no_progress")
    assert "train/episodes/count" not in unified_metrics([], {}, [facts])
    values = unified_metrics([], {}, [dict(facts, decisions=100),
                                      dict(facts, decisions=200, terminal_reason="time_limit")])
    assert values["train/episodes/episode_length"] == 150
    assert values["train/episodes/net_progress_laps"] == -.01
    assert values["train/episodes/no_progress_termination_rate"] == .5
    (tmp_path / "update_metrics.csv").write_text(
        "train/environment_steps,train/episodes/count,train/episodes/no_progress_termination_rate\n"
        "10,2,.5\n20,3,1\n20,3,0\n30,5,1\n")
    assert analysis.training(tmp_path, 20) == .2
    assert sweep.allocation() == {"normal": {"cpus": 636, "gpus": 6}, "q1wang": {"cpus": 180, "gpus": 6}}


def test_explicit_stage_a_export(tmp_path, monkeypatch):
    from agents.common import checkpoints
    import pipeline
    from unified_v2.plan import export, generate, settings
    from unified_v2.state import digest, read

    winner = "R3-LR3-GL98-B1024-S0"
    row = row_for(next(i for i, r in enumerate(sweep.design()) if r["configuration_id"] == winner))
    c = sweep.compose(row)
    c["environment"]["map_dir"] = c["maps"]["root"] = str(tmp_path / "other-worktree/maps_generated")
    row.update(resolved_sha256=sweep.digest(c), configuration_hash=c["configuration_hash"])
    directory = tmp_path / "A"
    out = directory / row["path"]
    out.mkdir(parents=True)
    sweep.native.atomic_yaml(out / "launch_config.yaml", c)
    plan = dict(
        trials=[row],
        interval=sweep.INTERVAL,
        stage="A",
        spec_sha256=sweep.digest(sweep.SPEC),
        git={},
        source_code_sha256="earlier",
    )
    monkeypatch.setattr(sweep, "load", lambda *a, **kw: plan)
    monkeypatch.setattr(sweep.native, "completed", lambda *a: True)
    monkeypatch.setattr(sweep.p1, "history", lambda *a: None)

    def checkpoint(path):
        return dict(
            _identity=dict(sha256=path.name),
            metadata=dict(provenance=dict(run_id=row["run_id"]), progress=dict(environment_steps=9216000)),
        )

    monkeypatch.setattr(checkpoints, "read_checkpoint", checkpoint)
    (out / "completed.json").write_text("{}")
    hashes = {name: name for name in ("initial.pt", "best.pt", "latest.pt", "final.pt")}
    state = dict(trial=row, status="running", checkpoint_sha256=hashes)
    status = out.with_suffix(".json")
    status.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        sweep.selected_stage_a(directory, row["configuration_id"])
    with pytest.raises(ValueError):
        sweep.selected_stage_a(directory, "missing")
    state["status"] = "completed"
    status.write_text(json.dumps(state))
    source = sweep.selected_stage_a(directory, row["configuration_id"])
    assert source["resolved"] == c and source["checkpoints"] == hashes
    # Use the existing mocked artifact boundary. No real sweep result is assumed.
    root = tmp_path / "pipeline"
    export(root, directory, winner)
    preset = read(root / "preset.json")
    assert digest(preset["source"]) == preset["sha256"]
    assert preset["source"]["configuration_id"] == winner
    assert preset["source"]["resolved"] == c
    assert c["reward_variant"] == "R3" and c["initial_action_std"] == 1
    assert c["environment"]["no_progress"] == dict(timeout_s=5, min_progress_m=0.5)
    assert dict(learning_rate=0.0003, gae_lambda=0.98, gamma=0.999, batch_size=1024,
                log_std_init=0., n_epochs=5, clip_range=0.2).items() <= c["training_defaults"].items()
    assert c["reward"]["reward"] == dict(
        progress_delta_bonus=dict(enabled=True, positive_only=False, units="metres", weight=.01, max_delta=.5),
        step_time_penalty=dict(enabled=True, per_second=-.01, apply_on_terminal=True),
        terminal_outcome=dict(enabled=True, completion=2, failure=-2, timeout=-1))
    frozen = generate(root, settings())
    monkeypatch.setenv("MARL_V2_RUNTIME", "1")
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "validate", "--root", str(root)])
    pipeline.main()
    assert read(root / "manifest.json")["paused"]
    assert frozen["base"]["reward"] == c["reward"]
    assert frozen["base"]["environment"]["map_dir"] != c["environment"]["map_dir"]
    assert preset == read(root / "preset.json")
    with pytest.raises(FileExistsError):
        export(root, directory, winner)
    hashes["final.pt"] = "changed"
    status.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="artifact"):
        sweep.selected_stage_a(directory, row["configuration_id"])
