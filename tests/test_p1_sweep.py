"""No rollout, Slurm, remote logging or GPU required."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import p1_sweep as sweep
from p1_sweep_analysis import rank, score, UNREACHED


def test_control_round_trip_and_production_device_check(tmp_path, monkeypatch):
    import torch
    p1 = sweep.native.load_and_expand_scenario(sweep.SPEC["scenario"])
    params = {k: sweep.select_path(p1, k) for k in sweep.DOMAINS}
    row = dict(profile="gpu", seed=42, budget=9216000, parameters=params,
               configuration_hash=sweep.digest(params), run_id="p1-check", wandb_id="test")
    config = sweep.compose(row, 24, 8, 30)
    frozen = tmp_path / "launch_config.yaml"
    sweep.native.atomic_yaml(frozen, config)
    loaded = sweep.native.load_and_expand_scenario(str(frozen))
    for key in ("agents", "reward", "network", "training_defaults", "observation"):
        assert loaded[key] == p1[key]
    env = dict(loaded["environment"])
    assert set(env.pop("map_bundles")) == set(p1["maps"]["train"] + p1["maps"]["selection"])
    assert env == {k: v for k, v in p1["environment"].items() if k != "map_bundles"}
    assert loaded["evaluation"] == dict(p1["evaluation"], every_steps=614400)
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Tesla V100")
    with pytest.raises(ValueError, match="L40S"):
        sweep.native.validate_gpu(p1)
    with pytest.raises(ValueError, match="reserved CPUs"):
        sweep.compose(row, 24, 8, 29)


def test_steps_and_ranking():
    def curve(values):
        return [dict(environment_steps=s, clean_completion_rate=v, earned_normalized_progress=.5,
                     successful_lap_time_s=12, collision_rate=0, timeout_rate=0) for s, v in zip([0, 10, 30, 50, 100], values)]
    metrics = score(curve([0, .5, .95, 1, .95]), 100)
    assert metrics["completion_auc"] == pytest.approx(.8525)
    assert metrics["progress_auc"] == .5
    assert metrics["steps_50"] == 10 and metrics["steps_100"] == 50
    assert metrics["sustained95"] == 30
    assert metrics["degradation"] == pytest.approx(.05)
    assert score(curve([0, .95, .95, .94, 1]), 100)["sustained95"] == UNREACHED
    params = {k.split(".")[-1]: v["values"][0] for k, v in sweep.DOMAINS.items()}
    first = dict(metrics, **params, configuration_id="first", steps_per_s=1)
    second = dict(first, configuration_id="second", sustained95=UNREACHED, steps_per_s=500)
    third = dict(first, configuration_id="third", completion_auc=.1, final_lap_s=8)
    assert [r["configuration_id"] for r in rank([third, second, first], sweep.DOMAINS)] == ["first", "second", "third"]


def test_screening_partition_and_recovery(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json
    import subprocess

    pytest.importorskip("ray.tune")
    directory = tmp_path / "A"
    directory.mkdir()
    with monkeypatch.context() as patch:
        # Only the exercised trial needs full Hydra composition here.
        patch.setattr(sweep, "compose", lambda *args: {})
        sweep.generate(directory, None)
    rows = sweep.read_manifest(directory)["trials"]
    main, gpu = [{r["configuration_hash"] for r in rows if r["profile"] == p} for p in ("main", "gpu")]
    assert (len(main), len(gpu), main & gpu) == (21, 13, {rows[-1]["configuration_hash"]})
    assert rows[32]["parameters"] == rows[33]["parameters"]
    row = rows[0]
    row["resolved_sha256"] = sweep.digest(sweep.compose(row, 24, 8, 30))
    args = SimpleNamespace(workers=24, envs=8, cpus=38, resume=False)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "main")
    monkeypatch.setenv("SLURM_JOB_ID", "mock")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "38")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setattr(sweep.native, "task_identity", lambda: (0, 1, list(range(38))))
    monkeypatch.setattr(sweep.native, "source_revision", lambda repo: {})
    monkeypatch.setattr(sweep, "check_device", lambda config: None)
    calls = []
    out = directory / row["path"]

    def fake_run(command, **kwargs):
        calls.append(command)
        (out / "latest.pt").touch()
        return SimpleNamespace(returncode=1 if len(calls) == 1 else 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(sweep.native, "completed", lambda *args: len(calls) == 2)
    monkeypatch.setattr(sweep, "history", lambda *args: [])
    with pytest.raises(RuntimeError, match="exit 1"):
        sweep.execute(directory, row, args)
    assert json.loads(out.with_suffix(".json").read_text())["status"] == "failed"
    args.resume = True
    sweep.execute(directory, row, args)
    sweep.execute(directory, row, args)
    assert len(calls) == 2 and calls[1][-2:] == ["--resume", str(out / "latest.pt")]
    assert json.loads(out.with_suffix(".json").read_text())["status"] == "completed"
