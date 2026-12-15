"""Small P1 selection checks. No training, remote services or Slurm."""
import json
from multiprocessing import active_children
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import evaluation_scaling as scaling
from training.evaluation_config import evaluation_workers


def test_worker_allocation():
    config = scaling.scenario(False)
    assert evaluation_workers(config) == 1
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            evaluation_workers({"evaluation": {"workers": invalid}})
    config["evaluation"]["workers"] = 8
    for collectors, envs, cpus in [(24, 8, 38), (16, 12, 30)]:
        config["execution"]["collector"].update(workers=collectors, envs_per_worker=envs)
        scaling.native.resolve_collectors(config, cpus)
        assert config["experiment"]["parallel_envs"] == collectors
        with pytest.raises(ValueError, match="reserved CPUs"):
            scaling.native.resolve_collectors(config, cpus-1)


def test_summary_and_equivalence():
    def group(seconds):
        return [dict(timing=dict(evaluation_wall_seconds=t, evaluation_steps=10,
                                 evaluation_cpu_seconds=t, evaluation_imbalance=1, evaluation_peak_rss_kib=100),
                     science=dict(episodes=2, clean_completion_rate=0, collision_rate=0, timeout_rate=1))
                for t in seconds]
    runs = group([8, 4, 6])
    row = scaling.summarize("test", 2, runs, group([20, 10, 10]))
    assert (row["cold"], row["warm"], row["mean"], row["std"]) == (8, 5, 6, 2)
    assert (row["speedup"], row["efficiency"], row["steps_per_s"]) == (2, 1, 2)
    assert not list(scaling.differences([1, 1.0], [1, 1.+1e-11]))
    assert len(list(scaling.differences([1, 1.0], [True, 1.1]))) == 2


def test_persistent_selection_and_failure(tmp_path):
    from agents.common.checkpoints import save_checkpoint
    from core.task_builder import create_race_task
    from training.algorithms import learner_params, create_learner
    from training.selection import BackgroundSelectionEvaluator, create_selection_evaluator

    config = scaling.scenario(True)
    directory = scaling.SCENARIO.parent
    task = create_race_task(config, scenario_dir=directory, mode="eval")
    spec = task.spec
    task.close()
    params = learner_params(config, spec, "ppo")
    params.update(device="cpu", compile_networks=False)
    args = ("ppo", config, directory, spec, params)
    reference = create_selection_evaluator(*args)
    config["evaluation"]["workers"] = 2
    service = BackgroundSelectionEvaluator(*args, tmp_path, device="cpu")
    try:
        for version in (1, 2):
            policy = create_learner("ppo", spec, params, training=False)
            save_checkpoint(policy, service.snapshot(version), progress={"updates": version})
            service.start(version, expected_sha256=scaling.native.sha256(service.snapshot(version)))
            expected = json.loads(json.dumps(reference.evaluate(policy)))
            result, _ = service.result(version, wait=True)
            assert {key: result[key] for key in expected} == expected
            pids = {item["pid"] for item in result["evaluation_workloads"]}
            if version == 1:
                first = pids
            assert first == pids and len(pids) == 2
        service.snapshot(3).write_bytes(b"invalid")
        service.start(3)
        with pytest.raises(RuntimeError, match="loaded"):
            service.result(3, wait=True)
        assert not service.snapshot(3).with_suffix(".json").exists()
        coordinator = service._process.pid
    finally:
        service.close()
        reference.close()
    assert coordinator not in {p.pid for p in active_children()}


def test_pin_and_manifest(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agents.common.checkpoints import save_checkpoint
    from training.algorithms import create_learner
    from training import evaluation_pool

    monkeypatch.setattr(evaluation_pool, "configure_cpu", lambda: None)
    policy = create_learner("ppo", *scaling.inputs(scaling.scenario(True))[-2:], training=False)
    original = tmp_path / "milestone.pt"
    save_checkpoint(policy, original, progress={"updates": 4})
    root = tmp_path / "bench"
    args = SimpleNamespace(action="prepare", root=root, workers=scaling.COUNTS, smoke=True,
                           checkpoint=[f"test={original}"], hash_trajectory=False, dry_run=False)
    scaling.prepare(args)
    plan = scaling.manifest(root)
    assert [row["workers"] for row in plan["jobs"]] == list(scaling.COUNTS)
    assert plan["pins"]["test"]["sha256"] == scaling.native.sha256(original)
    (root / "test.pt").unlink()
    (root / "test.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        scaling.manifest(root)
