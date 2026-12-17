"""Small selection checks. No training, remote services or Slurm."""
import json
from multiprocessing import active_children

import pytest

from pathlib import Path
from core.scenario import load_and_expand_scenario
from marl_race.execution import launch_experiment as native
from training.evaluation_config import evaluation_workers


SCENARIO = Path("configs/scenarios/ppo_multitask.yaml")


def scenario(smoke):
    config = load_and_expand_scenario(SCENARIO)
    if smoke:
        config["evaluation"].update(episodes=len(config["maps"]["selection"]), max_steps=4)
    return config


def test_worker_allocation():
    config = scenario(False)
    assert evaluation_workers(config) == 1
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            evaluation_workers({"evaluation": {"workers": invalid}})
    config["evaluation"]["workers"] = 8
    for collectors, envs, cpus in [(24, 8, 38), (16, 12, 30)]:
        config["execution"]["collector"].update(workers=collectors, envs_per_worker=envs)
        native.resolve_collectors(config, cpus)
        assert config["experiment"]["parallel_envs"] == collectors
        with pytest.raises(ValueError, match="reserved CPUs"):
            native.resolve_collectors(config, cpus-1)



@pytest.mark.multiprocessing
def test_persistent_selection_and_failure(tmp_path):
    from agents.common.checkpoints import save_checkpoint
    from core.task_builder import create_race_task
    from training.algorithms import learner_params, create_learner
    from training.selection import BackgroundSelectionEvaluator, create_selection_evaluator

    config = scenario(True)
    directory = SCENARIO.parent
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
            service.start(version, expected_sha256=native.sha256(service.snapshot(version)))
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

