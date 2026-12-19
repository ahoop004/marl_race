"""Focused profiling preflight and submission safeguards; no Slurm jobs or GPUs."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import time
from types import SimpleNamespace

import pytest
import yaml

from marl_race.execution import ray_tune_trials as adapter
from core.scenario import load_and_expand_scenario, ScenarioError
from application.configuration import validate_experiment_scenario
from support.ray_tune_sweeps import tune  # shared mocked Ray domains; native Hydra validation is real


@pytest.fixture
def matrix_env(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    env = os.environ.copy()
    env.update(PATH=str(bindir) + os.pathsep + env["PATH"], CRUN=str(bindir / "crun"),
               VENV=str(tmp_path), PROFILE_MATRIX_ROOT=str(tmp_path / "matrices"),
               MATRIX_TEST_EVENTS=str(tmp_path / "events"))
    scripts = {
        "crun": '''#!/usr/bin/env python3
import json,os,sys,pathlib
args=sys.argv
spec=pathlib.Path(args[args.index('--sweep-spec')+1])
with open(os.environ['MATRIX_TEST_EVENTS'],'a') as f: f.write('validate:'+spec.stem+'\\n')
if spec.stem==os.environ.get('FAIL_PROFILE'):
 print('ValueError: Unknown configuration path: experiment.measure_bogus',file=sys.stderr)
 sys.exit(1)
report = pathlib.Path(args[args.index('--preflight-report')+1])
report.write_text(json.dumps(dict(contracts=['model'], comparison_contracts=['workload'],
                                  versions={'torch': 'mock'}, cuda_build='mock')))
''',
        "git": '#!/usr/bin/env bash\nif [[ "$1" == branch ]]; then exit 1; fi\n',
        "sbatch": '''#!/usr/bin/env python3
import os,sys
p=os.environ['MATRIX_TEST_EVENTS']
with open(p) as f: n=sum(line.startswith('submit:') for line in f)+1
with open(p,'a') as f: f.write('submit:'+' '.join(sys.argv[1:])+'\\n')
if str(n)==os.environ.get('FAIL_SBATCH_AT'): sys.exit(1)
print(8000+n)
''',
    }
    for name, source in scripts.items():
        path = bindir / name
        path.write_text(source)
        path.chmod(0o755)
    return env


def submitter(env, *args):
    profiles = ["--mode", "collector", "--collectors", "4,8,16", "--mode", "strong",
                "--learner", "cuda", "--runtime", "crun", "--partition", "gpu"]
    return subprocess.run([sys.executable, "scripts/hpc/submit_ppo_matrix.py", *profiles, *args], cwd=adapter.REPO,
                          env=env, text=True, capture_output=True, timeout=30)


def test_pipeline_plan_separates_budgets_and_submits_held_dependency_chain(tmp_path, tune, monkeypatch):
    from scripts import ppo_mappo_pipeline as pipeline
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(tune=tune))
    root = tmp_path / "pipeline"
    value = pipeline.write_plan(root, "pipeline-test", 120000000, "revision")
    assert value["schema_version"] == 2 and "walltime" not in value
    assert all("nodes" not in stage for stage in value["stages"].values())
    ppo = yaml.safe_load(Path(value["stages"]["ppo"]["spec"]).read_text())
    mappo = yaml.safe_load(Path(value["stages"]["mappo"]["spec"]).read_text())
    assert ppo["total_steps"] == 120000000 and mappo["total_steps"] == 24576000
    assert ppo["seeds"] == [42] and mappo["seeds"] == [42, 43]
    assert mappo["resources_per_trial"] == {"cpu": 10, "gpu": 1}
    assert mappo["max_concurrent_trials"] == 4
    assert "environment.max_steps=8000" in mappo["fixed_overrides"]
    pipeline.preflight_stage(value, "ppo")
    # Validate all six real destination configurations using a native, untrained
    # model fixture. No collectors, environment steps or Ray cluster are started.
    from core.task_builder import create_race_task
    from training.algorithms import learner_params, create_learner
    source_dir = root / "sources"
    source_config = load_and_expand_scenario("configs/scenarios/ppo_lap_completion_pretrain.yaml",
        overrides=["network=mlp_base", "environment.lidar_beams=108", "execution.params.device=cpu"])
    task = create_race_task(source_config)
    try:
        policy = create_learner("ppo", task.spec, learner_params(source_config, task.spec, "ppo"), training=False)
        checkpoint = root / "best.pt"
        policy.save_checkpoint(checkpoint, configuration=source_config, selection={
            "selection_strategy": "completion_progress", "evaluation_protocol": {"name": "selection"}, "is_best": True})
        rows = [{"best_checkpoint": str(checkpoint), "network_preset": "mlp_base", "seed": 42}]
        records = pipeline.publish_source(root, rows)
        assert pipeline.publish_source(root, rows) == records
        assert Path(records[0]["checkpoint"]).parent == source_dir
        assert records[0]["sha256"] == pipeline.sha256(checkpoint)
        with pytest.raises(ValueError, match="exactly one"):
            pipeline.publish_source(root, rows * 2)
    finally:
        task.close()
    pipeline.preflight_stage(value, "mappo")
    submissions, releases = [], []
    def submit(command, **kwargs):
        submissions.append(command)
        return str(8000 + len(submissions)) + "\n"
    monkeypatch.setattr(pipeline.subprocess, "check_output", submit)
    monkeypatch.setattr(pipeline.subprocess, "run", lambda command, **kwargs: releases.append(command))
    options = {"ppo": {"--partition": "reserved-example", "--account": "example", "--qos": "example"},
               "mappo": {"--partition": "gpu", "--nodes": "2", "--gres": "gpu:2", "--cpus-per-task": "24",
                         "--time": "10:00:00"}}
    frozen = (root / "pipeline.json").read_bytes()
    pipeline.queue_pipeline(value, options=options, device="cpu")
    assert len(submissions) == 4
    assert all(c[-1].endswith("/scripts/hpc/ray_tune.sbatch") for c in submissions)
    assert all("--hold" in c and "--signal=B:USR1@240" in c for c in submissions)
    assert "--nodes=1" in submissions[0] and "--gres=gpu:1" in submissions[0]
    assert {"--partition=reserved-example", "--qos=example", "--cpus-per-task=20"} <= set(submissions[0])
    assert {"--partition=gpu", "--nodes=2", "--ntasks-per-node=1", "--gres=gpu:2", "--time=10:00:00"} <= set(submissions[1])
    assert not any(arg.startswith("--gres=") for arg in submissions[2])
    assert "PIPELINE_EVAL_DEVICE=cpu" in next(arg for arg in submissions[2] if arg.startswith("--export="))
    assert [next((a for a in c if a.startswith("--dependency")), None) for c in submissions] == [
        None, "--dependency=afterok:8001", "--dependency=afterok:8002", "--dependency=afterok:8003"]
    assert releases == [["scontrol", "release", str(job)] for job in range(8001, 8005)]
    assert json.loads((root / "jobs.json").read_text())["status"] == "released"
    with pytest.raises(ValueError, match="already submitted"):
        pipeline.queue_pipeline(value)
    # Resubmission from a mixed pipeline skips verified PPO and adapts the MAPPO allocation.
    monkeypatch.setattr(pipeline, "stage_complete", lambda plan, stage: stage == "ppo")
    original_submit = pipeline.subprocess.check_output
    monkeypatch.setattr(pipeline.subprocess, "check_output",
                        lambda command, **kwargs: "" if command[0] == "squeue" else original_submit(command, **kwargs))
    pipeline.queue_pipeline(value, stage="mappo", resume=True, walltime="04:00:00",
                            options={"mappo": {"--nodes": "1", "--gres": "gpu:1"}})
    assert {"--nodes=1", "--cpus-per-task=10", "--gres=gpu:1", "--time=04:00:00"} <= set(submissions[-1])
    assert (root / "pipeline.json").read_bytes() == frozen
    Path(value["stages"]["ppo"]["spec"]).chmod(0o644)
    Path(value["stages"]["ppo"]["spec"]).write_text("modified: true")
    monkeypatch.setattr(pipeline, "current_revision", lambda: "revision")
    with pytest.raises(ValueError, match="modified"):
        pipeline.load_pipeline(root)


def test_local_pipeline_stage_requires_handoff_and_reuses_driver_state(tmp_path, monkeypatch, capsys):
    from scripts import ppo_mappo_pipeline as pipeline

    root = tmp_path / "experiment"
    value = pipeline.write_plan(root, "local-stage", 120000000, "revision")
    with pytest.raises(ValueError, match="Complete the ppo"):
        pipeline.run_local(value, ["mappo"], "cpu")
    captured = []

    class Driver:
        returncode = 0

        def __init__(self, command, **kwargs):
            assert command[-1].endswith("scripts/ray_tune_trials.py")
            captured.append(kwargs["env"])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        wait = poll = lambda self: 0

    monkeypatch.setattr(pipeline.subprocess, "Popen", Driver)
    monkeypatch.setattr(pipeline, "current_revision", lambda: "revision")
    monkeypatch.setattr(pipeline, "finish_stage", lambda *_: None)
    monkeypatch.setattr(pipeline, "stage_complete", lambda plan, stage: stage == "ppo")
    stage_root = root / "mappo"
    stage_root.mkdir()
    (stage_root / "experiment.json").write_text("saved Tune manifest")
    pipeline.run_local(value, ["mappo"], "cpu")
    assert captured[0]["RESTORE"] == "1" and captured[0]["RAY_TUNE_JOB_ROOT"] == str(stage_root)
    assert captured[0]["RAY_TUNE_CHECKPOINT_STEPS"] == "1024000" and captured[0]["EXPERIMENT_ID"] == "local-stage-mappo"
    with pipeline.exclusive(root / ".mappo_allocation.lock"), pytest.raises(RuntimeError, match="Already in use"):
        pipeline.run_local(value, ["mappo"], "cpu")
    monkeypatch.setattr(pipeline, "stage_complete", lambda *_: True)
    pipeline.run_local(value, ["mappo"], "cpu")
    assert len(captured) == 1

    pipeline.stage_environment(value, "mappo")
    assert "RAY_TUNE_FIXED_NODES=''" in capsys.readouterr().out


def test_final_units_use_trial_keys_and_checkpoint_routing(tmp_path, monkeypatch):
    from agents.common import checkpoints
    from scripts import ppo_mappo_pipeline as pipeline

    value = pipeline.write_plan(tmp_path / "pipeline", "routing", 1000, "revision")
    source = dict(checkpoint="base.pt", sha256="abc", pretraining_seed=17)
    rows = [dict(trial_key=key, best_checkpoint=key + ".pt", adaptation="lora", seed=9)
            for key in ("one", "two")]
    monkeypatch.setattr(pipeline, "completion_sources", lambda *_: [source])
    monkeypatch.setattr(pipeline, "verify_complete", lambda *_: {"ranked_trials": rows})

    def read(path, *, with_digest):
        assert with_digest
        actors = ["leader"] if path == "base.pt" else ["leader", "wing"]
        return {"_identity": {"sha256": path}, "metadata": {
            "configuration": {"evaluation": {}, "maps": {"final_test": ["one", "two"]}},
            "structure": {"agent_ids": actors},
            "adaptation": {"source_checkpoint": source,
                           "lora": {"agent_to_adapter": {"leader": 0, "wing": 0}}}}}

    monkeypatch.setattr(checkpoints, "read_checkpoint", read)
    units = pipeline.evaluation_units(value, "solo")
    assert {u["name"] for u in units} == {"one_leader", "one_wing", "two_leader", "two_wing", "ppo_abc_leader"}
    assert all(u["adapter_index"] == 0 for u in units if u["adaptation"] == "lora")
    assert next(u for u in units if u["adaptation"] == "ppo")["training_seed"] == 17
    assert all(u["config"]["evaluation"]["final_test"]["map_bundles"] == ["one", "two"] for u in units)


def test_local_final_evaluation_keeps_receipts_across_execution_devices(tmp_path, monkeypatch):
    from scripts import ppo_mappo_pipeline as pipeline
    from application import evaluate

    value = pipeline.write_plan(tmp_path / "pipeline", "eval-test", 120000000, "revision")
    root = Path(value["root"])
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(b"fixed checkpoint")
    calls, summaries = [], []

    def units(_, stage):
        actor = "car_1" if stage == "solo" else None
        unit = {"stage": stage, "name": "scratch_seed42", "actor": actor, "adaptation": "scratch",
                "checkpoint": str(checkpoint), "checkpoint_sha256": pipeline.sha256(checkpoint),
                "config": {"execution": {"params": {"device": "cuda"}},
                           "evaluation": {"final_test": {"seed": 91, "episodes": 3, "map_bundles": ["map"],
                              "target_laps": 2 if actor else 1, "max_steps": 500}}}}
        return [{**unit, "digest": pipeline.digest(unit)}]

    def evaluate_fixture(config, args, *_):
        calls.append((args.eval_device, config["execution"]["params"]["device"]))
        seeds = list(range(91, 94))
        pipeline.atomic_json(Path(args.output_dir) / "evaluation_report.json", {
            "checkpoint_sha256": pipeline.sha256(checkpoint), "protocol": "final", "seeds": seeds,
            "episode_results": [{"seed": seed, "map_bundle": "map", "race_record": {"spawn_configuration": {}}}
                                for seed in seeds],
            "summary": {"episodes": 3}, "target_laps": 2 if args.eval_actor else 1,
            "max_steps": 500,
            "actor_identity": {"source_actor": args.eval_actor, "critic_loaded": False, "adapter_active": False}})

    monkeypatch.setattr(pipeline, "evaluation_units", units)
    monkeypatch.setattr(pipeline, "visible_resources", lambda **_: ({"cpu": 8, "gpu": 0}, list(range(8))))
    monkeypatch.setattr(evaluate, "run_evaluation", evaluate_fixture)
    monkeypatch.setattr(pipeline, "combine_results", lambda plan: summaries.append(plan["digest"]))
    pipeline.evaluate_stage(value, "team", "auto")
    pipeline.evaluate_stage(value, "solo", "cpu")
    receipt = root / "evaluations/solo/scratch_seed42/complete.json"
    frozen = receipt.read_bytes()
    monkeypatch.setattr(pipeline, "visible_resources", lambda **_: ({"cpu": 8, "gpu": 1}, list(range(8))))
    pipeline.evaluate_stage(value, "solo", "cuda")
    assert calls == [("cpu", "cuda"), ("cpu", "cuda")]
    assert receipt.read_bytes() == frozen and summaries == [value["digest"]] * 2
    assert pipeline.stage_complete(value, "solo")
    wrong_map = units(value, "solo")[0]
    wrong_map["config"]["evaluation"]["final_test"]["map_bundles"] = ["unexpected"]
    with pytest.raises(ValueError, match="protocol"):
        pipeline.checked_report(root, wrong_map)
    attempts = pipeline.stage_allocations(root, "solo")
    assert {attempt["evaluation_device"] for attempt in attempts} == {"cpu", "cuda"}
    assert all(attempt["ray_node_count"] == 0 for attempt in attempts)


@pytest.mark.parametrize("restart,expected", [(0, ["evaluating", "interrupted", "requeue"]),
                                              (1, ["evaluating", "interrupted", "failed"])])
def test_pipeline_pretimeout_requeues_same_job_with_explicit_limit(tmp_path, restart, expected):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    events = tmp_path / "events"
    commands = {
        "git": '#!/usr/bin/env bash\nif [[ "$1" == rev-parse ]]; then echo "$TEST_REVISION"; fi\n',
        "scontrol": '#!/usr/bin/env bash\nif [[ "$1" == requeue ]]; then echo requeue >> "$TEST_EVENTS"; fi\n',
        "crun": '''#!/usr/bin/env python3
import os,sys,time
from pathlib import Path
if '-c' in sys.argv:
 assert 'source_revision' in sys.argv[-1]
 print(os.environ['TEST_REVISION'])
 sys.exit(0)
action=sys.argv[sys.argv.index('--stage-action')+1]
if action=='environment':
 print('export PIPELINE_MAX_RESTARTS=1')
else:
 with Path(os.environ['TEST_EVENTS']).open('a') as f:
  f.write(('evaluating' if action=='evaluate' else action)+'\\n')
 if action=='evaluate': time.sleep(60)
'''}
    for name, source in commands.items():
        path = bindir / name
        path.write_text(source)
        path.chmod(0o755)
    env = {**os.environ, "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
        "CRUN": str(bindir / "crun"), "VENV": str(tmp_path), "RAY_TUNE_REPO": str(adapter.REPO),
        "PIPELINE_ROOT": str(tmp_path), "PIPELINE_STAGE": "team", "SLURM_JOB_ID": "9001",
        "SLURM_RESTART_COUNT": str(restart), "TEST_EVENTS": str(events), "TEST_REVISION": "a" * 40}
    process = subprocess.Popen(["bash", str(adapter.REPO / "scripts/hpc/ray_tune.sbatch")],
        env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 5
        while not events.exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert events.exists()
        process.send_signal(signal.SIGUSR1)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 75, stdout + stderr
        assert events.read_text().splitlines() == expected
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.parametrize("capacities,expected", [
    ({"n1": [5, 0]}, 0),
    ({"n1": [12, 5], "n2": [12, 5]}, 143),
    ({"n1": [12, 2], "n2": [12, 2]}, 75),
    ({"n1": [12, 5], "n2": [12, 1]}, 2),
    ({"n1": [12, 5], "n2": [12, 5]}, 2),  # fixed workload expects six GPUs/node
])
def test_ray_slurm_steps_probe_capacity_and_cleanup(tmp_path, capacities, expected):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    events = tmp_path / "events"
    scripts = {
        "git": '#!/usr/bin/env bash\nif [[ "$1" == rev-parse ]]; then echo revision; fi\n',
        "scontrol": '#!/usr/bin/env bash\nif [[ "$2" == hostnames ]]; then printf "%s\\n" ${TEST_NODES}; fi\n'
                    'if [[ "$2" == job ]]; then echo "SubmitTime=2026-01-01T00:00:00 StartTime=2026-01-01T00:00:10"; fi\n'
                    'if [[ "$1" == requeue ]]; then echo requeue >> "$TEST_EVENTS"; fi\n',
        "getent": '#!/usr/bin/env bash\nprintf "127.0.0.%s STREAM\\n" "${2#n}"\n',
        "crun": '''#!/usr/bin/env bash
shift 3
if [[ "$1" == scripts/ppo_mappo_pipeline.py ]]; then
  if [[ "${@: -1}" == environment ]]; then
    printf 'export SWEEP_SPEC=configs/sweeps/architectures_cpu_smoke.yaml PIPELINE_MAX_RESTARTS=1 RAY_TUNE_JOB_ROOT=%q\\n' "$PIPELINE_ROOT/ppo"
  else
    printf '%s\\n' "${@: -1}" >> "$TEST_EVENTS"
  fi
else
  exec "$TEST_PYTHON" "$@"
fi
''',
        "srun": '''#!/usr/bin/env python3
import json, os, signal, socket, sys, time
args = sys.argv[1:]
node = next(a.split('=')[1] for a in args if a.startswith('--nodelist='))
cpus, gpus = json.loads(os.environ['TEST_CAPACITIES'])[node]
def log(event):
    with open(os.environ['TEST_EVENTS'], 'a') as stream:
        stream.write(event + '\\n')
def hold(role):
    def stop(*_):
        log('stop:' + role)
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    if role == 'driver':
        def checkpoint(*_):
            log('checkpoint:driver')
            sys.exit(0)
        signal.signal(signal.SIGUSR1, checkpoint)
    log('start:' + role)
    time.sleep(60)
assert '--cpus-per-task=12' in args and not any(a.startswith('--gres=') for a in args)
if '--node' in args:
    assert 'scripts/hpc/validate_cluster.py' in args
    print(cpus, gpus, 1000000000, 100000000, '0,1', '', '', sep='\\t')
elif '--preflight-only' in args:
    assert args[-6:] == ['--cluster-nodes', os.environ['RAY_EXPECTED_NODES'],
                         '--cpus-per-node', str(cpus), '--gpus-per-node', str(gpus)]
    log('preflight')
elif 'start' in args:
    assert f'--num-cpus={cpus}' in args and f'--num-gpus={gpus}' in args
    with open(os.environ['RAY_AUTH_TOKEN_PATH']) as stream:
        assert stream.read().strip()
    if '--head' in args:
        host, port = os.environ['RAY_ADDRESS'].split(':')
        listener = socket.create_server((host, int(port)))
    hold(node)
elif '--monitor' in args:
    assert 'scripts/hpc/validate_cluster.py' in args and gpus > 0
    hold('gpu-' + node)
else:
    assert os.environ['RAY_EXPECTED_GPUS'] == str(gpus * int(os.environ['RAY_EXPECTED_NODES']))
    if gpus:
        hold('driver')
    else:
        log('driver-completed')
''',
    }
    for name, source in scripts.items():
        path = bindir / name
        path.write_text(source)
        path.chmod(0o755)
    env = {**os.environ, "PATH": str(bindir) + os.pathsep + os.environ["PATH"], "RAY_TUNE_REPO": str(adapter.REPO),
           "CRUN": str(bindir / "crun"), "VENV": str(tmp_path), "SLURM_JOB_ID": "9144",
           "SLURM_JOB_NODELIST": "mock", "SLURM_CPUS_PER_TASK": "12", "RESTORE": "0", "PROFILE_GPU_MONITOR": "1",
           "TEST_CAPACITIES": json.dumps(capacities), "TEST_NODES": " ".join(capacities), "TEST_EVENTS": str(events),
           "TEST_PYTHON": sys.executable}
    if expected == 2 and len(set(gpu for _, gpu in capacities.values())) == 1:
        env["RAY_TUNE_FIXED_GPUS_PER_NODE"] = "6"
    if expected == 0:
        python_exec = bindir / "python"
        python_exec.write_text('#!/usr/bin/env bash\nexec "$TEST_PYTHON" "$@"\n')
        python_exec.chmod(0o755)
        del env["CRUN"]
        env["PROFILE_GPU_MONITOR"] = "0"
    root = tmp_path / "output with spaces"
    command = ["bash", "scripts/hpc/ray_tune.sbatch"]
    if expected == 75:
        root.mkdir()
        env.update(PIPELINE_ROOT=str(root), PIPELINE_STAGE="ppo", SLURM_RESTART_COUNT="0")
        root = root / "ppo"
    else:
        command.extend(["--root", str(root), "--sweep-spec", "configs/sweeps/architectures_cpu_smoke.yaml"])
    with subprocess.Popen(command, cwd=adapter.REPO, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        started = {"start:n1", "start:n2", "start:gpu-n1", "start:gpu-n2", "start:driver"}
        try:
            if expected in (75, 143):
                deadline = time.monotonic() + 10
                while process.poll() is None and time.monotonic() < deadline:
                    if events.exists() and started <= set(events.read_text().splitlines()):
                        break
                    time.sleep(.05)
                process.send_signal(signal.SIGUSR1 if expected == 75 else signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == expected, stdout + stderr
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
    attempt = root / ("attempts/9144_r0" if expected == 75 else "attempts/9144")
    rows = (attempt / "allocation.tsv").read_text().splitlines()
    assert [row.split("\t")[:3] for row in rows[1:]] == [[node, str(cpu), str(gpu)] for node, (cpu, gpu) in capacities.items()]
    assert not (attempt / ".ray_auth_token").exists()
    if expected == 2:
        assert "Heterogeneous Slurm" in stderr or "fixed workload layout" in stderr
        assert not events.exists()
    elif expected == 143:
        logged = set(events.read_text().splitlines())
        assert {event.replace("start:", "stop:") for event in started} <= logged
    elif expected == 75:
        logged = events.read_text().splitlines()
        assert "checkpoint:driver" in logged and "stop:driver" not in logged
        assert logged[-2:] == ["interrupted", "requeue"]
    else:
        assert events.read_text().splitlines() == ["preflight", "start:n1", "driver-completed", "stop:n1"]


def test_collector_and_strong_profiles_pass_native_preflight_without_cluster_or_manifest(tmp_path, matrix_env, tune, monkeypatch):
    cp = submitter(matrix_env, "--dry-run", "--tag", "validated")
    assert cp.returncode == 0, cp.stderr
    events = Path(matrix_env["MATRIX_TEST_EVENTS"]).read_text().splitlines()
    assert len(events) == 7 and not any(e.startswith("submit:") for e in events)
    manifest = Path(matrix_env["PROFILE_MATRIX_ROOT"]) / "validated/jobs.tsv"
    with manifest.open() as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    expected = [(f"collector_cuda_{w}", 1, 1, w) for w in (4, 8, 16)]
    expected += [(f"strong_n{n}", n, 1, 16) for n in (1, 2, 3, 6)]
    assert [(r["profile"], int(r["nodes"]), int(r["gpus_per_node"]), int(r["workers"])) for r in records] == expected
    # Only Ray's parameter generator is mocked because Ray is not installed here.
    def forbidden(*args, **kwargs):
        pytest.fail("Validation attempted cluster startup, training, or production revision handling")
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(tune=tune, init=forbidden))
    monkeypatch.setattr(adapter, "current_revision", forbidden)
    monkeypatch.setattr(adapter, "trial", forbidden)
    production = tmp_path / "production"
    production.mkdir()
    sentinel = production / "experiment.json"
    sentinel.write_text("keep production manifest")
    for record in records:
        spec = Path(record["spec"])
        raw = yaml.safe_load(spec.read_text())
        assert raw["seeds"] == ([42] if record["modes"] == "collector" else [42, 43, 44, 45, 46, 47])
        assert raw["total_steps"] == 262144 and raw["resources_per_trial"]["gpu"] == 1
        assert "algorithm.params.n_steps=32768" in raw["fixed_overrides"]
        assert "++algorithm.params.frames_per_batch=4096" in raw["fixed_overrides"]
        assert "algorithm.params.batch_size=1024" in raw["fixed_overrides"]
        assert "algorithm.params.n_epochs=10" in raw["fixed_overrides"]
        monkeypatch.setattr(sys, "argv", ["adapter", "--preflight-only", "--sweep-spec", str(spec),
                           "--root", str(production), "--cluster-nodes", record["nodes"],
                           "--cpus-per-node", record["cpus_per_node"], "--gpus-per-node", record["gpus_per_node"]])
        adapter.main()
        assert sentinel.read_text() == "keep production manifest"
        assert list(production.iterdir()) == [sentinel]


def test_configuration_defaults_optional_types_and_typo_rejection(tmp_path, tune, monkeypatch):
    from support.ray_tune_sweeps import spec_file
    for flag in ("measure_stages", "measure_services"):
        base = load_and_expand_scenario(adapter.SCENARIOS["ppo"])
        assert base["experiment"][flag] is False
        enabled = load_and_expand_scenario(adapter.SCENARIOS["ppo"], overrides=[f"experiment.{flag}=true"])
        validate_experiment_scenario(enabled)
        assert enabled["experiment"][flag] is True
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(tune=tune))
    # measure_cuda_sync is supported natively but absent from the base YAML.
    for override, error in [("experiment.measure_cuda_sync=false", None),
                            ("experiment.profiling_detail_samples=2", None),
                            ('experiment.measure_stages="true"', "requires bool"),
                            ("++experiment.measure_bogus=true", "Unknown configuration path"),
                            ("++experiment.measure_cuda_sync=1", "requires bool"),
                            ("++experiment.profiling_detail_samples=33", r"integer in \[0, 32\]")]:
        spec = spec_file(tmp_path, fixed_overrides=[override])
        monkeypatch.setattr(sys, "argv", ["adapter", "--preflight-only", "--sweep-spec", str(spec)])
        if error:
            with pytest.raises((ValueError, ScenarioError), match=error):
                adapter.main()
        else:
            adapter.main()
    spec = spec_file(tmp_path)
    monkeypatch.setattr(sys, "argv", ["adapter", "--preflight-only", "--sweep-spec", str(spec),
                       "--cluster-nodes", "1", "--cpus-per-node", "2", "--gpus-per-node", "1"])
    with pytest.raises(ValueError, match="do not fit"):
        adapter.main()


def test_invalid_profile_prevents_every_submission(matrix_env):
    env = {**matrix_env, "FAIL_PROFILE": "strong_n1_r1"}
    cp = submitter(env, "--submit", "--tag", "invalid")
    assert cp.returncode != 0
    assert "Failed configurations: strong_n1_r1" in cp.stderr
    assert not any(line.startswith("submit:") for line in Path(env["MATRIX_TEST_EVENTS"]).read_text().splitlines())
    manifest = Path(env["PROFILE_MATRIX_ROOT"]) / "invalid/jobs.tsv"
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 7 and not any(row["job_id"] for row in rows)
    assert [r["profile"] for r in rows if r["preflight_status"] == "failed"] == ["strong_n1"]
    assert "Unknown configuration path" in (manifest.parent / "validation/strong_n1_r1.log").read_text()


@pytest.mark.parametrize("profile,nodes,workers", [
    ("collector_cuda_4", 1, 4), ("strong_n2", 2, 16), ("strong_n3", 3, 16),
])
def test_single_profile_selection(matrix_env, profile, nodes, workers):
    cp = submitter(matrix_env, "--dry-run", "--profile", profile, "--tag", "single")
    assert cp.returncode == 0, cp.stderr
    assert Path(matrix_env["MATRIX_TEST_EVENTS"]).read_text().splitlines() == [f"validate:{profile}_r1"]
    with (Path(matrix_env["PROFILE_MATRIX_ROOT"]) / "single/jobs.tsv").open() as stream:
        row, = csv.DictReader(stream, delimiter="\t")
    assert row["profile"] == profile
    assert (int(row["nodes"]), int(row["gpus_per_node"]), int(row["workers"])) == (nodes, 1, workers)


def test_afterany_chain_and_preserved_ids(matrix_env):
    cp = submitter(matrix_env, "--submit", "--tag", "chain")
    assert cp.returncode == 0, cp.stderr
    events = Path(matrix_env["MATRIX_TEST_EVENTS"]).read_text().splitlines()
    assert all(line.startswith("validate:") for line in events[:7])
    submitted = events[7:]
    assert len(submitted) == 7 and "--dependency" not in submitted[0]
    for index, line in enumerate(submitted[1:], 1):
        assert f"--dependency=afterany:{8000+index}" in line
        assert "--kill-on-invalid-dep=no" in line
    assert all("--partition=gpu" in line and "reserved-example" not in line for line in submitted)
    with (Path(matrix_env["PROFILE_MATRIX_ROOT"]) / "chain/jobs.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [r["job_id"] for r in rows] == [str(i) for i in range(8001, 8008)]
    assert [r["dependency"] for r in rows] == ["", *map(str, range(8001, 8007))]
    # Tag reuse cannot overwrite either IDs or the failed/finished profile outputs.
    again = submitter(matrix_env, "--dry-run", "--tag", "chain")
    assert again.returncode != 0 and "exists" in again.stderr


def test_partial_submission_retains_ids(matrix_env):
    cp = submitter({**matrix_env, "FAIL_SBATCH_AT": "3"}, "--submit", "--tag", "partial")
    assert cp.returncode != 0 and "Failed configurations: collector_cuda_16" in cp.stderr
    with (Path(matrix_env["PROFILE_MATRIX_ROOT"]) / "partial/jobs.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [r["job_id"] for r in rows] == ["8001", "8002"] + [""] * 5
    assert rows[2]["failure_reason"]


def test_summary_reports_failed_elapsed_and_preserves_successful_scaling(tmp_path, monkeypatch, capsys):
    path = adapter.REPO / "scripts/hpc/summarize_ppo_matrix.py"
    spec = importlib.util.spec_from_file_location("matrix_summary", path)
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    monkeypatch.setattr(summary, "REPO", tmp_path)
    states = {"101": "101|91|FAILED|1:0|NonZeroExitCode\n", "102": "102|0|PENDING|0:0|DependencyNeverSatisfied\n",
              "103": "103|100|COMPLETED|0:0|None\n"}
    monkeypatch.setattr(summary.subprocess, "check_output",
                        lambda args, **kwargs: states[args[5]].rstrip() + "||\n")
    manifest = tmp_path / "jobs.tsv"
    fields = "profile experiment_id job_id nodes gpus_per_node cpus_per_node workers envs_per_worker trials steps_per_trial modes learner seeds".split()
    with manifest.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(fields)
        for row in [("failed", "failed", "101"), ("blocked", "blocked", "102"), ("strong_n1", "success", "103")]:
            writer.writerow([*row, 1, 1, 24, 16, 8, 1, 262144, "strong", "cuda", 42])
    root = tmp_path / "outputs/ray_tune_success"
    attempt = root / "attempts/103"
    attempt.mkdir(parents=True)
    (attempt / "execution.json").write_text(json.dumps({"status": "completed", "ensemble_makespan_seconds": 80}))
    (attempt / "hardware_0.json").write_text(json.dumps({"cpu": {"model": "cpu"}, "gpus": [{"model": "gpu"}]}))
    trial = root / "trial_runs" / "ppo_one"
    trial.mkdir(parents=True)
    entry = dict(trial_key="one", config_digest="digest", seed=42)
    settings = dict(root=str(root), experiment_id="success", trial_plan=[entry])
    settings["manifest_digest"] = adapter.digest(settings)
    (root / "experiment.json").write_text(json.dumps(settings))
    (trial / "ray_trial.json").write_text(json.dumps({"settings": dict(experiment_id="success", sweep_trial=entry)}))
    (trial / "run_summary.json").write_text(json.dumps({"environment_steps": 262144, "physics_steps": 262144,
                                                       "agent_steps": 262144, "optimizer_steps": 2560,
                                                       "perf/learner_device": "cuda", "perf/collection_device": "cpu",
                                                       "perf/environment_steps_per_second": 100.,
                                                       "perf/steady_environment_steps_per_second": 120.}))
    (root / "results.json").write_text(json.dumps([{"status": "completed", "error": None,
                                                   **entry, "environment_steps": 262144, "training_output_dir": str(trial)}]))
    summary.run(manifest)
    with (tmp_path / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    failed, blocked, successful = rows
    assert failed["allocation_seconds"] == "91" and failed["slurm_exit_code"] == "1:0"
    assert failed["slurm_state"] == "FAILED" and failed["status"] == "incomplete"
    assert failed["aggregate_decisions_per_second"] == "" and failed["environment_steps_per_second"] == ""
    assert "DependencyNeverSatisfied" in blocked["failure_reason"]
    assert successful["status"] == "valid" and successful["allocation_seconds"] == "100"
    assert float(successful["aggregate_decisions_per_second"]) == 262144 / 80
    assert successful["environment_steps_per_second"] == "100.0"
    assert successful["strong_speedup"] == "1.0"
    assert "1/3 valid allocations" in capsys.readouterr().out
