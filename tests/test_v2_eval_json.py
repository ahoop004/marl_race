"""Regression coverage for the V2 benchmark export and live controller migration."""
from contextlib import nullcontext
from hashlib import sha256
import json
import subprocess
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from hierarchical import benchmark
from unified_v2 import controller, heldout, policy
from unified_v2.state import REPO, digest


def test_resume_numpy_benchmark(tmp_path, monkeypatch):
    task = SimpleNamespace(possible_agents=['car'], close=Mock())
    monkeypatch.setitem(sys.modules, 'core.task_builder', SimpleNamespace(create_race_task=lambda *a, **k: task))
    monkeypatch.setitem(sys.modules, 'training.runtime', SimpleNamespace(
        preserve_random_state=nullcontext, seed_process=lambda seed: None))
    monkeypatch.setattr(benchmark, 'load_characteristics', lambda path: None)
    monkeypatch.setattr(benchmark, 'spawn', lambda *args: {})
    monkeypatch.setattr(benchmark, 'initial_state', lambda *args: dict(s_m=np.float32(1.25)))

    def episode(*args, on_reset, trace_context, **kwargs):
        on_reset(None)
        summary = trace_context['output'] / 'routing/one/routing_summary.json'
        summary.parent.mkdir(parents=True)
        summary.write_text('{"artifacts": {}}')
        return SimpleNamespace(
            record=dict(routing_episode_id='one', routing_summary=str(summary), steps=np.int64(1)),
            physics=dict(ok=np.bool_(True), v=np.array([1.25], dtype=np.float32)))

    run = Mock(side_effect=episode)
    monkeypatch.setitem(sys.modules, 'training.evaluation', SimpleNamespace(run_evaluation_episode=run))
    trial = dict(mode='lap', seconds=1, path='track', start_m=0, lateral=0, heading=0, speed=1, seed=42)
    scenario = dict(environment=dict(timestep=0.05, max_speed=4), evaluation={}, experiment=dict(seed=42),
                    _benchmark_policy=dict(name='G1', sha256='abc'))
    job = tmp_path, scenario, [trial], [None], True
    assert benchmark.run_group(job) == {'completed': 1}
    folder = tmp_path / benchmark.digest([trial, 'abc'])
    report = json.loads((folder / 'evaluation_report.json').read_text())
    summary = json.loads((folder / 'routing/one/routing_summary.json').read_text())
    assert report['benchmark'] == summary['benchmark']
    assert summary['benchmark']['initial']['s_m'] == 1.25
    assert summary['benchmark']['physics'] == {'ok': True, 'v': [1.25]}
    assert report['episode_results'][0]['race_record']['steps'] == 1
    assert benchmark.run_group(job) == {'resumed': 1}
    assert run.call_count == 1
    assert benchmark.digest([np.float32(1.25)]) == benchmark.digest([1.25])
    with pytest.raises(ValueError):
        benchmark._json([np.float32(np.nan)])
    with pytest.raises(TypeError):
        benchmark._json(object())


def test_recover_only_failed_legacy_benchmarks():
    error = 'TypeError: Object of type float32 is not JSON serializable'
    def job(kind='evaluate', state='failed', failure=error, **attempt):
        return dict(kind=kind, state=state, depends=[], failure=failure, attempts=[dict(failure=failure, **attempt)])
    jobs = dict(frozen=job(), geometry=job('selector'), running=job('train', 'running'),
                done=job(state='completed'), other=job(failure='other'), new=job(evaluation_revision='fixed'),
                train=job('train'), gate=job('train', 'validation_failed'), held=job())
    jobs['analysis'] = dict(kind='analysis', state='blocked', depends=['geometry', 'frozen'])
    selected = set(jobs) - {'held'}
    assert controller.recover_json(jobs, selected) == ['frozen', 'geometry']
    controller.dependencies(jobs)
    assert jobs['analysis']['state'] == 'waiting'
    assert jobs['geometry']['attempts'][0]['failure'] == error
    assert jobs['running']['state'] == 'running'
    assert controller.recover_json(jobs, selected) == []


def test_pinned_evaluation_checkout(monkeypatch):
    # Verify the approved evaluation checkout even when the working tree has advanced.
    revision = '096f3b308e0dbe064b5bf418f3e23864d95ee068'
    hashes = {path: sha256(subprocess.check_output(['git', 'show', f'{revision}:{path}'], cwd=REPO)).hexdigest()
              for path in policy.BASELINE_FILES}
    assert digest(hashes) == policy.BASELINE_SHA256
    old = dict(scheduler_repo='/old', scheduler_revision='66880f2a83fdae4dabbdc88e42588b6c5e48bdb5',
               original_revision='base', execution_repo='/exec')
    audit = dict(old, scheduler_repo=str(REPO), scheduler_revision='new', evaluation_code='hash')
    plan = dict(root='/test', git=dict(commit='base'), orchestration=audit, baseline_ids=['P1'],
                baseline_repo='/plus', spec=dict(scheduler=dict(walltime='01:00:00', partitions={'main': {}})))
    assert heldout.compatible_binding(plan, old)
    assert not heldout.compatible_binding(plan, dict(old, scheduler_revision='untrusted'))
    monkeypatch.setattr(policy, 'history', lambda *args: [audit])
    profile = dict(partition='main', account='odu', qos='normal', cpus=2, memory_mb=2048, gpus=0)
    a = dict(name='uv2-test', experiment='eval-P0', profile=profile, evaluation_revision='new')
    assert policy.evaluator_hash(plan, dict(kind='evaluate'), a) == 'hash'
    assert '--chdir=' + str(REPO) in controller.command(plan, a)
    with pytest.raises(ValueError):
        policy.evaluator_hash(plan, dict(kind='train', family='fixed'), a)
    with pytest.raises(ValueError):
        policy.evaluator_hash(plan, dict(kind='selector'), dict(a, evaluation_revision='other'))
    del a['evaluation_revision']
    for name, repo in [('P1', '/plus'), ('H1-K05', '/exec')]:
        assert '--chdir=' + repo in controller.command(plan, dict(a, experiment=name))
