from contextlib import nullcontext
import json
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from hierarchical import benchmark


def test_resume_numpy_benchmark(tmp_path, monkeypatch):
    task = SimpleNamespace(possible_agents=['car'], close=Mock(), config=dict(selector={}),
                           bank=SimpleNamespace(manifest=[dict(name='base', sha256='abc')], training_seeds=[42]))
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
                    hierarchical=dict(selector={}))
    job = tmp_path, scenario, [trial], [0], True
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


def test_offline_legacy_and_linked_races(tmp_path):
    import json
    from hierarchical.analysis import analyze
    from utils.artifacts import json_digest

    for size in (1, 2, 4):
        lineup = {str(i): {} for i in range(size)}
        for policy in ('old', 'new'):
            folder = tmp_path / str(size) / policy
            folder.mkdir(parents=True)
            meta = dict(scenario=str(size), method=policy, training_seed=7, seeds=[1, 2])
            races, cars = [], []
            for seed in meta['seeds']:
                ok = policy == 'new' or seed == 1
                agents = {a: dict(team='trainable' if int(a) < max(1, size//2) else 'fixed',
                          start_pose=[int(a), seed, 0], finished=ok, normalized_progress=.9876543210987654,
                          mean_valid_lap_time_s=2.1 if ok else None) for a in lineup}
                race = dict(seed=seed, episode_id=str(seed), map_id='fixture', valid_laps=int(ok),
                            lineup_id=json_digest(lineup), at_least_one_finished=ok, mean_valid_lap_time_s=2.1)
                if policy == 'old':
                    race['agents'] = agents
                else:
                    cars.extend(dict(car, agent_id=a, episode_id=str(seed)) for a, car in agents.items())
                races.append(race)
            if cars:
                meta.update(episodes=races, agent_results=cars[::-1], lineup=lineup, lineup_id=json_digest(lineup),
                            summary=dict(episodes=2))
            else:
                meta.update(episode_results=races)
            (folder / 'evaluation_report.json').write_text(json.dumps(meta))
    data = analyze([tmp_path], tmp_path / 'offline', reference='old')
    pairs = data['paired']
    assert set(pairs.matched) == {2}
    assert set(pairs[pairs.metric == 'completion'].a_minus_b) == {.5}
    assert set(pairs[pairs.metric == 'lap_time_s'].eligible) == {1}
    assert set(data['agents'].progress) == {.9876543210987654}
    assert set(pairs.scope) == {'race', 'team', 'agent'}
