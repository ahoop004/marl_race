import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location(
    'upload_v2_evaluations', Path(__file__).resolve().parents[1] / 'tools/upload_v2_evaluations.py')
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (data if isinstance(data, str) else json.dumps(data)).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def fixture(root):
    jobs = {'P0': dict(family='backbone', kind='train', state='completed'),
            'running': dict(kind='evaluate', state='running'),
            'broken': dict(kind='selector', state='failed')}
    state = dict(plan_sha256='abc', jobs=jobs, baselines=dict(jobs={}), heldout=dict(jobs={}))
    for name, split in [('eval-P0', 'validation'), ('G1-K05', 'validation'),
                        ('test-P0', 'test'), ('original-P0', 'original')]:
        selector = name == 'G1-K05'
        policy = name if selector else 'P0'
        output = root / 'attempts' / name
        result = dict(output=str(output), files={}, counts=dict(completed=3, skipped=1))
        job = dict(kind='selector' if selector else 'evaluate', state='completed',
                   configuration_hash='cfg', result=result, family='geometry' if selector else 'frozen')
        if not selector:
            job['policy'] = policy
        if split == 'validation':
            jobs[name] = job
        else:
            job.update(split=split, family='heldout')
            state['heldout']['jobs'][name] = job
        lines = []
        for i in range(4):
            key = str(i)
            folder = root / name / 'shards' / key
            b = dict(experiment=policy, split=split, target=None, mode='lap', map='circle', speed=2,
                     condition=key, trial_id=key, training_seed=42, checkpoint='sha', start_m=0)
            if i >= 2:
                b.update(mode='segment', target={'type': 'hairpin'}, failure_reason='timeout',
                         target_progress=0.5, traversal_success=False, approach_success=True, post_exit_success=False)
            if i == 3:
                b['skipped'] = 'invalid'
            else:
                metrics = {}
                if selector:
                    k = i + 1
                    metrics = {'hl_decisions': 1, 'll_decisions': k, 'switches': 0, 'forward_progress_m': 3,
                               'mean_requested_k': 5, 'requested_k/5': 1, f'executed_k/{k}': 1,
                               'selection/base/execution_fraction': float(i == 0)}
                write(folder / 'routing/ep/routing_summary.json',
                      dict(checkpoint='sha', episode_id='ep', benchmark=b, metrics=metrics))
            agent = dict(timeout=False, mean_valid_lap_time_s=40 + i, mean_speed_m_s=3)
            race = dict(agents=dict(car=agent), collision_observed=i == 1, routing_episode_id='ep',
                        mean_net_progress_laps=1.2, strict_clean_finish=i == 0)
            path = folder / 'evaluation_report.json'
            sha = write(path, dict(benchmark=b, episode_results=[] if i == 3 else [dict(race_record=race)]))
            result['files'][key + '/evaluation_report.json'] = sha
            lines.append(json.dumps(dict(policy=policy, split=split, source=str(path),
                                         checkpoint='sha', report_hash=sha)))
        if split != 'validation':
            result.update(policy_sha256='sha', files={'episodes.jsonl': write(output / 'episodes.jsonl', '\n'.join(lines))})
    write(root / 'manifest.json', state)


def test_metrics(tmp_path):
    fixture(tmp_path)
    jobs = list(u.completed(tmp_path))
    assert len(jobs) == 4
    for meta, result in jobs:
        rows, scores, hist = u.summarize(tmp_path, meta, result)
        assert len(rows) == 4 and scores['coverage/skipped'] == 1
        assert all(type(r['timeout']) is int for r in rows if not r['skipped'])
        assert scores['lap/clean_completion_rate'] == scores['lap/collision_rate'] == 0.5
        assert scores['lap/successful_lap_time_s'] == 40
        assert scores['lap/normalized_progress'] == 1
        assert scores['maneuver/hairpin/traversal_success_rate'] == 0
        if meta['policy'] == 'P0':
            assert not hist and 'routing/hl_decisions' not in scores
        else:
            assert scores['routing/selection/base/execution_fraction'] == 1/6
            assert scores['routing/mean_executed_k'] == 2
            assert hist[-1] == [5, 3, 0]


def test_reject_changed_report(tmp_path):
    fixture(tmp_path)
    write(tmp_path / 'eval-P0/shards/0/evaluation_report.json', {})
    with pytest.raises(ValueError, match='Checksum'):
        u.summarize(tmp_path, *next(u.completed(tmp_path)))


def test_repeat_and_failed_upload(tmp_path, monkeypatch):
    fixture(tmp_path)
    run = Mock(step=0, disabled=False, offline=False)
    wb = Mock()
    wb.init.return_value = run
    monkeypatch.setitem(sys.modules, 'wandb', wb)
    args = SimpleNamespace(root=tmp_path, output=tmp_path / 'outside', mode='online', entity='lab', project='eval')
    def export():
        u.process(args, *next(u.completed(tmp_path)))
    run.log.side_effect = RuntimeError('network')
    with pytest.raises(RuntimeError):
        export()
    run.log.side_effect = None
    export()
    export()
    assert wb.init.call_count == 2
    assert wb.init.call_args_list[0].kwargs['id'] == wb.init.call_args_list[1].kwargs['id']
