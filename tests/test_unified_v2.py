"""Single-seed plan and tiny CPU checks. Never open production output paths."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import p1_factorial as factorial

from unified_v2.plan import build, digest, scenario, settings
from unified_v2.state import subset


@pytest.fixture(scope='module')
def plan(tmp_path_factory):
    spec = factorial.SPEC
    row = factorial.design()[0]
    params = {**spec['fixed'], **{k: row[k] for k in factorial.FACTORS}}
    row.update(
        seed=42,
        run_id='fixture',
        wandb_id='fixture',
        budget=9216000,
        index=0,
        evaluation_workers=8,
        sweep_stage='screening',
        parameters={f'algorithm.params.{k}': v for k, v in params.items()},
    )
    source = {'resolved': factorial.compose(row)}
    return build(tmp_path_factory.mktemp('plan'), settings(), dict(source=source, sha256=digest(source)))


def test_matrix(plan):
    jobs = plan['jobs']
    runs = [j for j in jobs.values() if j['kind'] == 'train']
    assert len(runs) == 48 and sum(j['budget'] for j in runs) == 534528000
    assert sum(j['kind'] == 'selector' for j in jobs.values()) == 8
    assert sum(j['kind'] == 'evaluate' for j in jobs.values()) == 48
    assert subset(jobs, ['bank']) == {'bank', 'pin', 'P0', 'L1', 'L2', 'L3', 'L4', 'L5'}
    assert len({j['configuration_hash'] for j in jobs.values()}) == len(jobs)
    for j in runs:
        c = scenario(plan, j)
        p = c['training_defaults']
        assert c['reward'] == c['agents']['car_0']['reward'] == plan['base']['reward']
        assert p['gamma'] == 0.999
        assert not any('test_' in m for m in c['maps']['available'])
        assert not c['evaluation']['no_progress']['timeout_s']
        if 'method' in j:
            assert c['adaptation']['mode'] == 'scratch'
            assert 'log_std_init' not in p and p['frames_per_batch'] == 64
            assert len(c['maps']['train']) == 40 and len(c['maps']['selection']) == 8
            if j['id'].startswith('D'):
                assert j['choices'] == [5, 10, 15, 20]
            elif j['id'].startswith('E'):
                assert j['choices'] == list(range(1, 21))
            else:
                assert j['k'] in (5, 10, 15, 20)
        else:
            assert c['pipeline']['slots'] == 192
    for i, skill in enumerate(['straight', 'sweeper', 'hairpin', 'chicane', 's_curve'], 1):
        assert jobs[f'L{i}']['skill'] == jobs[f'F{i}']['skill'] == skill


def test_ranking():
    from training.hooks import EvaluationCheckpointHook

    def score(rate, progress, lap):
        return EvaluationCheckpointHook.selection_score(
            dict(clean_completion_rate=rate, earned_normalized_progress=progress, successful_lap_time_s=lap),
            'clean_progress_time',
        )

    assert score(1.0, 1.0, 10) > score(1.0, 1.0, 11) > score(1.0, 1.0, None) > score(0.99, 1.0, 8)
    assert score(0.5, 0.8, 11) > score(0.5, 0.7, 2)
    assert score(0.5, 0.8, None) == score(0.5, 0.8 + 1e-12, float('nan'))


@pytest.mark.parametrize(
    'n,low,high',
    [(12288, 1024, 1024), (6144, 512, 512), (4096, 341, 342), (3072, 256, 256), (103, 8, 9), (5, 1, 1)],
)
def test_balanced(n, low, high):
    from agents.torchrl_updates import balanced_sizes

    sizes = balanced_sizes(n, 12)
    assert (min(sizes), max(sizes), sum(sizes), len(sizes)) == (low, high, n, min(n, 12))


@pytest.fixture(scope='module')
def bank(plan):
    """Construct tiny test artifacts from untrained V2 policies in a temporary root."""
    import torch
    from phase2 import parity

    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from unified_v2.state import sha

    torch.set_num_threads(1)
    skills = []
    for i in range(6):
        name = f'L{i}' if i else 'P0'
        c = scenario(plan, plan['jobs'][name])
        task = create_race_task(c)
        try:
            agent = create_learner('ppo', task.spec, learner_params(c, task.spec, 'ppo'))
            if i:
                agent.initialize_from_checkpoint(Path(skills[0]['checkpoint']), scope='actor_and_critic')
            path = Path(plan['root']) / (name + '.pt')
            split = dict(train=c['maps']['train'], eval=c['maps']['selection'])
            agent.save_checkpoint(
                path, configuration=c, provenance=dict(seed=42, map_split=split), selection={'fixture': True}
            )
            skills.append(
                dict(id=i, name=plan['jobs'][name].get('skill', 'base'), checkpoint=str(path), sha256=sha(path))
            )
        finally:
            task.close()
    parity(dict(skills=skills))
    return dict(skills=skills)


def test_parallel_adaptive_parity(plan, bank, tmp_path):
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.evaluation_pool import EvaluationPool
    from unified_v2.state import sha

    c = scenario(plan, plan['jobs']['E2'])
    c['hierarchical']['bank'] = bank
    c['_benchmark_hash_trajectory'] = True
    c['evaluation'].update(max_steps=7, episodes=4, workers=2)
    task = create_race_task(c)
    try:
        params = learner_params(c, task.spec, 'ppo')
        policy = create_learner('ppo', task.spec, params)
        file = tmp_path / 'test.pt'
        policy.save_checkpoint(file, progress={'updates': 1})
        args = ('ppo', c, None, task.spec, params)
        results = []
        for n in (1, 2):
            pool = EvaluationPool(args, n)
            try:
                summary, stats = pool.evaluate(file, (sha(file), 1))
                assert stats['evaluation_workers'] == n
                keys = [
                    'map_id',
                    'seed',
                    'spawn_configuration',
                    'trajectory_sha256',
                    'strict_clean_finish',
                    'mean_net_progress_laps',
                    'geometry_metrics',
                ]
                results.append(
                    (summary['evaluation_protocol'], [{k: r[k] for k in keys} for r in summary['episode_results']])
                )
            finally:
                pool.close()
        assert results[0] == results[1]
    finally:
        task.close()


def test_segment_preserves_k_and_resumes(plan, bank, tmp_path):
    from core.task_builder import create_race_task
    from hierarchical.benchmark import run_policy
    from training.algorithms import create_learner, learner_params
    from training.routing_export import read_traces
    from unified_v2.state import sha

    cfg = dict(
        plan['spec']['benchmark'],
        maps=['validation_composite_01'],
        lap_seconds=0.15,
        segment_seconds=0.15,
        max_segments_per_map=1,
    )
    for name in ['G2-K20', 'P0', 'D2']:
        c = scenario(plan, plan['jobs'][name])
        if name == 'P0':
            descriptor = dict(bank['skills'][0], name=name)
        else:
            c['hierarchical']['bank'] = bank
            descriptor = dict(name=name, sha256=digest(c))
            if name == 'D2':
                task = create_race_task(c)
                try:
                    learner = create_learner('ppo', task.spec, learner_params(c, task.spec, 'ppo'))
                    ckpt = tmp_path / 'D2.pt'
                    learner.save_checkpoint(ckpt, configuration=c)
                    descriptor.update(checkpoint=str(ckpt), sha256=sha(ckpt))
                finally:
                    task.close()
        c['_benchmark_policy'] = descriptor
        path = tmp_path / name
        assert run_policy(path, c, cfg, 1)['completed'] == 2
        assert run_policy(path, c, cfg, 1)['resumed'] == 2
        if name != 'P0':
            for file in path.rglob('routing_summary.json'):
                macros = dict(read_traces(file))['routing_decisions']
                allowed = [20] if name == 'G2-K20' else [5, 10, 15, 20]
                assert len(macros) == 1 and macros[0]['requested_duration_ll_decisions'] in allowed
                assert macros[0]['duration_ll_decisions'] <= 3 and macros[0]['early_termination']
    from hierarchical.analysis import analyze

    analyze([tmp_path / 'P0', tmp_path / 'G2-K20', tmp_path / 'D2'], tmp_path / 'report', examples=0)
    assert (tmp_path / 'report' / 'performance.csv').exists()
    from unified_v2.analysis import temporal

    temporal(tmp_path / 'report')
    assert (tmp_path / 'report' / 'decision_rates.csv').exists()


def test_all_hierarchical_actor_contracts(plan, bank):
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.on_policy import OnPolicyTrainer

    for j in plan['jobs'].values():
        if 'method' not in j:
            continue
        c = scenario(plan, j)
        c['hierarchical']['bank'] = bank
        task = create_race_task(c)
        try:
            learner = create_learner('ppo', task.spec, learner_params(c, task.spec, 'ppo'))
            assert learner.minibatches == 12
            assert learner.gae.gamma == 0.999 and learner.gae.lmbda == 0.98
            assert learner.network_config['actor_hidden_dims'] == [128, 128]
            assert tuple(j.get('choices', [])) == task.action_contract.durations
            if j['id'] == 'D1':
                for count in [8, 16, 32]:
                    trainer = OnPolicyTrainer(
                        task,
                        learner,
                        algorithm='ppo',
                        scenario=c,
                        parallel_envs=count,
                        envs_per_worker=64 // count,
                    )
                    seeds = [
                        (w.worker * w.envs_per_worker + i, w.seed + i)
                        for w in trainer._process_factories()
                        for i in range(w.envs_per_worker)
                    ]
                    assert seeds == [(i, 42 + i) for i in range(64)]
        finally:
            task.close()


def test_recover_short_rollout_in_new_attempt(plan, bank, tmp_path):
    from types import SimpleNamespace

    from application.train import run_training
    from core.agent_roles import resolve_agent_roles
    from loggers.console import ConsoleLogger
    from unified_v2.state import read, sha, write
    from unified_v2.worker import train

    c = scenario(plan, plan['jobs']['E4'])
    c['hierarchical'].update(bank=bank, rollout_ll_steps=16)
    c['experiment'].update(parallel_envs=2, envs_per_worker=2, total_steps=60, stop_after_steps=16)
    c['environment']['max_steps'] = 6
    c['evaluation'].update(episodes=8, max_steps=6, every_steps=20, workers=1)
    c['training_defaults'].update(frames_per_batch=4, n_steps=16, n_epochs=1, minibatches=3)
    c['checkpoint']['milestones'] = [20]
    c['wandb']['enabled'] = False
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    write(a / 'scenario.json', c)
    args = SimpleNamespace(
        checkpoint=None, output_dir=str(a), run_id=c['experiment']['name'], scenario=str(a / 'scenario.json')
    )
    run_training(c, args, ConsoleLogger(), Path('scenarios').resolve(), resolve_agent_roles(c['agents']))
    latest = sha(a / 'latest.pt')
    first = read(a / 'telemetry.json')
    assert 16 <= first['ll_batch'] < 16 + 4 * 6 and first['batch_optimizer_steps'] == 3
    c['experiment']['stop_after_steps'] = None
    result = train(b, c, a)
    last = read(b / 'telemetry.json')
    assert sha(a / 'latest.pt') == latest and (b / 'step_20.pt').exists()
    assert last['ll_decisions'] == result['completed_steps'] and 60 <= last['ll_decisions'] < 60 + 4 * 6
    assert last['hl_decisions'] > first['hl_decisions']
    assert last['optimizer_steps'] == last['updates'] * 3
    assert last['minibatch_max'] - last['minibatch_min'] <= 1
