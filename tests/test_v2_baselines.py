from copy import deepcopy
from pathlib import Path

import pytest
from unified_v2 import baselines as b
from unified_v2 import controller as ctl
from unified_v2.plan import scenario
from unified_v2.state import digest, load, write, REPO
from support.unified_v2 import plan  # noqa: F401


def test_comparison(plan, tmp_path):
    original = deepcopy(plan)
    extra = b.build(plan)
    jobs = extra['jobs']
    assert len(jobs) == 11 and sum(j['budget'] for j in jobs.values()) == 61440000
    assert plan == original
    view = dict(plan, curriculum=extra['curriculum'])
    ids = set()
    for name in b.IDS:
        c = scenario(view, jobs[name])
        p5 = scenario(plan, plan['jobs']['P5'])
        assert c['evaluation'] == p5['evaluation'] and c['maps'] == p5['maps']
        assert c['reward'] == p5['reward'] and c['training_defaults'] == p5['training_defaults']
        assert c['experiment']['total_steps'] == 12288000
        assert c['_launch']['configuration_hash'] == jobs[name]['configuration_hash']
        ids.add(c['wandb']['id'])
        if name in b.STRICT:
            assert c['continual']['rehearsal'] == (0.2 if name in ('P10', 'P12') else 0.0)
            assert c['continual']['gate']['strict']
        else:
            assert not c.get('continual')
        if name in ('P11', 'P12'):
            assert c['adaptation'] == p5['adaptation']
        else:
            assert c['adaptation']['mode'] == 'scratch'
    assert len(ids) == 5
    root = Path(plan['root'])
    extra['binding'] = {'scheduler_repo': str(REPO)}
    write(root / b.FILE, extra)
    write(root / 'plan.json', plan)
    state = dict(
        plan_sha256=digest(plan),
        jobs={i: dict(j, state='waiting') for i, j in plan['jobs'].items()},
        active=list(plan['jobs']),
        baselines=dict(
            active=list(jobs),
            sha256=digest(extra),
            jobs={i: dict(j, state='planned') for i, j in jobs.items()},
        ),
    )
    state['jobs']['P0'].update(state='running', slurm_id='8377426')
    write(root / 'manifest.json', state)
    loaded, state = load(root)
    combined = b.expand(loaded, state)
    ctl.dependencies(state['jobs'])
    assert len(state['active']) == 118
    assert {i for i, j in state['jobs'].items() if j['state'] == 'eligible'} == {'P1', 'P9', 'P10'}
    state['jobs']['pin']['state'] = 'completed'
    ctl.dependencies(state['jobs'])
    assert state['jobs']['P11']['state'] == state['jobs']['P12']['state'] == 'eligible'
    state['jobs']['P9']['state'] = 'running'
    b.save(root, state)
    frozen, original = load(root)
    assert frozen == plan and len(original['jobs']) == 107 and len(original['active']) == 107
    assert original['jobs']['P0']['slurm_id'] == '8377426'
    b.expand(frozen, original)
    assert original['jobs']['P9']['state'] == 'running'
    profile = dict(qos='normal', account='odu', cpus=12, gpus=0, memory_mb=49152, partition='main')
    for name, expected in [('P0', '/original'), ('P9', str(REPO))]:
        cmd = ctl.command(
            dict(combined, orchestration=dict(execution_repo='/original')),
            dict(profile=profile, experiment=name, name='job'),
        )
        assert '--chdir=' + expected in cmd
    write(root / b.FILE, dict(extra, parent='tampered'))
    with pytest.raises(ValueError):
        b.expand(*load(root))


def test_endings():
    cfg = dict(tasks=[dict(name='X')])
    data = dict(
        protocol=cfg,
        task_order=['X'],
        global_steps=100,
        mastered_count=0,
        completed_tasks=0,
        mastered_tasks=[],
        stages=[],
        complete=False,
        unfinished_task='X',
        stop_reason='global_budget_exhausted',
    )
    assert b.outcome(cfg, data, 100, 100) == 'global_budget_exhausted'
    with pytest.raises(ValueError):
        b.outcome(cfg, data, 100, 120)
    data.update(
        mastered_count=1,
        completed_tasks=1,
        mastered_tasks=['X'],
        stages=[dict(reason='mastered')],
        complete=True,
        stop_reason='all_mastered',
    )
    assert b.outcome(cfg, data, 100, 120) == 'all_mastered'
