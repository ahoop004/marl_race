from copy import deepcopy
from pathlib import Path

import pytest

from unified_v2 import controller, slurm
from unified_v2.plan import matrix, settings
from unified_v2.state import read, sha, write


@pytest.fixture
def cluster(monkeypatch):
    commands = {
        'sinfo': ['n1|main*|idle', 'n2|gpu|mix', 'n3|reserved-q1wang|idle'],
        'nodes': [
            'NodeName=n1 CPUTot=40 CPUAlloc=0 RealMemory=120000 AllocMem=0',
            'NodeName=n2 CPUTot=32 CPUAlloc=6 RealMemory=128000 AllocMem=16000 CfgTRES=cpu=32,gres/gpu=4 AllocTRES=cpu=6,gres/gpu=2',
            'NodeName=n3 CPUTot=192 CPUAlloc=0 RealMemory=400000 Gres=gpu:l40s:7',
        ],
        'partition': [
            'PartitionName=main State=UP AllowAccounts=odu AllowQos=normal',
            'PartitionName=gpu State=UP',
            'PartitionName=reserved-q1wang State=UP',
        ],
        'squeue': ['7|other|RUNNING|gpu|odu|normal|6|gpu:2|me|a|b'],
        'qos': ['normal|cpu=768,gres/gpu=14|50||', 'q1wang|cpu=196,gres/gpu=7|10||'],
        'assoc': ['odu||normal||', 'q1wang||q1wang||'],
        'sacct': ['11|old|main|COMPLETED|2026-01-01T00:00:00|2026-01-01T00:00:20|100|cpu=20|100|2G'],
    }
    monkeypatch.setattr(slurm.getpass, 'getuser', lambda: 'me')
    monkeypatch.setattr(
        slurm, 'query', lambda *a: commands[a[2] if a[0] == 'scontrol' else a[3] if a[0] == 'sacctmgr' else a[0]]
    )
    return slurm.discover()


@pytest.fixture
def example(tmp_path):
    spec = settings()
    jobs = matrix(spec)
    plan = dict(root=str(tmp_path), spec=spec, code='revision', preset_sha256='preset', ll_slots=192, jobs=jobs)
    state = dict(
        paused=False,
        jobs={
            i: dict(**j, state='planned', attempts=[], completed_steps=0, configuration_hash='hash')
            for i, j in jobs.items()
        },
        active=list(jobs),
    )
    return plan, state


def test_capacity_and_measured_placement(example, cluster):
    plan, state = example
    j = state['jobs']['E3']
    assert cluster['nodes'][1]['gpus'] == 2 and cluster['nodes'][2]['gpus'] == 7
    assert cluster['history'][0]['delay'] == 20
    assert [p['envs'] for p in slurm.profiles(plan, j, 'main')] == [8, 4, 2]
    assert [p['envs'] for p in slurm.profiles(plan, state['jobs']['P0'], 'gpu')] == [24, 12]
    cfg = plan['spec']['scheduler']

    def choose(p, history=None):
        return slurm.choose(plan, j, deepcopy(cluster), [], history or {}, [p])

    selected = choose('gpu')
    assert selected['name'] == 'GPU-medium'
    cluster['qos']['normal']['gpus'] = 2
    assert not choose('gpu')
    cluster['qos']['normal']['gpus'] = 4
    cfg['accounts']['odu']['cpus'] = 16
    assert not choose('main')
    cfg['accounts']['odu']['cpus'] = 768
    cfg['partitions']['reserved-q1wang']['reserve']['gpus'] = 3
    assert not choose('reserved-q1wang')
    gpu = choose('gpu', {selected['workload']: [dict(rate=50000, peak_mb=50000)]})
    assert gpu['estimate_s'] == j['budget'] / 50000 and gpu['memory_mb'] == 60000
    assert choose('gpu', {selected['workload']: [dict(rate=50000, peak_mb=200000)]})['name'] == 'GPU-small'
    cluster['limited'] = True
    assert choose('main')['name'] == 'CPU-small'


def test_submit_interruption_and_retry(example, cluster, monkeypatch):
    plan, state = example
    manifest = Path(plan['root']) / 'manifest.json'

    def interrupt(cmd):
        assert '--nodes=1' in cmd
        raise KeyboardInterrupt

    monkeypatch.setattr(controller, 'submit', interrupt)
    assert len(controller.schedule(plan, state, deepcopy(cluster), dry=True)) == 1
    assert not manifest.exists()
    with pytest.raises(KeyboardInterrupt):
        controller.schedule(plan, state, cluster, dry=False)
    state = read(manifest)
    job = state['jobs']['P0']
    a = job['attempts'][0]
    assert job['state'] == 'submitting'
    assert not controller.schedule(plan, state, cluster, dry=False)
    cluster['queue'].append(dict(id='12', name=a['name'], user='me', state='RUNNING'))
    controller.refresh(plan, state, cluster)
    assert job['state'] == 'running' and job['slurm_id'] == '12'
    cluster['queue'].pop()
    cluster['history'].append(dict(name=a['name'], id='12', state='NODE_FAIL'))
    controller.refresh(plan, state, cluster)
    assert job['state'] == 'eligible'
    for state_name in ('PREEMPTED', 'TIMEOUT'):
        job['attempts'].append({})
        controller.fail(job, state_name, 2)
    assert job['state'] == 'infrastructure_failed'
    controller.fail(job, 'nonfinite checkpoint', 4)
    assert job['state'] == 'failed'


def test_gate_blocks_only_descendants(example, tmp_path):
    plan, state = example
    jobs = state['jobs']
    for name in ['P0', 'pin']:
        jobs[name]['state'] = 'completed'
    j = jobs['L3']
    path = tmp_path / 'best.pt'
    write(path, {})
    result = dict(
        output=str(tmp_path),
        files={path.name: sha(path)},
        target=j['budget'],
        completed_steps=j['budget'],
        validation=dict(clean_completion_rate=0.94),
        sha256=sha(path),
        checkpoint=path.name,
    )
    controller.finish(plan, j, dict(configuration_hash='hash', result=result))
    controller.dependencies(jobs)
    assert j['state'] == 'validation_failed'
    assert jobs['bank']['state'] == jobs['D1']['state'] == 'blocked'
    assert jobs['P5']['state'] == jobs['F3']['state'] == jobs['L1']['state'] == 'eligible'
    path.write_text('changed')
    with pytest.raises(ValueError):
        controller.verify(result)


def test_profile_fallback_walltime_exclusions_and_reservations(example, cluster):
    plan, state = example
    job = state['jobs']['H1-K05']
    cluster['limited'] = True
    cluster['partitions']['gpu']['MaxTime'] = '04:30:00'
    plan['spec']['evaluation']['workers'] = 8
    p = slurm.choose(plan, job, deepcopy(cluster), [], {}, ['gpu'])
    assert (p['cpus'], p['workers'], p['collectors']) == (26, 8, 16)
    cmd = controller.command(plan, dict(profile=p, name='example', experiment=job['id']))
    assert {'--exclude=d3-w4140b-05', '--gres=gpu:1', '--time=04:30:00'} <= set(cmd)
    cluster['nodes'][1]['name'] = 'd3-w4140b-05'
    assert not slurm.choose(plan, job, cluster, [], {}, ['gpu'])
    cluster['groups']['normal'] = dict(jobs=1)
    assert not slurm.choose(plan, job, cluster, [], {}, ['main'])
    cluster['groups']['normal'].clear()
    cluster['queue_known'] = False
    assert controller.schedule(plan, state, cluster, dry=False) == []


def test_automatic_scope_and_cancel_identity(example, cluster, monkeypatch, tmp_path):
    from types import SimpleNamespace

    plan, state = example
    state['plan_sha256'] = controller.digest(plan)
    write(tmp_path / 'plan.json', plan)
    write(tmp_path / 'manifest.json', state)
    calls = []
    monkeypatch.setattr(slurm, 'discover', lambda: deepcopy(cluster))
    monkeypatch.setattr(controller, 'submit', lambda cmd: calls.append(cmd) or str(len(calls)))
    monkeypatch.setattr(controller.subprocess, 'run', lambda cmd, **kw: calls.append(cmd))
    args = SimpleNamespace(action='dry-run', automatic=True, select=['bank'], partition=None)
    controller.manage(tmp_path, args)
    assert not calls and read(tmp_path / 'manifest.json') == state
    args.action = 'start'
    controller.manage(tmp_path, args)
    active = read(tmp_path / 'manifest.json')
    assert len(calls) == 2 and '--begin=now+5minutes' in calls[1]
    assert set(active['active']) == {'P0', 'pin', 'bank', 'L1', 'L2', 'L3', 'L4', 'L5'}
    name = active['jobs']['P0']['attempts'][0]['name']
    args.action, args.select = 'cancel', ['P0']
    cluster['queue'].append(dict(id='1', name=name, user='somebody_else'))
    with pytest.raises(ValueError, match='ownership'):
        controller.manage(tmp_path, args)
    assert len(calls) == 2
    cluster['queue'][-1]['user'] = 'me'
    controller.manage(tmp_path, args)
    assert calls[-1] == ['scancel', '1']
    assert read(tmp_path / 'manifest.json')['jobs']['P0']['state'] == 'cancelling'


def test_automatic_fallback_reserves_controller_without_blocking_main(example, cluster):
    plan, state = example
    state['automatic'] = True
    cluster.update(nodes=[], limited=True)
    actions = controller.schedule(plan, state, cluster, dry=True, partitions=['main'])
    assert len(actions) == 1 and actions[0]['profile']['name'] == 'CPU-small'
    plan['spec']['scheduler']['partitions']['main']['ceiling']['jobs'] = 1
    assert not controller.schedule(plan, state, cluster, dry=True, partitions=['main'])
