import json
from copy import deepcopy
from pathlib import Path

import pytest

from unified_v2 import controller, slurm
from unified_v2.plan import matrix, settings
from unified_v2.state import read, sha, write


@pytest.fixture
def responses(monkeypatch):
    commands = {
        'sinfo': ['n1|main*|idle', 'n2|gpu|mix', 'n3|reserved-q1wang|idle'],
        'nodes': [
            'NodeName=n1 CPUTot=40 CPUAlloc=0 RealMemory=120000 AllocMem=0',
            'NodeName=n2 CPUTot=32 CPUAlloc=6 RealMemory=128000 AllocMem=16000 CfgTRES=cpu=32,gres/gpu=4 AllocTRES=cpu=6,gres/gpu=2',
            'NodeName=n3 CPUTot=192 CPUAlloc=0 RealMemory=400000 AllocMem=0 Gres=gpu:l40s:7 AllocTRES=',
        ],
        'partition': [
            'PartitionName=main State=UP AllowAccounts=odu AllowQos=normal',
            'PartitionName=gpu State=UP',
            'PartitionName=reserved-q1wang State=UP',
        ],
        'squeue': [
            json.dumps(
                dict(
                    jobs=[
                        dict(
                            job_id=7,
                            name='other',
                            job_state=['RUNNING'],
                            partition='gpu',
                            account='odu',
                            qos='normal',
                            user_name='me',
                            tres_alloc_str='cpu=6,mem=16000M,gres/gpu=2',
                        )
                    ]
                )
            )
        ],
        'qos': ['normal|cpu=768,gres/gpu=14|50||||||||||', 'q1wang|cpu=196,gres/gpu=7|10||||||||||'],
        'assoc': ['odu||normal|||||||me|', 'q1wang||q1wang|||||||me|'],
        'sacct': ['11|old|main|COMPLETED|2026-01-01T00:00:00|2026-01-01T00:00:20|100|cpu=20|100|2G'],
    }
    for i in range(2, 6):
        commands['sinfo'].append(f'cpu{i}|main|idle')
        commands['nodes'].append(commands['nodes'][0].replace('n1', f'cpu{i}'))
    for i in range(2, 5):
        commands['sinfo'].append(f'gpu{i}|gpu|idle')
        commands['nodes'].append(
            f'NodeName=gpu{i} CPUTot=32 CPUAlloc=0 RealMemory=128000 AllocMem=0 CfgTRES=gres/gpu=4 AllocTRES='
        )
    monkeypatch.setattr(slurm.getpass, 'getuser', lambda: 'me')
    monkeypatch.setattr(
        slurm,
        'query',
        lambda *a: commands[a[2] if a[0] == 'scontrol' else a[3] if a[0] == 'sacctmgr' else a[0]],
    )
    return commands


@pytest.fixture
def cluster(responses):
    return slurm.discover()


@pytest.fixture
def example(tmp_path):
    spec = settings()
    jobs = matrix(spec)
    plan = dict(
        root=str(tmp_path), spec=spec, code='revision', preset_sha256='preset', ll_slots=192, jobs=jobs
    )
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
    assert selected['name'] == 'GPU-small'
    cluster['qos']['normal']['gpus'] = 2
    assert not choose('gpu')
    cluster['qos']['normal']['gpus'] = 4
    cfg['accounts']['odu']['cpus'] = 16
    assert not choose('main')
    cfg['accounts']['odu']['cpus'] = 768
    cfg['partitions']['reserved-q1wang']['floor']['gpus'] = 7
    assert not choose('reserved-q1wang')
    gpu = choose('gpu', {selected['workload']: [dict(rate=50000, peak_mb=50000)]})
    assert gpu['estimate_s'] == j['budget'] / 50000 and gpu['memory_mb'] == 60000
    assert choose('gpu', {selected['workload']: [dict(rate=50000, peak_mb=200000)]})['name'] == 'GPU-medium'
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
    cluster['nodes'] = cluster['nodes'][:3]
    assert not slurm.choose(plan, job, cluster, [], {}, ['gpu'])
    plan['spec']['scheduler']['partitions']['main']['floor']['cpus'] = 0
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
    cluster.update(limited=True)
    actions = controller.schedule(plan, state, cluster, dry=True, partitions=['main'])
    assert len(actions) == 1 and actions[0]['profile']['name'] == 'CPU-small'
    plan['spec']['scheduler']['partitions']['main']['ceiling']['jobs'] = 1
    assert not controller.schedule(plan, state, cluster, dry=True, partitions=['main'])


RESERVED = 'reserved-q1wang'


def waiting(**changes):
    return dict(
        dict(
            id='123',
            name='lab',
            user='other',
            partition=RESERVED,
            account='q1wang',
            qos='q1wang',
            state='PENDING',
            reason='Resources',
            cpus=12,
            gpus=1,
            memory_mb=8192,
            jobs=1,
        ),
        **changes,
    )


@pytest.mark.parametrize('available,expected', list(enumerate([0, 0, 0, 0, 1, 2, 3, 3])))
def test_shared_gpu_floor_across_cycles(example, cluster, available, expected):
    plan, state = example
    node = cluster['nodes'][2]
    node['gpus'] = available
    requests = []
    for i in range(4):
        profile = slurm.choose(plan, state['jobs']['P0'], cluster, requests, {}, [RESERVED])
        if not profile:
            break
        requests.append(dict(profile, id=str(i)))
        # Alternate unresolved, queued and running commitments.
        if i == 0:
            cluster['queue'].append(waiting(id=str(i), user='me', state='RUNNING', memory_mb=49152))
            for k in slurm.PHYSICAL:
                node[k] -= profile[k]
        elif i == 1:
            cluster['queue'].append(waiting(id=str(i), user='me', memory_mb=49152))
    assert len(requests) == expected
    info = slurm.resources(plan['spec']['scheduler'], cluster, requests, RESERVED)
    assert info['pipeline']['gpus'] == info['pipeline']['jobs'] == expected
    assert info['headroom']['gpus'] == 0


@pytest.mark.parametrize('key,edge', [('cpus', 64 + 12), ('memory_mb', 204800 + 49152)])
def test_reserved_exact_floor_and_unallocated_commitments(example, cluster, key, edge):
    plan, state = example
    node = cluster['nodes'][2]
    node[key] = edge
    job = state['jobs']['P0']
    p = slurm.choose(plan, job, cluster, [], {}, [RESERVED])
    assert p and not slurm.choose(plan, job, cluster, [p], {}, [RESERVED])
    node[key] -= 1
    reasons = {}
    assert not slurm.choose(plan, job, cluster, [], {}, [RESERVED], reasons=reasons)
    assert 'Insufficient remaining' in reasons[RESERVED]


@pytest.mark.parametrize(
    'reason,cpu,blocked',
    [
        ('Resources', 12, True),
        ('Priority', 32, True),
        ('JobHeldUser', 12, False),
        ('Dependency', 12, False),
        ('PartitionConfig', 196, False),
        ('Resources', 196, False),
    ],
)
def test_competing_workload(example, cluster, reason, cpu, blocked):
    plan, state = example
    job = state['jobs']['P0']
    cluster['queue'].append(waiting(reason=reason, cpus=cpu))
    reasons = {}
    p = slurm.choose(plan, job, cluster, [], {}, [RESERVED], reasons=reasons)
    assert (p is None) == blocked
    if blocked:
        assert 'Competing' in reasons[RESERVED]
        assert slurm.choose(plan, job, cluster, [], {}, [RESERVED, 'gpu'])['partition'] == 'gpu'
    plan['spec']['scheduler']['partitions'][RESERVED]['competition'] = 'ignore'
    assert slurm.choose(plan, job, cluster, [], {}, [RESERVED])


def test_competing_cpu_and_memory(example, cluster):
    plan, state = example
    cfg = plan['spec']['scheduler']
    for attrs in (dict(cpus=120), dict(memory_mb=160000)):
        cluster['queue'].append(waiting(gpus=0, **attrs))
        assert not slurm.choose(plan, state['jobs']['P0'], cluster, [], {}, [RESERVED])
        cluster['queue'].pop()
    cluster['queue'].append(waiting(partition='main', cpus=30, gpus=0))
    assert slurm.resources(cfg, cluster, [], 'main')['headroom']['cpus'] == 10


@pytest.mark.parametrize(
    'failure', ['sinfo', 'nodes', 'partition', 'squeue', 'missing', 'stale', 'memory', 'gpu', 'truncated']
)
def test_unsafe_snapshots_never_submit(example, responses, monkeypatch, failure):
    plan, state = example
    if failure in responses:
        responses[failure] = None
    elif failure == 'missing':
        responses['partition'].pop()
    elif failure == 'memory':
        responses['nodes'][2] = responses['nodes'][2].replace('AllocMem=0', '')
    elif failure == 'gpu':
        responses['nodes'][2] = responses['nodes'][2].replace('AllocTRES=', '')
    elif failure == 'truncated':
        responses['squeue'] = ['{"jobs":[']
    live = slurm.discover()
    if failure == 'stale':
        live['snapshot_at'] -= 120
    monkeypatch.setattr(controller, 'submit', lambda cmd: pytest.fail('Unsafe submission'))
    for dry in (True, False):
        report = {}
        assert not controller.schedule(plan, state, live, partitions=[RESERVED], dry=dry, report=report)
        assert 'Unavailable' in report['decisions'][0]['reasons'][RESERVED]


def test_optional_accounting_and_fragmentation(example, responses):
    plan, state = example
    for key in ('sacct', 'assoc', 'qos'):
        responses[key] = None
    live = slurm.discover()
    assert live['limited']
    assert slurm.choose(plan, state['jobs']['P0'], live, [], {})['name'] == 'CPU-small'
    for n in live['nodes']:
        if n['partition'] == 'main':
            n['memory_mb'] = 48000
    assert not slurm.choose(plan, state['jobs']['P0'], live, [], {}, ['main'])
    for status in ('drain', 'down', 'fail', 'maint', 'idle*', 'mix~'):
        live['nodes'][0].update(state=status, memory_mb=120000)
        assert not slurm.choose(plan, state['jobs']['P0'], live, [], {}, ['main'])


def test_gpu_and_array_parsing(responses):
    from unified_v2.slurm_data import queue_rows

    assert slurm.gpu_count('gpu:l40s:3(IDX:0,2-3),gpu:v100:1') == 4
    assert slurm.gpu_count('gres/gpu=2,gres/gpu:l40s=2') == 2
    assert slurm.gpu_count('gres:gpu:1') == 1
    assert slurm.limits('cpu=UNLIMITED,gres/gpu=2,mem=3G', 'UNLIMITED') == dict(gpus=2, memory_mb=3072)
    row = dict(
        job_id=8,
        name='name|extra',
        job_state='PENDING',
        partition=RESERVED,
        account='q1wang',
        qos='q1wang',
        user_name='other',
        state_reason='Priority',
        array_task_string='1-5:2,8%2',
        tres_per_task='gres/gpu:l40s:1',
        tasks={'set': True, 'number': 2},
        cpus=8,
        memory_per_cpu=1024,
    )
    responses['squeue'] = [json.dumps(dict(jobs=[row]))]
    responses['nodes'][2] += 'cpu=32,gres/gpu=4,gres/gpu:l40s=4'
    live = slurm.discover()
    assert live['nodes'][2]['gpus'] == 3
    assert slurm.totals(live['queue']) == dict(cpus=32, gpus=8, memory_mb=32768, jobs=4)
    row.update(job_state=['RUNNING'], tres_req_str='gres/gpu=2', tres_alloc_str='cpu=8,gres/gpu=4')
    assert queue_rows([json.dumps(dict(jobs=[row]))], structured=True)[0]['gpus'] == 4
    fallback = '8_2|PENDING|gpu|odu|normal|other|8|1|4|16G|Priority|cpu=8||gpu:1||name|extra'
    j = queue_rows([fallback], structured=False)[0]
    assert j['name'] == 'name|extra' and j['gpus'] == 1 and j['memory_mb'] == 16384


def test_live_limits_by_scope(example, responses):
    plan, state = example

    def main():
        return slurm.choose(plan, state['jobs']['P0'], slurm.discover(), [], {}, ['main'])

    # The same user is already using 6 CPUs in gpu. MaxTRES is per job.
    responses['assoc'][0] = 'odu||normal|cpu=18||cpu=12|2|2||me|'
    assert main()['cpus'] == 12
    for record in (
        'odu||normal|cpu=17||cpu=12|2|2||me|',
        'odu||normal|||cpu=11|2|2||me|',
        'odu||normal|||cpu=12|1|2||me|',
        'odu||normal|||cpu=12|2|1||me|',
        'odu|main|other|||||||me|',
    ):
        responses['assoc'][0] = record
        assert not main()
    responses['assoc'][0] = 'odu||normal|||||||me|'
    responses['squeue'][0] = responses['squeue'][0].replace('"me"', '"other"')
    responses['qos'][0] = 'normal|cpu=12|1|cpu=18|2|cpu=12|1|2|||||'
    assert main()
    responses['assoc'].append('odu|||cpu=17|||||||root')
    assert not main()
    responses['assoc'].pop()
    responses['qos'][0] = 'normal|cpu=12|1|cpu=17|2|cpu=12|1|2|||||'
    assert not main()
    responses['qos'][0] = 'normal|cpu=12|1|cpu=18|2|cpu=12|1|1|||||'
    assert not main()


def test_qos_submission_counts_held_array_but_not_as_running(example, cluster):
    plan, state = example
    cluster['queue'].append(waiting(jobs=4, reason='Dependency', user='me'))
    cluster['qos']['q1wang'].update(jobs=1, submit=5)
    assert slurm.choose(plan, state['jobs']['P0'], cluster, [], {}, [RESERVED])
    cluster['qos']['q1wang']['submit'] = 4
    assert not slurm.choose(plan, state['jobs']['P0'], cluster, [], {}, [RESERVED])


def test_worker_and_global_throttles(example, cluster):
    from collections import Counter

    plan, state = example
    for name in ('P0', 'pin'):
        state['jobs'][name]['state'] = 'completed'
    for p, n in [('main', 3), ('gpu', 2), (RESERVED, 1)]:
        actions = controller.schedule(plan, state, cluster, dry=True, partitions=[p])
        assert len(actions) == n and all(a['experiment'].startswith('L') for a in actions)
    report = {}
    actions = controller.schedule(plan, state, cluster, dry=True, report=report)
    assert len({a['experiment'] for a in actions}) == len(actions) == 5
    assert Counter(a['profile']['partition'] for a in actions)['main'] == 3
    assert 'Submission throttle' in report['decisions'][-1]['reasons'].values()
    # Leave room for exactly one CPU-small placement.
    cluster['nodes'][0]['cpus'] = 12
    assert len(controller.schedule(plan, state, cluster, dry=True, partitions=['main'])) == 1


def test_time_tolerance_and_memory_margin(example, cluster):
    plan, state = example
    cfg = plan['spec']['scheduler']
    job = state['jobs']['L2']
    small, medium, _ = slurm.profiles(plan, job, 'main')
    gpu = next(slurm.profiles(plan, job, 'gpu'))
    history = {
        slurm.workload(plan, job, p): [dict(rate=job['budget'] / seconds, peak_mb=12)]
        for p, seconds in [(small, 112), (medium, 100), (gpu, 100)]
    }
    cluster['history'] = []

    def choose():
        return slurm.choose(plan, job, cluster, [], history)

    assert choose()['name'] == 'CPU-small' and choose()['memory_mb'] == 49152
    cfg['completion_tolerance'] = 0.1
    assert choose()['name'] == 'CPU-medium'
    history[slurm.workload(plan, job, gpu)] = [dict(rate=job['budget'] / 70, peak_mb=60000)]
    cfg['memory_margin'] = 0.25
    assert choose()['name'] == 'GPU-small' and choose()['memory_mb'] == 75000


@pytest.mark.parametrize(
    'name,cpus,gb',
    [
        ('pin', 2, 8),
        ('bank', 2, 12),
        ('analysis', 4, 32),
        ('G1-K05', 5, 24),
        ('eval-P0', 5, 24),
        ('eval-D1', 5, 24),
    ],
)
def test_support_jobs(example, cluster, name, cpus, gb):
    plan, state = example
    job = state['jobs'][name]
    assert not list(slurm.profiles(plan, job, 'gpu')) and not list(slurm.profiles(plan, job, RESERVED))
    p = slurm.choose(plan, job, cluster, [], {})
    assert (p['cpus'], p['gpus'], p['memory_mb']) == (cpus, 0, gb * 1024)
    assert not any(
        '--gres' in arg for arg in controller.command(plan, dict(name='test', profile=p, experiment=name))
    )
    cfg = plan['spec']['scheduler']
    cfg['support']['evaluation']['cpus'] = 4
    with pytest.raises(ValueError, match='support'):
        slurm.validate_settings(cfg)


def test_drop_in_headroom_after_first_worker(example, cluster, responses, monkeypatch):
    plan, state = example
    for name in ('P0', 'pin'):
        state['jobs'][name].update(state='completed', result=dict(files={}))
    calls = []

    def submit(args):
        calls.append(args)
        responses['nodes'][0] = responses['nodes'][0].replace('CPUAlloc=0', 'CPUAlloc=40')
        return '100'

    monkeypatch.setattr(controller, 'submit', submit)
    actions = controller.schedule(plan, state, cluster, dry=False, partitions=['main'])
    assert len(calls) == len(actions) == 1
    worker = state['jobs']['L1']
    name = worker['attempts'][0]['name']
    cluster['queue'].append(
        waiting(
            id='100',
            name=name,
            state='RUNNING',
            user='me',
            partition='main',
            qos='normal',
            account='odu',
            gpus=0,
        )
    )
    assert not controller.schedule(plan, state, cluster, dry=False, partitions=['main'])
    assert worker['state'] == 'running' and len(calls) == 1
    cluster.update(queue_known=False, queue=[])
    assert not controller.schedule(plan, state, cluster, dry=False)
    assert worker['state'] == 'running' and len(worker['attempts']) == 1


def test_transient_failure_and_successor_visibility(example, cluster, monkeypatch, tmp_path):
    plan, state = example
    state['automatic'] = True
    cfg = plan['spec']['scheduler']
    cfg['retry_seconds'] = 0
    calls = []
    monkeypatch.setattr(controller, 'submit', lambda cmd: calls.append(cmd) or str(len(calls)))
    monkeypatch.setattr(slurm, 'discover', lambda: deepcopy(cluster))
    bad = dict(cluster, queue_known=False, queue=[])
    assert not controller.schedule(plan, state, bad, dry=False)
    controller.periodic(plan, state, bad)
    assert len(calls) == 1 and '--begin=now+5minutes' in calls[0] and '--mem=1024M' in calls[0]
    assert '--partition=main' in calls[0] and '--gres=gpu:1' not in calls[0]
    controller.periodic(plan, read(tmp_path / 'manifest.json'), cluster)
    assert len(calls) == 1
    ctl = 'uv2-ctl-' + controller.digest(plan['root'])[:10]
    cluster['queue'].append(
        waiting(
            name=ctl,
            id='1',
            user='me',
            reason='BeginTime',
            partition='main',
            gpus=0,
            cpus=1,
            memory_mb=1024,
            account='odu',
            qos='normal',
        )
    )
    requests = controller.commitments(plan, state, cluster, reserve=True)
    assert slurm.resources(cfg, cluster, requests, 'main')['pipeline']['jobs'] == 1
    monkeypatch.setenv('SLURM_JOB_ID', '1')
    monkeypatch.setenv('SLURM_JOB_NAME', ctl)
    cluster['queue'][-1]['state'] = 'RUNNING'
    assert len(controller.commitments(plan, state, cluster, reserve=True)) == 2
    assert len(controller.schedule(plan, state, cluster, dry=False)) == 1
    assert not controller.schedule(plan, state, cluster, dry=False)
    controller.periodic(plan, state, cluster)
    assert len(calls) == 3 and '--dependency=afterany:1' in calls[-1]
    assert len(state['jobs']['P0']['attempts']) == 1


def test_interrupted_successor_submission(example, cluster, monkeypatch, tmp_path):
    plan, state = example
    state['automatic'] = True
    controller.dependencies(state['jobs'])

    def interrupt(cmd):
        raise KeyboardInterrupt

    monkeypatch.setattr(controller, 'submit', interrupt)
    with pytest.raises(KeyboardInterrupt):
        controller.periodic(plan, state, cluster)
    state = read(tmp_path / 'manifest.json')
    controller.periodic(plan, state, cluster)
    name = 'uv2-ctl-' + controller.digest(plan['root'])[:10]
    cluster['queue'].append(waiting(id='11', name=name, user='me'))
    controller.periodic(plan, state, cluster)
    assert state['controller'] == '11' and 'controller_intent' not in state


def test_resources_and_dry_run_read_only(example, cluster, tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    plan, state = example
    state['plan_sha256'] = controller.digest(plan)
    write(tmp_path / 'plan.json', plan)
    write(tmp_path / 'manifest.json', state)
    monkeypatch.setattr(slurm, 'discover', lambda: deepcopy(cluster))
    monkeypatch.setattr(controller, 'submit', lambda cmd: pytest.fail('Dry run submitted'))
    for action in ('resources', 'dry-run'):
        args = SimpleNamespace(action=action, automatic=True, select=['bank'], partition=None)
        controller.manage(tmp_path, args)
        message = capsys.readouterr().out
        assert all(
            s in message
            for s in (
                'available=',
                'pipeline=',
                'floor=',
                'headroom=',
                'external=',
                'pending=',
                'CPU-small',
                'Waiting for experiment dependency 7',
            )
        )
        assert read(tmp_path / 'manifest.json') == state
        assert not (tmp_path / 'scheduler.jsonl').exists()
    report = {}
    controller.schedule(plan, state, cluster, dry=True, report=report)
    for _ in range(2):
        controller.record(tmp_path, state, report)
    assert len((tmp_path / 'scheduler.jsonl').read_text().splitlines()) == 1


def test_node_allocatable_tres_and_gres_used(responses):
    responses['nodes'][2] = (
        'NodeName=n3 State=MIXED CPUTot=192 CPUEfctv=190 CPUAlloc=32 '
        'RealMemory=400000 AllocMem=32000 Gres=gpu:l40s:7 FreeMem=3000 GresUsed=gpu:l40s:4(IDX:0-3)'
    )
    responses['sinfo'][2] = 'n3|reserved-q1wang|mix'
    n = slurm.discover()['nodes'][2]
    assert (n['cpus'], n['gpus'], n['memory_mb']) == (158, 3, 368000)
    responses['nodes'][2] = responses['nodes'][2].split('GresUsed')[0] + 'AllocTRES=cpu=32'
    assert slurm.discover()['nodes'][2]['gpus'] is None


def test_partition_qos_and_typed_limit(example, cluster):
    plan, state = example
    job = state['jobs']['P0']
    cluster['partitions']['gpu']['QoS'] = 'accelerator'
    cluster['qos']['accelerator'] = {'gpu:v100': 2}
    assert not slurm.choose(plan, job, cluster, [], {}, ['gpu'])
    cluster['queue'][0]['gpu_types'] = {'l40s': 2}
    assert slurm.choose(plan, job, cluster, [], {}, ['gpu'])
    cluster['partitions']['gpu']['MinNodes'] = '2'
    assert not slurm.choose(plan, job, cluster, [], {}, ['gpu'])


def test_fallback_queue_and_truncation(example, responses, monkeypatch):
    query = slurm.query
    responses['squeue'] = ['8_2|PENDING|gpu|odu|normal|other|8|1|4|16G|Priority|cpu=8|||gres/gpu:1|n']
    monkeypatch.setattr(slurm, 'query', lambda *a: None if '--json' in a else query(*a))
    assert slurm.discover()['queue'][0]['gpus'] == 4
    responses['squeue'][0] = responses['squeue'][0].replace('cpu=8', 'cpu=8,gres/gpu=1+')
    assert not slurm.discover()['queue_known']
