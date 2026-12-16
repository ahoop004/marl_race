from copy import deepcopy
from pathlib import Path
import json
import pytest

from unified_v2 import controller, slurm
from unified_v2.plan import matrix, settings
from unified_v2.state import read, sha, write


@pytest.fixture
def cluster(monkeypatch):
    commands = {
        'sinfo':['n1|main*|idle','n2|gpu|mix','n3|reserved-q1wang|idle'],
        'nodes':['NodeName=n1 CPUTot=40 CPUAlloc=0 RealMemory=120000 AllocMem=0',
                 'NodeName=n2 CPUTot=32 CPUAlloc=6 RealMemory=128000 AllocMem=16000 CfgTRES=cpu=32,gres/gpu=4 AllocTRES=cpu=6,gres/gpu=2',
                 'NodeName=n3 CPUTot=192 CPUAlloc=0 RealMemory=400000 Gres=gpu:l40s:7'],
        'partition':['PartitionName=main State=UP AllowAccounts=odu AllowQos=normal'],
        'squeue':['7|other|RUNNING|gpu|odu|normal|6|gpu:2|me|a|b'],
        'qos':['normal|cpu=768,gres/gpu=14|50||','q1wang|cpu=196,gres/gpu=7|10||'],
        'assoc':['odu||normal||','q1wang||q1wang||'],
        'sacct':['11|old|main|COMPLETED|2026-01-01T00:00:00|2026-01-01T00:00:20|100|cpu=20|100|2G']}
    monkeypatch.setattr(slurm.getpass,'getuser',lambda:'me')
    monkeypatch.setattr(slurm,'query',lambda *a:commands[a[2] if a[0]=='scontrol' else
                         a[3] if a[0]=='sacctmgr' else a[0]])
    return slurm.discover()


@pytest.fixture
def example(tmp_path):
    spec = settings()
    jobs = matrix(spec)
    plan = dict(root=str(tmp_path),spec=spec,code='revision',preset_sha256='preset',ll_slots=192,jobs=jobs)
    state = dict(paused=False,jobs={i:dict(**j,state='planned',attempts=[],completed_steps=0,
                 configuration_hash='hash') for i,j in jobs.items()},active=list(jobs))
    return plan,state


def test_capacity_and_measured_placement(example,cluster):
    plan,state = example
    j = state['jobs']['E3']
    assert cluster['nodes'][1]['gpus']==2 and cluster['nodes'][2]['gpus']==7
    assert cluster['history'][0]['delay']==20
    assert [p['envs'] for p in slurm.profiles(plan,j,'main')]==[8,4,2]
    assert [p['envs'] for p in slurm.profiles(plan,state['jobs']['P0'],'gpu')]==[24,12]
    cfg = plan['spec']['scheduler']
    def choose(p,history=None):
        return slurm.choose(plan,j,deepcopy(cluster),[],history or {},[p])
    selected = choose('gpu')
    assert selected['name']=='GPU-medium'
    cluster['qos']['normal']['gpus']=2
    assert not choose('gpu')
    cluster['qos']['normal']['gpus']=4
    cfg['accounts']['odu']['cpus']=16
    assert not choose('main')
    cfg['accounts']['odu']['cpus']=768
    cfg['partitions']['reserved-q1wang']['reserve']['gpus']=3
    assert not choose('reserved-q1wang')
    gpu = choose('gpu',{selected['workload']:[dict(rate=50000,peak_mb=50000)]})
    assert gpu['estimate_s']==j['budget']/50000 and gpu['memory_mb']==60000
    assert choose('gpu',{selected['workload']:[dict(rate=50000,peak_mb=200000)]})['name']=='GPU-small'
    cluster['limited']=True
    assert choose('main')['name']=='CPU-small'


def test_submit_interruption_and_retry(example,cluster,monkeypatch):
    plan,state = example
    manifest = Path(plan['root'])/'manifest.json'
    def interrupt(cmd):
        assert '--nodes=1' in cmd
        raise KeyboardInterrupt
    monkeypatch.setattr(controller,'submit',interrupt)
    assert len(controller.schedule(plan,state,deepcopy(cluster),dry=True))==1
    assert not manifest.exists()
    with pytest.raises(KeyboardInterrupt):
        controller.schedule(plan,state,cluster,dry=False)
    state = read(manifest)
    job=state['jobs']['P0']
    a=job['attempts'][0]
    assert job['state']=='submitting'
    assert not controller.schedule(plan,state,cluster,dry=False)
    cluster['queue'].append(dict(id='12',name=a['name'],user='me',state='RUNNING'))
    controller.refresh(plan,state,cluster)
    assert job['state']=='running' and job['slurm_id']=='12'
    cluster['queue'].pop()
    cluster['history'].append(dict(name=a['name'],id='12',state='NODE_FAIL'))
    controller.refresh(plan,state,cluster)
    assert job['state']=='eligible'
    for state_name in ('PREEMPTED','TIMEOUT'):
        job['attempts'].append({})
        controller.fail(job,state_name,2)
    assert job['state']=='infrastructure_failed'
    controller.fail(job,'nonfinite checkpoint',4)
    assert job['state']=='failed'


def test_gate_blocks_only_descendants(example,tmp_path):
    plan,state = example
    jobs = state['jobs']
    for name in ['P0','pin']:
        jobs[name]['state']='completed'
    j = jobs['L3']
    path = tmp_path/'validation.json'
    write(path,{})
    result = dict(output=str(tmp_path),files={path.name:sha(path)},target=j['budget'],
                  completed_steps=j['budget'],validation=dict(clean_completion_rate=.94),sha256='selected')
    controller.finish(plan,j,dict(configuration_hash='hash',result=result))
    controller.dependencies(jobs)
    assert j['state']=='validation_failed'
    assert jobs['bank']['state']==jobs['D1']['state']=='blocked'
    assert jobs['P5']['state']==jobs['F3']['state']==jobs['L1']['state']=='eligible'
    path.write_text('changed')
    with pytest.raises(ValueError):
        controller.verify(result)
