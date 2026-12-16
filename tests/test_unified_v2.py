"""Single-seed plan and tiny CPU checks. Never open production output paths."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import p1_factorial as factorial
from unified_v2.plan import build, digest, matrix, scenario, settings
from unified_v2.state import subset


@pytest.fixture(scope='module')
def plan(tmp_path_factory):
    spec = factorial.SPEC
    row = factorial.design()[0]
    params = {**spec['fixed'], **{k:row[k] for k in factorial.FACTORS}}
    row.update(seed=42, run_id='fixture', wandb_id='fixture', budget=9216000, index=0,
               evaluation_workers=8, sweep_stage='screening',
               parameters={f'algorithm.params.{k}':v for k,v in params.items()})
    source = {'resolved':factorial.compose(row)}
    return build(tmp_path_factory.mktemp('plan'), settings(), dict(source=source, sha256=digest(source)))


def test_matrix(plan):
    jobs = plan['jobs']
    runs = [j for j in jobs.values() if j['kind'] == 'train']
    assert len(runs) == 48 and sum(j['budget'] for j in runs) == 534528000
    assert sum(j['kind'] == 'selector' for j in jobs.values()) == 8
    assert sum(j['kind'] == 'evaluate' for j in jobs.values()) == 48
    assert subset(jobs, ['bank']) == {'bank','pin','P0','L1','L2','L3','L4','L5'}
    assert len({j['configuration_hash'] for j in jobs.values()}) == len(jobs)
    for j in runs:
        c = scenario(plan, j)
        p = c['training_defaults']
        assert c['reward'] == c['agents']['car_0']['reward'] == plan['base']['reward']
        assert p['gamma'] == .999
        assert not any('test_' in m for m in c['maps']['available'])
        assert not c['evaluation']['no_progress']['timeout_s']
        if 'method' in j:
            assert c['adaptation']['mode'] == 'scratch'
            assert 'log_std_init' not in p and p['frames_per_batch'] == 64
            assert len(c['maps']['train']) == 40 and len(c['maps']['selection']) == 8
            if j['id'].startswith('D'):
                assert j['choices'] == [5,10,15,20]
            elif j['id'].startswith('E'):
                assert j['choices'] == list(range(1,21))
            else:
                assert j['k'] in (5,10,15,20)
        else:
            assert c['pipeline']['slots'] == 192
    for i, skill in enumerate(['straight','sweeper','hairpin','chicane','s_curve'],1):
        assert jobs[f'L{i}']['skill'] == jobs[f'F{i}']['skill'] == skill


def test_ranking():
    from training.hooks import EvaluationCheckpointHook
    def score(rate, progress, lap):
        return EvaluationCheckpointHook.selection_score(dict(clean_completion_rate=rate,
            earned_normalized_progress=progress, successful_lap_time_s=lap), 'clean_progress_time')
    assert score(1.,1.,10) > score(1.,1.,11) > score(1.,1.,None) > score(.99,1.,8)
    assert score(.5,.8,11) > score(.5,.7,2)
    assert score(.5,.8,None) == score(.5,.8+1e-12,float('nan'))


@pytest.mark.parametrize('n,low,high', [(12288,1024,1024),(6144,512,512),(4096,341,342),
                                         (3072,256,256),(103,8,9),(5,1,1)])
def test_balanced(n, low, high):
    from agents.torchrl_updates import balanced_sizes
    sizes = balanced_sizes(n,12)
    assert (min(sizes),max(sizes),sum(sizes),len(sizes)) == (low,high,n,min(n,12))
