"""Small evaluation-only contracts for directed segment traversal and timing."""
from collections import defaultdict

import pytest

from hierarchical.trace_analysis import reduce_trace
from hierarchical.traversal import Traversal


def monitor():
    return Traversal({'start_m': 9., 'length_m': 2.}, 10., 1., .5,
                     {'s_m': 8., 'pose': [0.,0.,0.], 'velocity': [1.,0.]})


def step(x, **flags):
    return dict(s=(8+x)%10, x=x, y=0, speed=1., decision_dt=1., lateral_error=0., steering=0.,
                **{'collision': False, 'truncated': False, 'terminated': False, **flags})


def test_seam_crossing_and_post_exit():
    m = monitor()
    for x in (1,2,3):
        assert not m.advance(step(x))
    assert m.result()['traversal_time_s'] == 2.
    assert m.advance(step(4))
    assert m.result()['post_exit_success']


@pytest.mark.parametrize('row,reason', [(step(1,collision=True),'collision'), (step(-.2),'reverse'),
    (dict(step(.1),s=2.),'projection_jump'), (step(.5,truncated=True),'timeout')])
def test_approach_failure(row,reason):
    m = monitor()
    assert m.advance(row)
    result = m.result()
    assert not result['traversal_success'] and result['conditional_success'] is None
    assert result['failure_reason'] == reason


def test_activation_censoring_and_lead():
    rows = [dict(step(i), skill=int(i>0), progress_m=1., pre_action=dict(
        s_m=i, timestamp_s=i, speed_m_s=1., segment_id=str(i//3), feature='straight', since_entry_m=i%3))
        for i in range(6)]
    tables = defaultdict(list)
    reduce_trace(tables, {}, rows, [], ['base','straight'], [], None)
    first, _, _, last = tables['anticipation']
    assert first['left_censored'] and first['lead_s'] is None
    assert last['sustained'] and last['lead_s'] == last['lead_m'] == 2.
