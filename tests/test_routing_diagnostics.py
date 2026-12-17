from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from core.scenario import load_and_expand_scenario
from core.task_builder import create_race_task
from metrics.routing import count_macro, count_step, summarize
from training.evaluation import run_evaluation_episode
from training.routing_export import read_traces
from utils.characteristics import load_characteristics


def test_absolute_segment_lookup(tmp_path):
    assert load_characteristics(tmp_path/'missing.yaml') is None
    for path in (Path('maps/Budapest_map/Budapest_map.yaml'),
                 next(Path('maps_generated/tracks/validation_composite_01').glob('*.yaml'))):
        track = load_characteristics(path)
        assert track is load_characteristics(path)
        seam = track.lookup(0)
        assert seam['since_entry_m'] > 0
        assert track.lookup(-.01)['segment_id'] == seam['segment_id']
        assert track.lookup(track.length)['segment_id'] == seam['segment_id']
        assert track.distance_to_entry(0, seam['next_feature']) == pytest.approx(seam['to_exit_m'])
        for row in track.segments:
            assert track.lookup(row['start_m'])['segment_id'] == row['id']
            assert track.lookup(row['end_m'])['segment_id'] == track.lookup(row['start_m'])['next_segment_id']


def test_pool_before_weighting():
    combined = Counter()
    for i, k in enumerate((1, 4)):
        worker = Counter()
        for _ in range(k):
            count_step(worker, 'straight', 1., False)
        count_macro(worker, i, -1, 4, k, k, {'straight': k}, None, None, None)
        combined.update(worker)
    metrics = summarize(combined, [{'name': 'base'}, {'name': 'straight'}])
    assert metrics['selection/base/fraction'] == .5
    assert metrics['selection/base/execution_fraction'] == .2
    assert metrics['feature/straight/base/execution_fraction'] == .2


@pytest.mark.parametrize('selector', ['fixed', 'preview_geometry'])
def test_routing_export_parity(tmp_path, selector):
    config = load_and_expand_scenario('configs/scenarios/ppo_hierarchical.yaml')
    config['environment']['max_steps'] = config['evaluation']['max_steps'] = 37
    config['hierarchical']['selector']['type'] = selector
    config['hierarchical']['interval'] = 20
    def run(enabled):
        config['diagnostics'].update(characteristics=enabled, evaluation_traces=enabled, format='jsonl.gz')
        task = create_race_task(config, mode='eval')
        outputs = []
        original = task.task.step
        def observe(actions, **kwargs):
            result = original(actions, **kwargs)
            outputs.append((actions[task.aid].tolist(), result.decisions[task.aid].individual_reward,
                            task.env.get_agent_state(task.aid).pose.tolist()))
            return result
        task.task.step = observe
        try:
            result = run_evaluation_episode(task, lambda *_: {task.aid: np.array([0])},
                episode=0, seed=42, trace_context={'output': tmp_path})
            return result.record, outputs
        finally:
            task.close()
    record, observed = run(True)
    assert observed == run(False)[1]
    traces = dict(read_traces(record['routing_summary']))
    decisions, steps = traces['routing_decisions'], traces['execution_steps']
    assert len(decisions) == 2 and decisions[-1]['early_termination']
    assert sum(row['duration_ll_decisions'] for row in decisions) == len(steps) == 37
    assert len({step['pre_action']['segment_id'] for step in steps}) > 1
    for i, step in enumerate(steps):
        assert step['hl_decision_index'] == i//20
        assert step['skill'] == decisions[i//20]['skill']
        assert step['ll_decision_index'] == i


def test_signed_layer_statistics_preserve_bank_order():
    counts = Counter()
    coefficients = np.array([[0., -.8, .2], [0., .4, -.1]])
    for feature in ('other', 'straight', 'straight'):
        count_step(counts, feature, .1, False)
    count_macro(counts, 1, -1, 5, 3, .3, {'other': 1, 'straight': 2}, coefficients, None, None)
    metrics = summarize(counts, [{'name': name} for name in ('base', 'hairpin', 'straight')], ('0', '2'))
    assert metrics['layer/0/coefficient/hairpin/mean'] == -.8
    assert metrics['feature/straight/hairpin/mean'] == pytest.approx(-.2)
    assert metrics['feature/straight/hairpin/mean_abs'] == pytest.approx(.6)
    assert metrics['feature/other/mean_k'] == 3
    assert metrics['feature/straight/steps'] == 2


def test_selective_traces_and_shared_parts(tmp_path):
    from types import SimpleNamespace as NS
    from training.routing_export import export_episode, trace_samples, TraceBuffer

    car = NS(pose=np.zeros(3), velocity=np.ones(2), angular_velocity=0.)
    task = NS(action_repeat=2, physical_agents=['a'], diagnostics={'format': 'jsonl.gz'},
              env=NS(yaml_path='map', get_agent_state=lambda aid: car))
    facts = NS(agent_states={'a': car, 'b': car}, info={'a': {'centerline': {'s': 0}}},
               terminations={'a': False}, truncations={'a': False})
    track = NS(lookup=lambda s: dict(segment_id='new'))
    writers = [TraceBuffer(), TraceBuffer()]
    records = []
    for i, switch in enumerate(('trajectory', 'control', 'geometry', 'interaction', 'event', 'physics', 'routing')):
        rows, observe = trace_samples({switch: True, 'intervals': {'position': 2}}, track, task)
        for tick in range(1, 6):
            facts.info['a']['collision'] = tick >= 3
            facts.truncations['a'] = tick == 5
            observe(NS(physics_step=tick, physical_actions={'a': np.ones(2)}, timestep=.1, facts=facts))
        if switch == 'event':
            assert [r['events'] for r in rows['events']] == [['section_entry'], ['contact'], ['termination']]
        elif switch == 'trajectory':
            assert [r['physics_step'] for r in rows['samples'] if 'pose' in r] == [2, 5]
        record = dict(seed=i, map_id='map', environment_episode=i)
        export_episode(task, record, dict(output=tmp_path, buffer=writers[i%2]), None, Counter(),
                       None, [{}] if switch == 'routing' else None, rows)
        records.append(record)
    for writer in writers:
        writer.flush()
    for record, name in zip(records, ['samples']*4 + ['events', 'physics', 'routing_decisions'], strict=True):
        traces = dict(read_traces(record['routing_summary']))
        assert list(traces) == [name]
        assert {r['evaluation_seed'] for r in traces[name]} == {record['seed']}


def test_changed_and_overlapping_labels(tmp_path):
    import json
    import shutil
    from utils.characteristics import Characteristics

    path = Path('maps/Budapest_map/Budapest_map.yaml')
    for source in path.parent.glob(path.stem + '*'):
        if source.suffix in ('.yaml', '.json', '.csv'):
            shutil.copyfile(source, tmp_path / source.name)
    local = tmp_path / path.name
    track = load_characteristics(local)
    first = track.segments[0]
    data = dict(track.provenance, segments=track.segments + [dict(first, id='added', type='new_feature')])
    updated = Characteristics(data)
    assert set(updated.features(first['start_m'])) >= {first['type'], 'new_feature'}
    assert updated.distance_to_entry(0, 'missing') is None
    sidecar = local.with_name(local.stem + '_characteristics.json')
    sidecar.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='checksum'):
        load_characteristics(local)
