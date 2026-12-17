"""Per-episode artifacts shared by standalone and checkpoint evaluations."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from metrics.routing import ACTIVE_THRESHOLD, summarize


def capture_policy(task, actor, parameters):
    """Consume the existing actor output without sampling or another forward."""
    if task.categorical:
        task.policy_diagnostics['selection_probabilities'] = parameters[0].softmax(-1).flatten().tolist()
    if task.duration_layout:
        task.policy_diagnostics['duration_probabilities'] = parameters[-1].softmax(-1).flatten().tolist()
    else:
        task.policy_diagnostics['routing_policy_entropy'] = actor.entropy_from_parameters(*parameters).item()


def _default(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(type(value))


def _write(path, rows, fmt):
    if fmt == 'parquet':
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            pass
        else:
            # Optional fields (e.g. costs) can first occur after the first row.
            columns = dict.fromkeys(key for row in rows for key in row)
            table = pa.table({key: [row.get(key) for row in rows] for key in columns})
            try:
                pq.write_table(table, path.with_suffix('.parquet'), compression='zstd')
                return path.name + '.parquet'
            except pa.ArrowNotImplementedError:  # e.g. empty preview feature structs
                path.with_suffix('.parquet').unlink(missing_ok=True)
    elif fmt != 'jsonl.gz':
        raise ValueError('diagnostics.format must be parquet or jsonl.gz')
    with gzip.open(path.with_suffix('.jsonl.gz'), 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, default=_default) + '\n')
    return path.name + '.jsonl.gz'


class TraceBuffer:
    """One writer per evaluation. UUID part names keep simultaneous workers isolated."""
    def __init__(self, limit=50000):
        self.limit = limit
        self.pending = defaultdict(list)
        self.summaries = []
        self.size = 0

    def add(self, directory, summary, streams, fmt):
        self.root, self.fmt = directory.parent, fmt
        self.summaries.append((directory, summary))
        for key, rows in streams.items():
            self.pending[key].extend(rows)
            self.size += len(rows)
        if self.size >= self.limit or len(self.summaries) >= 16:
            self.flush()

    def flush(self):
        for name, rows in self.pending.items():
            for i in range(0, len(rows), self.limit):
                chunk = rows[i:i+self.limit]
                filename = _write(self.root / (name + '_' + uuid4().hex), chunk, self.fmt)
                ids = {row['episode_id'] for row in chunk}
                for _, summary in self.summaries:
                    if summary['episode_id'] in ids:
                        summary['artifacts'].setdefault(name, []).append('../' + filename)
        for directory, summary in self.summaries:
            static = {k: summary.pop(k) for k in ('skills', 'layers', 'map_yaml', 'characteristics',
                      'settings', 'actor', 'routing_config', 'duration_layout', 'composition_layout')}
            data = json.dumps(static, allow_nan=False, default=_default, sort_keys=True)
            path = self.root / (hashlib.sha256(data.encode()).hexdigest() + '.json')
            if not path.exists():
                temp = path.with_suffix('.' + uuid4().hex)
                temp.write_text(data)
                temp.replace(path)
            summary['metadata'] = '../' + path.name
            (directory/'routing_summary.json').write_text(json.dumps(summary, allow_nan=False, default=_default))
        self.pending.clear()
        self.summaries.clear()
        self.size = 0


def trace_samples(settings, track, task):
    """Collect optional signals on decision boundaries and events at their physical step."""
    signals = {'trajectory', 'control', 'routing', 'geometry', 'interaction', 'event', 'physics'}
    intervals = settings.get('intervals', {})
    if settings.keys() - signals - {'intervals'} or any(type(settings[k]) is not bool for k in signals & settings.keys()):
        raise ValueError('Expected boolean trace switches for ' + ', '.join(sorted(signals)))
    if (not isinstance(intervals, dict) or intervals.keys() - {'position', 'velocity', 'steering', 'acceleration', 'relative_position'}
            or any(type(n) is not int or n < 1 for n in intervals.values())):
        raise ValueError('Trace intervals must be positive integers')
    rows = defaultdict(list)
    previous, order = {}, {}
    repeat = task.action_repeat
    if settings.get('control'):
        previous.update({aid: (task.env.get_agent_state(aid).velocity.copy(), 0.) for aid in task.physical_agents})

    def observe(step):
        index = step.physics_step - 1
        tick = index // repeat
        states = step.facts.agent_states
        def due(name):
            return tick % intervals.get(name, 1) == 0
        for aid, action in step.physical_actions.items():
            state, info = states[aid], step.facts.info[aid]
            time = step.physics_step * step.timestep
            key = dict(agent_id=aid, physics_step=step.physics_step, timestamp_s=time, ll_decision_index=tick)
            if settings.get('physics'):
                rows['physics'].append(dict(key, pose=state.pose.tolist(), velocity=state.velocity.tolist(),
                                             angular_velocity=state.angular_velocity, action=action.tolist()))
            terminal = step.facts.terminations[aid] or step.facts.truncations[aid]
            boundary = step.physics_step % repeat == 0 or terminal
            position = info.get('centerline', {}).get('s')
            geometry = (track.lookup(position) if track and position is not None and
                        (settings.get('event') or (boundary and settings.get('geometry'))) else {})
            if settings.get('event'):
                segment = geometry.get('segment_id')
                events = []
                if segment and segment != previous.get((aid, 'section')):
                    events.append('section_entry')
                previous[aid, 'section'] = segment
                if info.get('collision') and not previous.get((aid, 'collision')):
                    events.append('contact')
                previous[aid, 'collision'] = info.get('collision')
                if terminal:
                    events.append('termination')
                if events:
                    rows['events'].append(dict(key, events=events, segment_id=segment, reason=info.get('terminal_reason')))
                if position is not None:
                    center = info['centerline']
                    previous[aid, 'progress'] = (previous[aid, 'progress'] + center.get('progress_delta', 0.)
                        if (aid, 'progress') in previous else center.get('progress', position))
            if not boundary:
                continue
            row = dict(key)
            if settings.get('trajectory'):
                if due('position'):
                    row['pose'] = state.pose.tolist()
                if due('velocity'):
                    row['velocity'] = state.velocity.tolist()
            if settings.get('control'):
                if due('steering'):
                    row.update(steering=float(action[0]), speed_command=float(action[1]))
                if due('acceleration') and aid in previous:
                    v, t = previous[aid]
                    row['acceleration'] = ((state.velocity-v)/(time-t)).tolist()
                previous[aid] = state.velocity.copy(), time
            if settings.get('interaction') and due('relative_position'):
                row['relative_positions'] = {other: (car.pose[:2]-state.pose[:2]).tolist()
                                             for other, car in states.items() if other != aid}
            if settings.get('geometry'):
                row.update(geometry, s_m=position)
            if len(row) > len(key):
                rows['samples'].append(row)
        if settings.get('event'):
            active = [aid for aid in step.physical_actions if (aid, 'progress') in previous]
            for i, a in enumerate(active):
                for b in active[i+1:]:
                    gap = previous[a, 'progress'] - previous[b, 'progress']
                    if gap and order.get((a,b), gap)*gap < 0:
                        rows['events'].append(dict(key, agent_id=a if gap > 0 else b, events=['overtake'],
                                                  other_id=b if gap > 0 else a))
                    if gap:
                        order[a,b] = gap
    return rows, observe


def export_episode(task, record, context, track, counts, steps, decisions, samples=None):
    hierarchical = getattr(task, 'hierarchical', False)
    manifest = task.bank.manifest if hierarchical else []
    layers = task.action_contract.layers if hierarchical else ()
    episode_id = uuid4().hex
    directory = Path(context['output']) / 'routing' / episode_id
    directory.mkdir(parents=True)
    identity = dict(episode_id=episode_id, evaluation_seed=record['seed'], map_id=record['map_id'],
                    episode=record['environment_episode'], run_id=context.get('run_id'),
                    training_seed=context.get('training_seed'), checkpoint=context.get('checkpoint'))
    artifacts = {}
    streams = dict(samples or {})
    if decisions is not None:
        streams['routing_decisions'] = decisions
    if steps is not None:
        streams['execution_steps'] = steps
    fmt = task.diagnostics.get('format', 'parquet')
    for name, rows in streams.items():
        for row in rows:
            if name == 'routing_decisions':
                row.setdefault('timestamp_s', row.get('pre_action', {}).get('timestamp_s'))
            row.update(identity)
            row.setdefault('agent_id', getattr(task, 'aid', None))
    outcome = {key: record[key] for key in ('agents', 'at_least_one_finished', 'mean_net_progress_laps',
                                            'collision_observed', 'duration_s') if key in record}
    summary = dict(**identity, outcome=outcome, map_yaml=str(task.env.yaml_path),
                   characteristics=track.provenance if track else None,
                   evaluation=context.get('evaluation'), settings=task.diagnostics,
                   actor=context.get('actor'), skills=manifest, layers=layers, active_threshold=ACTIVE_THRESHOLD,
                   routing_method=task.config.get('selector', {}).get('type', 'learned') if hierarchical else 'ppo',
                   routing_config=task.config if hierarchical else None,
                   duration_layout=task.duration_layout if hierarchical else None,
                   composition_layout=task.composition_layout if hierarchical else None,
                   selector_seed=record.get('hierarchical', {}).get('selector_seed'),
                   inference_seed=record.get('hierarchical', {}).get('inference_seed'),
                   metrics=summarize(counts, manifest, layers), artifacts=artifacts)
    path = directory / 'routing_summary.json'
    if buffer := context.get('buffer'):
        buffer.add(directory, summary, streams, fmt)
    else:
        summary['artifacts'] = {name: _write(directory/name, rows, fmt) for name, rows in streams.items()}
        path.write_text(json.dumps(summary, indent=2, allow_nan=False, default=_default) + '\n')
    record['routing_summary'] = str(path.resolve())
    record['routing_episode_id'] = episode_id


def read_summary(path):
    summary = json.loads(path.read_text())
    if 'metadata' in summary:
        summary.update(json.loads((path.parent / summary['metadata']).read_text()))
    return summary


def read_traces(path):
    path = Path(path)
    summary = read_summary(path)
    for name, files in summary['artifacts'].items():
        rows = []
        for filename in files if isinstance(files, list) else [files]:
            source = path.parent / filename
            if source.suffix == '.parquet':
                import pyarrow.parquet as pq
                rows.extend(pq.read_table(source).to_pylist())
            else:
                with gzip.open(source, 'rt') as stream:
                    rows.extend(json.loads(line) for line in stream)
        yield name, [r for r in rows if r.get('episode_id') == summary['episode_id']] if isinstance(files, list) else rows
