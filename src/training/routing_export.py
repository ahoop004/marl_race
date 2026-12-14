"""Per-episode artifacts shared by standalone and checkpoint evaluations."""
import gzip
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


def export_episode(task, record, context, track, counts, steps, decisions):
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
    for name, rows in [('routing_decisions', decisions), ('execution_steps', steps)]:
        if rows is None:
            continue
        for row in rows:
            row.update(identity)
        artifacts[name] = _write(directory/name, rows, task.diagnostics.get('format', 'parquet'))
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
    path.write_text(json.dumps(summary, indent=2, allow_nan=False, default=_default) + '\n')
    record['routing_summary'] = str(path.resolve())
    record['routing_episode_id'] = episode_id


def read_traces(path):
    path = Path(path)
    for name, filename in json.loads(path.read_text())['artifacts'].items():
        source = path.parent / filename
        if source.suffix == '.parquet':
            import pyarrow.parquet as pq
            yield name, pq.read_table(source).to_pylist()
        else:
            with gzip.open(source, 'rt') as stream:
                yield name, [json.loads(line) for line in stream]
