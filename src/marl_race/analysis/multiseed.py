"""Aggregate continual and sweep reports across training seeds."""
from collections import defaultdict
import json
from pathlib import Path
import statistics

from hierarchical import REGULARIZATION_COSTS, high_level_reward_contract

from .statistics import _ENTROPY_FIELDS, _fingerprint


def _continual_values(report):
    values = {}
    families = report.get('families', [])
    evaluations = report.get('evaluations') or []
    validation = [row for name, row in (evaluations[-1].get('tasks', {}) if evaluations else {}).items()
                  if name not in families]
    for score, matrix in report.get('matrices', {}).items():
        stages = [statistics.fmean(row) if row and None not in row else None for row in matrix[1:]]
        if stages:
            values[f'final/{score}'] = stages[-1]
            values[f'average_continual_performance/{score}'] = (
                statistics.fmean(stages) if None not in stages else None)
        observed = [row.get(score) for row in validation]
        if observed and None not in observed:
            values[f'final_validation/{score}'] = statistics.fmean(observed)
    for score, metrics in report.get('metrics', {}).items():
        for key in ('average_performance', 'fwt', 'bwt', 'forgetting_mean', 'historical_forgetting_mean'):
            if key in metrics:
                values[f'continual/{score}/{key}'] = metrics[key]
    for task in report.get('adaptation', []):
        for score, thresholds in task.get('first_observed_threshold_steps', {}).items():
            for threshold, steps in thresholds.items():
                values[f'adaptation_ll_steps/{task["family"]}/{score}/{threshold}'] = steps
    for domain, scores in report.get('domain_performance', {}).items():
        for score, stages in scores.items():
            if stages:
                values[f'final_domain/{domain}/{score}'] = stages[-1]
    for key in ('training_seconds', 'wall_seconds'):
        values[f'efficiency/{key}'] = report.get('efficiency', {}).get(key)
    values['efficiency/ll_environment_steps'] = report['completed_stages'][-1]['global_steps']
    if report.get('counts'):
        values.update({f'efficiency/{key}': value for key, value in report.get('counts', {}).items()
                       if key != 'll_decisions'})
    return values


def multi_seed_reports(paths):
    """Summarize one observation per complete training seed and experimental configuration."""
    import yaml

    manifests = {}

    def ray_trials(path, rows=None):
        if path not in manifests:
            trials = {}
            for index, row in enumerate(rows if rows is not None else json.loads(path.read_text())):
                folder = row.get('training_output_dir')
                source = (Path(folder) / 'continual_results.json').resolve() if folder else (path, index)
                status = 'completed' if row.get('status') == 'completed' and not row.get('error') else 'failed_or_incomplete'
                trials[source] = (status, row.get('seed'))
            manifests[path] = trials
        return manifests[path]

    candidates = {}
    for path in (Path(path).resolve() for path in paths):
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            for source, (status, seed) in ray_trials(path, payload).items():
                if candidates.get(source, (None, None))[0] != 'failed_or_incomplete':
                    candidates[source] = (status, seed)
        else:
            outcome = (None, None)
            if path.parent.parent.name == 'trial_runs':
                manifest = path.parents[2] / 'results.json'
                if manifest.is_file():
                    outcome = ray_trials(manifest).get(path, ('failed_or_incomplete', None))
            candidates.setdefault(path, outcome)

    runs, values, totals = [], [], []
    groups, seeds = defaultdict(dict), defaultdict(set)
    configurations = {}
    for source, (status, seed) in candidates.items():
        path = source if isinstance(source, Path) else None
        run = {'path': str(path or source), 'training_seed': seed}
        runs.append(run)
        if status == 'failed_or_incomplete' or path is None or not path.is_file():
            run['status'] = status if status == 'failed_or_incomplete' else 'missing_results'
            continue
        report = json.loads(path.read_text())
        stages = report.get('completed_stages') or []
        if report.get('complete') is not True or not stages or len(stages) != len(report.get('families', [])):
            run['status'] = 'incomplete'
            continue
        snapshot = path.with_name('config_snapshot.json')
        provenance = {}
        if snapshot.is_file():
            data = json.loads(snapshot.read_text())
            config = data['config']
            provenance = data.get('provenance') or {}
            revision = (provenance.get('git') or {}).get('commit')
        else:
            resolved = path.with_name('resolved_config.yaml')
            if not resolved.is_file():
                raise ValueError(f'{path}: a completed run requires config_snapshot.json or resolved_config.yaml')
            config = yaml.safe_load(resolved.read_text())
            revision = None
        experiment = config['experiment']
        training_seed = experiment.pop('seed', None)
        if type(training_seed) is not int or (seed is not None and seed != training_seed):
            raise ValueError(f'{path}: missing or inconsistent training seed')
        run['training_seed'] = training_seed
        if stages[-1]['global_steps'] < (experiment.get('total_steps') or 0):
            run['status'] = 'incomplete'
            continue
        config.pop('_configuration', None)
        config.pop('wandb', None)
        config.get('checkpoint', {}).pop('resume', None)
        hierarchy = config.get('hierarchical') or {}

        reward = (report.get('high_level_reward') or provenance.get('high_level_reward')
                  or high_level_reward_contract(hierarchy))
        entropy = report.get('entropy_objective') or provenance.get('entropy_objective') or {}
        regularization = {key: value for key, value in hierarchy.pop('regularization', {}).items()
                          if key not in REGULARIZATION_COSTS or value}
        if regularization:
            hierarchy['regularization'] = regularization
        backend = report.get('hierarchical_backend')
        if backend is None and hierarchy.get('enabled', False):
            from hierarchical.composition import composition_spec

            backend = composition_spec(hierarchy.get('composition', {})).backend
        layout = report.get('composition_layout')
        duration = report.get('duration')
        identity = (config, revision, backend, layout) if layout else (config, revision, backend)
        if duration:
            identity += (duration,)
        if reward:
            identity += (reward,)
        if entropy:
            identity += (entropy,)
        group = f'{experiment.get("name", "experiment")} [{_fingerprint(identity)[:16]}]'
        if training_seed in seeds[group]:
            raise ValueError(f'{group}: multiple completed runs for training seed {training_seed}')
        seeds[group].add(training_seed)
        granularity = (layout or hierarchy.get('composition') or {}).get('granularity', 'global')
        metadata = dict(backend=backend, granularity=granularity if backend else None,
                        distribution=(hierarchy.get('composition') or {}).get('distribution', 'categorical') if backend else None,
                        duration_mode=(duration or {}).get('mode', hierarchy.get('duration_mode', 'fixed')) if backend else None,
                        collection_interval=hierarchy.get('interval') if backend else None,
                        duration_choices='|'.join(map(str, duration['choices_ll_decisions'])) if duration else None,
                        reward_convention=(reward or {}).get('convention'),
                        entropy_objective_convention=entropy.get('convention'),
                        **{key: (reward or {}).get(key, 0.) if backend else None for key in REGULARIZATION_COSTS},
                        **{key: entropy.get(key) for key in _ENTROPY_FIELDS})
        run.update(group=group, status='completed', **metadata)
        configurations[group] = metadata
        for metric, value in _continual_values(report).items():
            values.append({**run, 'metric': metric, 'value': value})
            samples = groups[group].setdefault(metric, [])
            if value is not None:
                samples.append(value)
    for group, metrics in groups.items():
        for metric, samples in metrics.items():
            totals.append(dict(group=group, **configurations[group], metric=metric, training_seeds=len(seeds[group]),
                observed_seeds=len(samples), mean=statistics.fmean(samples) if samples else None,
                sample_std=statistics.stdev(samples) if len(samples) > 1 else None))
    return dict(multi_seed_runs=runs, multi_seed_values=values, multi_seed_summary=totals)
    grouping = ('group', 'backend', 'distribution', 'granularity', 'duration_mode', 'collection_interval',
                'duration_choices', *REGULARIZATION_COSTS, 'reward_convention', *_ENTROPY_FIELDS,
                'entropy_objective_convention')
    run_fields = ('path', 'training_seed', *grouping, 'status')


def columns():
    grouping = ('group', 'backend', 'distribution', 'granularity', 'duration_mode', 'collection_interval',
                'duration_choices', *REGULARIZATION_COSTS, 'reward_convention', *_ENTROPY_FIELDS,
                'entropy_objective_convention')
    run_fields = ('path', 'training_seed', *grouping, 'status')
    return dict(multi_seed_runs=run_fields,
        multi_seed_values=(*run_fields, 'metric', 'value'),
        multi_seed_summary=(*grouping, 'metric',
                            'training_seeds', 'observed_seeds', 'mean', 'sample_std'))
