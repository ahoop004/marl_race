"""Optional locked, evaluation-only extension of the 118-job V2 graph."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import time

from utils.artifacts import evaluation_rows
from unified_v2.state import REPO, digest, load, locked, read, sha, write

FILE = 'heldout-v1.json'
SPLITS = {'test': 12, 'original': 8}
FEATURES = ['straight', 'sweeper', 'hairpin', 'chicane', 's_curve']


def protocol(base):
    from hierarchical.benchmark import enumerate_trials
    from utils.characteristics import load_characteristics

    groups = {}
    for split, count in SPLITS.items():
        cfg = dict(
            base,
            splits=[split],
            domains=['f110'] if split == 'original' else ['specialist', 'composite'],
            seeds=[10042],
            lateral_m=[0.0],
            heading_rad=[0.0],
            lap_start_m=[0.0],
            features=FEATURES,
        )
        laps = list(enumerate_trials(dict(cfg, modes=['lap'], speeds_m_s=[2.0])))
        if len(laps) != count or len({t['map'] for t in laps}) != count:
            raise ValueError('Unexpected benchmark split')
        trials = []
        for trial in laps:
            track = load_characteristics(REPO / trial['path'])
            trials.extend(dict(trial, start_m=i * track.length / 10) for i in range(10))
        trials.extend(enumerate_trials(dict(cfg, modes=['segment'], speeds_m_s=[2.0, 4.0])))
        if len({digest(t) for t in trials}) != len(trials):
            raise ValueError('Duplicate benchmark conditions')
        groups[split] = trials
    return groups


def matrix(jobs, identity):
    sources = [j for j in jobs.values() if j['kind'] in ('train', 'selector')]
    if len(sources) != 61 or len(jobs) != 118:
        raise ValueError('Expected the complete V2 baseline graph')
    result = {}
    for split in SPLITS:
        for src in sources:
            name = src['id']
            selector = src['kind'] == 'selector'
            deps = ['bank'] if selector else [name]
            if not selector and 'bank' in src['depends']:
                deps.append('bank')
            key = f'{split}-{name}'
            result[key] = dict(
                id=key, kind='evaluate', family='heldout', depends=deps, policy=name, split=split, budget=0
            )
    result['heldout-report'] = dict(
        id='heldout-report', kind='analysis', family='heldout', budget=0, depends=list(result)
    )
    for job in result.values():
        job['configuration_hash'] = digest([identity, job])
    return result


def install(root, apply):
    from unified_v2 import baselines, policy

    code = (
        "import sys,json; sys.path.insert(0,'src'); from unified_v2.heldout import protocol; "
        'print(json.dumps(protocol(json.loads(sys.argv[1]))))'
    )
    original = read(root / 'plan.json')
    trials = json.loads(
        subprocess.check_output(
            [
                'bash',
                'scripts/hpc/runtime.sh',
                'python',
                '-c',
                code,
                json.dumps(original['spec']['benchmark']),
            ],
            cwd=REPO,
            text=True,
        )
    )
    with locked(root):
        plan, state = load(root)
        if plan != original or 'baselines' not in state:
            raise ValueError('Requires unchanged V2 plan with baselines')
        binding = policy.verify_sources(plan)
        base = baselines.expand(plan, state)
        if 'heldout' in state:
            return 'Already installed'
        spec = dict(
            parent=state['plan_sha256'],
            baseline=state['baselines']['sha256'],
            binding=binding,
            code=policy.source_hash(REPO),
            trials=trials,
        )
        spec['jobs'] = matrix(base['jobs'], digest(spec))
        path = root / FILE
        if path.exists() and read(path) != spec:
            raise ValueError('Existing held-out protocol differs')
        if apply:
            history = policy.history(plan, root / policy.FILE)
            if not state['paused'] or not history or any(history[-1][k] != v for k, v in binding.items()):
                raise ValueError('Pause and bind the new scheduler first')
            if not path.exists():
                write(path, spec, freeze=True)
            state['heldout'] = dict(
                sha256=digest(spec),
                active=[],
                jobs={
                    k: dict(
                        **j,
                        output=str(root / k),
                        attempts=[],
                        completed_steps=0,
                        state='planned',
                        updated=time.time(),
                    )
                    for k, j in spec['jobs'].items()
                },
            )
            baselines.save(root, state)
        return dict(
            applied=apply,
            additional=len(spec['jobs']),
            policies=61,
            sha256=digest(spec),
            conditions_per_policy={k: Counter(t['mode'] for t in v) for k, v in trials.items()},
        )


def compatible_binding(plan, original):
    current = plan.get('orchestration')
    if original['scheduler_repo'] == str(REPO):
        return current is None or current == original
    # Accept only the deployed held-out protocol when moving evaluation workers.
    # Read-only commands and workers load the frozen plan without orchestration.
    return (
        original['scheduler_revision'] == '66880f2a83fdae4dabbdc88e42588b6c5e48bdb5'
        and original['original_revision'] == plan['git']['commit']
        and (current is None or (
            current['scheduler_repo'] == str(REPO)
            and current['execution_repo'] == original['execution_repo']
            and current['original_revision'] == original['original_revision']
            and bool(current.get('evaluation_code'))
        ))
    )


def expand(plan, state):
    extra = state.get('heldout')
    if not extra:
        return plan
    spec = read(Path(plan['root']) / FILE)
    rows = extra['jobs']
    if (
        digest(spec) != extra['sha256']
        or spec['parent'] != state['plan_sha256']
        or spec['baseline'] != state['baselines']['sha256']
        or not compatible_binding(plan, spec['binding'])
        or rows.keys() != spec['jobs'].keys()
        or rows.keys() & state['jobs'].keys()
        or not set(extra['active']) <= rows.keys()
        or any(rows[i].get(k) != v for i, j in spec['jobs'].items() for k, v in j.items())
    ):
        raise ValueError('Held-out protocol or manifest changed')
    state['jobs'].update(rows)
    state['active'] = sorted(set(state['active']) | set(extra['active']))
    return dict(plan, jobs={**plan['jobs'], **spec['jobs']}, heldout=spec)


def evaluate(plan, jobs, job, profile, out):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from hierarchical.benchmark import run_group, initialize, digest as key
    from unified_v2.worker import prepare
    from unified_v2.artifacts import checked

    root = Path(plan['root'])
    name = job['policy']
    src = jobs[name]
    if src['kind'] == 'selector':
        c = prepare(plan, jobs, src, profile)
        descriptor = dict(name=name, sha256=digest(c))
    else:
        result = src['result']
        parent = Path(result['output'])
        c = read(checked(parent / 'scenario.json', result['files']['scenario.json']))
        file = parent / result['checkpoint']
        descriptor = dict(
            name=name,
            family=src.get('skill'),
            sha256=result['sha256'],
            checkpoint=str(checked(file, result['sha256'])),
        )
    c['evaluation']['workers'] = 1
    c['diagnostics'].update(characteristics=True, evaluation_traces=True)
    c['_benchmark_policy'] = descriptor
    folder = root / job['id'] / 'shards'
    folder.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    trials = plan['heldout']['trials'][job['split']]
    for t in trials:
        groups[t['map'], t['mode']].append(t)
    work = [(folder, c, rows, [None], True) for rows in groups.values()]
    with ProcessPoolExecutor(
        profile['workers'], mp_context=multiprocessing.get_context('spawn'), initializer=initialize
    ) as pool:
        counts = sum(pool.map(run_group, work), Counter())
    paths = [folder / key([t, descriptor['sha256']]) / 'evaluation_report.json' for t in trials]
    if set(paths) != set(folder.glob('*/evaluation_report.json')) or sum(counts.values()) != len(paths):
        raise ValueError('Incomplete or extra held-out shards')
    summarize(paths, trials, descriptor, out)
    return dict(
        output=str(out),
        files={n: sha(out / n) for n in ['episodes.jsonl', 'routing.jsonl.gz']},
        counts=counts,
        policy_sha256=descriptor['sha256'],
    )


def summarize(paths, trials, descriptor, out):
    import gzip
    from hierarchical.benchmark import digest as key
    from hierarchical.trace_analysis import reduce_trace
    from training.routing_export import read_traces
    from utils.characteristics import load_characteristics

    with (out / 'episodes.jsonl').open('w') as rows, gzip.open(out / 'routing.jsonl.gz', 'wt') as routes:
        for path, t in zip(paths, trials, strict=True):
            data = read(path)
            b = data['benchmark']
            if (
                b['experiment'] != descriptor['name']
                or b['checkpoint'] != descriptor['sha256']
                or b['condition'] != key(t)
                or any(b[k] != v for k, v in t.items())
            ):
                raise ValueError(f'Inconsistent shard {path}')
            target = t['target'] or {}
            row = dict(
                policy=b['experiment'],
                checkpoint=b['checkpoint'],
                condition=b['condition'],
                split=t['split'],
                domain=t['domain'],
                map=t['map'],
                mode=t['mode'],
                speed=t['speed'],
                start_m=t['start_m'],
                feature=target.get('type'),
                severity=target.get('severity'),
                skipped=b.get('skipped'),
                source=str(path),
                report_hash=sha(path),
            )
            if not b.get('skipped'):
                race = evaluation_rows(data)[0]['race_record']
                agent = next(iter(race['agents'].values()))
                summary_path = path.parent / 'routing' / race['routing_episode_id'] / 'routing_summary.json'
                summary = read(summary_path)
                if (
                    summary['checkpoint'] != b['checkpoint']
                    or summary['benchmark']['trial_id'] != b['trial_id']
                ):
                    raise ValueError('Trace identity mismatch')
                traces = dict(read_traces(summary_path))
                steps = traces['execution_steps']
                decisions = traces.get('routing_decisions', [])
                h = race.get('hierarchical', {})
                row.update(
                    initial=digest(b['initial']),
                    collision=race['collision_observed'],
                    timeout=agent.get('timeout'),
                    reason=agent.get('terminal_reason'),
                    mean_speed=agent.get('mean_speed_m_s'),
                    fallback=h.get('metrics', {}).get('hierarchical/geometry_fallback_fraction'),
                )
                if t['mode'] == 'lap':
                    clean = race['strict_clean_finish']
                    row.update(
                        clean=clean,
                        lap_time=agent.get('mean_valid_lap_time_s') if clean else None,
                        progress=min(1.0, max(0.0, race['mean_net_progress_laps'])),
                    )
                else:
                    row.update(
                        {
                            k: b[k]
                            for k in (
                                'approach_success',
                                'traversal_success',
                                'post_exit_success',
                                'conditional_success',
                                'failure_phase',
                                'failure_reason',
                                'entry_speed_m_s',
                                'exit_speed_m_s',
                                'traversal_time_s',
                            )
                        }
                    )
                    row.update(progress=b['target_progress'], timeout=b['failure_reason'] == 'timeout')
                if h:
                    if not decisions:
                        raise ValueError('Missing hierarchical routing')
                    tables = defaultdict(list)
                    reduce_trace(
                        tables,
                        dict(episode=b['condition'], interval=h.get('interval')),
                        steps,
                        decisions,
                        [s['name'] for s in summary['skills']],
                        summary['layers'],
                        load_characteristics(REPO / t['path']),
                    )
                    routes.write(
                        json.dumps(
                            dict(condition=b['condition'], policy=b['experiment'], tables=tables),
                            default=lambda v: v.item(),
                        )
                        + '\n'
                    )
            rows.write(json.dumps(row, allow_nan=False) + '\n')


def compare(frame, output):
    """Paired A minus B. Match conditions first, then weight maps equally."""
    import numpy as np
    import pandas as pd

    if frame.duplicated(['policy', 'condition']).any():
        raise ValueError('Duplicate conditions')
    checks = frame.groupby('condition', dropna=False)
    if (
        checks.size().ne(frame.policy.nunique()).any()
        or checks.initial.nunique(dropna=False).gt(1).any()
        or checks.skipped.nunique(dropna=False).gt(1).any()
    ):
        raise ValueError('Unmatched policy starts or coverage')
    frame.to_csv(output / 'episodes.csv', index=False)
    valid = frame[frame.skipped.isna()]
    rows = []
    pairs = []
    rng = np.random.default_rng(42)
    for (split, mode), group in valid.groupby(['split', 'mode']):
        metrics = ['collision', 'progress', 'mean_speed', 'timeout']
        metrics += (
            ['clean', 'lap_time']
            if mode == 'lap'
            else [
                'approach_success',
                'traversal_success',
                'post_exit_success',
                'conditional_success',
                'traversal_time_s',
            ]
        )
        subsets = [('all', group)]
        if mode == 'segment':
            subsets.extend(group.groupby('feature'))
            for label, sub in group.groupby(
                pd.cut(group.severity, [0, 0.1, 0.2, 0.3, 0.4, 0.5, np.inf], include_lowest=True),
                observed=True,
            ):
                subsets.append(('severity ' + str(label), sub))
        for feature, sub in subsets:
            for metric in metrics:
                values = sub.pivot(index=['map', 'condition'], columns='policy', values=metric).astype(float)
                means = values.groupby(level=0).mean()
                identity = dict(split=split, mode=mode, stratum=feature, metric=metric)
                rows.extend(
                    dict(
                        **identity,
                        policy=p,
                        mean=means[p].mean(),
                        maps=means[p].count(),
                        trials=values[p].count(),
                    )
                    for p in means
                )
                if feature != 'all':
                    continue
                names = values.columns.to_numpy()
                i, j = np.triu_indices(len(names), 1)
                diff = values.to_numpy()[:, i] - values.to_numpy()[:, j]
                grouped = pd.DataFrame(diff, index=values.index).groupby(level=0).mean()
                n = grouped.count().to_numpy()
                ci = np.full((2, len(i)), np.nan)
                # For conditional times include only common successes on each map.
                for size in np.unique(n[n >= 2]):
                    mask = n == size
                    v = np.stack([x[np.isfinite(x)] for x in grouped.to_numpy().T[mask]])
                    weights = rng.multinomial(size, np.full(size, 1 / size), size=2000) / size
                    ci[:, mask] = np.quantile(weights @ v.T, [0.025, 0.975], axis=0)
                pairs.append(
                    pd.DataFrame(
                        dict(
                            **identity,
                            a=names[i],
                            b=names[j],
                            maps=n,
                            matched=np.isfinite(diff).sum(axis=0),
                            a_minus_b=grouped.mean().to_numpy(),
                            lower95=ci[0],
                            upper95=ci[1],
                        )
                    )
                )
    if not pairs:
        raise ValueError('No valid matched conditions')
    pd.DataFrame(rows).to_csv(output / 'map_weighted.csv', index=False)
    pd.concat(pairs).to_csv(output / 'paired.csv', index=False)


def report(plan, jobs, job, out):
    import pandas as pd
    from hierarchical.benchmark import digest as key

    rows = []
    sources = {}
    for parent in job['depends']:
        src = jobs[parent]
        result = src['result']
        path = Path(result['output'])
        batch = [json.loads(line) for line in (path / 'episodes.jsonl').read_text().splitlines()]
        expected = {key(t) for t in plan['heldout']['trials'][src['split']]}
        if {r['condition'] for r in batch} != expected or any(
            r['policy'] != src['policy']
            or r['split'] != src['split']
            or r['checkpoint'] != result['policy_sha256']
            for r in batch
        ):
            raise ValueError('Incorrect held-out coverage')
        rows.extend(batch)
        sources[parent] = dict(path=str(path), hashes=result['files'])
    frame = pd.DataFrame(rows)
    if frame.policy.nunique() != 61 or frame.groupby('policy').checkpoint.nunique().ne(1).any():
        raise ValueError('Policy identity changed across datasets')
    compare(frame, out)
    write(out / 'sources.json', sources)
    return dict(
        output=str(out),
        files={n: sha(out / n) for n in ('episodes.csv', 'map_weighted.csv', 'paired.csv', 'sources.json')},
    )
