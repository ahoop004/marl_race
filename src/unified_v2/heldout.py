"""Optional locked, evaluation-only extension of the V2 graph."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

from utils.artifacts import evaluation_rows
from unified_v2.state import REPO, digest, install_extension, join_extension, load, locked, read, sha, write

FILE = 'heldout-v1.json'
SPLITS = ('test', 'original')


def protocol(base):
    from hierarchical.benchmark import enumerate_trials
    from utils.characteristics import load_characteristics

    from marl_race.analysis.statistics import F110_MAPS

    groups = {}
    for split in SPLITS:
        count = len(F110_MAPS) if split == 'original' else base['test_count']
        cfg = dict(
            base,
            splits=[split],
            domains=['f110'] if split == 'original' else ['specialist', 'composite'],
            seeds=[10042],
            lateral_m=[0.0],
            heading_rad=[0.0],
            lap_start_m=[0.0],
            features=base['heldout_features'],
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
    from unified_v2.baselines import IDS

    sources = [j for j in jobs.values() if j['kind'] in ('train', 'selector')]
    if (not {'bank', 'comparison', *IDS} <= jobs.keys()
            or any('eval-' + j['id'] not in jobs for j in sources if j['kind'] == 'train')):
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
    command = ['bash', 'scripts/hpc/runtime.sh', 'python', '-c', code, json.dumps(original['spec']['benchmark'])]
    trials = json.loads(subprocess.check_output(command, cwd=REPO, text=True))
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
            state['heldout'] = install_extension(path, plan, state, spec)
            baselines.save(root, state)
        return dict(applied=apply, additional=len(spec['jobs']), sha256=digest(spec),
                    policies=len({j['policy'] for j in spec['jobs'].values() if 'policy' in j}),
                    conditions_per_policy={k: Counter(t['mode'] for t in v) for k, v in trials.items()})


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
    if spec['baseline'] != state['baselines']['sha256'] or not compatible_binding(plan, spec['binding']):
        raise ValueError('Held-out protocol or manifest changed')
    join_extension(state, extra, spec)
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
        files={'episodes.jsonl': sha(out / 'episodes.jsonl')},
        counts=counts,
        policy_sha256=descriptor['sha256'],
    )


def summarize(paths, trials, descriptor, out):
    from hierarchical.benchmark import digest as key

    with (out / 'episodes.jsonl').open('w') as rows:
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
            row = dict(policy=b['experiment'], checkpoint=b['checkpoint'], condition=b['condition'],
                       feature=target.get('type'), severity=target.get('severity'), skipped=b.get('skipped'),
                       source=str(path), report_hash=sha(path),
                       **{k: t[k] for k in ('split', 'domain', 'map', 'mode', 'seed', 'speed', 'start_m')})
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
                h = race.get('hierarchical', {})
                artifacts = summary['artifacts']
                required = ['execution_steps'] + (['routing_decisions'] if h else [])
                for name in required:
                    files = artifacts.get(name)
                    if not files or any(not (summary_path.parent / f).is_file()
                                        for f in (files if isinstance(files, list) else [files])):
                        raise ValueError(f'Missing {name} for {path}')
                row.update(initial=digest(b['initial']), collision=race['collision_observed'],
                           timeout=agent.get('timeout'), reason=agent.get('terminal_reason'),
                           mean_speed=agent.get('mean_speed_m_s'),
                           fallback=h.get('metrics', {}).get('hierarchical/geometry_fallback_fraction'))
                if t['mode'] == 'lap':
                    clean = race['strict_clean_finish']
                    row.update(clean=clean, lap_time=agent.get('mean_valid_lap_time_s') if clean else None,
                               progress=min(1.0, max(0.0, race['mean_net_progress_laps'])))
                else:
                    fields = ('approach_success', 'traversal_success', 'post_exit_success', 'conditional_success',
                              'failure_phase', 'failure_reason', 'entry_speed_m_s', 'exit_speed_m_s', 'traversal_time_s')
                    row.update({k: b[k] for k in fields}, progress=b['target_progress'],
                               timeout=b['failure_reason'] == 'timeout')
            rows.write(json.dumps(row, allow_nan=False) + '\n')


def validate_coverage(frame):
    if frame.duplicated(['policy', 'condition']).any():
        raise ValueError('Duplicate conditions')
    checks = frame.groupby('condition', dropna=False)
    if (
        checks.size().ne(frame.policy.nunique()).any()
        or checks.initial.nunique(dropna=False).gt(1).any()
        or checks.skipped.nunique(dropna=False).gt(1).any()
    ):
        raise ValueError('Unmatched policy starts or coverage')


def compare(frame, output, *, tables=False, latex=False, **selection):
    import pandas as pd
    from marl_race.analysis.comparisons import paired
    from marl_race.analysis.tables import export

    validate_coverage(frame)
    data = frame[frame.skipped.isna()].copy()
    # Historical condition hashes already include the evaluation seed.
    if 'seed' not in data:
        data['seed'] = data.condition
    data['training_seed'] = None
    data['match'] = data.condition
    common = ['collision', 'progress', 'mean_speed', 'timeout']
    metrics = dict(lap=common + ['clean', 'lap_time'], segment=common + [
        'approach_success', 'traversal_success', 'post_exit_success', 'conditional_success', 'traversal_time_s'])
    rows = []
    for mode, group in data.groupby('mode'):
        for metric in metrics[mode]:
            means = group.groupby(['split', 'policy', 'map'])[metric].agg(['mean', 'count'])
            stats = means.groupby(level=[0, 1]).agg(mean=('mean', 'mean'), maps=('mean', 'count'),
                                                    trials=('count', 'sum')).reset_index()
            rows.append(stats.assign(mode=mode, metric=metric))
    if not rows:
        raise ValueError('No valid matched conditions')
    export(dict(map_weighted=pd.concat(rows), paired=paired(data, metrics, **selection)),
           output, tables=tables, latex=latex)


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
    expected = {jobs[parent]['policy'] for parent in job['depends']}
    if set(frame.policy) != expected or frame.groupby('policy').checkpoint.nunique().ne(1).any():
        raise ValueError('Policy identity changed across datasets')
    validate_coverage(frame)
    write(out / 'sources.json', sources)
    return dict(
        output=str(out),
        files={'sources.json': sha(out / 'sources.json')},
    )


if __name__ == '__main__':
    import argparse
    import pandas as pd
    from marl_race.analysis.comparisons import options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    options(parser)
    args = vars(parser.parse_args())
    frames = []
    for source in read(args.pop('sources')).values():
        path = Path(source['path']) / 'episodes.jsonl'
        if sha(path) != source['hashes'][path.name]:
            raise ValueError(f'Changed held-out outcomes in {path}')
        frames.append(pd.DataFrame.from_records(map(json.loads, path.read_text().splitlines())))
    compare(pd.concat(frames, ignore_index=True), **args)
