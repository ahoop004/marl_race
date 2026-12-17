"""Read completed Unified V2 evaluations. Default is a local, read-only preview."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.artifacts import evaluation_rows

PROJECT = 'marl-f110-unified-v2-eval'
SPLITS = ('validation', 'test', 'original')


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    return raw


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def completed(root):
    # Manifest is atomically replaced. Never acquire the controller's lock.
    state = json.loads((root / 'manifest.json').read_bytes())
    jobs = dict(state['jobs'])
    for section in ('baselines', 'heldout'):
        for name, job in state.get(section, {}).get('jobs', {}).items():
            if name in jobs:
                raise ValueError(f'Duplicate job {name}')
            jobs[name] = job
    for name, job in jobs.items():
        if job['state'] != 'completed' or job['kind'] not in ('selector', 'evaluate'):
            continue
        policy = job.get('policy', name)
        split = job.get('split', 'validation')
        source = jobs[policy]
        meta = dict(policy=policy, split=split, job=name, family=source['family'],
                    plan_sha256=state['plan_sha256'], configuration_hash=job['configuration_hash'])
        for key in ('method', 'selector', 'skill', 'choices', 'k'):
            if key in source:
                meta[key] = source[key]
        yield meta, job['result']


def reports(root, meta, result):
    folder = root / meta['job'] / 'shards'
    if meta['split'] == 'validation':
        for name, sha in sorted(result['files'].items()):
            path = folder / name
            if path.parent.parent != folder or path.name != 'evaluation_report.json':
                raise ValueError(f'Unexpected validation path {name}')
            yield path, sha
    else:
        # Held-out receipts pin episodes.jsonl, which in turn pins each shard.
        output = Path(result['output'])
        if not output.resolve().is_relative_to(root):
            raise ValueError('Expected the original pipeline root')
        rows = checked(output / 'episodes.jsonl', result['files']['episodes.jsonl'])
        for line in rows.splitlines():
            row = json.loads(line)
            if (row['policy'], row['split'], row['checkpoint']) != (
                    meta['policy'], meta['split'], result['policy_sha256']):
                raise ValueError('Wrong held-out policy, split or checkpoint')
            yield folder / Path(row['source']).parent.name / 'evaluation_report.json', row['report_hash']


def episodes(root, meta, result):
    seen = set()
    for path, sha in reports(root, meta, result):
        data = json.loads(checked(path, sha))
        b = data['benchmark']
        if (b['experiment'] != meta['policy'] or b['split'] != meta['split']
                or b['trial_id'] != path.parent.name or b['condition'] in seen):
            raise ValueError(f'Wrong or duplicate benchmark condition: {path}')
        seen.add(b['condition'])
        for key in ('checkpoint', 'training_seed'):
            if meta.setdefault(key, b[key]) != b[key]:
                raise ValueError(f'Mixed {key}: {path}')
        row = dict(condition=b['condition'], map=b['map'], mode=b['mode'],
                   feature=(b['target'] or {}).get('type'), speed=b['speed'],
                   start_m=b['start_m'], skipped=b.get('skipped'))
        if row['skipped']:
            yield row, {}
            continue
        race = evaluation_rows(data)[0]['race_record']
        agent, = race['agents'].values()
        summary = json.loads((path.parent / 'routing' / race['routing_episode_id'] /
                              'routing_summary.json').read_bytes())
        if (summary['checkpoint'] != b['checkpoint'] or summary['benchmark']['trial_id'] != b['trial_id']
                or summary['episode_id'] != race['routing_episode_id']):
            raise ValueError(f'Routing identity mismatch: {path}')
        row.update(collision=int(race['collision_observed']), mean_speed_m_s=agent.get('mean_speed_m_s'))
        if b['mode'] == 'lap':
            clean = race['strict_clean_finish']
            row.update(clean_completion=int(clean), timeout=int(agent['timeout']) if agent.get('timeout') is not None else None,
                       successful_lap_time_s=agent.get('mean_valid_lap_time_s') if clean else None,
                       normalized_progress=min(1., max(0., race['mean_net_progress_laps'])))
        elif b['mode'] == 'segment':
            row.update(timeout=int(b['failure_reason'] == 'timeout'), target_progress=b['target_progress'],
                       approach_success=int(b['approach_success']), traversal_success=int(b['traversal_success']),
                       post_exit_success=int(b['post_exit_success']))
        else:
            raise ValueError(f'Unknown mode: {path}')
        yield row, summary['metrics']
    if not seen or len(seen) != sum(result['counts'].values()):
        raise ValueError('Incomplete benchmark receipt')


def summarize(root, meta, result):
    rows, totals = [], Counter()
    routing, durations = Counter(), Counter()
    for row, metrics in episodes(root, meta, result):
        rows.append(row)
        if not metrics.get('hl_decisions'):
            continue
        hl, ll = metrics['hl_decisions'], metrics['ll_decisions']
        totals.update(dict(hl=hl, ll=ll, switches=metrics['switches'], transitions=max(0, hl-1),
                           distance=metrics['forward_progress_m'], requested=hl*metrics['mean_requested_k']))
        for key, value in metrics.items():
            if key.startswith(('requested_k/', 'executed_k/')):
                durations[key] += value
            if key.startswith(('selection/', 'dominant/')) and key.endswith('/execution_fraction'):
                routing[key] += value*ll
            if 'coefficient/' in key and key.endswith('/mean_abs'):
                routing[key] += value*hl
    rows.sort(key=lambda r: (r['mode'], r['map'], r['condition']))
    groups = defaultdict(list)
    for r in rows:
        if not r['skipped']:
            groups[r['mode']].append(r)
            if r['feature']:
                groups['maneuver/' + r['feature']].append(r)
    scores = {'coverage/conditions': len(rows), 'coverage/skipped': sum(bool(r['skipped']) for r in rows)}
    rates = {'clean_completion', 'timeout', 'collision', 'approach_success', 'traversal_success', 'post_exit_success'}
    for prefix, group in groups.items():
        scores[prefix + '/episodes'] = len(group)
        fields = ('traversal_success', 'post_exit_success') if '/' in prefix else (
            'clean_completion', 'successful_lap_time_s', 'normalized_progress', 'mean_speed_m_s',
            'collision', 'timeout', 'target_progress', 'approach_success', 'traversal_success', 'post_exit_success')
        for field in fields:
            values = [r[field] for r in group if r.get(field) is not None]
            if values:
                scores[prefix + '/' + field + ('_rate' if field in rates else '')] = statistics.fmean(values)
    if totals['hl']:
        scores.update({'routing/hl_decisions': totals['hl'], 'routing/switches': totals['switches'],
                       'routing/mean_executed_k': totals['ll']/totals['hl'],
                       'routing/mean_requested_k': totals['requested']/totals['hl']})
        if totals['transitions']:
            scores['routing/switch_frequency'] = totals['switches']/totals['transitions']
        if totals['distance']:
            scores['routing/switches_per_100m'] = 100*totals['switches']/totals['distance']
        for key, value in routing.items():
            scores['routing/' + key] = value / totals['hl' if key.endswith('/mean_abs') else 'll']
    hist = [[int(k), durations[f'requested_k/{k}'], durations[f'executed_k/{k}']]
            for k in sorted({key.split('/')[1] for key in durations}, key=int)]
    return rows, scores, hist


def publish(wandb, args, directory, uid, meta, rows, scores, hist):
    mode = args.mode
    run = wandb.init(project=args.project, entity=args.entity, id=uid, dir=str(directory), mode=mode,
                     name=f"{meta['policy']}-{meta['split']}-s{meta['training_seed']}",
                     group=meta['policy'], job_type=meta['split'], tags=['V2', meta['family'], meta['split']],
                     config=meta, save_code=False, resume='allow' if mode == 'online' else None)
    try:
        if run.disabled or run.offline != (mode == 'offline'):
            raise RuntimeError('W&B disabled or in unexpected mode')
        columns = sorted(set().union(*(r.keys() for r in rows)))
        start = run.step
        for i, row in enumerate(rows):
            if i < start:
                continue
            values = {f"episode/{key}": float(value) for key, value in row.items()
                      if isinstance(value, (float, int)) and key not in ('speed', 'start_m')}
            run.log(dict(values, **{'episode/index': i, 'episode/skipped': int(bool(row['skipped']))}), step=i)
        if start <= len(rows):
            tables = {'episodes': wandb.Table(columns=columns, data=[[r.get(c) for c in columns] for r in rows])}
            if hist:
                tables['duration_counts'] = wandb.Table(columns=['k', 'requested', 'executed'], data=hist)
            run.log({**scores, **tables}, step=len(rows))
        run.summary.update(scores)
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()


def process(args, meta, result):
    uid = fingerprint(['v2-eval-1', meta['plan_sha256'], meta['job'], meta['configuration_hash']])[:32]
    directory = args.output / fingerprint([args.entity, args.project, args.mode])[:16]
    receipt = directory / (uid + '.json')
    signature = fingerprint(result['files'])
    if args.mode != 'preview' and receipt.exists():
        if json.loads(receipt.read_text())['signature'] != signature:
            raise ValueError('Changed results for a previously exported job')
        print(meta['job'], 'already exported', uid)
        return
    rows, scores, hist = summarize(args.root, meta, result)
    json.dumps([rows, scores, hist], allow_nan=False)
    print(meta['job'], json.dumps(scores, sort_keys=True), flush=True)
    if args.mode == 'preview':
        return
    import wandb
    directory.mkdir(parents=True, exist_ok=True)
    publish(wandb, args, directory, uid, meta, rows, scores, hist)
    tmp = receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(signature=signature, id=uid, metadata=meta, scores=scores), indent=2))
    tmp.replace(receipt)
    print(meta['job'], args.mode, uid, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path.home() / 'marl-eval-exports')
    parser.add_argument('--project', default=PROJECT)
    parser.add_argument('--entity')
    parser.add_argument('--mode', choices=('preview', 'online', 'offline'), default='preview')
    parser.add_argument('--split', choices=(*SPLITS, 'all'), default='validation')
    parser.add_argument('--select', nargs='+', help='Exact pipeline job IDs')
    args = parser.parse_args()
    args.root, args.output = args.root.resolve(), args.output.resolve()
    if args.output.is_relative_to(args.root):
        parser.error('Keep exports outside the pipeline root')
    if args.mode != 'preview':
        args.output.mkdir(parents=True, exist_ok=True)
        lock = (args.output / '.upload.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    found, failed = set(), 0
    for meta, result in completed(args.root):
        name = meta['job']
        if args.select and name not in args.select:
            continue
        if args.split not in ('all', meta['split']):
            continue
        found.add(name)
        try:
            process(args, meta, result)
        except Exception as exc:
            print(name, 'ERROR', exc, file=sys.stderr)
            failed += 1
    missing = set(args.select or []) - found
    if missing:
        print('Not completed or outside selection:', sorted(missing), file=sys.stderr)
    print(f'Matched {len(found)}, errors {failed}')
    return int(bool(failed or missing))


if __name__ == '__main__':
    sys.exit(main())
