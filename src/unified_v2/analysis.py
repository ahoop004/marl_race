"""Descriptive single-training-seed reports with map-level uncertainty for racing comparisons."""

import json
from pathlib import Path

import pandas as pd

from hierarchical.analysis import analyze
from hierarchical.figures import heat, plt, save
from unified_v2.controller import verify
from unified_v2.state import read, sha


def records(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def learning(job, curves, scores):
    from p1_sweep_analysis import score

    result = job['result']
    out = Path(result['output'])
    snapshots = list(records(out / 'evaluation_history.jsonl'))
    timing = {0: dict(hl_decisions=0, optimizer_steps=0, wall_seconds=0)}
    wall = 0
    for a in job['attempts']:
        for row in records(Path(a['path']) / 'telemetry.jsonl'):
            timing[row['updates']] = dict(
                hl_decisions=row['hl_decisions'],
                optimizer_steps=row['optimizer_steps'],
                wall_seconds=wall + row['elapsed'],
            )
        wall += max(0, a.get('ended', 0) - a.get('started', a.get('ended', 0)))
    for r in snapshots:
        curves.append(
            dict(
                id=job['id'],
                family=job['family'],
                **timing.get(r['policy_version'], {}),
                **{
                    k: r.get(k)
                    for k in (
                        'environment_steps',
                        'policy_version',
                        'clean_completion_rate',
                        'earned_normalized_progress',
                        'successful_lap_time_s',
                        'collision_rate',
                        'timeout_rate',
                        'evaluation_wall_seconds',
                        'evaluation_steps_per_second',
                        'evaluation_queue_wait_seconds',
                        'evaluation_lag_steps',
                        'evaluation_blocked_seconds',
                        'evaluation_workers',
                    )
                },
            )
        )
    scores.append(
        dict(
            id=job['id'],
            family=job['family'],
            **score(snapshots, result['completed_steps']),
            trainable=result['parameters']['learner_trainable'],
            selected_bytes=(out / result['checkpoint']).stat().st_size,
            checkpoint_bytes=sum(p.stat().st_size for p in out.glob('*.pt')),
            steps=result['completed_steps'],
            target=job['budget'],
            overshoot=result['overshoot'],
        )
    )


def costs(state, output):
    attempts = []
    for j in state['jobs'].values():
        for a in j['attempts']:
            profile = a['profile']
            file = Path(a['path']) / 'telemetry.json'
            stats = read(file) if file.exists() else {}
            slurm = a.get('slurm', {})
            started = a.get('started')
            elapsed = float(slurm.get('elapsed') or 0) or (
                a['ended'] - started if started and a.get('ended') else stats.get('elapsed')
            )
            queue = slurm.get('delay')
            if queue is None and started:
                queue = max(0, started - a['submitted'])
            rate = stats.get('rate') or None
            attempts.append(
                dict(
                    id=j['id'],
                    family=j['family'],
                    kind=j['kind'],
                    attempt=a['name'],
                    partition=profile['partition'],
                    profile=profile['name'],
                    hardware=profile['hardware'],
                    queue_s=queue,
                    wall_s=elapsed,
                    cpus=profile['cpus'],
                    gpus=profile['gpus'],
                    cpu_hours=elapsed * profile['cpus'] / 3600 if elapsed is not None else None,
                    gpu_hours=elapsed * profile['gpus'] / 3600 if elapsed is not None else None,
                    ll_per_cpu_second=rate / profile['cpus'] if rate else None,
                    failed=a.get('failure'),
                    **{
                        k: stats.get(k)
                        for k in (
                            'rate',
                            'hl_rate',
                            'collector_rate',
                            'peak_mb',
                            'gpu_percent',
                            'cpu_percent',
                            'learner_s',
                            'evaluation_s',
                            'blocked_s',
                        )
                    },
                )
            )
    if not attempts:
        return
    df = pd.DataFrame(attempts)
    df.to_csv(output / 'attempts.csv', index=False)
    training = df[df.kind == 'train']
    totals = []
    for name, frame in [
        ('all recorded jobs', df),
        ('training', training),
        ('backbone and LoRA pretraining', training[training.family.isin(['backbone', 'lora'])]),
        ('hierarchical training', training[training.family.isin(['fixed', 'adaptive', 'expanded'])]),
    ]:
        totals.append(
            dict(
                scope=name,
                attempts=len(frame),
                unknown_wall_times=frame.wall_s.isna().sum(),
                **frame[['wall_s', 'cpu_hours', 'gpu_hours', 'queue_s']].sum(min_count=1).to_dict(),
            )
        )
    pd.DataFrame(totals).to_csv(output / 'costs.csv', index=False)
    if not training.empty:
        groups = training.groupby(['id', 'profile'])
        table = (
            groups[['rate', 'll_per_cpu_second']]
            .mean()
            .join(groups[['cpu_hours', 'gpu_hours', 'queue_s']].sum(min_count=1))
            .reset_index()
        )
        table.to_csv(output / 'efficiency.csv', index=False)
        heat(
            output,
            'efficiency',
            table,
            'id',
            'profile',
            dict(
                rate='LL decisions per second',
                ll_per_cpu_second='LL decisions per allocated CPU second',
                cpu_hours='CPU hours',
                gpu_hours='GPU hours',
                queue_s='Queue delay (s)',
            ),
        )


def temporal(output):
    file = output / 'macro_context.csv'
    if not file.exists():
        return
    df = pd.read_csv(file)
    for label, width in [('speed_m_s', 1), ('segment_rms_curvature', 0.1), ('to_next_entry_m', 2)]:
        df[label] = (df[label] // width * width).round(3)
    for mode, rows in df.groupby('mode'):
        for key in ('feature', 'speed_m_s', 'segment_rms_curvature', 'to_next_entry_m'):
            table = (
                rows.groupby(['policy', key])
                .agg(
                    requested=('requested', 'mean'),
                    executed=('executed', 'mean'),
                    early=('early', 'mean'),
                    routing=('routing_entropy', 'mean'),
                    duration=('duration_entropy', 'mean'),
                    normalized=('normalized_entropy', 'mean'),
                    decisions=('executed', 'size'),
                )
                .reset_index()
            )
            if table.empty:
                continue
            stem = mode + '_duration_by_' + key
            table.to_csv(output / (stem + '.csv'), index=False)
            labels = dict(requested='Requested K', executed='Executed K')
            if key == 'feature':
                labels.update(
                    early='Early termination fraction',
                    routing='Routing entropy (nats)',
                    duration='Duration entropy (nats)',
                    normalized='Normalized duration entropy',
                )
            heat(output, stem, table, 'policy', key, labels)
        for key in ('requested', 'executed'):
            table = rows.groupby(['policy', key]).size().rename('count').reset_index()
            table['fraction'] = table['count'] / table.groupby('policy')['count'].transform('sum')
            table.to_csv(output / f'{mode}_{key}_distribution.csv', index=False)
            heat(
                output,
                mode + '_' + key,
                table,
                'policy',
                key,
                {'fraction': key.capitalize() + ' duration fraction'},
            )
    switches = pd.read_csv(output / 'switching.csv')
    totals = switches.groupby(['policy', 'mode'])[['decisions', 'forward_m']].sum().reset_index()
    totals['decisions_per_km'] = 1000 * totals.decisions / totals.forward_m.where(totals.forward_m > 0)
    totals.to_csv(output / 'decision_rates.csv', index=False)
    heat(
        output,
        'decision_rates',
        totals,
        'policy',
        'mode',
        {'decisions_per_km': 'HL decisions per forward km'},
    )


def report(state, output):
    output.mkdir(parents=True, exist_ok=False)
    curves, scores, inputs = [], [], []
    for j in state['jobs'].values():
        if j['state'] not in ('completed', 'validation_failed'):
            continue
        if j['kind'] == 'train':
            verify(j['result'])
            learning(j, curves, scores)
        elif j['kind'] in ('selector', 'evaluate'):
            result = j['result']
            verify(result)
            inputs.extend(Path(result['output']) / file for file in result['files'])
    summary = []
    for job in state['jobs'].values():
        if job['family'] != 'strict' or job['state'] != 'completed':
            continue
        result = job['result']
        data = read(Path(result['output']) / 'continual_results.json')
        for score, stats in data['metrics'].items():
            point = stats['history'][-1]
            summary.append(
                dict(
                    id=job['id'],
                    metric=score,
                    stop_reason=data['stop_reason'],
                    mastered=data['mastered_count'],
                    budget_used=data['global_steps'],
                    unfinished=data['unfinished_task'],
                    **point,
                )
            )
    if summary:
        pd.DataFrame(summary).to_csv(output / 'continual_baselines.csv', index=False)
    if not curves and not inputs:
        raise ValueError('No verified results yet')
    if inputs:
        analyze(inputs, output)
        temporal(output)
    if curves:
        frame = pd.DataFrame(curves)
        frame.to_csv(output / 'learning.csv', index=False)
        efficiency = pd.DataFrame(scores)
        efficiency.to_csv(output / 'learning_efficiency.csv', index=False)
        for family, rows in frame.groupby('family'):
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
            for ax, (key, label) in zip(
                axes.flat,
                [
                    ('environment_steps', 'LL decisions'),
                    ('hl_decisions', 'HL decisions'),
                    ('optimizer_steps', 'Optimizer steps'),
                    ('wall_seconds', 'Training wall time (s)'),
                ],
            ):
                if key not in rows or not rows[key].max():
                    ax.set_visible(False)
                    continue
                for name, run in rows.groupby('id'):
                    ax.plot(run[key], run.clean_completion_rate, label=name)
                ax.set(xlabel=label, ylabel='Validation clean completion', ylim=(-0.02, 1.02))
            axes[0, 0].legend(fontsize=7, ncol=3, frameon=False)
            save(fig, output, 'convergence_' + family)
        heat(
            output,
            'learning_efficiency',
            efficiency,
            'id',
            'family',
            dict(
                completion_auc='Clean completion AUC',
                progress_auc='Earned progress AUC',
                trainable='Trainable parameters',
                selected_bytes='Selected policy bytes',
            ),
        )
        evaluation = (
            frame.groupby(['id', 'family'])[['evaluation_steps_per_second', 'evaluation_lag_steps']]
            .mean()
            .reset_index()
        )
        heat(
            output,
            'evaluation_efficiency',
            evaluation,
            'id',
            'family',
            dict(
                evaluation_steps_per_second='Evaluation decisions per second',
                evaluation_lag_steps='Evaluation lag (LL decisions)',
            ),
        )
    costs(state, output)
    return dict(output=str(output), files={p.name: sha(p) for p in output.iterdir() if p.is_file()})
