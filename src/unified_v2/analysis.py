"""Descriptive single-training-seed reports with map-level uncertainty for racing comparisons."""

import json
from pathlib import Path

import pandas as pd

from hierarchical.analysis import analyze
from marl_race.analysis.tables import export
from marl_race.experiments.p1_sweep_analysis import FIELDS, POOL_FIELDS, score
from unified_v2.controller import verify
from unified_v2.state import read, sha


def records(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def learning(job, curves, scores):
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
    for row in snapshots:
        curves.append(dict(id=job['id'], family=job['family'], **timing.get(row['policy_version'], {}),
                           **{k: row.get(k) for k in (*FIELDS, *POOL_FIELDS)}))
    scores.append(dict(id=job['id'], family=job['family'], **score(snapshots, result['completed_steps']),
        trainable=result['parameters']['learner_trainable'], selected_bytes=(out / result['checkpoint']).stat().st_size,
        checkpoint_bytes=sum(p.stat().st_size for p in out.glob('*.pt')), steps=result['completed_steps'],
        target=job['budget'], overshoot=result['overshoot']))


def costs(state, frames):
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
            fields = ('rate', 'hl_rate', 'collector_rate', 'peak_mb', 'gpu_percent', 'cpu_percent',
                      'learner_s', 'evaluation_s', 'blocked_s')
            attempts.append(dict(id=j['id'], family=j['family'], kind=j['kind'], attempt=a['name'],
                partition=profile['partition'], profile=profile['name'], hardware=profile['hardware'],
                queue_s=queue, wall_s=elapsed, cpus=profile['cpus'], gpus=profile['gpus'],
                cpu_hours=elapsed * profile['cpus'] / 3600 if elapsed is not None else None,
                gpu_hours=elapsed * profile['gpus'] / 3600 if elapsed is not None else None,
                ll_per_cpu_second=rate / profile['cpus'] if rate else None, failed=a.get('failure'),
                **{k: stats.get(k) for k in fields}))
    if not attempts:
        return
    df = pd.DataFrame(attempts)
    frames['attempts'] = df
    training = df[df.kind == 'train']
    totals = []
    for name, frame in [
        ('all recorded jobs', df),
        ('training', training),
        ('backbone and LoRA pretraining', training[training.family.isin(['backbone', 'lora'])]),
        ('hierarchical training', training[training.family.isin(['fixed', 'adaptive', 'expanded'])]),
    ]:
        total = frame[['wall_s', 'cpu_hours', 'gpu_hours', 'queue_s']].sum(min_count=1)
        totals.append(dict(scope=name, attempts=len(frame), unknown_wall_times=frame.wall_s.isna().sum(), **total))
    frames['costs'] = pd.DataFrame(totals)
    if not training.empty:
        groups = training.groupby(['id', 'profile'])
        usage = groups[['cpu_hours', 'gpu_hours', 'queue_s']].sum(min_count=1)
        frames['efficiency'] = groups[['rate', 'll_per_cpu_second']].mean().join(usage).reset_index()


def temporal(frames):
    if 'switching' in frames and not frames['switching'].empty:
        switches = frames['switching']
        totals = switches.groupby(['policy', 'mode'])[['decisions', 'forward_m']].sum().reset_index()
        totals['decisions_per_km'] = 1000 * totals.decisions / totals.forward_m.where(totals.forward_m > 0)
        frames['decision_rates'] = totals
    if 'macro_context' not in frames or frames['macro_context'].empty:
        return
    df = frames['macro_context'].copy()
    for label, width in [('speed_m_s', 1), ('segment_rms_curvature', 0.1), ('to_next_entry_m', 2)]:
        df[label] = (df[label] // width * width).round(3)
    for mode, rows in df.groupby('mode'):
        for key in ('feature', 'speed_m_s', 'segment_rms_curvature', 'to_next_entry_m'):
            groups = rows.groupby(['policy', key])
            table = groups.agg(requested=('requested', 'mean'), executed=('executed', 'mean'),
                early=('early', 'mean'), routing=('routing_entropy', 'mean'), duration=('duration_entropy', 'mean'),
                normalized=('normalized_entropy', 'mean'), decisions=('executed', 'size')).reset_index()
            if not table.empty:
                frames[f'{mode}_duration_by_{key}'] = table
        for key in ('requested', 'executed'):
            table = rows.groupby(['policy', key]).size().rename('count').reset_index()
            table['fraction'] = table['count'] / table.groupby('policy')['count'].transform('sum')
            frames[f'{mode}_{key}_distribution'] = table


def report(state, output, *, tables=False, plots=False, latex=False):
    output.mkdir(parents=True, exist_ok=False)
    curves, scores, inputs = [], [], []
    frames, summary = {}, []
    for job in state['jobs'].values():
        if job['state'] not in ('completed', 'validation_failed'):
            continue
        result = job['result']
        if job['kind'] in ('train', 'selector', 'evaluate'):
            verify(result)
            if job['kind'] == 'train':
                learning(job, curves, scores)
            else:
                inputs.extend(Path(result['output']) / file for file in result['files'])
        if job['family'] == 'strict' and job['state'] == 'completed':
            data = read(Path(result['output']) / 'continual_results.json')
            for metric, stats in data['metrics'].items():
                summary.append(dict(id=job['id'], metric=metric, stop_reason=data['stop_reason'],
                    mastered=data['mastered_count'], budget_used=data['global_steps'],
                    unfinished=data['unfinished_task'], **stats['history'][-1]))
    if summary:
        frames['continual_baselines'] = pd.DataFrame(summary)
    if not curves and not inputs and not summary:
        raise ValueError('No verified results yet')
    if inputs:
        frames.update(analyze(inputs, output, plots=plots, geometry=tables, traces=tables))
        if tables or plots:
            temporal(frames)
    if curves:
        frames['learning'] = frame = pd.DataFrame(curves)
        frames['learning_efficiency'] = efficiency = pd.DataFrame(scores)
    costs(state, frames)
    export(frames, output, tables=tables, latex=latex)
    if plots and curves:
        from hierarchical.figures import heat, plt, save

        for family, rows in frame.groupby('family'):
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
            axes_labels = [('environment_steps', 'LL decisions'), ('hl_decisions', 'HL decisions'),
                           ('optimizer_steps', 'Optimizer steps'), ('wall_seconds', 'Training wall time (s)')]
            for ax, (key, label) in zip(axes.flat, axes_labels):
                if key not in rows or not rows[key].max():
                    ax.set_visible(False)
                    continue
                for name, run in rows.groupby('id'):
                    ax.plot(run[key], run.clean_completion_rate, label=name)
                ax.set(xlabel=label, ylabel='Validation clean completion', ylim=(-0.02, 1.02))
            axes[0, 0].legend(fontsize=7, ncol=3, frameon=False)
            save(fig, output, 'convergence_' + family)
        heat(output, 'learning_efficiency', efficiency, 'id', 'family',
             dict(completion_auc='Clean completion AUC', progress_auc='Earned progress AUC',
                  trainable='Trainable parameters', selected_bytes='Selected policy bytes'))
        labels = dict(evaluation_steps_per_second='Evaluation decisions per second',
                      evaluation_lag_steps='Evaluation lag (LL decisions)')
        evaluation = frame.groupby(['id', 'family'])[list(labels)].mean().reset_index()
        heat(output, 'evaluation_efficiency', evaluation, 'id', 'family', labels)
    return dict(output=str(output), files={p.name: sha(p) for p in output.iterdir() if p.is_file()})
