"""Headless offline analysis of evaluation directories and individual trace artifacts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from marl_race.analysis.comparisons import options, paired
from marl_race.analysis.tables import export
from hierarchical.benchmark import digest, inventory
from hierarchical.trace_analysis import reduce_trace, ratio
from training.routing_export import read_summary, read_traces
from utils.artifacts import evaluation_rows
from utils.characteristics import load_characteristics


def episodes(inputs, traces):
    reports, summaries, seen = set(), set(), set()
    for path in inputs:
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir():
            reports.update(path.rglob('evaluation_report.json'))
            summaries.update(path.rglob('routing_summary.json'))
        elif path.name == 'evaluation_report.json':
            reports.add(path)
        else:
            summaries.add(path.with_name('routing_summary.json'))
    for path in sorted(reports):
        report = json.loads(path.read_text())
        if report.get('benchmark', {}).get('skipped'):
            yield report, {}, {}, {}, path
        for entry in evaluation_rows(report):
            race = entry.get('race_record', entry)
            ref = race.get('routing_summary')
            if ref:
                local = path.parent/'routing'/Path(ref).parent.name/'routing_summary.json'
                source = local if local.exists() else Path(ref)
                summary = read_summary(source)
                if summary['episode_id'] in seen:
                    continue
                seen.add(summary['episode_id'])
                yield report, race, summary, dict(read_traces(source)) if traces else {}, path
            else:
                h = race.get('hierarchical', {}) if traces else {}
                yield report, race, {}, dict(execution_steps=h.get('trajectory', []),
                    routing_decisions=h.get('composition_trajectory', h.get('skill_trajectory', []))), path
    for path in sorted(summaries):
        summary = read_summary(path)
        if summary['episode_id'] not in seen:
            seen.add(summary['episode_id'])
            yield {}, summary.get('outcome', {}), summary, dict(read_traces(path)) if traces else {}, path


def characterize(tables, meta, track):
    stats = track.provenance['global_metrics'] if track else {}
    width = stats.get('width_m', {})
    row = dict(meta, **{k:v for k,v in stats.items() if k != 'width_m'},
               **{'width_'+k+'_m': v for k,v in width.items()})
    for feature in track.entries if track else ("unknown",):
        row[feature] = (100*sum(s['length_m'] for s in track.segments if s['type']==feature)/track.length
                        if track else 100.*(feature=='unknown'))
    tables['maps'].append(row)
    if track:
        for seg in track.segments:
            tables['segments'].append(dict(meta, **seg))


def describe(frame, keys, metrics, confidence):
    """One independent unit per map for cross-map inference, within training seed."""
    rows = []
    for group, sub in frame.groupby(keys, dropna=False, sort=True):
        for metric in metrics:
            sample = sub.dropna(subset=[metric])
            values = sample.groupby('map')[metric].mean().to_numpy(float)
            n = len(values)
            mean = values.mean() if n else None
            sd = values.std(ddof=1) if n > 1 else None
            error = t.ppf((1+confidence)/2, n-1)*sd/np.sqrt(n) if n > 1 else None
            rows.append(dict(zip(keys, group), metric=metric, trials=len(sub), samples=len(sample),
                maps=n, training_seeds=sample.training_seed.nunique(), evaluation_seeds=sample.seed.nunique(),
                evaluation_seed_std=sample.groupby('seed')[metric].mean().std() if sample.seed.nunique()>1 else None,
                mean=mean, median=np.median(values) if n else None, std=sd,
                ci_low=mean-error if error is not None else None, ci_high=mean+error if error is not None else None))
    return pd.DataFrame(rows)


def performance(tables, *, confidence=.95, **comparison):
    episodes = tables['episodes']
    if episodes.empty:
        return
    summaries, seed_stats, by_mode = [], [], {}
    for mode, frame in episodes.groupby('mode'):
        lap = mode == 'lap'
        metrics = ['completion', 'lap_time_s'] if lap else ['approach_success', 'traversal_success',
            'conditional_success', 'post_exit_success', 'entry_speed_m_s', 'exit_speed_m_s', 'traversal_time_s']
        metrics += ['progress', 'collision', 'mean_speed_m_s']
        metrics += [k for k in ('timeout','no_progress') if k in frame]
        by_mode[mode] = metrics
        groups = ['scenario','mode','domain','split','policy','training_seed']
        by = 'map' if lap else 'feature'
        summaries.append(describe(frame, groups+[by], metrics, confidence))
        summaries.append(describe(frame, groups, metrics, confidence).assign(**{by: 'all'}))
        # Collapse evaluation replications within each training seed on the same map.
        seed_groups = ['scenario','mode','domain','split','family','map'] + ([] if lap else ['feature'])
        for metric in metrics:
            by_seed = frame.dropna(subset=[metric,'training_seed']).groupby(seed_groups+['training_seed'])[metric].mean()
            if not by_seed.empty:
                stats = by_seed.groupby(level=seed_groups).agg(['count','mean','std']).reset_index()
                seed_stats.append(stats.assign(metric=metric))
    tables['performance'] = pd.concat(summaries, ignore_index=True)
    if seed_stats:
        tables['training_seed_variation'] = pd.concat(seed_stats, ignore_index=True)
    strata = ['scenario', 'domain', 'split', 'mode']
    comparisons = [paired(episodes, by_mode, strata=strata, confidence=confidence, **comparison).assign(scope='race')]
    cars = tables['agents']
    if not cars.empty:
        metrics = ['completion', 'progress', 'collision', 'lap_time_s']
        for key in ('team', 'agent'):
            # Average team members inside a race before estimating uncertainty.
            races = cars.groupby([*strata, key, 'map', 'training_seed', 'policy', 'seed', 'match', 'episode'],
                                 dropna=False, as_index=False)[metrics].mean()
            tables[key+'_performance'] = describe(races, [*strata, key, 'policy', 'training_seed', 'map'],
                                                   metrics, confidence)
            comparisons.append(paired(races, dict.fromkeys(by_mode, metrics), strata=[*strata, key],
                                      confidence=confidence, **comparison).assign(scope=key))
    tables['paired'] = pd.concat(comparisons, ignore_index=True)
    exposure = episodes.groupby(['mode','policy','map'], dropna=False)
    rows = []
    for (mode, policy, name), sub in exposure:
        valid = sub.dropna(subset=['distance_m','collision_count'])
        meters = valid.distance_m.sum()
        rows.append(dict(mode=mode, policy=policy, map=name, episodes=len(valid), distance_m=meters,
            collisions=valid.collision_count.sum(), collisions_per_km=ratio(1000*valid.collision_count.sum(), meters)))
    tables['collision_rates'] = pd.DataFrame(rows)


def analyze(inputs, output, examples=2, *, plots=False, geometry=False, traces=True, **comparison):
    if plots:
        from hierarchical.figures import figures, spatial
        output.mkdir(parents=True, exist_ok=True)
    catalog = {p.stem:(name,domain,split,p) for name,domain,split,p in inventory()} if geometry or plots else {}
    tables = defaultdict(list)
    seen, drawn, tracks, spatial_tables = set(), set(), {}, {}
    for report, race, summary, traces, path in episodes(inputs, traces or plots or geometry):
        b = report.get('benchmark') or summary.get('benchmark', {})
        if b.get('skipped'):
            tables['skips'].append(b)
            continue
        stem = Path(b.get('path') or summary.get('map_yaml') or race.get('map_id') or 'unknown').stem
        name, domain, split, yaml_path = catalog.get(stem, (stem,'unknown','unknown',None))
        meta = dict(map=b.get('map', name), domain=b.get('domain', domain), split=b.get('split', split))
        if (geometry or plots) and name not in tracks:
            tracks[name] = load_characteristics(yaml_path) if yaml_path else None
            characterize(tables, meta, tracks[name])
        track = tracks.get(name)
        provenance = summary.get('characteristics') or race.get('characteristics') or {}
        if track and provenance.get('result_sha256', track.provenance['result_sha256']) != track.provenance['result_sha256']:
            raise ValueError(f'Changed characteristics: {name}')
        steps = traces.get('execution_steps', [])
        for kind in ('samples', 'events', 'physics'):
            if kind in traces:
                tables[kind].extend(traces[kind])
        decisions = traces.get('routing_decisions', [])
        h = race.get('hierarchical', {})
        actor = summary.get('actor') or report.get('actor_identity') or {}
        cfg = summary.get('routing_config') or {}
        comp = cfg.get('composition', {})
        names = [r['name'] for r in summary.get('skills', h.get('skills', []))]
        layers = summary.get('layers') or h.get('composition_layout', {}).get('adapted_layers', [])
        method = summary.get('routing_method') or actor.get('method') or ('learned' if h else 'ppo')
        distribution = comp.get('distribution', h.get('distribution', 'categorical' if names else ''))
        backend = comp.get('backend') or h.get('backend') or actor.get('backend') or (decisions[0].get('backend') if decisions else None)
        selector = cfg.get('selector') or actor.get('selector') or {}
        fixed = selector.get('type') == 'fixed' or method=='fixed'
        training = b.get('training_seed', summary.get('training_seed', report.get('training_seed')))
        checkpoint = summary.get('checkpoint') or report.get('checkpoint_sha256')
        interval = cfg.get('interval', h.get('interval'))
        if fixed and names:
            family = policy = names[selector.get('skill', 0)]
        else:
            policy = report.get('method') or method
            if names:
                policy += f" {distribution} {backend or ''}" + (' layers' if layers else '')
                policy += ' adaptive' if h.get('duration') or summary.get('duration_layout') else f' K{interval}'
            family = policy
            if method == 'ppo' or 'learned' in method:
                policy += ' '+str(checkpoint or summary.get('run_id') or path.parent.name)[:10]
            if training is not None:
                policy += f' s{training}'
        if label := b.get('experiment') or report.get('method'):
            family = policy = label
        target = b.get('target') or {}
        seed = summary.get('evaluation_seed', race.get('seed'))
        mode = b.get('mode','lap')
        scenario = report.get('scenario') or report.get('experiment') or report.get('protocol') or 'unknown'
        identity = dict(meta, scenario=scenario, policy=policy, family=family, mode=mode, training_seed=training, seed=seed,
            episode=b.get('trial_id') or summary.get('episode_id') or race.get('episode_id') or digest([str(path),seed,name]),
            distribution=distribution, backend=backend, interval=interval)
        agents = race.get('agents', {})
        controlled = [a for a in agents.values() if a.get('team') == 'trainable']
        agent = controlled[0] if len(controlled) == 1 else {}
        completion = agent.get('finished', race.get('at_least_one_finished'))
        if b.get('experiment'):
            completion = race.get('strict_clean_finish', completion)
        progress = race.get('mean_net_progress_laps')
        physical = b.get('distance_m', h.get('metrics',{}).get('hierarchical/physical_distance_m'))
        if physical is None and steps and 'end_x_m' in steps[0]:
            physical = sum(np.hypot(r['end_x_m']-r['pre_action']['x_m'], r['end_y_m']-r['pre_action']['y_m']) for r in steps)
        if physical is None and steps and all('x' in r and 'pre_action' in r for r in steps):
            physical = sum(np.hypot(r['x']-r['pre_action']['x_m'], r['y']-r['pre_action']['y_m']) for r in steps)
        collision = race.get('collision_observed')
        contacts = None
        if steps:
            flags = np.array([r.get('collision', False) for r in steps], bool)
            contacts = int(np.sum(flags & ~np.r_[False, flags[:-1]]))
            collision = bool(flags.any())
        # Only verified equivalent starts may be paired. Suppress deterministic reruns.
        initial = b.get('initial') or (steps[0].get('pre_action') if steps else None)
        if initial is None and agents and all(a.get('start_pose') is not None for a in agents.values()):
            initial = {aid: a['start_pose'] for aid, a in agents.items()}
        protocol = [name, scenario, report.get('protocol'), report.get('target_laps'), mode, target.get('id'), initial, b.get('seconds', report.get('max_steps')),
                    b.get('approach_m'), b.get('beyond_m'), b.get('geometry'), b.get('physics',{}).get('mu') if b.get('physics') else None]
        match = digest([protocol,seed]) if initial and seed is not None else None
        repeat = digest([protocol,policy,b['trajectory_hash']]) if b.get('trajectory_hash') else identity['episode']
        repeat = scenario, policy, training, repeat
        if repeat in seen:
            tables['duplicates'].append(identity)
            continue
        seen.add(repeat)
        if len(agents) > 1:
            for aid, car in agents.items():
                tables['agents'].append(dict(identity, match=match, agent=aid, team=car['team'],
                    completion=car['finished'], progress=car.get('normalized_progress', car.get('net_progress_laps')),
                    collision=car.get('collision'), lap_time_s=car.get('mean_valid_lap_time_s') if car['finished'] else None))
        row = dict(identity, match=match, checkpoint=checkpoint,
            start_m=b.get('start_m'), initial_speed_m_s=b.get('speed'), lateral_m=b.get('lateral'),
            heading_rad=b.get('heading'), limit_s=b.get('seconds'),
            feature=target.get('type'), target=target.get('id'), severity=target.get('severity'),
            alignment=('backbone' if policy in ('base','P0') else 'diagonal'
                       if (b.get('family') or policy)==target.get('type') else 'off_diagonal'),
            no_progress=agent.get('terminal_reason')=='no_progress', inference_seconds=b.get('inference_seconds'),
            low_level_inference_s=h.get('metrics',{}).get('hierarchical/ll_inference_seconds_episode'),
            collision=collision, collision_count=contacts, distance_m=physical, timeout=agent.get('timeout'),
            mean_speed_m_s=agent.get('mean_speed_m_s'), source=str(path))
        if mode=='segment':
            row.update({key:b[key] for key in ('approach_success','entry_reached','traversal_success',
                'post_exit_success','conditional_success','entry_speed_m_s','exit_speed_m_s','minimum_speed_m_s',
                'traversal_time_s','mean_abs_lateral_m','mean_abs_steering_rad','failure_phase','failure_reason','failure_s_m')})
            row.update(progress=b['target_progress'],timeout=b['failure_reason']=='timeout')
        else:
            row.update(completion=completion, lap_time_s=agent.get('mean_valid_lap_time_s', race.get('mean_valid_lap_time_s')) if completion else None,
                       progress=np.clip(progress/(report.get('target_laps') or (summary.get('evaluation') or {}).get('target_laps') or 1),0,1)
                       if progress is not None else None)
        tables['episodes'].append(row)
        data = reduce_trace(tables,identity,steps,decisions,names,layers,track) if steps else None
        key = mode,policy
        if plots and data and track and key not in drawn and len(drawn)<examples:
            stem, table = spatial(output,identity,data,track,names,layers)
            spatial_tables[stem] = table
            drawn.add(key)
    if not tables:
        raise ValueError('No evaluation reports or routing summaries found')
    frames = defaultdict(pd.DataFrame, {k:pd.DataFrame(v) for k,v in tables.items()})
    performance(frames, **comparison)
    if plots:
        figures(output, frames)
        frames.update(spatial_tables)
    return frames


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--examples', default=2, type=int)
    parser.add_argument('--figures', dest='plots', action='store_true')
    parser.add_argument('--geometry', action='store_true')
    options(parser)
    args = vars(parser.parse_args())
    output = args.pop('output')
    tables, latex = args.pop('tables'), args.pop('latex')
    export(analyze(args.pop('paths'), output, traces=tables, **args), output, tables=tables, latex=latex)
