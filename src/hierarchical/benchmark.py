"""Matched frozen policy evaluations. Run with python -m hierarchical.benchmark."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml

from hierarchical.reporting import F110_MAPS
from hierarchical.traversal import InvalidStart, Traversal, initial_state, spawn
from utils.characteristics import load_characteristics

ROOT = Path(__file__).resolve().parents[2]


def _json(value, **options):
    # Episode metadata can contain NumPy scalars from poses and traversal metrics.
    from training.routing_export import _default
    return json.dumps(value, allow_nan=False, default=_default, **options)


def digest(value):
    return sha256(_json(value, sort_keys=True).encode()).hexdigest()[:20]


def inventory():
    for r in json.loads((ROOT/'maps_generated/manifest.json').read_text())['accepted']:
        yield r['slot_id'], r['generation_mode'], r['split'], ROOT/'maps_generated'/r['map']
    for name in sorted(F110_MAPS):
        yield name, 'f110', 'original', ROOT/'maps'/name/(name+'.yaml')


def enumerate_trials(cfg):
    explicit = set(cfg.get('maps', []))
    found = set()
    for name, domain, split, path in inventory():
        matches = explicit.intersection((name, path.stem, str(path.relative_to(ROOT)), str(path)))
        if explicit and not matches:
            continue
        if domain not in cfg.get('domains', [domain]) or split not in cfg.get('splits', [split]):
            continue
        found.update(matches)
        track = load_characteristics(path)
        if not track or not track.closed:
            raise ValueError(f'Expected a characterized circuit: {path}')
        for mode in cfg['modes']:
            if mode == 'lap':
                targets = [(None, s % track.length) for s in cfg['lap_start_m']]
            elif mode == 'segment':
                rows = [r for r in track.segments if r['length_m'] >= cfg['min_length_m']
                        and r['type'] in cfg.get('features', [r['type']])
                        and r['id'] in cfg.get('segment_ids', [r['id']])]
                rows.sort(key=lambda r: digest([cfg['sampling_seed'], name, r['id']]))
                targets = [(r, (r['start_m']-cfg['approach_m']) % track.length)
                           for r in rows[:cfg.get('max_segments_per_map')]]
            else:
                raise ValueError(mode)
            for (target, s), speed, lateral, yaw, seed in product(targets, cfg['speeds_m_s'],
                    cfg['lateral_m'], cfg['heading_rad'], cfg['seeds']):
                yield dict(mode=mode, map=name, domain=domain, split=split, path=str(path.relative_to(ROOT)),
                           geometry=track.provenance['result_sha256'], target=target, seed=seed,
                           start_m=s, speed=speed, lateral=lateral, heading=yaw,
                           approach_m=cfg['approach_m'], beyond_m=cfg['beyond_m'],
                           seconds=cfg[mode+'_seconds'])
    if explicit-found:
        raise ValueError(f'Unknown or filtered maps: {explicit-found}')


def initialize():
    import torch
    torch.set_num_threads(1)


def run_group(job):
    from core.task_builder import create_race_task
    from training.evaluation import run_evaluation_episode
    from training.runtime import preserve_random_state, seed_process

    root, scenario, trials, policies, resume = job
    scenario = deepcopy(scenario)
    trial = trials[0]
    path = ROOT/trial['path']
    env = scenario['environment']
    env.update(map_dir=str(path.parent), map_bundles=[path.name], map_bundles_train=[path.name],
               map_bundles_eval=[path.name], map_cycle='per_episode', map_pick='round_robin')
    controlled = trial['mode'] == 'segment'
    horizon = int(trial['seconds']/env['timestep'] + 1e-8)
    if horizon < 1 or env.get('action_repeat', 1) != 1:
        raise ValueError('Require a positive horizon and single-step action repeat')
    env['max_steps'] = horizon
    scenario['evaluation'].update(max_steps=horizon, lap_completion=not controlled)
    if controlled:
        scenario['evaluation']['terminate_on_collision'] = True
    track = load_characteristics(path)
    task = create_race_task(scenario, mode='eval')
    counts = Counter()
    aid = task.possible_agents[0]
    try:
        learner = None
        descriptor = scenario.get('_benchmark_policy')
        if descriptor and descriptor.get('checkpoint'):
            from agents.common.checkpoints import read_checkpoint
            from training.algorithms import create_learner, learner_params
            params = learner_params(scenario, task.spec, 'ppo')
            learner = create_learner('ppo', task.spec, dict(params, device='cpu'), training=False)
            checkpoint = read_checkpoint(descriptor['checkpoint'])
            if checkpoint['_identity']['sha256'] != descriptor['sha256']:
                raise ValueError('Changed benchmark checkpoint')
            learner.load_for_evaluation(checkpoint)
            learner.actor.eval()
        for trial in trials:
            expected = None
            for policy in policies:
                skill = descriptor or task.bank.manifest[policy]
                key = digest([trial, skill['sha256']])
                dest = root/key
                report = dest/'evaluation_report.json'
                if report.exists():
                    if not resume:
                        raise FileExistsError(f'{report} exists. Use --resume or change --output')
                    prior = json.loads(report.read_text())
                    if prior['benchmark']['trial_id'] != key or prior['benchmark']['checkpoint'] != skill['sha256']:
                        raise ValueError(f'Wrong benchmark shard {dest}')
                    if prior.get('episode_results'):
                        summary = dest/'routing'/prior['episode_results'][0]['race_record']['routing_episode_id']/'routing_summary.json'
                        if not all((summary.parent/f).exists() for f in json.loads(summary.read_text())['artifacts'].values()):
                            raise ValueError(f'Incomplete artifacts in {dest}')
                    counts['resumed'] += 1
                    continue
                if not descriptor:
                    task.config['selector'].update(type='fixed', skill=policy)
                    scenario['hierarchical']['selector'].update(type='fixed', skill=policy)
                options = spawn(track, trial['start_m'], trial['lateral'], trial['heading'], trial['speed'])
                info = dict(**trial, policy=skill['name'], skill_id=policy, checkpoint=skill['sha256'],
                            trial_id=key, spawn=options, training_seed=(scenario['experiment']['seed']
                                if descriptor else task.bank.training_seeds[policy]))
                if descriptor:
                    info.update(experiment=descriptor['name'], family=descriptor.get('family'),condition=digest(trial))
                monitor = None

                def start(snapshot):
                    nonlocal monitor, expected
                    if abs(trial['speed']) > env['max_speed']:
                        raise InvalidStart('speed_out_of_range')
                    state = initial_state(task, snapshot, trial['speed'])
                    if expected is not None and state != expected:
                        raise RuntimeError('Policy starts differ')
                    info['initial'] = expected = state
                    if controlled:
                        monitor = Traversal(trial['target'], track.length, trial['approach_m'],
                                            trial['beyond_m'], state)

                def boundary(step):
                    d = step.decisions[aid]
                    state = step.substeps[-1].facts.agent_states[aid]
                    center = d.info['centerline']
                    return monitor.advance(dict(x=state.pose[0], y=state.pose[1], s=center['s'],
                        decision_dt=step.elapsed_seconds, speed=float(np.linalg.norm(state.velocity)),
                        lateral_error=center.get('d',0.), steering=d.action_physical[0],
                        terminated=d.terminated, truncated=d.truncated, collision=bool(d.info.get('collision'))))

                def actions(ids, obs):
                    before = time.perf_counter()
                    action = learner.evaluation_actions(ids, obs) if learner else {aid: np.array([policy or 0])}
                    info['inference_seconds'] += time.perf_counter() - before
                    return action

                with tempfile.TemporaryDirectory(dir=root, prefix='.pending-') as tmp:
                    folder = Path(tmp)
                    payload = dict(benchmark=info, episode_results=[], configuration=scenario)
                    try:
                        seed_process(trial['seed'])
                        with preserve_random_state():
                            info['inference_seconds'] = 0.
                            result = run_evaluation_episode(task, actions, inference_policy=learner,
                                episode=0, seed=trial['seed'], reset_options=options, on_reset=start,
                                stop_after_ll=boundary if controlled else None,
                                trace_context=dict(output=folder, run_id=key, checkpoint=skill['sha256'],
                                                   training_seed=info['training_seed'],
                                                   evaluation=scenario['evaluation']))
                        record = result.record
                        record['routing_summary'] = str(dest/Path(record['routing_summary']).relative_to(folder))
                        info.update(physics=result.physics)
                        if getattr(task, 'hierarchical', False):
                            info.update(distance_m=task.physical_distance_m,
                                trajectory_hash=digest([(r['x'], r['y'], r['speed'], r['collision']) for r in task.trace]))
                        if monitor:
                            info.update(monitor.result())
                        # Keep direct artifact inputs self-describing after a result tree is copied.
                        summary = folder/'routing'/record['routing_episode_id']/'routing_summary.json'
                        summary.write_text(_json(dict(json.loads(summary.read_text()), benchmark=info), indent=2))
                        payload['episode_results'].append(dict(race_record=record))
                        counts['completed'] += 1
                    except InvalidStart as error:
                        info['skipped'] = str(error)
                        counts['skipped'] += 1
                    (folder/'evaluation_report.json').write_text(_json(payload))
                    folder.rename(dest)
    finally:
        task.close()
    return counts


def run_policy(root, scenario, profile, workers):
    """Each map/mode group owns one task and policy. Completed shards survive retries."""
    root.mkdir(parents=True, exist_ok=True)
    scenario = deepcopy(scenario)
    scenario['diagnostics'].update(characteristics=True, evaluation_traces=True)
    groups = {}
    for trial in enumerate_trials(profile):
        if trial['split'] != 'validation':
            raise ValueError('V2 benchmarks only accept generated validation maps')
        groups.setdefault((trial['map'],trial['mode']), []).append(trial)
    if not groups:
        raise ValueError('No benchmark trials')
    jobs = [(root, scenario, rows, [None], True) for rows in groups.values()]
    if workers == 1:
        results = list(map(run_group, jobs))
    else:
        with ProcessPoolExecutor(min(workers,len(jobs)), mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize) as pool:
            results = list(pool.map(run_group, jobs))
    return dict(sum(results, Counter()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/hierarchical/benchmark.yaml')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=YAML')
    parser.add_argument('--mode', choices=['lap', 'segment'])
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/frozen')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    data = yaml.safe_load(args.config.read_text())
    cfg = {**data['defaults'], **data['profiles'][args.profile]}
    for option in args.set:
        key, value = option.split('=', 1)
        if key not in {*cfg, 'maps', 'splits', 'domains', 'segment_ids', 'features', 'max_segments_per_map'}:
            parser.error(f'Unknown option {key}')
        cfg[key] = yaml.safe_load(value)
    if args.mode:
        cfg['modes'] = [args.mode]
    workers = cfg['workers'] if args.workers is None else args.workers
    if not 0 <= args.shard < args.shards or workers < 1 or min(cfg['approach_m'], cfg['beyond_m']) < 0:
        parser.error('Invalid shard, worker count or interval')
    if workers > int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)):
        parser.error('Worker count exceeds CPU allocation')
    from core.scenario import load_and_expand_scenario
    scenario = load_and_expand_scenario(str(ROOT/'scenarios/ppo_hierarchical.yaml'))
    scenario['diagnostics'].update(characteristics=True, evaluation_traces=True)
    bank = scenario['hierarchical']['bank']['skills']
    names = [r['name'] for r in bank]
    choices = names if cfg['policies'] == 'all' else cfg['policies']
    policies = sorted({names.index(i) if isinstance(i, str) else i for i in choices})
    if not policies or not set(policies) <= set(range(len(names))):
        parser.error('Invalid policy subset')
    trials = {digest(t): t for t in enumerate_trials(cfg)}
    if not trials:
        parser.error('No matching trials')
    root = args.output.resolve()/(args.profile+'-'+digest([cfg, scenario, sorted(trials)]))
    groups = {}
    for i, (_, trial) in enumerate(sorted(trials.items())):
        if i % args.shards == args.shard:
            groups.setdefault((trial['map'], trial['mode']), []).append(trial)
    print(root, 'total', len(trials)*len(policies), 'shard',
          {str(k): len(v)*len(policies) for k,v in groups.items()}, flush=True)
    if args.dry_run or not groups:
        return
    root.mkdir(parents=True, exist_ok=True)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    jobs = [(root, scenario, v, policies, args.resume) for v in groups.values()]
    started = time.monotonic()
    if workers == 1:
        initialize()
        results = list(map(run_group, jobs))
    else:
        with ProcessPoolExecutor(min(workers,len(jobs)), mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize) as pool:
            results = list(pool.map(run_group, jobs))
    print(dict(sum(results, Counter())), f'{time.monotonic()-started:.2f}s')


if __name__ == '__main__':
    main()
