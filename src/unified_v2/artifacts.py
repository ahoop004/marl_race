"""Check completed training, then publish content-addressed inputs by directory rename."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from agents.common.checkpoints import read_checkpoint
from application.phase2 import validate_p0
from core.map_selection import SPECIALISTS
from unified_v2.plan import scenario
from unified_v2.state import read, sha, write


def checked(path, expected):
    if path.is_symlink() or sha(path) != expected:
        raise ValueError(f'Changed artifact {path}')
    return path


def inspect_run(out, config):
    from launch_experiment import completed

    # The native completion check also verifies asynchronous selection and pending snapshots.
    if not config['experiment']['async_evaluation'] or not completed(out, config):
        raise ValueError('Incomplete run')
    name = config['pipeline']['checkpoint'] + '.pt'
    budget = config['experiment']['total_steps']
    history = [json.loads(line) for line in (out / 'evaluation_history.jsonl').read_text().splitlines()]
    summary = read(out / 'run_summary.json')
    actual = summary['environment_steps']
    stop = None
    if config.get('continual'):
        from unified_v2.baselines import outcome

        stop = outcome(config['continual'], read(out / 'continual_results.json'), actual, budget)
    h = config.get('hierarchical', {})
    bound = config['pipeline']['slots'] * max(h.get('duration_choices', [h.get('interval', 1)]))
    if (
        (stop != 'all_mastered' and not budget <= actual < budget + (bound if h else 1))
        or history[0]['environment_steps'] != 0
        or history[-1]['environment_steps'] != actual
        or not all(a['environment_steps'] < b['environment_steps'] for a, b in zip(history, history[1:]))
    ):
        raise ValueError('Invalid evaluation boundaries or budget')
    from training.hooks import EvaluationCheckpointHook

    winner = None
    best = None
    v = config['evaluation']
    for event in history:
        score = EvaluationCheckpointHook.selection_score(event, v['selection_strategy'])
        improved = best is None or score > best
        if (
            event['is_best'] != improved
            or event['run_id'] != config['_launch']['run_id']
            or event['evaluation_protocol']['seeds'] != list(range(v['seed'], v['seed'] + v['episodes']))
            or set(event['per_map']) != set(config['maps']['selection'])
            or any(
                row['episodes'] * len(event['per_map']) != v['episodes'] for row in event['per_map'].values()
            )
        ):
            raise ValueError('Invalid selection history or map coverage')
        if improved:
            winner, best = event, score
    required = [
        'scenario.json',
        'initial.pt',
        'latest.pt',
        'best.pt',
        'final.pt',
        'evaluation_history.jsonl',
        'run_summary.json',
    ]
    if stop:
        required.append('continual_results.json')
    required.extend(f'step_{n}.pt' for n in config['checkpoint']['milestones'] if n <= actual)
    hashes = {f: sha(out / f) for f in required}
    for f in {'best.pt', 'final.pt'}:
        ckpt = read_checkpoint(out / f)
        m = ckpt['metadata']
        provenance, stored = m['provenance'], m['configuration']
        selection = m['selection']
        if (
            stored['_launch'] != config['_launch']
            or stored['pipeline'] != config['pipeline']
            or any(
                stored.get(k) != config.get(k)
                for k in (
                    'network',
                    'algorithm',
                    'observation',
                    'training_defaults',
                    'evaluation',
                    'adaptation',
                    'reward',
                    'environment',
                    'phase2',
                    'maps',
                    'agents',
                    'hierarchical',
                    'continual',
                )
            )
            or provenance['seed'] != config['experiment']['seed']
            or provenance['map_split']
            != dict(train=config['maps']['train'], eval=config['maps']['selection'])
            or m['progress']['environment_steps'] != selection['environment_steps']
            or selection != (history[-1] if f == 'final.pt' else winner)
            or set(selection['per_map']) != set(config['maps']['selection'])
            or selection['episodes'] != config['evaluation']['episodes']
            or any(not torch.isfinite(t).all() for role in ckpt['models'].values() for t in role.values())
        ):
            raise ValueError(f'Invalid scientific identity, parameters or validation for {f}')
        if phase := config.get('phase2'):
            a = m['adaptation']
            if (
                a['source_checkpoint']['sha256'] != phase['source_sha256']
                or a['method'] != config['adaptation']['mode']
            ):
                raise ValueError('Wrong P0 or adaptation')
            if a['lora'] and any(
                a['lora'][k] != config['adaptation']['lora'][k]
                for k in ('rank', 'alpha', 'mode', 'train_log_std')
            ):
                raise ValueError('LoRA contract changed')
        if f == name:
            diagnostics = {
                k: selection.get(k)
                for k in (
                    'clean_completion_rate',
                    'earned_normalized_progress',
                    'successful_lap_time_s',
                    'collision_rate',
                    'timeout_rate',
                    'per_map',
                    'environment_steps',
                )
            }
            from collections import Counter

            diagnostics['terminal_reasons'] = dict(
                Counter(
                    str(a.get('terminal_reason'))
                    for row in selection['episode_results']
                    for a in row['agents'].values()
                )
            )
            parameters = provenance['parameter_counts']
    return dict(
        output=str(out),
        completed_steps=actual,
        target=budget,
        overshoot=max(0, actual - budget),
        stop_reason=stop,
        checkpoint=name,
        sha256=hashes[name],
        files=hashes,
        validation=diagnostics,
        parameters=parameters,
    )


def publish(plan, jobs, bank):
    from phase2 import parity

    root = Path(plan['root'])
    target = root / ('bank' if bank else 'pin')
    skills = []
    for i, family in enumerate(['base', *SPECIALISTS] if bank else ['base']):
        code = f'L{i}' if i else 'P0'
        job = jobs[code]
        result = job['result']
        gate = job.get('gate', {})
        if job['state'] != 'completed' or not (gate.get('passed') or gate.get('override')):
            raise ValueError(f'{code} has no readiness authorization')
        out = Path(result['output'])
        config = read(out / 'scenario.json')
        expected = scenario(plan, plan['jobs'][code])
        if (
            config['_launch'] != expected['_launch']
            or config['pipeline'] != expected['pipeline']
            or inspect_run(out, config) != result
        ):
            raise ValueError(f'{code} result changed')
        path = checked(out / result['checkpoint'], result['sha256'])
        if not i:
            validate_p0(read_checkpoint(path), expected=expected)
            if bank:
                path = checked(root / 'pin/p0.pt', result['sha256'])
        elif (
            config['phase2'] != dict(id=code, family=family, source_sha256=skills[0]['sha256'])
            or config['adaptation']['lora'] != plan['lora']
            or config['maps'] != expected['maps']
        ):
            raise ValueError(f'{code} is not the expected specialist')
        skills.append(
            dict(
                id=i,
                name=family,
                checkpoint=str(path),
                sha256=result['sha256'],
                gate=gate,
                configuration_hash=job['configuration_hash'],
            )
        )
    if bank:
        parity(dict(skills=skills))
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        for entry in skills:
            name = 'p0.pt' if entry['id'] == 0 else f'L{entry["id"]}.pt'
            shutil.copyfile(entry['checkpoint'], folder / name)
            checked(folder / name, entry['sha256']).chmod(0o444)
            entry['checkpoint'] = str(target / name)
        manifest = dict(skills=skills, preset_sha256=plan['preset_sha256'])
        if target.exists():  # Recover a crash between atomic publication and receipt.
            if manifest != read(target / 'manifest.json'):
                raise ValueError('Conflicting immutable publication')
            for entry in skills:
                checked(Path(entry['checkpoint']), entry['sha256'])
        else:
            write(folder / 'manifest.json', manifest, freeze=True)
            folder.rename(target)
    return dict(
        output=str(target),
        files={
            'manifest.json': sha(target / 'manifest.json'),
            **{Path(s['checkpoint']).name: s['sha256'] for s in skills},
        },
    )
