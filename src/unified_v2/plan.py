"""Materialize the scientific plan once. Only placement and dependency hashes are late bound."""

import time
from copy import deepcopy
from pathlib import Path

import yaml

from application.configuration import validate_experiment_scenario
from core.map_selection import manifest_rows, specialist_names, specialist_rows, split_maps
from core.provenance import source_revision
from unified_v2.state import REPO, digest, planned, read, subset, write

METHODS = [
    dict(distribution='categorical'),
    dict(distribution='dirichlet'),
    dict(distribution='dirichlet', backend='action_mixture'),
    dict(distribution='dirichlet', granularity='layerwise'),
    dict(distribution='positive_gaussian'),
    dict(distribution='signed_gaussian'),
]


def settings(path=REPO / 'configs/unified_v2.yaml'):
    return yaml.safe_load(path.read_text())


def matrix(spec):
    jobs = {}

    def add(name, kind, family, depends=(), **fields):
        if name in jobs or set(depends) - jobs.keys():
            raise ValueError(f'Duplicate ID or invalid dependencies for {name}')
        jobs[name] = dict(
            id=name,
            kind=kind,
            family=family,
            depends=list(depends),
            budget=spec['budgets'][family] if kind == 'train' else 0,
            **fields,
        )

    add('P0', 'train', 'backbone')
    add('pin', 'pin', 'pin', ['P0'])
    specialists = specialist_names(spec['specialists'])
    for prefix, family in [('L', 'lora'), ('F', 'full')]:
        for i, skill in enumerate(specialists, 1):
            add(f'{prefix}{i}', 'train', family, ['pin'], skill=skill)
    add('P5', 'train', 'generalized', ['pin'])
    add('bank', 'bank', 'bank', ['pin', *(name for name, job in jobs.items() if job['family'] == 'lora')])
    h = spec['hierarchy']
    for i, selector in enumerate(['geometry', 'preview_geometry'], 1):
        for k in h['fixed']:
            add(f'G{i}-K{k:02}', 'selector', 'geometry', ['bank'], selector=selector, k=k)
    for i, method in enumerate(METHODS, 1):
        for k in h['fixed']:
            add(f'H{i}-K{k:02}', 'train', 'fixed', ['bank'], method=method, k=k)
        for prefix, family in [('D', 'adaptive'), ('E', 'expanded')]:
            add(f'{prefix}{i}', 'train', family, ['bank'], method=method, choices=h[family])
    for name, job in list(jobs.items()):
        if job['kind'] == 'train':
            frozen = job['family'] in ('backbone', 'lora')
            add(
                'eval-' + name,
                'evaluate',
                'frozen' if frozen else 'evaluation',
                ['bank'] if frozen else [name],
                policy=name,
            )
    add(
        'analysis',
        'analysis',
        'analysis',
        [i for i, j in jobs.items() if j['kind'] in ('selector', 'evaluate')],
    )
    return jobs


def export(root, directory, name):
    from marl_race.experiments.p1_factorial import selected_stage_a

    source = selected_stage_a(directory, name)
    source.update(export_git=source_revision(REPO), directory=str(directory))
    write(root / 'preset.json', dict(source=source, sha256=digest(source)), freeze=True)


def check_maps(c, checkout=REPO):
    maps = c['maps']
    env = c['environment']
    root = Path(env['map_dir'])
    if (not root.is_absolute() or root.resolve() != (checkout / maps['dataset_root']).resolve()
            or not root.resolve().is_relative_to(checkout.resolve()) or not maps.get('manifest_sha256')):
        raise ValueError('Changed generated map manifest or root')
    rows = manifest_rows(root, maps)
    for key, paths in split_maps(rows).items():
        if key == 'final_test' and key not in maps:
            continue
        if not paths or paths != maps[key]:
            raise ValueError(f'Invalid {key} split')
    return rows


def scenario(plan, job):
    """Resolve a native training/evaluation scenario without loading any fallback checkpoints."""
    spec, root = plan['spec'], Path(plan['root'])
    c = deepcopy(plan['base'])
    name, family = job['id'], job['family']
    seed = spec['seed']
    run = name
    env, maps, e = c['environment'], c['maps'], c['experiment']
    v = spec['evaluation']

    def setting(key):
        options = v[key]
        return options.get(name, options.get(family, options['default']))

    from unified_v2.baselines import STRICT

    if name in STRICT:
        c['continual'] = deepcopy(plan['curriculum'])
        c['continual']['rehearsal'] = 0.2 if name in ('P10', 'P12') else 0.0
        env['epoch_shuffle'] = False
        c['wandb']['logging']['metrics'] += [
            'cl/mastered',
            'cl/gate_completion',
            'cl/streak',
            'cl/budget_exhausted',
        ]
    if name == 'P0':
        backbone = spec['backbone']
        bundles = list(backbone['bundles'])
        maps = c['maps'] = dict(train=bundles, selection=bundles, root=str(REPO / backbone['root']),
                                cycle=maps['cycle'], pick=maps['pick'])
        env.update(map_dir=maps['root'], epoch_shuffle=False)
    if skill := job.get('skill'):
        run += '-' + skill
        maps.update(deepcopy(plan['specialist_maps'][skill]))
    if 'pin' in job['depends']:
        c['phase2'] = dict(id=name, family=job.get('skill'), source_sha256=None)
        a = c['adaptation']
        a.update(checkpoint=str(root / 'pin/p0.pt'), mode='lora' if family == 'lora' else 'full_finetune')
        e['checkpoint'] = a['checkpoint']
        if family == 'lora':
            c['training_defaults']['lora'] = a['lora'] = plan['lora']
    slots = plan['ll_slots']
    if 'bank' in job['depends']:
        h = spec['hierarchy']
        slots = h['envs']
        hierarchy = c['hierarchical'] = deepcopy(plan['hierarchy'])
        hierarchy.update(interval=job.get('k', 5), gamma=0.999, bank={'skills': []})
        hierarchy['preview'].update(enabled=True, spacing_m=h['preview_m'] / hierarchy['preview']['samples'])
        hierarchy['composition'].update(job.get('method', {}))
        hierarchy['selector']['type'] = job.get('selector', 'learned')
        hierarchy['selector']['preview_geometry']['distance_m'] = h['preview_m']
        if job['kind'] == 'train':
            reg = hierarchy['regularization'] = dict(h['regularization'])
            if 'choices' in job:
                hierarchy.update(duration_mode='learned', duration_choices=job['choices'])
                run += f'-K{len(job["choices"])}choices'
            else:
                reg.pop('duration_entropy_coef', None)
        c['network'] = deepcopy(plan['network'])
        for key in ('actor_hidden_dims', 'critic_hidden_dims'):
            c['network'][key] = h[key]
        c['network']['actor']['distribution'] = (
            'categorical' if hierarchy['composition']['distribution'] == 'categorical' else 'composition'
        )
        p = dict(
            h['params'],
            lr_scheduler_kwargs={},
            gamma=0.999,
            target_kl=None,
            n_steps=h['rollout_ll_steps'],
            frames_per_batch=slots,
            minibatches=h['minibatches'],
            progress_unit='environment_steps',
            update_version='torchrl-ppo-v1',
        )
        c['algorithm'].update(
            params=p, optimizer=h['optimizer'], optimizer_kwargs=h.get('optimizer_kwargs', {})
        )
        c['training_defaults'] = dict(p, device='cpu', collection_device='cpu')
        hierarchy['rollout_ll_steps'] = p['n_steps']
    run += f'-s{seed}'
    maps['available'] = env['map_bundles'] = (
        maps['train'] + maps['selection'] if name != 'P0' else maps['train']
    )
    env.update(map_bundles_train=maps['train'], map_bundles_eval=maps['selection'])
    c['paths'].update(pretrained_checkpoint=c['adaptation']['checkpoint'], output_root=str(root))
    c['diagnostics'].update(evaluation_traces=v['traces'], format=v['format'])
    e.update(
        seed=seed,
        total_steps=job['budget'] or None,
        name=run,
        parallel_envs=8,
        envs_per_worker=slots // 8,
        profiling_warmup_updates=spec['scheduler']['warmup_updates'],
    )
    c['execution']['collector'].update(workers=8, envs_per_worker=slots // 8, reserved_cpus=2)
    c['evaluation'].update(
        episodes=setting('episodes'),
        every_steps=setting('every_steps'),
        selection_strategy=v['ranking'],
        workers=1,
    )
    cadence = setting('milestones')
    c['checkpoint']['milestones'] = list(range(cadence, job['budget'] + 1, cadence)) if cadence else []
    c['wandb'].update(
        project=spec['project'],
        name=run,
        job_type=family,
        group=family,
        id=digest([str(root), plan['preset_sha256'], run])[:32],
        tags=['V2', name],
    )
    c['wandb']['logging']['metrics'] += [
        'train/updates',
        'train/learning_rate',
        'train/gradient_norm',
        'train/optimizer_steps_total',
        'train/update_environment_steps',
        'train/update_agent_samples',
        'train/agent_steps',
        'train/optimizer_entropy/routing_policy_entropy',
        'train/optimizer_entropy/duration_policy_entropy',
        'train/optimizer_entropy/normalized_duration_entropy',
        'train/routing/mean_requested_k',
        'train/routing/mean_executed_k',
        'train/routing/early_macro_fraction',
        'train/routing/switch_frequency',
        'train/routing/decisions_per_km',
        'train/routing/selection/*/execution_fraction',
        'train/routing/dominant/*/execution_fraction',
        'train/routing/coefficient/*/mean',
        'eval/evaluation_queue_wait_seconds',
        'eval/evaluation_startup_seconds',
    ]
    c['pipeline'] = dict(
        id=spec['id'],
        experiment=name,
        preset_sha256=plan['preset_sha256'],
        family=family,
        checkpoint=setting('checkpoint'),
        slots=slots,
    )
    c['_launch'] = dict(run_id=run, configuration_hash=digest(c))
    return c


def validate(c):
    from unified_v2.baselines import STRICT

    name = c['pipeline']['experiment']
    cl = c.get('continual')
    if bool(cl) != (name in STRICT) or (
        cl
        and (
            not cl['gate']['strict']
            or cl['gate']['cap'] is not None
            or cl['rehearsal'] != (0.2 if name in ('P10', 'P12') else 0.0)
            or len(cl['tasks']) != len(c['maps']['train'])
            or {t['bundle'] for t in cl['tasks']} != set(c['maps']['train'])
            or c['environment']['epoch_shuffle']
        )
    ):
        raise ValueError('Invalid strict baseline')
    validate_experiment_scenario(c)
    p, e, v, env = (c[k] for k in ('training_defaults', 'experiment', 'evaluation', 'environment'))
    if not c.get('hierarchical') and (
        e['total_steps'] % p['n_steps']
        or p['n_steps'] % p['frames_per_batch']
        or p['frames_per_batch'] % c['pipeline']['slots']
        or p['n_steps'] % p['batch_size']
    ):
        raise ValueError('LL training needs aligned PPO updates')
    if (
        v['selection_strategy'] not in ('clean_progress', 'clean_progress_time')
        or v['episodes'] % len(c['maps']['selection'])
        or c['maps'].get('final_test')
        or v['final_test']
        or c['pipeline']['checkpoint'] not in ('best', 'final')
        or p['gamma'] != 0.999
        or env['timestep'] * env['action_repeat'] != 0.05
        or env['no_progress'] != dict(timeout_s=5.0, min_progress_m=0.5)
        or v['no_progress']['timeout_s'] != 0
        or not env['terminate_on_collision']
        or c['reward'] != c['agents']['car_0']['reward']
    ):
        raise ValueError('Inconsistent V2 protocol')


def build(root, spec, preset):
    from marl_race.experiments.launch_experiment import source_code_sha256

    from core.configuration import compose_configuration
    from unified_v2.slurm import validate_settings

    if preset['sha256'] != digest(preset['source']):
        raise ValueError('Preset hash mismatch')
    original = preset['source']['resolved']
    base = {
        k: deepcopy(original[k])
        for k in (
            'algorithm network checkpoint adaptation environment observation reward agents maps evaluation execution '
            'controllers paths experiment training_defaults diagnostics wandb protocol logging _configuration'
        ).split()
    }
    # Stage A may have been launched in another worktree. Keep the original
    # preset intact and require the identical generated map manifest here.
    spec = deepcopy(spec)
    dataset_root = Path(spec['dataset_root'])
    if dataset_root.is_absolute() or '..' in dataset_root.parts or not dataset_root.parts:
        raise ValueError('dataset_root must be a directory relative to the execution checkout')
    backbone = spec['backbone']
    if not backbone['bundles'] or not isinstance(backbone['bundles'], list):
        raise ValueError('Missing backbone map bundles')
    from utils.map_loader import resolve_bundle_yaml
    for bundle in backbone['bundles']:
        resolve_bundle_yaml(REPO / backbone['root'], bundle)
    base['maps']['dataset_root'] = spec['dataset_root']
    base['environment']['map_dir'] = base['maps']['root'] = str(REPO / spec['dataset_root'])
    rows = check_maps(base)
    spec['benchmark']['dataset_root'] = spec['dataset_root']
    spec['benchmark']['test_count'] = len(split_maps(rows)['final_test'])
    if 'dataset' in original:
        spec['curriculum'] = deepcopy(original['dataset']['curriculum'])
    specialist_maps = {}
    for skill in specialist_names(spec['specialists']):
        splits = split_maps(specialist_rows(rows, skill))
        if not splits['train'] or not splits['selection']:
            raise ValueError(f'Missing training or validation maps for specialist {skill}')
        specialist_maps[skill] = {key: splits[key] for key in ('train', 'selection')}
    base['maps'].pop('final_test', None)
    base['training_defaults']['device'] = base['execution']['params']['device'] = 'cpu'
    e = base['experiment']
    reference = compose_configuration('scenarios/ppo_hierarchical.yaml')
    hierarchy = reference['hierarchical']
    hierarchy.pop('bank')
    plan = dict(
        root=str(root),
        spec=spec,
        preset_sha256=preset['sha256'],
        git=source_revision(REPO),
        code=source_code_sha256(),
        base=base,
        specialist_maps=specialist_maps,
        hierarchy=hierarchy,
        network=reference['network'],
        lora=settings(REPO / 'configs/adaptation/ppo_lora.yaml')['lora'],
        ll_slots=e['parallel_envs'] * e['envs_per_worker'],
        jobs=matrix(spec),
    )
    b = spec['benchmark']
    h = spec['hierarchy']
    limits = spec['scheduler']
    validate_settings(limits)
    if (
        not limits['preference']
        or limits['interval_minutes'] < 1
        or limits['retries'] < 0
        or any(n <= 0 for n in spec['budgets'].values())
        or h['rollout_ll_steps'] <= 0
        or any(type(k) is not int or k <= 0 for k in h['fixed'])
        or h['preview_m'] <= 0
        or not b['modes']
        or not set(b['modes']) <= {'lap', 'segment'}
        or spec['evaluation']['format'] not in ('parquet', 'jsonl.gz')
    ):
        raise ValueError('Invalid V2 execution settings')
    if (
        plan['ll_slots'] != 192
        or spec['hierarchy']['envs'] != 64
        or spec['hierarchy']['minibatches'] < 1
        or b['splits'] != ['validation']
        or not set(b['domains']) <= {'specialist', 'composite'}
        or not b['domains']
        or any(not 0 <= n <= 1 for n in spec['evaluation']['gates'].values())
    ):
        raise ValueError('Unexpected slots, gate or benchmark split')
    jobs = plan['jobs']
    for job in jobs.values():
        if job['kind'] in ('train', 'selector'):
            c = scenario(plan, job)
            validate(c)
            job['configuration_hash'] = c['_launch']['configuration_hash']
        else:
            job['configuration_hash'] = digest([job, preset['sha256'], b])
    for i, skill in enumerate(spec['specialists'], 1):
        pair = [scenario(plan, jobs[p + str(i)]) for p in 'LF']
        for key in ('environment', 'maps', 'evaluation', 'reward'):
            if pair[0][key] != pair[1][key] or spec['budgets']['lora'] != spec['budgets']['full']:
                raise ValueError(f'Unmatched specialist pair {skill}')
    return plan


def generate(root, spec):
    plan = build(root, spec, read(root / 'preset.json'))
    jobs = plan['jobs']
    included = subset(jobs, spec['include'])
    now = time.time()
    state = dict(
        plan_sha256=digest(plan),
        created=now,
        paused=True,
        automatic=False,
        active=sorted(included),
        jobs=planned(root, jobs, now),
    )
    if set(p.name for p in root.iterdir()) - {'preset.json', '.controller.lock', 'plan.json'}:
        raise FileExistsError('Use a fresh pipeline root')
    if (root / 'plan.json').exists():
        if read(root / 'plan.json') != plan:
            raise ValueError('Conflicting interrupted plan')
    else:
        write(root / 'plan.json', plan, freeze=True)
    write(root / 'manifest.json', state)
    return plan
