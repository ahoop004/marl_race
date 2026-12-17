"""One allocation, one immutable attempt. Invoked through scripts/hpc/runtime.sh."""

import os
import shutil
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from unified_v2.artifacts import checked, inspect_run, publish
from unified_v2.controller import verify
from unified_v2.plan import check_maps, scenario, validate
from unified_v2.state import REPO, digest, load, read, sha, write


def frozen_bank(root, jobs):
    result = jobs['bank']['result']
    manifest = checked(root / 'bank/manifest.json', result['files']['manifest.json'])
    return read(manifest)


def prepare(plan, jobs, job, profile):
    c = scenario(plan, job)
    if c['_launch']['configuration_hash'] != job['configuration_hash']:
        raise ValueError('Scenario differs from frozen plan')
    root = Path(plan['root'])
    if 'phase2' in c:
        c['phase2']['source_sha256'] = jobs['pin']['result']['files']['p0.pt']
    if 'hierarchical' in c:
        c['hierarchical']['bank'] = frozen_bank(root, jobs)
    if job['kind'] == 'train':
        device = 'cuda' if profile['gpus'] else 'cpu'
        c['execution']['params']['device'] = c['training_defaults']['device'] = device
        c['execution']['collector'].update(workers=profile['collectors'], envs_per_worker=profile['envs'])
        c['experiment'].update(parallel_envs=profile['collectors'], envs_per_worker=profile['envs'])
        c['evaluation']['workers'] = profile['workers']
        if profile['envs'] * profile['collectors'] != c['pipeline']['slots']:
            raise ValueError('Invalid slot count')
    validate(c)
    return c


def train(out, c, resume):
    from application.train import run_training
    from core.agent_roles import resolve_agent_roles
    from loggers.console import ConsoleLogger

    if resume:
        old = Path(resume)
        prior = read(old / 'scenario.json')
        if prior['_launch'] != c['_launch'] or prior.get('hierarchical') != c.get('hierarchical'):
            raise ValueError('Recovery would change scientific settings or bank')
        # Work on copies. A failed recovery cannot damage the original journal.
        for pattern in (
            '*.pt',
            '*.jsonl',
            '*.csv',
            '.evaluation_pending',
            'routing',
            'continual_results.json',
        ):
            for path in old.glob(pattern):
                if path.name in ('telemetry.jsonl', 'latest.pt'):
                    continue
                if path.is_dir():
                    shutil.copytree(path, out / path.name)
                else:
                    shutil.copyfile(path, out / path.name)
        c['checkpoint']['resume'] = str(out / 'latest.pt')
    file = out / 'scenario.json'
    write(file, c, freeze=True)
    if resume:
        # The controller treats latest.pt as a recoverable attempt. Publish it
        # only after the companion files and the checkpoint are fully copied.
        shutil.copyfile(old / 'latest.pt', out / '.resume.tmp')
        (out / '.resume.tmp').replace(out / 'latest.pt')
    os.environ['WANDB_DIR'] = str(out)
    args = SimpleNamespace(
        checkpoint=c['adaptation']['checkpoint'],
        output_dir=str(out),
        run_id=c['_launch']['run_id'],
        scenario=str(file),
    )
    run_training(c, args, ConsoleLogger(), REPO / 'scenarios', resolve_agent_roles(c['agents']))
    result = inspect_run(out, c)
    write(out / 'validation.json', result['validation'], freeze=True)
    return result


def benchmark(plan, jobs, job, profile):
    from hierarchical.benchmark import run_policy

    root = Path(plan['root'])
    name = job.get('policy', job['id'])
    source = jobs[name]
    if job['kind'] == 'selector':
        c = prepare(plan, jobs, job, profile)
        descriptor = dict(name=name, sha256=digest(c))
    else:
        result = source['result']
        c = read(Path(result['output']) / 'scenario.json')
        if job['family'] == 'frozen':
            skill = frozen_bank(root, jobs)['skills'][0 if name == 'P0' else int(name[1:])]
            file = Path(skill['checkpoint'])
        else:
            file = Path(result['output']) / result['checkpoint']
        descriptor = dict(
            name=name,
            family=source.get('skill'),
            sha256=result['sha256'],
            checkpoint=str(checked(file, result['sha256'])),
        )
    c['evaluation']['workers'] = 1
    c['_benchmark_policy'] = descriptor
    folder = root / job['id'] / 'shards'
    counts = run_policy(folder, c, plan['spec']['benchmark'], profile['workers'])
    # A node failure may leave an unpublished .pending-* directory.
    reports = {str(p.relative_to(folder)): sha(p) for p in folder.glob('[0-9a-f]*/evaluation_report.json')}
    if len(reports) != sum(counts.values()):
        raise ValueError('Wrong number of benchmark shards')
    return dict(output=str(folder), files=reports, counts=counts)


def execute(root, name, token):
    from marl_race.experiments.launch_experiment import source_code_sha256

    from unified_v2.baselines import expand
    from unified_v2.policy import evaluator_hash, execution_repo

    frozen, state = load(root)
    plan = expand(frozen, state)
    is_test = name in plan.get('heldout', {}).get('jobs', {})
    extension = name in plan.get('baseline_ids', ())
    jobs = state['jobs']
    job = jobs[name]
    a = job['attempts'][-1]
    evaluation_code = evaluator_hash(frozen, job, a)
    if not evaluation_code and not is_test and extension and plan['baseline_repo'] != str(REPO):
        raise ValueError('Run original workers in their frozen worktrees')
    expected = plan['heldout']['code'] if is_test else plan['baseline_code' if extension else 'code']
    p = a['profile']
    if (
        token != a['name']
        or token != os.environ['SLURM_JOB_NAME']
        or a.get('id', os.environ['SLURM_JOB_ID']) != os.environ['SLURM_JOB_ID']
        or job['state'] not in ('submitting', 'submitted', 'running')
    ):
        raise ValueError('Unexpected Slurm attempt')
    out = Path(a['path'])
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    failure = 'execution'
    try:
        if (
            p['partition'] != os.environ['SLURM_JOB_PARTITION']
            or p['cpus'] != int(os.environ['SLURM_CPUS_PER_TASK'])
            or len(os.sched_getaffinity(0)) < p['cpus']
            or source_code_sha256() != (evaluation_code or expected)
        ):
            raise ValueError('Allocation or frozen training code changed')
        check_maps(plan['base'], execution_repo(plan) if evaluation_code or extension or is_test else REPO)
        torch.set_num_threads(1)
        hardware = dict(
            node=socket.gethostname(),
            runtime=os.getenv('MARL_RUNTIME'),
            cpu=next(
                (
                    s.split(':', 1)[1].strip()
                    for s in Path('/proc/cpuinfo').read_text().splitlines()
                    if s.startswith('model name')
                ),
                None,
            ),
        )
        if p['gpus']:
            failure = 'CUDA_INIT'
            if torch.cuda.device_count() != 1:
                raise RuntimeError('Expected a single visible GPU')
            torch.ones(1, device='cuda').sum().item()
            hardware['gpu'] = torch.cuda.get_device_name(0)
            failure = 'execution'
        hardware['started'] = started
        write(out / 'hardware.json', hardware, freeze=True)
        for parent in job['depends']:
            if (
                jobs[parent]['state'] != 'completed'
                or jobs[parent]['result']['files'] != job['sources'][parent]
            ):
                raise ValueError('Unverified dependency')
            verify(jobs[parent]['result'])
        kind = job['kind']
        if job['family'] == 'heldout':
            from unified_v2 import heldout

            result = (
                heldout.report(plan, jobs, job, out)
                if kind == 'analysis'
                else heldout.evaluate(plan, jobs, job, p, out)
            )
        elif kind == 'train':
            result = train(out, prepare(plan, jobs, job, p), a['resume'])
        elif kind in ('pin', 'bank'):
            result = publish(plan, jobs, kind == 'bank')
        elif kind in ('evaluate', 'selector'):
            result = benchmark(plan, jobs, job, p)
        elif kind == 'analysis':
            from unified_v2.analysis import report

            result = report(state, out / 'report')
        else:
            raise ValueError(kind)
        write(
            out / 'receipt.json',
            dict(
                attempt=token,
                configuration_hash=job['configuration_hash'],
                result=result,
                hardware=hardware,
                started=started,
                ended=time.time(),
            ),
            freeze=True,
        )
    except Exception as exc:
        write(
            out / 'failure.json',
            dict(reason=failure if failure == 'CUDA_INIT' else f'{type(exc).__name__}: {exc}'),
            freeze=True,
        )
        raise
