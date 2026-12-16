"""One locked reconciliation. Only explicit execution commands can call sbatch."""

import json
import os
import shlex
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from unified_v2 import slurm
from unified_v2.state import REPO, digest, load, locked, read, sha, subset, write

INFRA = {'NODE_FAIL', 'TIMEOUT', 'PREEMPTED', 'BOOT_FAIL', 'CUDA_INIT'}
FAILED = {'validation_failed', 'failed', 'infrastructure_failed', 'cancelled', 'blocked'}


def transition(job, state, reason=None):
    if job['state'] != state:
        job.update(state=state, updated=time.time())
    job['failure'] = reason


def dependencies(jobs):
    for job in jobs.values():
        if job['state'] not in {'planned', 'waiting', 'eligible', 'blocked'}:
            continue
        parents = [jobs[i] for i in job['depends']]
        failed = [p['id'] for p in parents if p['state'] in FAILED]
        if failed:
            transition(job, 'blocked', 'Blocked by ' + ', '.join(failed))
        else:
            ready = all(p['state'] == 'completed' for p in parents)
            transition(job, 'eligible' if ready else 'waiting')


def verify(result):
    out = Path(result['output'])
    if not result['files']:
        raise ValueError('Empty artifact receipt')
    for file, expected in result['files'].items():
        path = out / file
        if path.is_symlink() or sha(path) != expected:
            raise ValueError(f'Missing or changed artifact {path}')


def finish(plan, job, receipt):
    if receipt['configuration_hash'] != job['configuration_hash']:
        raise ValueError('Attempt configuration mismatch')
    result = receipt['result']
    verify(result)
    job.update(result=result, completed_steps=result.get('completed_steps', 0))
    if job['kind'] == 'train':
        if result['files'].get(result['checkpoint']) != result['sha256'] or result['checkpoint'] not in (
            'best.pt',
            'final.pt',
        ):
            raise ValueError('Unverified selected checkpoint')
        if result['target'] != job['budget'] or job['completed_steps'] < job['budget']:
            raise ValueError('Incomplete training budget')
        threshold = plan['spec']['evaluation']['gates'].get(job['family'], 0)
        rate = result['validation']['clean_completion_rate']
        job['gate'] = dict(
            threshold=threshold, observed=rate, checkpoint=result['sha256'], passed=rate >= threshold
        )
        if rate < threshold:
            transition(job, 'validation_failed', f'Clean completion {rate:.3%} below {threshold:.3%}')
            return
    transition(job, 'completed')


def fail(job, reason, retries):
    last = job['attempts'][-1]
    last.update(failure=reason, ended=time.time())
    if reason == 'CANCELLED':
        transition(job, 'cancelled', reason)
    elif reason in INFRA:
        previous = sum(a.get('failure') in INFRA for a in job['attempts'])
        transition(job, 'planned' if previous <= retries else 'infrastructure_failed', reason)
    else:
        transition(job, 'failed', reason)


def observations(state):
    history = defaultdict(list)
    for j in state['jobs'].values():
        for attempt in j['attempts']:
            out = Path(attempt['path'])
            if (out / 'hardware.json').is_file():
                attempt['hardware'] = read(out / 'hardware.json')
                attempt['started'] = attempt['hardware']['started']
            progress = out / 'telemetry.json'
            if progress.is_file():
                data = read(progress)
                attempt['telemetry'] = data
                j['completed_steps'] = data['environment_steps']
            if (out / 'latest.pt').is_file():
                j['resume_profile'] = attempt['profile']['name']
                j['resume_from'] = str(out)
            metrics = attempt.get('telemetry', {})
            history[attempt['profile']['workload']].append(
                dict(
                    rate=metrics.get('rate', 0),
                    peak_mb=metrics.get('peak_mb', 0),
                    failed=attempt.get('failure') in INFRA,
                )
            )
    return history


def refresh(plan, state, live):
    config = plan['spec']['scheduler']
    known = {r['name']: r for r in live['history']}
    known.update({r['name']: r for r in live['queue'] if r['user'] == live['user']})
    for job in state['jobs'].values():
        if job['state'] not in slurm.ACTIVE:
            continue
        a = job['attempts'][-1]
        record = known.get(a['name'])
        path = Path(a['path'])
        if record:
            if a.get('id') and record['id'] != a['id']:
                raise ValueError('Unexpected Slurm identity')
            a.update(id=record['id'], slurm=record)
            job['slurm_id'] = a['id']
        status = record['state'] if record else None
        if status in ('RUNNING', 'PENDING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'RESIZING'):
            if job['state'] != 'cancelling':
                transition(job, 'running' if status == 'RUNNING' else 'submitted')
            continue
        if not status and not live['queue_known']:
            continue
        if (path / 'receipt.json').exists():
            try:
                receipt = read(path / 'receipt.json')
                if receipt['attempt'] != a['name']:
                    raise ValueError('Mismatched attempt')
                finish(plan, job, receipt)
                a.update(started=receipt['started'], ended=receipt['ended'], hardware=receipt['hardware'])
            except (ValueError, KeyError, OSError, TypeError) as error:
                fail(job, f'Artifact validation failed: {error}', 0)
        elif (path / 'failure.json').exists():
            error = read(path / 'failure.json')
            fail(job, error['reason'], config['retries'])
        elif status:
            fail(job, status if status != 'COMPLETED' else 'Missing receipt', config['retries'])
        # No accounting record is not evidence of failure. Keep the intent
        # until squeue, sacct or an atomic worker receipt resolves it.
    dependencies(state['jobs'])


def command(plan, attempt, *, controller=False):
    p = attempt['profile']
    cfg = plan['spec']['scheduler']
    root = Path(plan['root'])
    args = [
        'sbatch',
        '--parsable',
        '--nodes=1',
        '--ntasks=1',
        '--no-requeue',
        '--job-name=' + attempt['name'],
        '--chdir=' + str(REPO),
        '--partition=' + p['partition'],
        '--account=' + p['account'],
        '--qos=' + p['qos'],
        '--cpus-per-task=' + str(p['cpus']),
        '--mem=' + str(p['memory_mb']) + 'M',
        '--time=' + ('00:05:00' if controller else p.get('walltime', cfg['walltime'])),
        '--output=' + str(root / (attempt['name'] + '-%j.log')),
    ]
    if p['gpus']:
        args.append('--gres=gpu:1')
    exclude = cfg['partitions'][p['partition']].get('exclude', [])
    if exclude:
        args.append('--exclude=' + ','.join(exclude))
    if controller:
        args.append('--begin=now+' + str(cfg['interval_minutes']) + 'minutes')
        if os.getenv('SLURM_JOB_NAME', '').startswith('uv2-ctl-'):
            args.append('--dependency=afterany:' + os.environ['SLURM_JOB_ID'])
        cmd = ['python3', 'scripts/pipeline.py', 'tick', '--root', str(root)]
    else:
        cmd = [
            'srun',
            '--nodes=1',
            '--ntasks=1',
            '--cpu-bind=cores',
            '--cpus-per-task=' + str(p['cpus']),
            'bash',
            'scripts/hpc/runtime.sh',
            'python',
            'scripts/pipeline.py',
            'worker',
            '--root',
            str(root),
            '--select',
            attempt['experiment'],
            '--token',
            attempt['name'],
        ]
    export = 'export MARL_THREADS=1 WEIGHT_SYNC_TIMEOUT=900; '
    if not p['gpus']:
        export += 'export CUDA_VISIBLE_DEVICES=""; '
    return args + ['--wrap=' + export + 'exec ' + shlex.join(cmd)]


def submit(args):
    identifier = subprocess.check_output(args, text=True).strip().split(';')[0]
    if not identifier.isdigit():
        raise RuntimeError('Unknown sbatch response. Reconcile by unique job name.')
    return identifier


def schedule(plan, state, live, *, dry, partitions=None, selected=None):
    root = Path(plan['root'])
    cfg = plan['spec']['scheduler']
    jobs = state['jobs']
    refresh(plan, state, live)
    history = observations(state)
    requests = [
        dict(j['attempts'][-1]['profile'], id=j.get('slurm_id'))
        for j in jobs.values()
        if j['state'] in slurm.ACTIVE
    ]
    if state.get('automatic'):
        ctl = cfg['partitions']['main']
        # Reserve a slot for the next short controller in addition to any
        # already running controller visible in the user's queue.
        requests.append(
            dict(partition='main', account=ctl['account'], qos=ctl['qos'], cpus=1, gpus=0, jobs=1, controller=True)
        )
    active = set(state['active']) if selected is None else selected
    priority = ['backbone', 'pin', 'lora', 'bank', 'generalized', 'full', 'frozen', 'geometry']
    eligible = sorted(
        (j for j in jobs.values() if j['id'] in active and j['state'] == 'eligible'),
        key=lambda j: priority.index(j['family']) if j['family'] in priority else len(priority),
    )
    prefix = digest(str(root))[:10]
    actions = []
    if not dry and (state['paused'] or not live['queue_known']):
        return actions
    for job in eligible:
        p = slurm.choose(plan, job, live, requests, history, partitions)
        if not p:
            continue
        name = f'uv2-{prefix}-{job["id"]}-{len(job["attempts"]) + 1}'
        attempt = dict(
            name=name,
            experiment=job['id'],
            profile=p,
            submitted=time.time(),
            path=str(root / 'attempts' / name),
            resume=job.get('resume_from'),
        )
        args = command(plan, attempt)
        actions.append(dict(experiment=job['id'], profile=p, command=shlex.join(args)))
        if not dry:
            sources = {i: jobs[i]['result']['files'] for i in job['depends']}
            job.update(sources=sources, partition=p['partition'], profile=p['name'], slurm_id=None)
            transition(job, 'submitting')
            job['attempts'].append(attempt)
            write(root / 'manifest.json', state)  # persist intent before the external side effect
            try:
                attempt['id'] = submit(args)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                fail(job, f'Submission rejected: {exc}', 0)
                write(root / 'manifest.json', state)
                continue
            job['slurm_id'] = attempt['id']
            transition(job, 'submitted')
            write(root / 'manifest.json', state)
        requests.append(dict(p, id=attempt.get('id')))
    return actions


def periodic(plan, state, live):
    root = Path(plan['root'])
    current = os.getenv('SLURM_JOB_ID')
    name = 'uv2-ctl-' + digest(str(root))[:10]
    pending = [j for j in live['queue'] if j['name'] == name and j['id'] != current and j['user'] == live['user']]
    if not live['queue_known']:
        print('Cannot read squeue. Resume reconciliation manually when it is available.')
        return
    if pending:
        state['controller'] = pending[0]['id']
        return
    if (
        not state['automatic']
        or state['paused']
        or not any(
            state['jobs'][i]['state'] in slurm.ACTIVE | {'eligible', 'planned', 'waiting'} for i in state['active']
        )
    ):
        return
    cfg = plan['spec']['scheduler']
    part = cfg['partitions']['main']
    p = dict(partition='main', account=part['account'], qos=part['qos'], cpus=1, gpus=0, jobs=1, memory_mb=1024)
    requests = [
        dict(j['attempts'][-1]['profile'], id=j.get('slurm_id'))
        for j in state['jobs'].values()
        if j['state'] in slurm.ACTIVE
    ]
    if not slurm.capacity(cfg, live, requests, p):
        print('No remaining capacity for the next controller. Reconcile manually when capacity returns.')
        return
    state['controller'] = submit(command(plan, dict(name=name, profile=p), controller=True))


def manage(root, args):
    with locked(root):
        plan, state = load(root)
        jobs, action = state['jobs'], args.action
        selected = subset(jobs, args.select, dependencies=action in ('start', 'dry-run')) if args.select else None
        cfg = plan['spec']['scheduler']
        if action == 'tick' and (
            not state['automatic']
            or not os.getenv('SLURM_JOB_ID')
            or os.getenv('SLURM_JOB_NAME') != 'uv2-ctl-' + digest(str(root))[:10]
        ):
            return
        if action in ('start', 'resume'):
            state['paused'] = False
            if action == 'start':
                state['automatic'] = args.automatic or cfg['automatic']
                state['active'] = sorted(selected or subset(jobs, plan['spec']['include']))
                state['partitions'] = args.partition
        if action == 'dry-run' and (args.automatic or cfg['automatic']):
            state['automatic'] = True  # Include the controller's allocation in the simulation.
        if action == 'pause':
            state['paused'] = True
        if action in ('retry', 'recover', 'override', 'cancel'):
            if not selected:
                raise ValueError('Specify --select')
            live = slurm.discover() if action in ('cancel', 'recover') else None
            for i in selected:
                job = jobs[i]
                if action == 'cancel':
                    if job['state'] not in slurm.ACTIVE:
                        if job['state'] in ('waiting', 'planned', 'eligible', 'blocked'):
                            transition(job, 'cancelled')
                        continue
                    identity = job['attempts'][-1]
                    if not any(
                        j['id'] == identity.get('id')
                        and j['name'] == identity['name']
                        and j['user'] == live['user']
                        for j in live['queue']
                    ):
                        raise ValueError('Cannot verify live job ownership')
                    subprocess.run(['scancel', identity['id']], check=True)
                    transition(job, 'cancelling')
                elif action == 'recover' and job['state'] in slurm.ACTIVE:
                    a = job['attempts'][-1]
                    if (
                        not args.reason
                        or not live['queue_known']
                        or any(j['name'] == a['name'] for j in live['queue'] + live['history'])
                        or (Path(a['path']) / 'receipt.json').exists()
                    ):
                        raise ValueError('Unresolved intent requires absent Slurm records and explicit --reason')
                    a.update(failure=args.reason, ended=time.time())
                    transition(job, 'planned')
                elif action == 'override':
                    if job['state'] != 'validation_failed' or not args.reason:
                        raise ValueError('Explicit gate override requires --reason and a failed gate')
                    verify(job['result'])
                    job['gate']['override'] = dict(reason=args.reason, time=time.time(), user=os.getenv('USER'))
                    transition(job, 'completed')
                elif job['state'] in (
                    ('infrastructure_failed',)
                    if action == 'retry'
                    else ('cancelled', 'infrastructure_failed', 'failed')
                ):
                    transition(job, 'planned')
                else:
                    raise ValueError(f'Ineligible for {action}: {i}')
                write(root / 'manifest.json', state)
        dependencies(jobs)
        if action in ('start', 'reconcile', 'dry-run', 'tick', 'resume'):
            live = slurm.discover()
            dry = action == 'dry-run'
            actions = schedule(
                plan, state, live, dry=dry, partitions=args.partition or state.get('partitions'), selected=selected
            )
            if not dry:
                write(root / 'manifest.json', state)
                periodic(plan, state, live)
            print(
                json.dumps(
                    dict(dry_run=dry, queue_known=live['queue_known'], limited=live['limited'], actions=actions),
                    indent=2,
                )
            )
            if dry:
                return
        write(root / 'manifest.json', state)
