"""One locked reconciliation. Only explicit execution commands can call sbatch."""

import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from unified_v2 import baselines, policy, slurm
from unified_v2.state import REPO, digest, load, locked, read, sha, subset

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
        early = (
            job['id'] in baselines.STRICT
            and result.get('stop_reason') == 'all_mastered'
            and 'continual_results.json' in result['files']
            and 0 < job['completed_steps'] < job['budget']
        )
        if result['target'] != job['budget'] or (job['completed_steps'] < job['budget'] and not early):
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
    queued = {r['name']: r for r in live['queue'] if r['user'] == live['user']}
    known.update(queued)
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
        if a['name'] in queued or status in slurm.ALLOCATED | {'PENDING', 'REQUEUED', 'REQUEUE_HOLD'}:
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
    binding = plan.get('orchestration', {})
    extension = attempt.get('experiment') in plan.get('baseline_ids', ())
    checkout = binding.get('execution_repo', REPO)
    if extension:
        checkout = plan.get('baseline_repo', REPO)
    if (controller or 'evaluation_revision' in attempt
            or attempt.get('experiment') in plan.get('heldout', {}).get('jobs', {})):
        checkout = REPO
    args = [
        'sbatch',
        '--parsable',
        '--nodes=1',
        '--ntasks=1',
        '--no-requeue',
        '--job-name=' + attempt['name'],
        '--chdir=' + str(checkout),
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
        if attempt != dict(
            name='uv2-ctl-' + digest(plan['root'])[:10], profile=slurm.controller_profile(cfg)
        ):
            raise ValueError('Unexpected controller identity or allocation')
        args.append('--begin=now+' + str(cfg['interval_minutes']) + 'minutes')
        if os.getenv('SLURM_JOB_NAME') == attempt['name']:
            args.append('--dependency=afterany:' + os.environ['SLURM_JOB_ID'])
        cmd = [policy.host_python(), str(REPO / 'scripts/pipeline.py'), 'tick', '--root', str(root)]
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


def controllers(plan, live):
    name = 'uv2-ctl-' + digest(plan['root'])[:10]
    return [r for r in live['queue'] if r['user'] == live['user'] and r['name'] == name]


def commitments(plan, state, live, *, reserve):
    cfg = plan['spec']['scheduler']
    requests = [
        dict(j['attempts'][-1]['profile'], id=j.get('slurm_id'))
        for j in state['jobs'].values()
        if j['state'] in slurm.ACTIVE
    ]
    ctl = slurm.controller_profile(cfg)
    current = os.getenv('SLURM_JOB_ID')
    ids = {r['id'] for r in controllers(plan, live)}
    if os.getenv('SLURM_JOB_NAME') == 'uv2-ctl-' + digest(plan['root'])[:10] and current:
        ids.add(current)
    requests.extend(dict(ctl, id=i) for i in ids)
    if reserve and state.get('automatic') and not ids - {current}:
        requests.append(ctl)
    return requests


def schedule(plan, state, live, *, dry, partitions=None, selected=None, report=None):
    root = Path(plan['root'])
    cfg = plan['spec']['scheduler']
    jobs = state['jobs']
    refresh(plan, state, live)
    history = observations(state)
    requests = commitments(plan, state, live, reserve=True)
    active = set(state['active']) if selected is None else selected
    priority = ['backbone', 'pin', 'lora', 'bank', 'generalized', 'strict', 'full', 'frozen', 'geometry']
    eligible = sorted(
        (j for j in jobs.values() if j['id'] in active and j['state'] == 'eligible'),
        key=lambda j: priority.index(j['family']) if j['family'] in priority else len(priority),
    )
    prefix = digest(str(root))[:10]
    actions = []
    cycle = Counter()
    decisions = []
    pools = {}
    if report is not None:
        summary = []
        for partition in partitions or cfg['preference']:
            info = slurm.resources(cfg, live, requests, partition)
            pools[partition] = info
            row = {k: v for k, v in info.items() if k not in ('nodes', 'reasons')}
            if 'P0' in jobs:
                # Reference fit independent of whether the backbone has already started.
                reference = dict(jobs['P0'], resume_profile=None)
                row['worker_eligible'] = bool(
                    slurm.choose(plan, reference, live, requests, history, [partition], pools=pools)
                )
            else:
                row['worker_eligible'] = None
            if partition == cfg['support']['controller']['partition']:
                _, reason = successor(plan, state, live)
                row.update(controller_eligible=reason is None, controller_reason=reason)
            summary.append(row)
        report.update(
            partitions=summary,
            decisions=decisions,
            waiting=sum(jobs[i]['state'] == 'waiting' for i in active),
            blocked=sum(jobs[i]['state'] == 'blocked' for i in active),
            queue_known=live['queue_known'],
            limited=live['limited'],
            dry_run=dry,
            orchestration=plan.get('orchestration'),
        )
    if not dry and state['paused']:
        return actions
    for job in eligible:
        reasons = {}
        p = slurm.choose(
            plan, job, live, requests, history, partitions, cycle=cycle, reasons=reasons, pools=pools
        )
        decision = dict(experiment=job['id'], reasons=reasons)
        decisions.append(decision)
        if not p:
            continue
        decision.update(
            partition=p['partition'],
            profile=p['name'],
            node=p['capacity_node'],
            cpus=p['cpus'],
            gpus=p['gpus'],
            memory_mb=p['memory_mb'],
        )
        name = f'uv2-{prefix}-{job["id"]}-{len(job["attempts"]) + 1}'
        attempt = dict(
            name=name,
            experiment=job['id'],
            profile=p,
            submitted=time.time(),
            path=str(root / 'attempts' / name),
            resume=job.get('resume_from'),
        )
        binding = plan.get('orchestration', {})
        if binding.get('evaluation_code') and policy.uses_evaluator(job):
            attempt['evaluation_revision'] = binding['scheduler_revision']
        args = command(plan, attempt)
        cycle[p['partition']] += 1
        if not dry:
            sources = {i: jobs[i]['result']['files'] for i in job['depends']}
            job.update(sources=sources, partition=p['partition'], profile=p['name'], slurm_id=None)
            transition(job, 'submitting')
            job['attempts'].append(attempt)
            baselines.save(root, state)
            if not slurm.fresh(cfg, live):
                # No external side effect yet. Roll back only this intent.
                job['attempts'].pop()
                transition(job, 'eligible')
                decision['error'] = 'Deferred due to stale snapshot'
                baselines.save(root, state)
                continue
            try:
                attempt['id'] = submit(args)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                fail(job, f'Submission rejected: {exc}', 0)
                decision['error'] = 'Submission rejected'
                baselines.save(root, state)
                continue
            job['slurm_id'] = attempt['id']
            transition(job, 'submitted')
            baselines.save(root, state)
            # Keep local commitments even while the new job is invisible in squeue.
            slurm.snapshot(live)
        pools.clear()
        requests.append(dict(p, id=attempt.get('id')))
        actions.append(dict(experiment=job['id'], profile=p, command=shlex.join(args)))
    return actions


def successor(plan, state, live):
    cfg = plan['spec']['scheduler']
    current = os.getenv('SLURM_JOB_ID')
    name = 'uv2-ctl-' + digest(plan['root'])[:10]
    if not live['queue_known']:
        return None, 'Unavailable queue information'
    other = [r for r in controllers(plan, live) if r['id'] != current]
    if other:
        return other[0]['id'], 'Existing controller ' + other[0]['id']
    intent = state.get('controller_intent')
    if intent and (time.time() - intent < cfg['interval_minutes'] * 60 or not live['accounting_known']):
        return None, 'Awaiting controller submission confirmation'
    previous = state.get('controller')
    if (
        previous
        and previous != current
        and not any(
            r['name'] == name and r['id'] == previous and r['state'] not in slurm.ALLOCATED | {'PENDING'}
            for r in live['history']
        )
    ):
        return None, 'Awaiting confirmation of existing controller ' + previous
    requests = commitments(plan, state, live, reserve=False)
    return None, slurm.controller_admission(cfg, live, requests)


def periodic(plan, state, live):
    if (
        not state['automatic']
        or state['paused']
        or not any(
            state['jobs'][i]['state'] in slurm.ACTIVE | {'eligible', 'planned', 'waiting'}
            for i in state['active']
        )
    ):
        return
    root = Path(plan['root'])
    cfg = plan['spec']['scheduler']
    p = slurm.controller_profile(cfg)
    name = 'uv2-ctl-' + digest(str(root))[:10]
    for retry in range(cfg['discovery_retries'] + 1):
        if retry:
            time.sleep(cfg['retry_seconds'])
            live = slurm.discover()
        existing, reason = successor(plan, state, live)
        if existing:
            state.pop('controller_intent', None)
            state['controller'] = existing
            return existing
        if not reason:
            # Persist the intent across interruption between sbatch and its response.
            state['controller_intent'] = time.time()
            baselines.save(root, state)
            state['controller'] = submit(command(plan, dict(name=name, profile=p), controller=True))
            state.pop('controller_intent')
            baselines.save(root, state)
            return state['controller']
        if not reason.startswith('Unavailable'):
            break
    print('Controller deferred.', reason, 'Run reconcile to restart automatic scheduling.', file=sys.stderr)


def show(report):
    def counts(row):
        if row is None:
            return '?'
        return '/'.join(str(row[k]) if row[k] is not None else '?' for k in slurm.RESOURCES if k in row)

    print(
        'Simulation' if report['dry_run'] else 'Reconciliation',
        '(CPUs/GPUs/MiB[/jobs])',
        'Limited accounting' if report['limited'] else '',
    )
    for r in report['partitions']:
        print(
            r['partition'],
            'competition=' + r['competition'],
            *(
                f'{k}={counts(r[k])}'
                for k in (
                    'available',
                    'external',
                    'pending',
                    'pending_applied',
                    'pipeline',
                    'floor',
                    'ceiling',
                    'headroom',
                )
            ),
            'worker_eligible=' + str(r['worker_eligible']).lower()
            if r['worker_eligible'] is not None
            else '',
            'controller_eligible=' + str(r['controller_eligible']).lower()
            if 'controller_eligible' in r
            else '',
            r.get('controller_reason') or '',
            r['error'] or '',
        )
    groups = defaultdict(list)
    for d in report['decisions']:
        result = d.get('error', 'Deferred')
        if 'profile' in d and not d.get('error'):
            result = f'{d["profile"]} {counts(d)} on {d["partition"]} (fits {d["node"]})'
        groups[result, tuple(d['reasons'].items())].append(d['experiment'])
    for (result, reasons), ids in groups.items():
        print(
            ','.join(ids[:5]),
            f'and {len(ids) - 5} more' if len(ids) > 5 else '',
            result,
            ' | '.join(f'{p} {why}' for p, why in reasons),
        )
    if report['waiting'] or report['blocked']:
        print('Waiting for experiment dependency', report['waiting'], 'Blocked', report['blocked'])


def record(root, state, report):
    # Omit fluctuating cluster totals from the change detector.
    key = digest(
        [
            report['decisions'],
            report['waiting'],
            report['blocked'],
            [r['error'] for r in report['partitions']],
        ]
    )
    if key != state.get('decision_hash'):
        grouped = {}
        for decision in report['decisions']:
            fields = {k: v for k, v in decision.items() if k != 'experiment'}
            group = grouped.setdefault(digest(fields), dict(fields, experiments=[]))
            group['experiments'].append(decision['experiment'])
        entry = dict(report, decisions=list(grouped.values()), timestamp=time.time())
        with (root / 'scheduler.jsonl').open('a') as stream:
            stream.write(json.dumps(entry, separators=(',', ':')) + '\n')
        state['decision_hash'] = key


def recover_json(jobs, selected):
    """Reopen only failed, pre-fix benchmark attempts. Preserve all prior receipts."""
    error = 'TypeError: Object of type float32 is not JSON serializable'
    recovered = []
    for name in sorted(selected):
        job = jobs[name]
        if (job['kind'] in ('evaluate', 'selector') and job['state'] == 'failed'
                and job.get('failure') == error and job.get('attempts')
                and job['attempts'][-1].get('failure') == error
                and 'evaluation_revision' not in job['attempts'][-1]):
            transition(job, 'planned')
            recovered.append(name)
    return recovered


def manage(root, args):
    with locked(root):
        plan, state = load(root)
        jobs, action = state['jobs'], args.action
        if action in ('start', 'reconcile', 'dry-run', 'tick', 'resume', 'resources', 'recover-json'):
            plan = policy.for_scheduler(plan)
        plan = baselines.expand(plan, state)
        if action == 'reconcile' and getattr(args, 'controller_only', False):
            if not state['automatic'] or state['paused']:
                raise ValueError('Controller-only reconciliation requires an active automatic pipeline')
            had_intent = 'controller_intent' in state
            previous = state.get('controller')
            identifier = periodic(plan, state, slurm.discover())
            if identifier and (identifier != previous or had_intent):
                baselines.save(root, state)
            print('Controller', identifier or 'deferred')
            return
        selected = (
            subset(jobs, args.select, dependencies=action in ('start', 'dry-run', 'resources'))
            if args.select
            else None
        )
        cfg = plan['spec']['scheduler']
        if action == 'tick' and (
            not state['automatic']
            or not os.getenv('SLURM_JOB_ID')
            or os.getenv('SLURM_JOB_NAME') != 'uv2-ctl-' + digest(str(root))[:10]
        ):
            return
        if action == 'tick':
            # A launched successor also resolves an interrupted submission.
            state.pop('controller_intent', None)
            if state.get('controller') == os.environ['SLURM_JOB_ID']:
                state.pop('controller')
        if action in ('start', 'resume'):
            state['paused'] = False
            if action == 'start':
                state['automatic'] = args.automatic or cfg['automatic']
                state['active'] = sorted(selected or subset(jobs, plan['spec']['include']))
                state['partitions'] = args.partition
        if action in ('dry-run', 'resources') and (args.automatic or cfg['automatic']):
            state['automatic'] = True  # Include the controller's allocation in the simulation.
        if action == 'recover-json':
            if not plan.get('orchestration', {}).get('evaluation_code'):
                raise ValueError('Bind the evaluation checkout with update-scheduler first')
            recovered = recover_json(jobs, selected if selected is not None else state['active'])
            if recovered:
                dependencies(jobs)
                baselines.save(root, state)
            print('Reopened', len(recovered), *recovered)
            return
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
                        raise ValueError(
                            'Unresolved intent requires absent Slurm records and explicit --reason'
                        )
                    a.update(failure=args.reason, ended=time.time())
                    transition(job, 'planned')
                elif action == 'override':
                    if job['state'] != 'validation_failed' or not args.reason:
                        raise ValueError('Explicit gate override requires --reason and a failed gate')
                    verify(job['result'])
                    job['gate']['override'] = dict(
                        reason=args.reason, time=time.time(), user=os.getenv('USER')
                    )
                    transition(job, 'completed')
                elif job['state'] in (
                    ('infrastructure_failed',)
                    if action == 'retry'
                    else ('cancelled', 'infrastructure_failed', 'failed')
                ):
                    transition(job, 'planned')
                else:
                    raise ValueError(f'Ineligible for {action}: {i}')
                baselines.save(root, state)
        dependencies(jobs)
        if action in ('start', 'reconcile', 'dry-run', 'tick', 'resume', 'resources'):
            live = slurm.discover()
            dry = action in ('dry-run', 'resources')
            report = {}
            actions = schedule(
                plan,
                state,
                live,
                dry=dry,
                partitions=args.partition or state.get('partitions'),
                selected=selected,
                report=report,
            )
            if not dry:
                baselines.save(root, state)
                periodic(plan, state, live)
                record(root, state, report)
            if getattr(args, 'json', False):
                print(json.dumps(dict(**report, actions=actions), indent=2))
            else:
                show(report)
            if dry:
                return
        baselines.save(root, state)
