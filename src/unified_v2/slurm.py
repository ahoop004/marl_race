"""Read-only discovery and single-node placement. No Slurm bindings on the container side."""

import getpass
import math
import statistics
import subprocess
import time
from datetime import datetime

from unified_v2.slurm_data import QUEUE_FORMAT, fields, limits, node, number, queue_rows
from unified_v2.slurm_data import gpu_count as gpu_count
from unified_v2.state import digest

ACTIVE = {'submitting', 'submitted', 'running', 'cancelling'}
PHYSICAL = ('cpus', 'gpus', 'memory_mb')
RESOURCES = (*PHYSICAL, 'jobs')
ALLOCATED = {'RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'RESIZING'}
PARSE_ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError)


def query(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.PIPE, timeout=20).splitlines()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def seconds(start, end):
    try:
        return max(0, (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())
    except ValueError:
        return None


def accounting(result):
    user = result['user']
    qos = query(
        'sacctmgr',
        '-nP',
        'show',
        'qos',
        'format=Name,MaxTRESPU,MaxJobsPU,GrpTRES,GrpJobs,MaxTRES,MaxSubmitJobsPU,GrpSubmitJobs,'
        'MaxTRESPA,MaxJobsPA,MaxSubmitJobsPA,MaxTRESPN,MinTRES',
    )
    assoc = query(
        'sacctmgr',
        '-nP',
        'show',
        'assoc',
        'format=Account,Partition,QOS,GrpTRES,GrpJobs,MaxTRES,MaxJobs,MaxSubmitJobs,GrpSubmitJobs,User,ParentName',
    )
    history = query(
        'sacct',
        '-nPX',
        '-S',
        'now-7days',
        '-u',
        user,
        '-o',
        'JobIDRaw,JobName%100,Partition,State,Submit,Start,ElapsedRaw,AllocTRES,TotalCPU,MaxRSS',
    )
    result.update(accounting_known=history is not None, limited=not (qos and assoc) or history is None)
    try:
        for line in qos or []:
            name, pu, n, group, total, job, submit, group_submit, pa, na, sa, pn, minimum = line.split('|')
            result['qos'][name] = limits(pu, n, submit)
            result['groups'][name] = limits(group, total, group_submit)
            result['qos_account'][name] = limits(pa, na, sa)
            result['qos_job'][name] = [limits(job), limits(pn)]
            result['minimum'][name] = limits(minimum)
        for line in assoc or []:
            account, p, q, group, n, job, jobs, submit, group_submit, owner, parent = line.split('|')
            if owner and owner != user:
                continue
            if not owner and parent:
                result['parents'][account] = parent
            result['assoc'].append(
                dict(
                    account=account,
                    partition=p,
                    qos=q.split(',') if q else [],
                    user=owner,
                    limits=limits(group, n, group_submit),
                    per_job=limits(job),
                    per_user=limits('', jobs, submit),
                )
            )
    except PARSE_ERRORS:
        result['limit_error'] = 'Incomplete Slurm limits'
    for line in history or []:
        try:
            i, rest = line.split('|', 1)
            name, p, state, submit, start, elapsed, allocation, cpu, rss = rest.rsplit('|', 8)
            result['history'].append(
                dict(
                    id=i,
                    name=name,
                    partition=p,
                    state=state.split()[0].rstrip('+'),
                    delay=seconds(submit, start),
                    elapsed=elapsed,
                    allocation=allocation,
                    total_cpu=cpu,
                    peak_rss=rss,
                )
            )
        except PARSE_ERRORS:
            result.update(accounting_known=False, limited=True)


def snapshot(result):
    """Read the queue first so a running job is reflected in the later node snapshot."""
    result.update(snapshot_at=time.time(), queue_known=False, queue=[], nodes=[], partitions={}, errors=[])
    queue = query('squeue', '--all', '--array', '--json')
    structured = queue is not None
    if not structured:
        queue = query('squeue', '--all', '--array', '-h', '-O', QUEUE_FORMAT)
    if queue is not None:
        try:
            result['queue'] = queue_rows(queue, structured=structured)
            result['queue_known'] = True
        except PARSE_ERRORS:
            result['errors'].append('Incomplete squeue data')
    else:
        result['errors'].append('Queue inspection failed')
    info = query('sinfo', '-Nh', '-o', '%N|%P|%t')
    rows = query('scontrol', 'show', 'nodes', '-o', '-d')
    parts = query('scontrol', 'show', 'partition', '-o')
    try:
        details = {f['NodeName']: f for f in map(fields, rows or [])}
        seen = set()
        for line in info or []:
            name, partition, state = line.split('|')
            p = partition.rstrip('*')
            if (name, p) not in seen:
                result['nodes'].append(node(name, p, state, details.get(name, {})))
                seen.add((name, p))
        result['partitions'] = {f['PartitionName']: f for f in map(fields, parts or [])}
    except PARSE_ERRORS:
        result['errors'].append('Incomplete Slurm inventory')
    if not (info and rows and parts):
        result['errors'].append('Node or partition discovery failed')
    return result


def discover():
    result = dict(
        user=getpass.getuser(),
        history=[],
        qos={},
        groups={},
        assoc=[],
        parents={},
        qos_job={},
        qos_account={},
        minimum={},
    )
    accounting(result)
    snapshot(result)
    running = [
        j['id']
        for j in result['queue']
        if j['user'] == result['user']
        and j['state'] == 'RUNNING'
        and j['name'].startswith('uv2-')
        and j['id'].isdigit()
    ]
    if running:
        result['usage'] = query(
            'sstat', '-anP', '-j', ','.join(running), '-o', 'JobID,AveCPU,MaxRSS,TRESUsageInAve'
        )
    return result


def support_profile(config, kind):
    label = 'evaluation' if kind in ('evaluate', 'selector') else kind
    layout = config['support'][label]
    p = layout['partition']
    part = config['partitions'][p]
    workers = layout.get('workers', 0)
    if (
        layout['cpus'] < 1 + workers
        or layout['cpus'] > part['node']['cpus']
        or layout['memory_mb'] < 1
        or layout.get('gpus', 0)
        or (label == 'evaluation' and workers not in (1, 2, 4, 8))
    ):
        raise ValueError(f'Invalid CPU support profile for {label}')
    return dict(
        name='CPU-' + label,
        partition=p,
        account=part['account'],
        qos=part['qos'],
        cpus=layout['cpus'],
        gpus=0,
        jobs=1,
        collectors=0,
        workers=workers,
        envs=0,
        memory_mb=layout['memory_mb'],
        hardware='cpu',
        backend=kind,
    )


def controller_profile(config):
    profile = support_profile(config, 'controller')
    if config.get('queue_controller') and (
        profile['partition'] != 'main'
        or profile['cpus'] != 1
        or profile['gpus'] != 0
        or profile['memory_mb'] != 1024
        or profile['workers'] != 0
    ):
        raise ValueError('Only the 1-CPU, 1024-MiB main controller may queue independently')
    return profile


def validate_settings(config):
    controller_profile(config)
    for kind in ('pin', 'bank', 'evaluation', 'analysis'):
        support_profile(config, kind)
    if (
        config['submissions_per_cycle'] < 1
        or config['max_snapshot_seconds'] <= 0
        or min(
            config[k] for k in ('memory_margin', 'completion_tolerance', 'discovery_retries', 'retry_seconds')
        )
        < 0
    ):
        raise ValueError('Invalid scheduler limits')
    for p, part in config['partitions'].items():
        if (
            part['competition'] not in ('reserve', 'defer_gpu', 'ignore')
            or part['submissions_per_cycle'] < 1
            or part['ceiling']['jobs'] < 1
            or min(*part['ceiling'].values(), *part['floor'].values()) < 0
        ):
            raise ValueError(f'Invalid scheduler limits for {p}')


def profiles(plan, job, partition):
    spec = plan['spec']
    config = spec['scheduler']
    part = config['partitions'][partition]
    if job['kind'] != 'train':
        profile = support_profile(config, job['kind'])
        if profile['partition'] == partition:
            yield profile
        return
    gpu = int(part['node']['gpus'] > 0)
    device = 'GPU' if gpu else 'CPU'
    for name, layout in config['profiles'].items():
        label = device + '-' + name
        if not config['dynamic'] and label != config['static'][partition]:
            continue
        slots = spec['hierarchy']['envs'] if 'method' in job else plan['ll_slots']
        cpus, collectors = layout['cpus'], layout['collectors']
        workers = spec['evaluation']['workers']
        if workers == 'auto':
            workers = layout['workers']
        if spec['evaluation']['traces'] and job['kind'] == 'train':
            workers = 1
        if workers == 8 and name == 'medium':
            # Optional evaluation-heavy layout reserves two more CPU slots.
            cpus = max(cpus, collectors + workers + 2)
        if (
            workers not in (1, 2, 4, 8)
            or min(collectors, cpus, layout['memory_mb']) < 1
            or slots % collectors
        ):
            raise ValueError(f'Invalid profile {label}')
        if cpus > part['node']['cpus'] or collectors + workers + 2 > cpus:
            continue
        yield dict(
            name=label,
            partition=partition,
            account=part['account'],
            qos=part['qos'],
            cpus=cpus,
            gpus=gpu,
            jobs=1,
            collectors=collectors,
            workers=workers,
            envs=slots // collectors if collectors else 0,
            memory_mb=layout['memory_mb'],
            hardware=part['node']['hardware'],
            backend='process' if collectors else job['kind'],
        )


def workload(plan, job, profile):
    return digest(
        [
            plan['code'],
            plan['preset_sha256'],
            job['family'],
            job.get('method'),
            job.get('choices'),
            job.get('k'),
            profile['name'],
            profile['hardware'],
            profile['workers'],
            profile['backend'],
        ]
    )


def wall_seconds(value):
    days, _, clock = value.rpartition('-')
    hours, minutes, secs = map(int, clock.split(':'))
    return (int(days or 0) * 24 + hours) * 3600 + minutes * 60 + secs


def ledger(live, requests):
    """Merge by Slurm identity, keeping unresolved submission intents as commitments."""
    queued = {r['id']: r for r in live['queue'] if r['user'] == live['user']}
    pipeline = []
    for request in requests:
        row = queued.pop(request.get('id'), {})
        resources = {k: max(request[k], row.get(k) or 0) for k in RESOURCES}
        pipeline.append({**request, **row, **resources, 'pipeline': True, 'user': live['user']})
    return pipeline + list(queued.values()) + [r for r in live['queue'] if r['user'] != live['user']]


def usage(rows, key):
    if key == 'jobs':
        return sum(r['jobs'] for r in rows)
    return sum(r['jobs'] * r.get(key, 1 if key == 'node' else 0) for r in rows)


def totals(rows):
    return {k: usage(rows, k) if all(r.get(k) is not None for r in rows) else None for k in RESOURCES}


def belongs(row, partition):
    return partition in row['partition'].split(',')


def eligible(config, live, job):
    if job.get('state') != 'PENDING' or job.get('held') or job.get('reason') not in config['pending_reasons']:
        return False
    # Compare to *installed* capacity. Being too big for today's free
    # resources is exactly what a legitimate waiting job looks like.
    count = job.get('node', 1)
    if not (job.get('cpus') or job.get('gpus')) or count < 1:
        return False
    for p in job['partition'].split(','):
        nodes = [n['total'] for n in live['nodes'] if n['partition'] == p and 'total' in n]
        if not nodes and p not in config['partitions']:
            return True
        if count > len(nodes):
            continue
        if count == 1 and any(all((job.get(k) or 0) <= n[k] for k in PHYSICAL) for n in nodes):
            return True
        if count > 1 and all(
            (job.get(k) or 0) <= sum(sorted(n[k] for n in nodes)[-count:]) for k in PHYSICAL
        ):
            return True
    return False


def ancestry(live, account):
    names = set()
    while account and account not in names:
        names.add(account)
        account = live['parents'].get(account)
    return names


def partition_qos(live, p):
    part = live['partitions'].get(p, {})
    return part.get('QoS', part.get('QOS'))


def applicable_qos(live, p, qos):
    extra = partition_qos(live, p)
    yield qos
    if extra in live['qos'] and extra != qos:
        yield extra


def restrictions(config, live, p, rows):
    """Yield independent limits with the exact population charged to each."""
    part = config['partitions'][p]
    account, qos = part['account'], part['qos']
    mine = [r for r in rows if r['user'] == live['user']]
    by_account = [r for r in mine if r['account'] == account]
    by_qos = [r for r in rows if r['qos'] == qos]
    user_qos = [r for r in by_qos if r['user'] == live['user']]
    yield 'Account', config['accounts'][account], by_account
    yield (
        'Account group',
        config.get('account_groups', {}).get(account, {}),
        [r for r in rows if r['account'] == account],
    )
    yield 'QoS', config['qos'][qos], user_qos
    yield 'QoS group', config.get('qos_groups', {}).get(qos, {}), by_qos
    for q in applicable_qos(live, p, qos):
        charged = [
            r
            for r in rows
            if r['qos'] == q or any(partition_qos(live, name) == q for name in r['partition'].split(','))
        ]
        yield 'QoS per user', live['qos'].get(q, {}), [r for r in charged if r['user'] == live['user']]
        yield 'QoS group', live['groups'].get(q, {}), charged
        yield 'QoS account', live['qos_account'].get(q, {}), [r for r in charged if r['account'] == account]
        for cap in live['qos_job'].get(q, []):
            yield 'QoS per job', cap, []
    accounts = ancestry(live, account)
    for a in live['assoc']:
        if a['partition'] not in ('', p) or a['account'] not in accounts:
            continue
        if a['user'] and a['account'] != account:
            continue
        scope = [
            r
            for r in (mine if a['user'] else rows)
            if (not a['partition'] or belongs(r, p)) and a['account'] in ancestry(live, r['account'])
        ]
        yield 'Association group', a['limits'], scope
        yield 'Association per job', a['per_job'], []
        yield 'Association per user', a['per_user'], [r for r in scope if r['user'] == live['user']]
    partition = live['partitions'][p]
    for field, key in [('MaxCPUsPerNode', 'cpus'), ('MaxMemPerNode', 'memory_mb')]:
        value = number(partition.get(field))
        if value is not None and (value or key != 'memory_mb'):
            yield 'Partition per node', {key: value}, []


def fresh(config, live):
    return 0 <= time.time() - live.get('snapshot_at', 0) <= config['max_snapshot_seconds']


def access(config, live, p):
    part = config['partitions'][p]
    partition = live['partitions'].get(p, {})
    if not live['queue_known']:
        return 'Unavailable resource information (queue inspection failed)'
    if live['errors'] or live.get('limit_error'):
        return 'Unavailable resource information (' + ', '.join(live['errors'] or [live['limit_error']]) + ')'
    if not fresh(config, live):
        return 'Unavailable resource information (stale snapshot)'
    if not partition.get('State'):
        return 'Unavailable resource information (missing partition)'
    if partition['State'] != 'UP':
        return 'Partition unavailable'
    try:
        if number(partition.get('MinNodes'), 1) > 1 or number(partition.get('MaxNodes'), 1) < 1:
            return 'Partition disallows single-node jobs'
    except ValueError:
        return 'Unavailable partition node limit'
    for key, value in [('Accounts', part['account']), ('Qos', part['qos'])]:
        allowed = partition.get('Allow' + key, 'ALL')
        denied = partition.get('Deny' + key, '')
        if value in denied.split(',') or (allowed != 'ALL' and value not in allowed.split(',')):
            return f'Partition {key} restriction'
    users = [a for a in live['assoc'] if a['user']]
    matches = [a for a in users if part['account'] == a['account'] and a['partition'] in ('', p)]
    if any(a['partition'] for a in matches):
        matches = [a for a in matches if a['partition']]
    if live['assoc'] and not any(not a['qos'] or part['qos'] in a['qos'] for a in matches):
        return 'Association or QoS restriction'


def best_node(nodes, row):
    fits = (n for n in nodes if all(n[k] >= row[k] for k in PHYSICAL))
    return min(fits, key=lambda n: (n['cpus'], n['memory_mb'], n['name']), default=None)


def resources(config, live, requests, p):
    """Build a fresh virtual node pool. Never mutate the live inventory during a simulation."""
    return _resources(config, live, requests, p, queue_controller=False)


def controller_admission(config, live, requests):
    # No caller-supplied worker profile can opt in to controller admission.
    profile = controller_profile(config)
    p = profile['partition']
    info = _resources(config, live, requests, p, queue_controller=config.get('queue_controller', False))
    if not info['error']:
        limit = live['partitions'][p].get('MaxTime', 'UNLIMITED')
        try:
            if limit != 'UNLIMITED' and wall_seconds(limit) < 300:
                return 'Partition cannot run a five-minute controller'
        except ValueError:
            return 'Unavailable partition time limit'
    return placement(live, profile, info)[1]


def _resources(config, live, requests, p, *, queue_controller):
    part = config['partitions'][p]
    rows = ledger(live, requests)
    local = [r for r in rows if belongs(r, p)]
    pipeline = [r for r in local if r.get('pipeline')]
    outside = [r for r in local if not r.get('pipeline') and r['state'] in ALLOCATED]
    pending = {r['id']: r for r in rows if not r.get('pipeline') and eligible(config, live, r)}
    competing = [r for r in pending.values() if belongs(r, p) and r['user'] != live['user']]
    reserve_external = not queue_controller and part['competition'] != 'ignore'
    applied = competing if reserve_external else []
    result = dict(
        partition=p,
        competition=part['competition'],
        ceiling=part['ceiling'],
        pending_applied=totals(applied) if live['queue_known'] else None,
        available=None,
        pipeline=totals(pipeline),
        external=totals(outside) if live['queue_known'] else None,
        floor=part['floor'],
        pending=totals(competing) if live['queue_known'] else None,
        headroom=None,
        reasons={},
        nodes=[],
    )
    result['error'] = access(config, live, p)
    if result['error']:
        return result
    nodes = [
        n.copy()
        for n in live['nodes']
        if n['partition'] == p
        and n['state'] in ('idle', 'mix', 'mixed', 'alloc', 'allocated')
        and n['name'] not in part.get('exclude', [])
    ]
    if not nodes or (part.get('single_node') and len(nodes) != 1):
        result['error'] = 'Unavailable resource information (no unambiguous operational node pool)'
        return result
    for n in nodes:
        if not part['node']['gpus']:
            n['gpus'] = 0
        missing = [k for k in PHYSICAL if n.get(k) is None]
        if n.get('error') or missing:
            detail = n.get('error') or f'{n["name"]} unknown {", ".join(missing)} allocation'
            result['error'] = f'Unavailable resource information ({detail})'
            return result
    available = {k: sum(n[k] for n in nodes) for k in PHYSICAL}
    result.update(available=available, nodes=nodes)
    headroom = {}

    def constrain(k, value, reason):
        if k not in headroom or value < headroom[k]:
            headroom[k] = value
            result['reasons'][k] = reason

    if queue_controller:
        # Slurm may queue this job. Check installed capacity on an operational
        # node and all Slurm restrictions, even when no hardware is idle.
        if any('total' not in n for n in nodes):
            result['error'] = 'Unavailable controller node capacity'
            return result
        result['nodes'] = [dict(n, **n['total']) for n in nodes]
    else:
        # Only pending or unconfirmed commitments consume additional physical
        # capacity. Running allocations are already in CPUAlloc/AllocTRES/AllocMem.
        free = available.copy()
        names = {n['name'] for n in nodes}
        for r in rows:
            if not r.get('pipeline') or r.get('state') in ALLOCATED:
                continue
            if not belongs(r, p) and r.get('capacity_node') not in names:
                continue
            target = best_node(nodes, r)
            for k in PHYSICAL:
                free[k] -= r[k]
                if target:
                    target[k] -= r[k]
            if target is None:
                nodes.clear()
        for r in applied:
            for k in PHYSICAL:
                free[k] -= r['jobs'] * (r.get(k) or 0)
        for k, label in zip(PHYSICAL, ('CPU reserve', 'GPU reserve', 'memory'), strict=True):
            constrain(k, free[k] - part['floor'][k], 'Insufficient remaining ' + label)
        for k, value in part['ceiling'].items():
            constrain(
                k,
                value - result['pipeline'][k],
                'Pipeline concurrency ceiling' if k == 'jobs' else f'Pipeline {k} ceiling',
            )
        if part['competition'] == 'defer_gpu' and any(
            r.get('gpus') is None or r['gpus'] > 0 for r in competing
        ):
            headroom['gpus'] = 0
            result['reasons']['gpus'] = 'Competing reserved-partition GPU workload'
    try:
        for label, cap, scope in restrictions(config, live, p, rows):
            if not cap:
                continue
            # Submission limits below still count every submitted job. Pending
            # external demand on general partitions has no allocation yet.
            active = [
                r
                for r in scope
                if r.get('pipeline')
                or r['state'] != 'PENDING'
                or (r['id'] in pending and (r['user'] == live['user'] or reserve_external))
            ]
            for k, limit in cap.items():
                if k.startswith('gpu:'):
                    if k[4:] != part['node']['hardware'].lower():
                        continue
                    # Known allocations of other GPU types do not use this quota.
                    # Untyped requests count conservatively against the matching cap.
                    if all(r.get('gpus') is not None for r in active):
                        used = sum(
                            r['jobs']
                            * r.get('gpu_types', {}).get(k[4:], 0 if r.get('gpu_types') else r['gpus'])
                            for r in active
                        )
                        constrain('gpus', limit - used, f'{label} {k} restriction')
                        continue
                    k = 'gpus'
                if k == 'submit':
                    constrain('jobs', limit - usage(scope, 'jobs'), label + ' submission restriction')
                elif any(r.get(k) is None for r in active) and k != 'node':
                    constrain(k, 0, f'Unavailable {label} {k} usage')
                else:
                    constrain(k, limit - usage(active, k), f'{label} {k} restriction')
    except PARSE_ERRORS:
        result['error'] = 'Unavailable resource information (invalid limits)'
        return result
    result['headroom'] = {k: max(0, v) for k, v in headroom.items()}
    return result


def placement(live, profile, info):
    if info['error']:
        return None, info['error']
    for k in ('jobs', 'gpus', 'cpus', 'memory_mb', 'node'):
        if profile.get(k, 1) > info['headroom'].get(k, math.inf):
            return None, info['reasons'][k]
    minima = (live['minimum'].get(q, {}) for q in applicable_qos(live, profile['partition'], profile['qos']))
    for k, value in (item for minimum in minima for item in minimum.items()):
        if k.startswith('gpu:'):
            if k[4:] != profile['hardware'].lower():
                return None, 'QoS GPU type restriction'
            k = 'gpus'
        if profile.get(k, 1 if k == 'node' else 0) < value:
            return None, 'QoS minimum restriction'
    try:
        maximum = number(live['partitions'][profile['partition']].get('MaxMemPerCPU'))
    except ValueError:
        return None, 'Unavailable partition memory limit'
    if maximum and profile['memory_mb'] > maximum * profile['cpus']:
        return None, 'Partition memory per CPU restriction'
    target = best_node(info['nodes'], profile)
    if not target:
        return None, 'No single eligible node fits CPU, GPU and memory request'
    return target['name'], None


def capacity(config, live, requests, profile):
    return placement(live, profile, resources(config, live, requests, profile['partition']))[0] is not None


def choose(plan, job, live, requests, history, partitions=None, *, cycle=None, reasons=None, pools=None):
    config = plan['spec']['scheduler']
    reasons = {} if reasons is None else reasons
    pools = {} if pools is None else pools
    options = []
    for rank, p in enumerate(partitions or config['preference']):
        part = config['partitions'][p]
        layouts = [
            x
            for x in profiles(plan, job, p)
            if not job.get('resume_profile') or job['resume_profile'] == x['name']
        ]
        if not layouts:
            reasons[p] = 'No compatible profile'
            continue
        if cycle and (
            sum(cycle.values()) >= config['submissions_per_cycle']
            or cycle.get(p, 0) >= part['submissions_per_cycle']
        ):
            reasons[p] = 'Submission throttle'
            continue
        if p not in pools or not fresh(config, live):
            pools[p] = resources(config, live, requests, p)
        info = pools[p]
        if info['error']:
            reasons[p] = info['error']
            continue
        delays = [
            r['delay'] for r in live['history'] if r.get('partition') == p and r.get('delay') is not None
        ]
        delay = statistics.median(delays) if delays else 0
        limit = live['partitions'][p].get('MaxTime', 'UNLIMITED')
        for profile in layouts:
            try:
                if limit != 'UNLIMITED' and wall_seconds(limit) < wall_seconds(config['walltime']):
                    profile['walltime'] = limit
            except ValueError:
                reasons[p] = 'Unavailable partition time limit'
                break
            key = workload(plan, job, profile)
            rows = history.get(key, [])
            rates = [r['rate'] for r in rows if r.get('rate', 0) > 0]
            peak = max((r.get('peak_mb', 0) for r in rows), default=0)
            profile['memory_mb'] = max(profile['memory_mb'], math.ceil((1 + config['memory_margin']) * peak))
            target, reason = placement(live, profile, info)
            if reason:
                reasons.setdefault(p, reason)
                continue
            reasons[p] = 'Eligible alternative'
            # Telemetry rate spans full PPO boundaries, including blocking on evaluation.
            rate = statistics.median(rates) if rates else None
            remaining = max(0, job['budget'] - job['completed_steps'])
            runtime = remaining / rate if rate else None
            prediction = delay + runtime if rate else None
            failures = sum(bool(r.get('failed')) for r in rows) / max(1, len(rows))
            profile.update(
                workload=key, rate=rate, queue_s=delay, estimate_s=prediction, capacity_node=target
            )
            # Keep cold starts separate from measured ETAs. Compare GPU hours,
            # CPU hours and reserved memory within the acceptable time window.
            hours = runtime / 3600 if rate else 1
            cost = (profile['gpus'] * hours, profile['cpus'] * hours, profile['memory_mb'] * hours)
            score = prediction * (1 + failures) if rate else None
            options.append((profile, score, (failures, cost, delay, rank)))
    if not options:
        return None
    measured = [o for o in options if o[1] is not None]
    if measured:
        fastest = min(o[1] for o in measured)
        tolerance = config['completion_tolerance']
        options = [o for o in measured if o[1] <= fastest * (1 + tolerance)]
        reason = f'Lowest cost within {tolerance:.0%} of fastest adjusted estimate'
    else:
        reason = 'Conservative initial placement' if job['kind'] == 'train' else 'CPU support profile'
    chosen = min(options, key=lambda o: o[2])[0]
    reasons[chosen['partition']] = reason
    return chosen
