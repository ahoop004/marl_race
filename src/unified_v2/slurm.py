"""Read-only discovery and single-node placement. No Slurm bindings on the container side."""

import getpass
import math
import re
import statistics
import subprocess
from datetime import datetime

from unified_v2.state import digest

ACTIVE = {'submitting', 'submitted', 'running', 'cancelling'}
RESOURCES = ('cpus', 'gpus', 'jobs')


def query(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.PIPE, timeout=30).splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


def fields(line):
    return dict(part.split('=', 1) for part in line.split() if '=' in part)


def gpu_count(value):
    return sum(int(x) for x in re.findall(r'(?:^|[,/])gpu(?::[^,:=()]+)?[:=](\d+)(?:\([^)]*\))?(?=,|$)', value))


def limits(tres, jobs=''):
    result = {}
    for k, label in [('cpu', 'cpus'), ('gres/gpu', 'gpus')]:
        match = re.search(r'(?:^|,)' + k + r'=(\d+)', tres)
        if match:
            result[label] = int(match[1])
    if jobs.isdigit():
        result['jobs'] = int(jobs)
    return result


def seconds(start, end):
    try:
        return max(0, (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())
    except ValueError:
        return None


def discover():
    user = getpass.getuser()
    info = query('sinfo', '-Nh', '-o', '%N|%P|%t')
    nodes = query('scontrol', 'show', 'nodes', '-o')
    partitions = query('scontrol', 'show', 'partition', '-o')
    queue = query('squeue', '--array', '-h', '-o', '%i|%j|%T|%P|%a|%q|%C|%b|%u|%V|%S')
    qos = query('sacctmgr', '-nP', 'show', 'qos', 'format=Name,MaxTRESPU,MaxJobsPU,GrpTRES,GrpJobs')
    assoc = query(
        'sacctmgr', '-nP', 'show', 'assoc', f'user={user}', 'format=Account,Partition,QOS,GrpTRES,GrpJobs'
    )
    accounting = query(
        'sacct',
        '-nPX',
        '-S',
        'now-7days',
        '-u',
        user,
        '-o',
        'JobIDRaw,JobName%100,Partition,State,Submit,Start,ElapsedRaw,AllocTRES,TotalCPU,MaxRSS',
    )
    result = dict(
        user=user,
        nodes=[],
        partitions={},
        queue=[],
        history=[],
        qos={},
        groups={},
        assoc=[],
        queue_known=queue is not None,
        accounting_known=accounting is not None,
        limited=not (info and nodes and qos and assoc and partitions) or accounting is None,
    )
    details = {f['NodeName']: f for f in map(fields, nodes or []) if 'NodeName' in f}
    for line in info or []:
        name, partition, state = line.split('|')
        f = details.get(name, {})
        allocated = limits(f.get('AllocTRES', ''))
        result['nodes'].append(
            dict(
                name=name,
                partition=partition.rstrip('*'),
                state=state,
                cpus=int(f.get('CPUTot', 0)) - int(f.get('CPUAlloc', 0)),
                gpus=limits(f.get('CfgTRES', '')).get('gpus', gpu_count(f.get('Gres', '')))
                - allocated.get('gpus', 0),
                memory_mb=int(f.get('RealMemory', 0)) - int(f.get('AllocMem', 0)),
                hardware=f.get('Gres', ''),
                allocated_gpus=allocated.get('gpus', 0),
            )
        )
    for f in map(fields, partitions or []):
        if 'PartitionName' in f:
            result['partitions'][f['PartitionName']] = f
    for line in queue or []:
        # Slurm allows pipes in user-supplied job names.
        i, rest = line.split('|', 1)
        name, state, p, account, q, cpu, gpu, owner, submitted, started = rest.rsplit('|', 9)
        result['queue'].append(
            dict(
                id=i,
                name=name,
                state=state,
                partition=p,
                account=account,
                qos=q,
                cpus=int(cpu),
                gpus=gpu_count(gpu),
                jobs=1,
                user=owner,
                submitted=submitted,
                started=started,
            )
        )
    for line in qos or []:
        name, per_user, n, group, total = line.split('|')[:5]
        result['qos'][name] = limits(per_user, n)
        result['groups'][name] = limits(group, total)
    for line in assoc or []:
        account, p, q, tres, n = line.split('|')[:5]
        result['assoc'].append(
            dict(account=account, partition=p, qos=q.split(',') if q else [], limits=limits(tres, n))
        )
    for line in accounting or []:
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
    running = [
        j['id']
        for j in result['queue']
        if j['user'] == user and j['state'] == 'RUNNING' and j['name'].startswith('uv2-') and j['id'].isdigit()
    ]
    if running:
        result['usage'] = query(
            'sstat', '-anP', '-j', ','.join(running), '-o', 'JobID,AveCPU,MaxRSS,TRESUsageInAve'
        )
    return result


def profiles(plan, job, partition):
    spec = plan['spec']
    config = spec['scheduler']
    part = config['partitions'][partition]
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
        if workers not in (1, 2, 4, 8) or min(collectors, cpus, layout['memory_mb']) < 1 or slots % collectors:
            raise ValueError(f'Invalid profile {label}')
        if cpus > part['node']['cpus'] or collectors + workers + 2 > cpus:
            continue
        if job['kind'] != 'train':
            collectors = 0
            cpus = workers + 1 if job['kind'] in ('selector', 'evaluate') else 2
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


def capacity(config, live, requests, profile):
    p, account, qos = (profile[k] for k in ('partition', 'account', 'qos'))
    part = config['partitions'][p]
    constraints = live['partitions'].get(p, {})
    if live['partitions'] and p not in live['partitions']:
        return False
    if constraints.get('State', 'UP') != 'UP':
        return False
    cpu_cap = constraints.get('MaxCPUsPerNode', 'UNLIMITED')
    if cpu_cap.isdigit() and profile['cpus'] > int(cpu_cap):
        return False
    for key, value in [('AllowAccounts', account), ('AllowQos', qos)]:
        if value in constraints.get(key.replace('Allow', 'Deny'), '').split(','):
            return False
        if constraints.get(key, 'ALL') != 'ALL' and value not in constraints[key].split(','):
            return False
    matches = [
        a
        for a in live['assoc']
        if account == a['account'] and a['partition'] in ('', p) and (not a['qos'] or qos in a['qos'])
    ]
    if live['assoc'] and not matches:
        return False
    known = {j['id'] for j in live['queue']}
    external = [r for r in requests if r.get('id') not in known]
    all_jobs = live['queue'] + external
    own = [r for r in all_jobs if r.get('user', live['user']) == live['user']]

    def fits(rows, cap):
        return all(profile[k] + sum(r[k] for r in rows) <= n for k, n in cap.items())

    usage = [r for r in requests if r['partition'] == p]
    reservation = part['reserve']
    if not fits(usage, {k: n - reservation.get(k, 0) for k, n in part['ceiling'].items()}):
        return False
    account_jobs = [r for r in own if r['account'] == account]
    qos_jobs = [r for r in own if r['qos'] == qos]
    if not (
        fits(account_jobs, config['accounts'][account])
        and fits(qos_jobs, config['qos'][qos])
        and fits(qos_jobs, live['qos'].get(qos, {}))
        and fits([r for r in all_jobs if r['qos'] == qos], live['groups'].get(qos, {}))
        and all(fits(account_jobs, a['limits']) for a in matches)
    ):
        return False
    return True


def wall_seconds(value):
    days, _, clock = value.rpartition('-')
    hours, minutes, secs = map(int, clock.split(':'))
    return (int(days or 0) * 24 + hours) * 3600 + minutes * 60 + secs


def choose(plan, job, live, requests, history, partitions=None):
    config = plan['spec']['scheduler']
    options = []
    for rank, p in enumerate(partitions or config['preference']):
        part = config['partitions'][p]
        delays = [r['delay'] for r in live['history'] if r['partition'] == p and r['delay'] is not None]
        delay = statistics.median(delays) if delays else 0
        layouts = list(profiles(plan, job, p))
        if live['limited'] and config['dynamic'] and not job.get('resume_profile') and layouts:
            layouts = [min(layouts, key=lambda x: (x['cpus'], x['memory_mb']))]
        for profile in layouts:
            limit = live['partitions'].get(p, {}).get('MaxTime', 'UNLIMITED')
            if limit != 'UNLIMITED' and wall_seconds(limit) < wall_seconds(config['walltime']):
                profile['walltime'] = limit
            # Worker RNGs and CUDA state are topology-specific at recovery.
            if job.get('resume_profile') and job['resume_profile'] != profile['name']:
                continue
            key = workload(plan, job, profile)
            rows = history.get(key, [])
            rates = [r['rate'] for r in rows if r.get('rate', 0) > 0]
            peak = max([r.get('peak_mb', 0) for r in rows] or [0])
            profile['memory_mb'] = max(profile['memory_mb'], math.ceil(1.2 * peak))
            if not capacity(config, live, requests, profile):
                continue
            nodes = [
                n
                for n in live['nodes']
                if n['partition'] == p
                and n['state'] in ('idle', 'mix', 'mixed')
                and n['name'] not in part.get('exclude', [])
                and all(n[k] >= profile[k] for k in ('cpus', 'gpus', 'memory_mb'))
            ]
            if live['nodes'] and not nodes:
                continue
            if not live['nodes'] and any(r['partition'] == p and not r.get('controller') for r in requests):
                continue
            node = min(nodes, key=lambda n: n['cpus']) if nodes else None
            rate = statistics.median(rates) if rates else None
            remaining = max(0, job['budget'] - job['completed_steps'])
            prediction = delay + remaining / rate if rate else None
            # A small cost for scarce resources breaks close speed ties. Cold
            # starts favor the smallest layout with room for four evaluators.
            failures = sum(bool(r.get('failed')) for r in rows)
            score = (prediction if prediction is not None else delay + 3600) * (
                1 + 0.002 * profile['cpus'] + 0.05 * profile['gpus'] + failures / max(1, len(rows))
            )
            if profile['gpus'] and job['kind'] != 'train':
                score *= 10
            if not rate and not live['limited'] and profile['workers'] < 4:
                score *= 1.10
            share = sum(r['partition'] == p for r in requests) / part['ceiling']['jobs']
            options.append(
                (
                    (score * (1 + 0.05 * share), rank),
                    dict(
                        profile,
                        workload=key,
                        rate=rate,
                        queue_s=delay,
                        estimate_s=prediction,
                        capacity_node=node['name'] if node else None,
                    ),
                    node,
                )
            )
    if options:
        _, chosen, node = min(options, key=lambda o: o[0])
        if node:
            for k in ('cpus', 'gpus', 'memory_mb'):
                node[k] -= chosen[k]
        return chosen
