"""Normalize read-only Slurm responses. Unknown allocations must stay distinct from zero."""

import getpass
import json
import math
import os
import re

# Use explicit widths and delimiters on older clusters without the JSON plugin.
QUEUE_FIELDS = (
    ('JobID', 64),
    ('State', 32),
    ('Partition', 128),
    ('Account', 64),
    ('QOS', 64),
    ('UserName', 64),
    ('NumCPUs', 16),
    ('NumNodes', 16),
    ('NumTasks', 16),
    ('MinMemory', 24),
    ('Reason', 128),
    ('tres-alloc', 512),
    ('tres-per-job', 128),
    ('tres-per-node', 128),
    ('tres-per-task', 128),
    ('Name', 256),
)
QUEUE_FORMAT = ','.join(f'{key}:{width}|' for key, width in QUEUE_FIELDS)[:-1]
UNLIMITED = ('', 'UNLIMITED', 'INFINITE', 'NONE', 'N/A', '(NULL)', '-1')


def fields(line):
    return dict(part.split('=', 1) for part in line.split() if '=' in part)


def number(value, default=None):
    if isinstance(value, dict):
        value = value.get('number') if value.get('set') and not value.get('infinite') else None
    if value is None or str(value).upper() in UNLIMITED:
        return default
    if not str(value).isdigit():
        raise ValueError(f'Invalid Slurm count {value!r}')
    return int(value)


def memory(value):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([KMGTPE]?)B?', str(value).upper())
    if not match:
        raise ValueError(f'Invalid memory {value!r}')
    return math.ceil(float(match[1]) * 1024 ** ('KMGTPE'.index(match[2] or 'M') - 1))


def gpu_counts(value):
    """The generic TRES already includes any typed breakdown. Ignore device indices."""
    counts = {}
    for item in re.sub(r'\([^)]*\)', '', value or '').split(','):
        if not re.match(r'^(?:gres[/:])?gpu[:=]', item):
            continue
        match = re.fullmatch(r'(?:gres[/:])?gpu(?::([^:=]+))?[:=](\d+)', item)
        if not match:
            raise ValueError('Incomplete GPU information')
        key = (match[1] or '').lower()
        counts[key] = counts.get(key, 0) + int(match[2])
    return counts


def gpu_count(value):
    counts = gpu_counts(value)
    return counts.get('', sum(counts.values()))


def limits(tres, jobs='', submit=''):
    cap = {}
    for key, val in [('jobs', jobs), ('submit', submit)]:
        if number(val) is not None:
            cap[key] = number(val)
    if tres.upper() in UNLIMITED:
        return cap
    for pair in tres.split(','):
        key, val = pair.split('=', 1)
        if not val or val.endswith('+'):
            raise ValueError('Truncated TRES')
        if val.upper() in UNLIMITED:
            continue
        if key == 'mem':
            cap['memory_mb'] = memory(val)
        elif key in ('cpu', 'gres/gpu', 'node') or key.startswith('gres/gpu:'):
            label = {'cpu': 'cpus', 'gres/gpu': 'gpus'}.get(key, key.removeprefix('gres/').lower())
            cap[label] = number(val)
    return cap


def array_size(value):
    total = 0
    for task in value.strip('[]').split('%')[0].split(','):
        match = re.fullmatch(r'(\d+)(?:-(\d+)(?::(\d+))?)?', task)
        if not match or int(match[2] or match[1]) < int(match[1]) or match[3] == '0':
            raise ValueError('Incomplete job array')
        total += 1 + (int(match[2] or match[1]) - int(match[1])) // int(match[3] or 1)
    return total


def text_job(line):
    columns = line.split('|', len(QUEUE_FIELDS) - 1)
    if len(columns) != len(QUEUE_FIELDS) or any(
        len(col.strip()) >= width for col, (_, width) in zip(columns[:-1], QUEUE_FIELDS[:-1], strict=True)
    ):
        raise ValueError('Truncated squeue row')
    i, state, part, account, qos, user, cpu, nodes, tasks, mem, reason, tres, job, node, task, name = (
        col.strip() for col in columns
    )
    row = dict(
        job_id=i,
        name=name,
        job_state=state,
        partition=part,
        account=account,
        qos=qos,
        user_name=user,
        cpus=cpu,
        node_count=nodes,
        tasks=tasks,
        state_reason=reason,
        tres_req_str=tres,
        tres_per_job=job,
        tres_per_node=node,
        tres_per_task=task,
    )
    if mem.upper() not in UNLIMITED:
        row['memory_per_cpu' if mem.endswith('c') else 'memory_per_node'] = memory(mem.rstrip('cn'))
    return row


def queue_job(row):
    state = row['job_state']
    if isinstance(state, list):
        state = state[0]
    i = str(row['job_id'])
    array = row.get('array_task_string')
    if array:
        i = f'{number(row.get("array_job_id"), i)}_[{array}]'
    elif number(row.get('array_task_id')) is not None and number(row.get('array_job_id')):
        i = f'{number(row["array_job_id"])}_{number(row["array_task_id"])}'
    count = array_size(i.split('_', 1)[1]) if '_[' in i else 1
    if not re.fullmatch(r'\d+(?:_(?:\d+|\[.+\])|\+\d+)?', i):
        raise ValueError('Invalid job identity')
    owner = row.get('user_name')
    if not owner and row.get('user_id') is not None:
        owner = getpass.getuser() if os.getuid() == number(row['user_id']) else f'uid-{row["user_id"]}'
    job = dict(
        id=i,
        name=row['name'],
        state=state,
        user=owner,
        partition=row['partition'],
        account=row['account'],
        qos=row['qos'],
        jobs=count,
        reason=row.get('state_reason') or '',
        held=row.get('hold', False),
    )
    # Preserve submission counts but never reserve hardware for clearly
    # ineligible requests, even if Slurm omits their resource fields.
    if not owner or not job['partition']:
        raise ValueError('Incomplete queue identity')
    invalid = state == 'PENDING' and (
        job['held']
        or job['reason']
        in {
            'PartitionConfig',
            'Dependency',
            'DependencyNeverSatisfied',
            'JobHeldUser',
            'JobHeldAdmin',
            'InvalidAccount',
            'InvalidQOS',
        }
    )
    if not invalid and any(
        not val or val.endswith('+')
        for val in (state, job['partition'], job['account'], job['qos'], job['user'])
    ):
        raise ValueError('Incomplete queue identity')
    try:
        return dict(job, **job_resources(row, state))
    except (TypeError, ValueError):
        if invalid:
            return dict(job, cpus=None, memory_mb=None, gpus=None, node=1)
        raise


def job_resources(row, state):
    allocated = row.get('tres_alloc_str') if state != 'PENDING' else ''
    requested = row.get('tres_req_str') or ''
    tres = allocated or requested
    totals = limits(tres)
    cpus = totals.get('cpus') or number(row.get('cpus'))
    nodes = totals.get('node') or number(row.get('node_count'), 1) or 1
    mem = totals.get('memory_mb') or number(row.get('memory_per_node'), 0) * nodes
    if not mem and cpus:
        mem = number(row.get('memory_per_cpu'), 0) * cpus
    # Prefer actual allocation, then the total request. TRES per task and
    # per node are alternative descriptions of that same request.
    gpus = gpu_count(allocated) or gpu_count(requested) or gpu_count(row.get('tres_per_job'))
    gpus = gpus or gpu_count(row.get('tres_per_node')) * nodes
    per_task = gpu_count(row.get('tres_per_task'))
    if not gpus and per_task:
        tasks = number(row.get('tasks') or row.get('num_tasks'))
        gpus = per_task * tasks if tasks else None
    if not gpus and not per_task and not totals:
        gpus = None
    typed = gpu_counts(tres)
    typed.pop('', None)
    if sum(typed.values()) != gpus:
        typed.clear()
    return dict(cpus=cpus, gpus=gpus, memory_mb=mem or None, node=nodes, gpu_types=typed)


def queue_rows(lines, *, structured):
    if structured:
        data = json.loads('\n'.join(lines))
        if data.get('errors') or not isinstance(data['jobs'], list):
            raise ValueError('Invalid squeue response')
        rows = data['jobs']
    else:
        rows = map(text_job, lines)
    result = [queue_job(row) for row in rows]
    if len({j['id'] for j in result}) != len(result):
        raise ValueError('Duplicate queue identities')
    return result


def node(name, partition, state, row):
    data = dict(name=name, partition=partition, state=state.lower(), hardware=row.get('Gres', ''))
    # Both sinfo and scontrol must agree that the node is operational.
    if data['state'] not in ('idle', 'mix', 'mixed', 'alloc', 'allocated') or (
        'State' in row and row['State'] not in ('IDLE', 'MIXED', 'ALLOCATED')
    ):
        return dict(data, state='unavailable')
    try:
        cfg = limits(row.get('CfgTRES', ''))
        alloc = limits(row.get('AllocTRES', ''))
        cpu = min(int(row['CPUTot']), int(row.get('CPUEfctv', row['CPUTot'])), cfg.get('cpus', math.inf))
        mem = min(int(row['RealMemory']) - int(row.get('MemSpecLimit', 0)), cfg.get('memory_mb', math.inf))
        total_gpu = gpu_count(row.get('CfgTRES')) or gpu_count(row.get('Gres'))
        gpu = max(gpu_count(row.get(k)) for k in ('AllocTRES', 'GresUsed'))
        totals = dict(cpus=cpu, gpus=total_gpu, memory_mb=mem)
        data.update(
            total=totals,
            allocated_gpus=gpu,
            cpus=cpu - max(int(row['CPUAlloc']), alloc.get('cpus', 0)),
            memory_mb=mem - max(int(row['AllocMem']), alloc.get('memory_mb', 0)),
            gpus=total_gpu - gpu,
        )
        if not total_gpu or not (
            'gpu:' in row.get('GresUsed', '')
            or 'gres/gpu' in row.get('AllocTRES', '')
            or (
                'AllocTRES' in row
                and row['AllocTRES'].upper() not in ('N/A', 'UNKNOWN', '(NULL)')
                and (data['state'] == 'idle' or ('gres/gpu' in row.get('CfgTRES', '') and bool(alloc)))
            )
        ):
            data['gpus'] = None
        if any(data[k] is not None and not 0 <= data[k] <= n for k, n in totals.items()):
            raise ValueError('Inconsistent node allocations')
    except (KeyError, TypeError, ValueError) as exc:
        data['error'] = f'{name} missing or invalid {exc}'
    return data
