"""The host controller only needs the standard library, even with container training."""

import fcntl
import fnmatch
import json
from contextlib import contextmanager
from pathlib import Path

from utils.artifacts import atomic_json, file_sha256 as sha, json_digest as digest

REPO = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def write(path, data, *, freeze=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, data, freeze=freeze, newline=False)


@contextmanager
def locked(root):
    with (root / '.controller.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def subset(jobs, patterns, *, dependencies=True):
    selected = set()
    for pattern in patterns:
        matches = {
            i
            for i, j in jobs.items()
            if fnmatch.fnmatchcase(i, pattern) or fnmatch.fnmatchcase(j['family'], pattern)
        }
        if not matches:
            raise ValueError(f'Unknown experiment or family {pattern}')
        selected.update(matches)
    if dependencies:
        todo = list(selected)
        while todo:
            new = set(jobs[todo.pop()]['depends']) - selected
            todo.extend(new)
            selected.update(new)
    return selected


def planned(root, jobs, now):
    return {i: dict(**job, output=str(root / i), attempts=[], completed_steps=0, state='planned', updated=now)
            for i, job in jobs.items()}


def matches_graph(section, spec):
    jobs = section['jobs']
    return (jobs.keys() == spec['jobs'].keys() and set(section['active']) <= jobs.keys()
            and all(jobs[i].get(k) == v for i, job in spec['jobs'].items() for k, v in job.items()))


def install_extension(path, plan, state, spec):
    """Bind an optional graph while the paused controller holds the manifest lock."""
    from unified_v2.policy import FILE, history
    import time

    audit = history(plan, path.parent / FILE)
    if not state['paused'] or not audit or any(audit[-1][k] != v for k, v in spec['binding'].items()):
        raise ValueError('Pause submissions and bind this scheduler before installing')
    if not path.exists():
        write(path, spec, freeze=True)
    return dict(sha256=digest(spec), active=[], jobs=planned(path.parent, spec['jobs'], time.time()))


def join_extension(state, extra, spec):
    rows = extra['jobs']
    if (spec['parent'] != state['plan_sha256'] or digest(spec) != extra['sha256']
            or rows.keys() & state['jobs'].keys() or not matches_graph(extra, spec)):
        raise ValueError('Extension identity or manifest changed')
    state['jobs'].update(rows)
    state['active'] = sorted(set(state['active']) | set(extra['active']))


def load(root):
    state = read(root / 'manifest.json')
    plan = read(root / 'plan.json')
    if str(root) != plan['root'] or digest(plan) != state['plan_sha256']:
        raise ValueError('Changed pipeline plan or root')
    if not matches_graph(state, plan):
        raise ValueError('Manifest differs from the frozen experiment graph')
    return plan, state
