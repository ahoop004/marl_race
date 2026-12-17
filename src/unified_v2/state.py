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


def load(root):
    state = read(root / 'manifest.json')
    plan = read(root / 'plan.json')
    if str(root) != plan['root'] or digest(plan) != state['plan_sha256']:
        raise ValueError('Changed pipeline plan or root')
    jobs = state['jobs']
    if (
        jobs.keys() != plan['jobs'].keys()
        or any(jobs[i].get(k) != v for i, j in plan['jobs'].items() for k, v in j.items())
        or not set(state['active']) <= jobs.keys()
    ):
        raise ValueError('Manifest differs from the frozen experiment graph')
    return plan, state
