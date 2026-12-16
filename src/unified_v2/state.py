"""The host controller only needs the standard library, even with container training."""

import fcntl
import fnmatch
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data, *, freeze=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            if freeze:
                temp.chmod(0o444)
                os.link(temp, path)
            else:
                temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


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
