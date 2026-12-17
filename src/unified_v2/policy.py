"""Host-only scheduling overrides. The frozen plan and execution checkout stay immutable."""

import hashlib
import os
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from unified_v2.slurm import validate_settings
from unified_v2.state import REPO, digest, load, locked, read, write

FILE = 'scheduler-policy.json'
OPERATIONAL_FILES = {
    'configs/unified_v2.yaml',
    'scripts/pipeline.py',
    'scripts/hpc/unified_v2.md',
    'src/unified_v2/controller.py',
    'src/unified_v2/policy.py',
    'src/unified_v2/slurm.py',
}
# Admit only the reviewed extension. Never allow arbitrary worker or plan edits.
BASELINE_FILES = {
    'src/unified_v2/' + n + '.py' for n in ('analysis', 'artifacts', 'plan', 'baselines', 'worker', 'heldout')
} | {'src/hierarchical/benchmark.py'}
BASELINE_SHA256 = '9a98bbb5cdb5f83a3961bc7ac141c76d9a3269e29831dca0fb15daa18c699647'
SOURCE_PATHS = ('run.py', 'src', 'scripts', 'configs', 'scenarios', 'maps', 'maps_generated')


def host_python():
    path = Path(sys.executable)
    if sys.version_info < (3, 12) or not path.is_absolute() or not os.access(path, os.X_OK):
        raise ValueError('Use the absolute native host Python 3.12 executable')
    return str(path)


def source_hash(repo):
    """Reproduce launch_experiment.source_code_sha256 without importing training dependencies."""
    h = hashlib.sha256()
    for path in sorted([repo / 'run.py', *(repo / 'src').rglob('*.py')]):
        h.update(path.relative_to(repo).as_posix().encode() + b'\0')
        h.update(path.read_bytes() + b'\0')
    return h.hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', '--no-optional-locks', *args], cwd=repo, text=True).strip()


def execution_repo(plan):
    # check_maps in the original plan requires exactly REPO/maps_generated.
    directory = Path(plan['base']['environment']['map_dir'])
    if not directory.is_absolute() or directory.name != 'maps_generated':
        raise ValueError('Cannot identify frozen execution checkout')
    return directory.parent.resolve()


def verify_sources(plan):
    """Verify the full original hash including the old scheduler, and both checkout identities."""
    execution = execution_repo(plan)
    original = plan['git']['commit']
    if not original or git(execution, 'rev-parse', 'HEAD') != original:
        raise ValueError('Execution checkout differs from original pipeline revision')
    if source_hash(execution) != plan['code']:
        raise ValueError('Frozen execution source hash mismatch')
    for repo in {execution, REPO}:
        if git(repo, 'status', '--porcelain', '--untracked-files=all', '--', *SOURCE_PATHS):
            raise ValueError(f'Uncommitted source or configuration changes in {repo}')
    revision = git(REPO, 'rev-parse', 'HEAD')
    changed = git(REPO, 'diff', '--no-renames', '--name-only', original, revision, '--', *SOURCE_PATHS)
    unexpected = set(changed.splitlines()) - OPERATIONAL_FILES
    if (
        unexpected == BASELINE_FILES
        and digest({path: hashlib.sha256((REPO / path).read_bytes()).hexdigest() for path in BASELINE_FILES})
        == BASELINE_SHA256
    ):
        unexpected.clear()
    if unexpected:
        raise ValueError(f'Non-scheduler source drift: {sorted(unexpected)}')
    preset = read(Path(plan['root']) / 'preset.json')
    if preset['sha256'] != plan['preset_sha256'] or digest(preset['source']) != plan['preset_sha256']:
        raise ValueError('Changed frozen preset')
    baseline = Path(plan['root']) / 'baselines-v1.json'
    if baseline.exists():
        spec = read(baseline)
        repo = Path(spec['binding']['scheduler_repo'])
        if (
            git(repo, 'rev-parse', 'HEAD') != spec['binding']['scheduler_revision']
            or source_hash(repo) != spec['code']
            or git(repo, 'status', '--porcelain', '--untracked-files=all', '--', *SOURCE_PATHS)
        ):
            raise ValueError('Frozen baseline checkout changed')
    return dict(
        original_revision=original,
        scheduler_revision=revision,
        execution_repo=str(execution),
        scheduler_repo=str(REPO),
        host_python=host_python(),
        evaluation_code=source_hash(REPO),
    )


def uses_evaluator(job):
    return job['kind'] in ('evaluate', 'selector') or job['family'] == 'heldout'


def evaluator_hash(plan, job, attempt):
    """Only an audited evaluation attempt may use the separate worker checkout."""
    if 'evaluation_revision' not in attempt:
        return None
    if not uses_evaluator(job):
        raise ValueError('Evaluation checkout cannot run training')
    for entry in reversed(history(plan, Path(plan['root']) / FILE)):
        if (entry['scheduler_revision'] == attempt['evaluation_revision']
                and entry['scheduler_repo'] == str(REPO) and entry.get('evaluation_code')):
            return entry['evaluation_code']
    raise ValueError('Unregistered evaluation checkout')


def operational_settings(spec):
    try:
        cfg = spec['scheduler']
        result = {p: cfg['partitions'][p]['competition'] for p in ('main', 'gpu')}
    except (KeyError, TypeError) as exc:
        raise ValueError('Expected the full Unified V2 configuration') from exc
    if 'queue_controller' in cfg:
        result['queue_controller'] = cfg['queue_controller']
    return result


def effective_spec(original, values):
    """Reconstruct from the original, never merge arbitrary keys from disk."""
    if (
        set(values) - {'main', 'gpu', 'queue_controller'}
        or type(values.get('queue_controller', False)) is not bool
        or any(values.get(p) not in ('ignore', 'reserve') for p in ('main', 'gpu'))
    ):
        raise ValueError('Unsupported scheduler override')
    spec = deepcopy(original)
    cfg = spec['scheduler']
    for p in ('main', 'gpu'):
        cfg['partitions'][p]['competition'] = values[p]
    if 'queue_controller' in values:
        cfg['queue_controller'] = values['queue_controller']
    validate_settings(cfg)
    return spec


def changes(before, after):
    return {
        ('queue_controller' if key == 'queue_controller' else f'partitions.{key}.competition'): dict(
            before=before.get(key), after=after.get(key)
        )
        for key in sorted(before.keys() | after.keys())
        if before.get(key) != after.get(key)
    }


def history(plan, path):
    if not path.exists():
        return []
    data = read(path)
    if data['version'] != 1 or data['plan_sha256'] != digest(plan) or not data['history']:
        raise ValueError('Scheduler policy does not match the frozen plan')
    previous = plan['spec']
    for entry in data['history']:
        current = effective_spec(plan['spec'], entry['settings'])
        if (
            entry['original_revision'] != plan['git']['commit']
            or entry['previous_sha256'] != digest(previous['scheduler'])
            or entry['new_sha256'] != digest(current['scheduler'])
            or entry['changes'] != changes(operational_settings(previous), operational_settings(current))
        ):
            raise ValueError('Invalid scheduler policy history')
        previous = current
    return data['history']


def update(root, candidate, *, apply=False, rollback=False, reason=None):
    """One atomic replacement publishes the complete audit and its active policy together."""
    with locked(root):
        plan, state = load(root)
        binding = verify_sources(plan)
        path = root / FILE
        entries = history(plan, path)
        original = plan['spec']
        before = entries[-1]['settings'] if entries else operational_settings(original)
        if rollback:
            if not entries or entries[-1]['action'] == 'rollback':
                raise ValueError('No pending scheduler update to roll back')
            after = entries[-2]['settings'] if len(entries) > 1 else operational_settings(original)
        else:
            after = operational_settings(candidate)
            if digest(effective_spec(original, after)) != digest(candidate):
                raise ValueError('Only main/gpu competition and queue_controller may change')
        previous = effective_spec(original, before)
        current = effective_spec(original, after)
        action = 'rollback' if rollback else 'update'
        entry = dict(
            **binding,
            action=action,
            timestamp=datetime.now(timezone.utc).isoformat(),
            reason=reason
            or (
                'Restore previous scheduling policy'
                if rollback
                else 'Delegate general partition backfill and controller queuing to Slurm'
            ),
            previous_sha256=digest(previous['scheduler']),
            new_sha256=digest(current['scheduler']),
            settings=after,
            changes=changes(before, after),
        )
        changed = (
            bool(entry['changes']) or not entries or any(entries[-1].get(k) != v for k, v in binding.items())
        )
        if apply and changed:
            if entries and entries[-1]['scheduler_repo'] != binding['scheduler_repo'] and not state['paused']:
                raise ValueError('Pause submissions before switching scheduler worktrees')
            write(path, dict(version=1, plan_sha256=digest(plan), history=[*entries, entry]))
        return dict(entry, changed=changed, applied=apply and changed, plan_sha256=digest(plan))


def for_scheduler(plan):
    """Only host orchestration sees this copy. Workers continue to use state.load."""
    entries = history(plan, Path(plan['root']) / FILE)
    if not entries:
        if execution_repo(plan) != REPO or source_hash(REPO) != plan['code']:
            raise ValueError('Use the original checkout or apply update-scheduler from an isolated worktree')
        return plan
    binding = verify_sources(plan)
    if any(entries[-1].get(k) != v for k, v in binding.items()):
        raise ValueError('Use the recorded scheduler checkout, revision and host interpreter')
    return dict(plan, spec=effective_spec(plan['spec'], entries[-1]['settings']), orchestration=binding)
