"""Opt-in PPO comparison. The original 107-job graph remains readable by its workers."""

import time
import subprocess
import json
from pathlib import Path

from unified_v2.state import REPO, digest, load, locked, read, write

IDS = ('P1', 'P9', 'P10', 'P11', 'P12')
STRICT = IDS[1:]
FILE = 'baselines-v1.json'


def matrix(plan):
    jobs = {}
    for name in IDS:
        jobs[name] = dict(
            id=name,
            family='generalized' if name == 'P1' else 'strict',
            kind='train',
            depends=['pin'] if name in ('P11', 'P12') else [],
            budget=plan['jobs']['P5']['budget'],
        )
        jobs['eval-' + name] = dict(
            id='eval-' + name, kind='evaluate', family='evaluation', depends=[name], policy=name, budget=0
        )
    # Existing analysis still runs, even if a new baseline fails.
    jobs['comparison'] = dict(
        id='comparison',
        kind='analysis',
        family='analysis',
        budget=0,
        depends=['analysis', *['eval-' + name for name in IDS]],
    )
    return jobs


def build(plan):
    from core.configuration import compose_configuration
    from unified_v2.plan import scenario, validate, check_maps
    from unified_v2.policy import source_hash, execution_repo

    check_maps(plan['base'], execution_repo(plan))
    cl = compose_configuration('scenarios/ppo_p9.yaml')['continual']
    if (
        len(cl['tasks']) != 40
        or {t['bundle'] for t in cl['tasks']} != set(plan['base']['maps']['train'])
        or not cl['gate']['strict']
        or cl['gate']['cap'] is not None
    ):
        raise ValueError('Unexpected strict curriculum')
    jobs = matrix(plan)
    view = dict(plan, curriculum=cl)
    for name, job in jobs.items():
        if name in IDS:
            c = scenario(view, job)
            validate(c)
            job['configuration_hash'] = c['_launch']['configuration_hash']
        else:
            job['configuration_hash'] = digest([job, plan['preset_sha256'], plan['spec']['benchmark']])
    return dict(parent=digest(plan), code=source_hash(REPO), jobs=jobs, curriculum=cl)


def install(root, apply):
    # Compose with container dependencies, bind to the native controller interpreter.
    code = (
        "import json,sys; from pathlib import Path; sys.path.insert(0,'src'); "
        'from unified_v2.baselines import build; from unified_v2.state import read; '
        "print(json.dumps(build(read(Path(sys.argv[1])/'plan.json'))))"
    )
    generated = json.loads(
        subprocess.check_output(
            ['bash', 'scripts/hpc/runtime.sh', 'python', '-c', code, str(root)], cwd=REPO, text=True
        )
    )
    from unified_v2.policy import verify_sources, history, FILE as POLICY

    with locked(root):
        plan, state = load(root)
        binding = verify_sources(plan)
        if generated['parent'] != digest(plan) or binding['execution_repo'] == str(REPO):
            raise ValueError('Use a separate baseline scheduler worktree with the original frozen plan')
        spec = dict(generated, binding=binding)
        if set(plan['jobs']) & spec['jobs'].keys():
            raise ValueError('Baseline job ID collision')
        path = root / FILE
        if path.exists() and read(path) != spec:
            raise ValueError('Conflicting baseline definition')
        if 'baselines' in state:
            expand(plan, state)
            return 'Already installed'
        if apply:
            audit = history(plan, root / POLICY)
            if not state['paused'] or not audit or any(audit[-1][k] != v for k, v in binding.items()):
                raise ValueError('Pause submissions and bind this scheduler before installing')
            if not path.exists():
                write(path, spec, freeze=True)
            state['baselines'] = dict(
                sha256=digest(spec),
                active=[],
                jobs={
                    i: dict(
                        **j,
                        output=str(root / i),
                        attempts=[],
                        completed_steps=0,
                        state='planned',
                        updated=time.time(),
                    )
                    for i, j in spec['jobs'].items()
                },
            )
            write(root / 'manifest.json', state)
        return dict(
            applied=apply,
            jobs=list(spec['jobs']),
            order=spec['curriculum']['fingerprint'],
            gate=spec['curriculum']['gate'],
            binding=binding,
            sha256=digest(spec),
        )


def expand(plan, state):
    """Expose a joint in-memory DAG after the original plan and policy have been checked."""
    extra = state.get('baselines')
    if extra is None:
        return plan
    spec = read(Path(plan['root']) / FILE)
    rows = extra['jobs']
    if (
        spec['parent'] != state['plan_sha256']
        or digest(spec) != extra['sha256']
        or (
            spec['binding']['scheduler_repo'] != str(REPO)
            and spec['binding'].get('scheduler_revision') != '88a64ca73b0344d7f82d38c8e07cce9625fa88b8'
        )
        or set(rows) != set(spec['jobs'])
        or set(rows) & state['jobs'].keys()
        or not set(extra['active']) <= rows.keys()
        or any(rows[i].get(k) != v for i, j in spec['jobs'].items() for k, v in j.items())
    ):
        raise ValueError('Baseline extension identity mismatch')
    state['jobs'].update(rows)
    state['active'] = sorted(set(state['active']) | set(extra['active']))
    from unified_v2.heldout import expand as join

    return join(
        dict(
            plan,
            baseline_repo=spec['binding']['scheduler_repo'],
            jobs={**plan['jobs'], **spec['jobs']},
            curriculum=spec['curriculum'],
            baseline_code=spec['code'],
            baseline_ids=list(rows),
        ),
        state,
    )


def save(root, state):
    # One atomic replacement under the controller lock. Legacy load() sees only its own graph.
    for section in ('heldout', 'baselines'):
        if section not in state:
            continue
        ids = state[section]['jobs'].keys()
        state = dict(
            state,
            jobs={k: v for k, v in state['jobs'].items() if k not in ids},
            active=[i for i in state['active'] if i not in ids],
            **{section: dict(state[section], active=[i for i in state['active'] if i in ids])},
        )
    write(root / 'manifest.json', state)


def outcome(cfg, data, actual, budget):
    names = [t['name'] for t in cfg['tasks']]
    count = data['mastered_count']
    reason = data['stop_reason']
    if (
        data['protocol'] != cfg
        or data['task_order'] != names
        or data['global_steps'] != actual
        or not 0 < actual <= budget
        or not 0 <= count <= len(names)
        or data['mastered_tasks'] != names[:count]
        or data['completed_tasks'] != count
        or len(data['stages']) != count
        or any(s['reason'] != 'mastered' for s in data['stages'])
        or (count == len(names)) != data['complete']
        or (
            reason != 'all_mastered'
            if data['complete']
            else reason != 'global_budget_exhausted'
            or actual != budget
            or data['unfinished_task'] != names[count]
        )
    ):
        raise ValueError('Invalid strict curriculum result')
    return reason
