"""Manage a single frozen V2 plan. Slurm calls stay on the host."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from unified_v2 import slurm
from unified_v2.state import digest, load, locked, read, subset

RUNTIME = ('candidates', 'export', 'generate', 'validate', 'analyze', 'worker')
HOST = (
    'list',
    'dependencies',
    'resources',
    'update-scheduler',
    'add-baselines',
    'add-heldout',
    'eligible',
    'estimate',
    'dry-run',
    'start',
    'reconcile',
    'status',
    'inspect',
    'pause',
    'resume',
    'retry',
    'recover',
    'recover-json',
    'override',
    'cancel',
    'tick',
)


def read_settings(path):
    # The native host only needs the standard library. Use the existing
    # container environment for YAML, never for Slurm commands.
    code = 'import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1])), allow_nan=False))'
    return json.loads(
        subprocess.check_output(
            ['bash', 'scripts/hpc/runtime.sh', 'python', '-c', code, str(path.resolve())], cwd=ROOT
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=RUNTIME + HOST)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/unified_v2.yaml')
    parser.add_argument(
        '--stage-a', type=Path, default=Path.home() / 'marl_race/outputs/p1-factorial-v2-clean/A'
    )
    parser.add_argument('--winner', help='Explicit Stage A ID')
    parser.add_argument('--select', nargs='+', help='Job IDs or families. Quote globs.')
    parser.add_argument('--partition', action='append', help='Restrict placement, in preference order')
    parser.add_argument('--automatic', action='store_true', help='Schedule periodic Slurm reconciliation')
    parser.add_argument(
        '--json', action='store_true', help='Show structured scheduler decisions and commands'
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Preview a scheduler policy update')
    mode.add_argument('--apply', action='store_true', help='Write the scheduler override and audit')
    parser.add_argument('--rollback', action='store_true', help='Restore the previous scheduler policy')
    parser.add_argument(
        '--controller-only', action='store_true', help='Reconcile only the automatic controller'
    )
    parser.add_argument('--reason', help='Policy update, recovery or override rationale')
    parser.add_argument('--token', help=argparse.SUPPRESS)
    args = parser.parse_args()
    action = args.action
    if args.controller_only and action != 'reconcile':
        parser.error('--controller-only requires reconcile')
    if action == 'add-heldout':
        from unified_v2.heldout import install

        if not args.root or not (args.dry_run or args.apply) or args.rollback or args.select:
            parser.error('Use add-heldout --root ROOT (--dry-run | --apply)')
        print(json.dumps(install(args.root.resolve(), args.apply), indent=2))
        return
    if action == 'add-baselines':
        from unified_v2.baselines import install

        if not args.root or not (args.dry_run or args.apply) or args.rollback:
            parser.error('Use add-baselines --root ROOT (--dry-run | --apply)')
        print(json.dumps(install(args.root.resolve(), args.apply), indent=2))
        return
    if action == 'update-scheduler':
        from unified_v2.policy import update

        if (
            not args.root
            or not (args.dry_run or args.apply)
            or args.select
            or args.partition
            or args.automatic
        ):
            parser.error('Use update-scheduler --root ROOT [--rollback] (--dry-run | --apply)')
        candidate = None if args.rollback else read_settings(args.config)
        result = update(
            args.root.resolve(), candidate, apply=args.apply, rollback=args.rollback, reason=args.reason
        )
        print(json.dumps(result, indent=2))
        return
    if args.apply or args.dry_run or args.rollback:
        parser.error('Policy update flags require update-scheduler')
    if action in RUNTIME and action != 'worker' and not os.getenv('MARL_V2_RUNTIME'):
        return subprocess.run(
            ['bash', 'scripts/hpc/runtime.sh', 'python', 'scripts/pipeline.py', *sys.argv[1:]],
            cwd=ROOT,
            env=dict(os.environ, MARL_V2_RUNTIME='1'),
        ).returncode
    if action == 'candidates':
        from p1_factorial import load as load_stage
        from p1_factorial_analysis import results

        directory = args.stage_a.resolve()
        stage = load_stage(directory, offline=True)
        if stage['stage'] != 'A':
            parser.error('Expected a Stage A manifest')
        ranked, _, _, statuses = results(directory, stage)
        print(Counter(r['status'] for r in statuses))
        fields = ('rank', 'configuration_id', 'completion_auc', 'progress_auc', 'last_three', 'final_lap_s')
        print(*fields, sep='\t')
        for row in ranked:
            print(*(row[k] for k in fields), sep='\t')
        return
    if action in RUNTIME:
        from unified_v2.plan import (
            check_maps,
            export,
            generate,
            scenario,
            settings,
            validate,
        )

        spec = settings(args.config)
        root = (args.root or Path(spec['root'])).resolve()
        if action == 'export':
            if not args.winner:
                parser.error('Specify --winner')
            root.mkdir(parents=True, exist_ok=True)
            with locked(root):
                if any(p.name != '.controller.lock' for p in root.iterdir()):
                    parser.error('Export requires an unused pipeline directory')
                export(root, args.stage_a.resolve(), args.winner)
            print(root / 'preset.json')
            return
        if action == 'generate':
            with locked(root):
                generate(root, spec)
            print(root / 'manifest.json')
            return
        if action == 'worker':
            from unified_v2.worker import execute

            return execute(root, args.select[0], args.token)
        plan, state = load(root)
        if action == 'analyze':
            from datetime import datetime

            from unified_v2.analysis import report

            from unified_v2.baselines import expand

            # Validation-only reports must never discover held-out jobs.
            state.pop('heldout', None)
            expand(plan, state)
            print(report(state, root / 'reports' / datetime.now().strftime('%Y%m%d-%H%M%S'))['output'])
            return
        from launch_experiment import source_code_sha256

        slurm.validate_settings(plan['spec']['scheduler'])
        check_maps(plan['base'])
        preset = read(root / 'preset.json')
        if (
            plan['preset_sha256'] != preset['sha256']
            or preset['sha256'] != digest(preset['source'])
            or plan['code'] != source_code_sha256()
        ):
            raise ValueError('Preset or training code changed')
        for j in plan['jobs'].values():
            if j['kind'] in ('train', 'selector'):
                c = scenario(plan, j)
                validate(c)
                if c['_launch']['configuration_hash'] != j['configuration_hash']:
                    raise ValueError(j['id'])
            if not any(list(slurm.profiles(plan, j, p)) for p in plan['spec']['scheduler']['preference']):
                raise ValueError(f'No compatible profiles for {j["id"]}')
        print('Validated', Counter(j['kind'] for j in plan['jobs'].values()))
        return
    root = (args.root or ROOT / 'outputs/ppo-unified-v2').resolve()
    from unified_v2.controller import dependencies, manage, schedule, show

    if action == 'resources' and not (root / 'manifest.json').exists():
        # Preflight is available before export. Keep YAML inside the existing
        # runtime and all Slurm calls on the host.
        cfg = read_settings(args.config)['scheduler']
        if args.partition and set(args.partition) - cfg['partitions'].keys():
            parser.error('Unknown partition')
        report = {}
        schedule(
            dict(root=str(root), spec=dict(scheduler=cfg)),
            dict(jobs={}, active=[], automatic=args.automatic or cfg['automatic']),
            slurm.discover(),
            dry=True,
            partitions=args.partition,
            report=report,
        )
        print('Preflight without a frozen plan or worker commitments.', file=sys.stderr)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            show(report)
        return
    plan, state = load(root)
    from unified_v2.baselines import expand

    plan = expand(plan, state)
    jobs = state['jobs']
    if args.partition and set(args.partition) - plan['spec']['scheduler']['partitions'].keys():
        parser.error('Unknown partition')
    if args.select and action in ('resume', 'reconcile', 'pause', 'tick'):
        parser.error('Use start --select to change active scope')
    if action in ('list', 'dependencies', 'status', 'eligible', 'estimate', 'inspect'):
        dependencies(jobs)
        selected = subset(jobs, args.select, dependencies=False) if args.select else set(jobs)
        rows = [j for i, j in jobs.items() if i in selected]
        if action == 'status':
            print(
                'paused',
                state['paused'],
                'automatic',
                state['automatic'],
                'active',
                len(state['active']),
                Counter(j['state'] for j in rows),
            )
        elif action == 'estimate':
            print(
                'LL target',
                sum(j['budget'] for j in rows),
                'remaining',
                sum(max(0, j['budget'] - j['completed_steps']) for j in rows),
            )
            for p in args.partition or plan['spec']['scheduler']['preference']:
                print(p, list(slurm.profiles(plan, jobs['P0'], p)), list(slurm.profiles(plan, jobs['D1'], p)))
            return
        for j in rows:
            if action == 'dependencies':
                print(j['id'], '<-', *j['depends'])
            elif action == 'inspect':
                print(json.dumps(j, indent=2))
            elif action != 'eligible' or j['state'] == 'eligible' and j['id'] in state['active']:
                print(
                    j['id'],
                    j['family'],
                    j['state'],
                    j.get('slurm_id', ''),
                    j['completed_steps'],
                    j['budget'],
                    j.get('failure') or '',
                )
        return
    manage(root, args)


if __name__ == '__main__':
    sys.exit(main())
