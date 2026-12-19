# MARL racing

Train a solo PPO driver or a MAPPO team in a headless racing simulator.
The local presets run on CPU with one environment, minimal metrics, no
background evaluation and no W&B session. They use the same physics and
learners as the longer experiments.

## First run

Use Python 3.12 or newer from the repository root. Choose a fresh output
directory for each run. The following example trains on the circle, then
evaluates the resulting model in a separate directory.

```bash
python3 -m pip install -e .
python3 run.py --scenario configs/scenarios/ppo.yaml --output-dir outputs/solo
python3 run.py --scenario configs/scenarios/ppo.yaml --eval --eval-episodes 3 \
  --checkpoint outputs/solo --output-dir outputs/solo-eval
```

For 2v2, two learners race against two fixed hybrid controllers. Start
from scratch or reuse the solo actor with a separate LoRA adapter per learner.

```bash
python3 run.py --scenario configs/scenarios/mappo.yaml --output-dir outputs/team
python3 run.py --scenario configs/scenarios/mappo.yaml --set adaptation=lora \
  --pretrained-actor outputs/solo --output-dir outputs/team-lora
```

## Change an experiment

Start with [PPO](configs/scenarios/ppo.yaml) or [MAPPO](configs/scenarios/mappo.yaml).
Use `--resolve-config` to inspect a composed scenario without training.
Repeat `--set` for Hydra overrides. Dedicated CLI flags take precedence.

| Goal | Arguments |
| --- | --- |
| Short CPU check | `--total-steps 32 --max-steps 8` |
| Change the learner | `--set network=mlp_base --set algorithm.params.learning_rate=0.0003` |
| Collect in parallel | `--set experiment.parallel_envs=4 --set experiment.envs_per_worker=2` |
| Train on GPU with CPU collectors | `--set execution.params.device=cuda --set execution.params.collection_device=cpu` |
| Select on validation races | `--set evaluation.enabled=true --set evaluation.every_steps=4096` |
| Evaluate the held-out protocol | `--eval --eval-protocol final --checkpoint RUN_DIR` |
| Train a solo specialist | `--set adaptation=ppo_lora --checkpoint outputs/solo` |
| Save recovery state periodically | `--set checkpoint.every_updates=10` |

Maps can be explicit lists of bundles or come from a generated dataset.
See [simulation and experiments](docs/experiments.md) for observation,
action, vehicle, map and hierarchy options. The longer paper and benchmark
presets have their own budgets, devices, logging and evaluation defaults.
Use `--no-wandb` for an offline run without a tracking service.

## Checkpoints and recovery

| File | Use |
| --- | --- |
| `latest.pt` | Resume the same training budget with optimizer, scheduler, RNG and hook state |
| `best.pt` | Reuse the best policy selected so far, when selection ran |
| `final.pt` | Reuse the policy at the training budget |
| `step_<n>.pt` | Optional recovery point at the first completed update reaching a milestone |

Pass `--resume RUN_DIR` with the original scenario and training overrides to
recover from `latest.pt`. Ordinary recovery starts a fresh episode. Worker
recovery additionally needs the original environment and collector layout.
Distributed recovery needs compatible ranks and devices. Selection with an
outstanding background evaluation needs its pending snapshots and journal.
Keep the run directory together.

For new training, `--checkpoint` initializes a PPO actor and critic and
`--pretrained-actor` initializes MAPPO actors. Both start a fresh optimizer.
Directories select `best.pt`, then `final.pt`. An explicit file always wins.
Use a separate output directory. Full LoRA checkpoints contain their base
weights. Adapter-only exports need their matching backbone.

The loader checks tensor layout, observation and action semantics, physics,
routing and optimizer compatibility. Git, package versions and launch records
are informational for direct runs. Recovery no longer detects edits to map
assets or training code. Keep inputs stable across a run and use a new output
directory when changing the task or selection criteria.

```bash
PYTHONPATH=src python3 -m application.checkpoints outputs/solo actor.pt
PYTHONPATH=src python3 -m application.checkpoints outputs/team-lora adapter.pt --kind adapter
```

Actor exports work independently. Adapter and reference exports use relative
paths and check the referenced file contents. All three exports are for evaluation.

## Outputs

`logging.profile=minimal` writes progress and throughput to `update_metrics.csv`.
Use `standard` for learner and completed-race statistics, `detailed` for
individual episodes, or `debug` for physics and worker telemetry. Set
`logging.every_updates` to reduce reporting frequency. Enabled profiles write
`config_snapshot.json`. Detailed and debug runs also write `resolved_config.yaml`.
The `off` profile keeps the training summary and checkpoints. Selection writes
`evaluation_history.jsonl`. Standalone evaluation writes `evaluation_report.json`.

## Parallel jobs and development

For a single Slurm job, submit from the repository root with the runtime and
resources appropriate to your site.

```bash
sbatch --ntasks=1 --cpus-per-task=4 --time=00:30:00 \
  --wrap='bash scripts/hpc/runtime.sh python run.py --scenario configs/scenarios/ppo.yaml'
```

See [parallel jobs and HPC](docs/hpc.md) for work queues, recovery, Ray Tune
and profiling. Keep running and queued jobs on their original checkout and
output roots. Use a separate checkout to try changes while jobs are active.

The base install covers simulation and local training. Use `.[tracking]` for
W&B, `.[analysis]` for plotting and notebooks, `.[hpc]` for Ray, or
`requirements.txt` for development.

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q -m 'not slow and not multiprocessing and not gpu and not compilation'
python3 -m pytest -q -rs
```
