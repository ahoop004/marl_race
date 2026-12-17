# Training and evaluation outputs

This inventory describes Phase 4 training outputs on top of `8823ca1`.
Paths are relative to a run unless a separate evaluation directory is named.
Training updates, checkpoint boundaries and completed evaluations have different
clocks. Changing `logging.every_updates` must leave the latter two intact.

## Experiment and replay inventory

Run the Python entry points below from the repository. They use the editable
project and its scenario, map and checkpoint files. Ray commands need the
`hpc` extra and shared paths on every node. Figures and LaTeX use the `analysis` extra.
The [scheduler guide](../scripts/hpc/unified_v2.md) covers live Slurm actions.

| Workflow | Command under `scripts/` | Inputs and dependencies | Persistent outputs |
| --- | --- | --- | --- |
| Native | `launch_experiment.py --scenario FILE --root DIR --plan` | Hydra work items, resource layout and optional source checkpoint | Preview only. Launch without `--plan` writes the manifest, frozen configuration, training logs and checkpoints. |
| Ray Tune | `ray_tune_trials.py --sweep-spec FILE --preflight-only` | Sweep YAML, optional PPO source records, Ray search domains | Preflight uses temporary storage. A launch freezes `experiment.json`, per-trial identity and attempts, native checkpoints, results and ranking. Use the same revision and `--restore` for recovery. |
| PPO to MAPPO | `ppo_mappo_pipeline.py --create --pipeline-id ID --root DIR`, then `--run --root DIR --stage STAGE` | Ray, PPO and MAPPO specs, selected PPO weights, team and solo final protocols | `pipeline.json`, verified sources, stage receipts, selection summary and final reports |
| P1 | `p1_sweep.py generate --root DIR --stage A` | `sweeps/p1_hparams.yaml`, Ray sampling, native trials | Stage manifest, trial status and validation history. Use `analyze` for ranking and `--figures` for plots. |
| Factorial | `p1_factorial.py generate --root DIR --stage A` | `sweeps/p1_factorial_v2.yaml`, allocation profile and explicit Stage A selection for follow-up | Manifest, matrix, checkpoints, validation curves and requested factorial analysis |
| Phase 2 | `phase2.py pin --source PATH --root DIR`, then `bank` and `check` with that root | Absolute selected P0 checkpoint and completed specialist runs, PyTorch | Pinned source, `bank-v1/bank.yaml` and hash manifest |
| Unified V2 | `pipeline.py export --root DIR --stage-a PATH --winner ID`, then `generate`, `validate`, `status` or `analyze` | Explicit Stage A preset, unified YAML, pinned checkout and worker runtime. Host commands use the standard library. | Plan, state, receipts, attempt telemetry, evaluation shards and optional derived reports |
| Historical replay | `benchmark_collection.py --matrix final`, `benchmark_physics.py --output DIR`, `evaluation_scaling.py inspect` | Original scenario, policy or checkpoint, collector layout and the matching revision | Timing matrices, profiles and numerical traces. Keep the O7 and P2 benchmarks, physics replay and parity scripts for the matching reference artifacts. |

The launchers delegate to `marl_race.experiments`. Keep frozen campaigns on
their recorded source and scheduler revisions. Recovery verifies the recorded
hashes. Offline analysis reads stored results and does not re-run policies.

## One update

`application/training_setup.py` assembles the learner, provenance and output
hooks. `training/collection.py` owns the native environment, collector and
cleanup for each run or curriculum stage. Workers use the collection timers
and controller counters from `training/profiling.py` directly.

`training/race_reporting.py` counts decisions, physics steps and learner samples.
Workers send ordered start, optional transition and end events in the collection
batch. The parent reconstructs progress and policy versions. For distributed
training, ranks gather completions and only the primary dispatches them to
output hooks. `OnPolicyTrainer` passes the learner update and progress to hooks
before calling their checkpoint boundary methods.

| Producer and output | When written and retained | Fields and readers |
| --- | --- | --- |
| `application/training_setup.py` and `loggers/csv_logger.py` write `config_snapshot.json` and `resolved_config.yaml` | Once at launch, preserved on in-place resume even with logging off | Resolved scenario in both, provenance and timestamp in JSON. Benchmark scripts and hierarchical multi-seed analysis use these for identity. |
| `TrainingLogHook` in `loggers/training.py` sends `update_metrics.csv`, console and optional W&B | One record every configured number of updates plus a normal final partial interval. CSV appends on resume. Console prints counters and W&B filters scalars with `MetricPolicy`. | Environment, physics, agent, episode, update and optimizer counters, elapsed time, rates, last learner statistics and interval race totals or means. Ray tails progress, the PPO/MAPPO pipeline reads rates, and P1 factorial analysis weights no-progress rates by episode count. |
| `CSVLogger.log_training_episode` and optional `WandbHook` | Per completion when requested. Serial PPO writes episode and agent CSVs. Race records go to `race_metrics.jsonl`, with `episode_metrics.csv` and `agent_metrics.csv` as overlapping optional exports. | Keep episode, environment, completion index, map, agent, reward, outcome and policy identity for detailed analysis. W&B can request episode details independently. These files are absent from the recovery contract. |
| `PhysicsEpisodeHook` | Appends one sampled physics record per episode to `physics_episodes.jsonl` when enabled and available | Episode ID, map ID and sampled parameters for provenance. The normal hook reads reset metadata without requesting transitions. |
| `unified_v2/telemetry.py` | Every pipeline boundary appends `telemetry.jsonl` and replaces `telemetry.json` with the same latest row | Controller progress and attempt costs use the latest row. Analysis joins history to selection by update and policy version. Keep worker CPU and peak memory inputs, batch counts, time, rates, resource usage and blocking time. |
| `application/train.py` writes `run_summary.json` | Replaced after a successful return from training, including a controlled stop | Launcher and Ray completion checks, P1 and V2 analysis use actual progress, service times and rates. Benchmarks also read placement and worker statistics. |

CSV and race JSONL flush on the next write reaching 64 rows or 10 seconds
by default, and on close. Adding columns can rewrite the existing CSV.
The interval accumulator and buffered rows can be lost on abrupt exit.
Recovery uses checkpoint progress, so readers must tolerate missing or replayed
observations. Unified map steps, starts and laps also feed recovery and curriculum
exposure. They can be counted without exporting a full agent record.

## One selection

`training/selection.py` resolves a fixed protocol. `TaskEvaluator` runs ordered
seeds through `training/evaluation.py`, ending PPO at policy retirement and
MAPPO at race completion. It groups by map and removes aggregate reward fields.
`EvaluationCheckpointHook` selects at configured step crossings or episode
intervals. Clean-progress runs also evaluate at initialization and completion.
Async runs with no scheduled result have a budget-end fallback.

| Output | Write and retention | Required data and consumers |
| --- | --- | --- |
| `.evaluation_pending/<version>.pt`, `.lock`, `.json` | Async only. Freeze weights, queue at most two, request recovery, start one after the boundary. Publish a synced result by rename and prune consumed files. | Pending version, step, digest, queue time and depth link the recovery queue to the snapshot and result. A queued item absent from the journal needs its snapshot. |
| `evaluation_history.jsonl` | Append a full record per completed selection. Async commits and syncs the journal before publishing the winner or CSV. | Run, step, policy version, strategy, score, winner flag, aggregate and per-map outcomes, protocol, seeds, nested races, timing and optional adaptation. Async adds index and snapshot digest. Ray, P1, pipeline learning curves and V2 depend on these clocks and outcomes. |
| `evaluation_metrics.csv` | Async only, one scalar projection per result. Rebuilt from the journal on recovery. | Identity, score inputs and service timings. The journal is authoritative for replay. |
| `best.pt` | Replace on strict improvement. Ties retain the earlier winner. Async publishes the evaluated snapshot after checking hash and progress. | Models, contracts, configuration, provenance, progress and a copy of the winning journal record. Transfer and evaluation select it by directory. |

On async resume the hook trims an incomplete final line, restores the winner
if publication was interrupted, reconciles pending hashes, and restarts unfinished
work. `verify_selected_checkpoint` compares the whole winning record, ordered
episode seeds and validation map membership. `unified_v2/artifacts.py` recomputes
scores, checks equal map coverage and derives termination counts from nested
agents. Continual probes consume per-race progress, violations, learner reasons
and skill counts. Preserve these inputs before compacting results in Phase 5.

## One recovery save

`CheckpointHook` in `training/hooks.py` saves at completed updates.
`OnPolicyTrainer.checkpoint_state`
requires no pending learner batches and synchronized distributed state. The
primary writer saves models and metadata with optimizer, scheduler, optimization
contract, schedule progress, immutable budget, counters, RNG, recovery seed and
hook state keyed by class name. Keep per-rank state and layout. Unified also
restores worker RNG, schedules, partial actions, observations, policy starts
and exposure. Older protocols restart partial races at the recovery seed.

| Output | Write and retention | Readers and potential overlap |
| --- | --- | --- |
| `latest.pt` | Atomic replacement on a due step, update, milestone or request, and on a newer safe shutdown boundary | Resume and Ray read training state. Async verification reconciles pending jobs against the journal. Unified requests every update. The former unconditional exit write is needed only when the queue drains. Curriculum transitions can also change state within one update. |
| `initial.pt`, `step_<n>.pt`, `task_*.pt` | Unified initially writes both initial and latest. Each configured milestone now triggers a save at the first crossing, including between cadence boundaries. Continual hooks also save at stage boundaries. | Retained recovery copies. V2 hashes initial and reached milestones along with latest, best, final, scenario, summary, history and applicable continual results. |
| `final.pt` | At budget completion. Pipeline waits for the matching last validation record. | Final weights and progress, with that record for pipeline runs. Evaluation falls back to final when best is absent. Neither best nor final carries optimizer recovery state. |
| `continual_results.json` and optional score CSVs | Rewritten at probes, gates or stage boundaries and completion, depending on curriculum | Stage order, mastery, exposures, stopping reason, matrices and metrics feed completion checks, hierarchical reports and V2. Stage changes can require another recovery save at the same update. |

## One standalone final evaluation

[Optional inference exports](../README.md#checkpoints-and-evaluation-exports)
use a separate evaluation format. A reference pins a full checkpoint and an
adapter pins its frozen PPO source. The bank shares verified dependencies
within a single construction. Standalone reports carry the export hash,
source identity and any backbone identity for analysis.

`application/evaluate.py` resolves the requested actor or checkpoint and
disjoint final seeds. It writes `resolved_config.yaml` in the evaluation folder,
then atomically publishes `evaluation_report.json` after all trials. The final report links race outcomes to agent rows through the episode ID and
to a fixed lineup through its hash. `utils.artifacts.evaluation_rows` validates
those joins and accepts historical nested reports. Keep checkpoint identity,
actor and adapter provenance, protocol, seed order, map and start data with
the results. The PPO to MAPPO pipeline checks the expected unit and a hashed
completion receipt. Final results stay outside the training selection journal.

Optional traces use shared Parquet or compressed JSONL parts and per-episode
summary links. Preserve the routing directory when copying reports. Held-out
jobs retain `episodes.jsonl`, source hashes and trial links. The held-out
report validates coverage and publishes `sources.json`. Routing tables can
be rebuilt from the original shards, including runs with older per-episode
trace files.

## Offline reports

Run from an editable installation or set `PYTHONPATH=src`. Use separate
destinations for different requests.

```bash
python -m hierarchical.analysis "$RESULTS" --output "$REPORT"
python -m hierarchical.analysis "$RESULTS" --output "$DETAIL" --tables --geometry --figures
python -m unified_v2.heldout "$SOURCES" --output "$COMPARISON" --pair L1 P0 --confidence .95 --bootstrap 2000
python -m hierarchical.reporting "$EVALUATION" --output "$ROUTING" --figures
```

The first command and `scripts/pipeline.py analyze --root DIR` default to
`summary.zip` with compact summary tables. Request `--tables` for individual
CSVs, `--figures` for SVG or `--latex` for summary tables. Geometry overlays
use matching map sidecars. Hierarchical reporting exports routing CSVs and
accepts `--multi-seed` for continual or Ray results.

Both comparison commands accept repeated `--pair A B`, `--reference B`
or `--group A B C`. Use the policy names in the summary. The held-out input
is the path to `sources.json`. Differences are A minus B in the original
units. Match evaluation seeds, starts and protocols within a training seed.
`trials_a`, `trials_b` and `matched` show coverage. `eligible` counts
nonmissing paired outcomes, so lap times include only common successes.
Failed attempts remain in completion rates. A team contributes one value
per race. Weight maps equally within a seed, then use independent seed
means for uncertainty or map means for a single seed. Intervals are absent
with fewer than two units. The default is a two-sided 95% t interval.
`--bootstrap N` resamples the same units with a fixed RNG and
`--bonferroni` adjusts coverage across requested pairs within each metric
and stratum. Read CSV floats with round-trip precision.
