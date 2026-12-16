# Unified V2 on Wahab

Run from the checkout containing the original Stage A manifest, trial directories and generated maps. Keep the checkout and its absolute path stable through the run. Review [the settings](../../configs/unified_v2.yaml) before generation. The default output root is `outputs/ppo-unified-v2`. To keep a replacement separate, pass the same fresh absolute `--root` on every command.

## Install the local branch and prepare the existing runtime

This transfer assumes a local incremental Git bundle and a Wahab clone containing base commit `b3e22be`. Run the following on the local machine.

```bash
read -r -p 'Wahab SSH destination (user@host) ' WAHAB
scp "$HOME/unified-v2-pipeline.bundle" "$WAHAB:~/"
ssh "$WAHAB"
```

On Wahab, use the existing clone and environment. Check for local changes and active jobs using this checkout before switching branches.

```bash
cd "$HOME/marl_race"
git status --short
git bundle verify "$HOME/unified-v2-pipeline.bundle"
git fetch "$HOME/unified-v2-pipeline.bundle" refs/heads/unified-v2-pipeline:refs/heads/unified-v2-pipeline
git switch unified-v2-pipeline
module load container_env/0.1 python3/2025.1-py312
export MARL_RUNTIME=crun CRUN=/cm/shared/containers/python3/2025.1-py312/crun.python3
export VENV="$HOME/envs/marl-race" MARL_THREADS=1 WEIGHT_SYNC_TIMEOUT=900
bash scripts/hpc/runtime.sh python -c 'import torch, torchrl, wandb, pandas, matplotlib, yaml; print(torch.__version__, torchrl.__version__)'
unified_v2() { python3 scripts/pipeline.py "$@"; }
```

Repeat the module, export and function lines in new shells. Host Python runs Slurm commands. The runtime runs configuration, training, evaluation and analysis. Use the existing W&B login for `marl-f110-unified-v2`.

## Freeze, validate and simulate

`candidates` reads the existing Stage A scores. Enter one completed configuration ID after reviewing the trials. Export checks the launch, budget, validation history and checkpoint identities. It requires no Stage B results. Generation freezes the plan and creates a paused manifest.

```bash
unified_v2 candidates --stage-a outputs/p1-factorial-v2/A
read -r -p 'Reviewed Stage A configuration ID ' WINNER
unified_v2 export --stage-a outputs/p1-factorial-v2/A --winner "$WINNER"
unified_v2 generate --config configs/unified_v2.yaml
unified_v2 validate
unified_v2 list
unified_v2 dependencies
unified_v2 eligible
unified_v2 estimate
unified_v2 resources
unified_v2 dry-run --automatic
unified_v2 dry-run --automatic --partition main
unified_v2 dry-run --automatic --partition gpu
unified_v2 dry-run --automatic --partition reserved-q1wang
```

Dry runs simulate currently eligible work, initially P0. They never call `sbatch` or update the manifest. Check `queue_known`, `limited`, associations, reservations and wall times. A missing queue prevents submission. Missing accounting or node data favors the smallest compatible profile. Memory requests start at 24/48/80 GiB and increase to cover measured peaks with 20% headroom. Static placement uses `scheduler.dynamic: false` and the per-partition `static` profiles before generation.

## Submission commands for later use

Use automatic mode only if Wahab permits a short Slurm job to submit its delayed successor and the workers. Each controller requests one CPU on main, with a five-minute time limit. Successors use a five-minute start delay and an `afterany` dependency. Check the controller log if the chain stops. Use manual mode when needed. No login-node loop is required.

First run only P0, pinning, the five LoRA specialists and bank verification. Review P0 and all five family validation summaries, especially L3.

```bash
unified_v2 start --automatic --select bank
unified_v2 status
unified_v2 inspect --select P0 L1 L2 L3 L4 L5 bank
```

After review, expand to the whole plan. Completed work is retained. Each `start` replaces the active submission scope and includes prerequisites. Existing running jobs continue.

```bash
unified_v2 start --automatic
unified_v2 status
unified_v2 inspect --select H1-K05
unified_v2 pause
unified_v2 resume
```

For manual operation with the default settings, use `unified_v2 start --select bank` or `unified_v2 start`, followed by `unified_v2 reconcile` for each scheduling pass. Both start and reconcile can submit work. Pausing stops new submissions. A paused reconcile refreshes state. Resume reconciles immediately. Status shows the last persisted state.

## Recovery, evaluations and reports

Choose individual commands as appropriate. Retry and recover mark jobs for the next pass. Recovery copies the previous journal and latest checkpoint into a fresh attempt, retaining the collector layout. Before the first checkpoint, a retry starts from the frozen initialization. Inspect a failed job before requesting manual recovery. A lost submission intent with no queue, accounting or receipt evidence additionally needs `--reason` after checking Slurm.

```bash
unified_v2 inspect --select L3
unified_v2 retry --select L3
unified_v2 recover --select H1-K05
unified_v2 reconcile
unified_v2 cancel --select D3
```

A failed 95% clean completion gate on P0 or any LoRA specialist blocks its descendants. Only after scientific review, authorize use of that checkpoint with `unified_v2 override --select L3 --reason "documented justification"` or generate a replacement under a fresh root. The gate record is retained. The default selects best clean completion, then earned progress, then fastest successful lap. Missing times rank last and ties retain the earlier checkpoint. Set `evaluation.checkpoint.default` or a family or job entry to `final` before generation to change the selected checkpoint.

The complete plan already includes benchmarks and analysis. To restrict future submissions, choose one scope below. An evaluation includes any unfinished training prerequisites. Run offline analysis on verified results at any time.

```bash
unified_v2 start --automatic --select frozen geometry
unified_v2 start --automatic --select eval-P5 eval-H1-K05 eval-D2
unified_v2 start --automatic --select geometry 'eval-*'
unified_v2 analyze
```

Analysis writes fresh CSV, SVG and PNG reports. Cost tables distinguish recorded allocations, training and pretraining. Intervals summarize variation across maps for one training seed. Duration plots use segment RMS curvature and distance to the next segment entry.

## Rollout interpretation

Each wave contains one complete macro per logical environment. The learner stops collecting after crossing the executed decision target or the remaining budget, then partitions each epoch's shuffled valid samples into 12 batches differing by at most one. A final partial wave is never forced. For executed duration `d`, rewards are summed with per-decision discount 0.999. Bootstrapping uses `0.999^d` except on true termination. Lambda is per low-level decision, so GAE propagates by `(0.999 × 0.98)^d` until a terminal or truncation boundary. Time limits bootstrap from the final observation. Adaptive PPO uses the joint routing and duration likelihood. The learner normalizes advantages across valid samples.
