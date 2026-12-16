# Unified V2 on Wahab

Use a new worktree and a new output root. The original Stage A files stay in `$HOME/marl_race/outputs/p1-factorial-v2-clean/A`. Keep both worktree paths stable. Review [the settings](../../configs/unified_v2.yaml) before generation. The scheduler, scientific settings and code digest are frozen in the plan.

## Prepare the worktree

The incremental bundle needs `b3e22be` in the Wahab clone. On the local machine, from the corrected branch, create and transfer the bundle. Skip creation if the current bundle is already available.

```bash
cd "$HOME/marl_race"
git bundle create "$HOME/unified-v2-scheduler.bundle" refs/heads/unified-v2-pipeline ^b3e22be
git rev-parse unified-v2-pipeline
read -r -p 'Wahab SSH destination (user@host) ' WAHAB
scp "$HOME/unified-v2-scheduler.bundle" "$WAHAB:~/"
ssh "$WAHAB"
```

On Wahab, use the existing clone to verify the bundle. Fetch into `FETCH_HEAD` and create a detached worktree. Compare its commit with the local revision. The original checkout and branches stay in place.

```bash
cd "$HOME/marl_race"
git bundle verify "$HOME/unified-v2-scheduler.bundle" &&
git fetch "$HOME/unified-v2-scheduler.bundle" refs/heads/unified-v2-pipeline &&
git worktree add --detach "$HOME/marl_race-v2" FETCH_HEAD
git -C "$HOME/marl_race-v2" rev-parse HEAD
```

Use these setup lines in each Wahab shell. Host Python runs Slurm commands. The existing runtime supplies the training and validation environment. Use the existing W&B login for `marl-f110-unified-v2`.

```bash
cd "$HOME/marl_race-v2"
module load container_env/0.1 python3/2025.1-py312
export MARL_RUNTIME=crun CRUN=/cm/shared/containers/python3/2025.1-py312/crun.python3
export VENV="$HOME/envs/marl-race" MARL_THREADS=1 WEIGHT_SYNC_TIMEOUT=900
STAGE_A="$HOME/marl_race/outputs/p1-factorial-v2-clean/A"
V2_ROOT="$PWD/outputs/ppo-unified-v2"
unified_v2() {
    python3 scripts/pipeline.py "$@" --root "$V2_ROOT"
}
bash scripts/hpc/runtime.sh python -c 'import torch, torchrl, wandb, pandas, matplotlib, yaml; print(torch.__version__, torchrl.__version__)'
```

## Freeze and validate the full plan

Export requires a fresh root. It verifies the explicit choice against the original manifest, resolved launch, completed budget, validation history and checkpoint identities. Stage B is unnecessary. Generation checks the worktree's generated maps against the frozen manifest hash and split lists. The exported preset retains its original paths.

```bash
unified_v2 candidates --stage-a "$STAGE_A"
unified_v2 export --stage-a "$STAGE_A" --winner R3-LR3-GL98-B1024-S0
python3 - "$V2_ROOT/preset.json" <<'PY'
import json, sys
source = json.load(open(sys.argv[1]))["source"]
c = source["resolved"]
print(source["configuration_id"], c["reward_variant"], c["initial_action_std"])
print({k: c["training_defaults"][k] for k in
       ("learning_rate", "gae_lambda", "gamma", "batch_size", "log_std_init", "n_epochs", "clip_range")})
print(c["environment"]["no_progress"], c["reward"]["reward"])
PY
unified_v2 generate --config configs/unified_v2.yaml
unified_v2 validate
unified_v2 list
unified_v2 dependencies
unified_v2 estimate
```

Check for R3, learning rate 0.0003, lambda 0.98, gamma 0.999, minibatches of 1024 samples, initial log standard deviation 0 (standard deviation 1), five PPO epochs and clip range 0.2. Training requires 0.5 m of progress within 5 seconds. R3 uses signed metres with weight 0.01 and a 0.5 m cap, −0.01 per second and terminal rewards of +2 for completion, −2 for failure and −1 for timeout. Expect 48 training runs, eight geometry selectors, 48 evaluations, pinning, bank assembly and analysis. Generation leaves the pipeline paused.

## Inspect live placement and simulate both scopes

```bash
unified_v2 resources --automatic
unified_v2 eligible
unified_v2 dry-run --select bank
unified_v2 dry-run --automatic --select bank
unified_v2 dry-run --automatic --select '*'
unified_v2 dry-run --automatic --select bank --partition main
unified_v2 dry-run --automatic --select bank --partition gpu
unified_v2 dry-run --automatic --select bank --partition reserved-q1wang --json
```

Both scopes initially propose only P0. The simulations include dependency counts and never call sbatch or update the manifest or decision log. Use `--json` to see command lines and timing estimates. A named node demonstrates a fit. Slurm chooses the actual node. Avoid permanently restricting a launch to GPU partitions because support jobs need main.

The summary shows free physical capacity, pipeline commitments including controllers, other running allocations, required floors, effective headroom and eligible competing requests. Units are CPUs, GPUs, MiB and job counts where applicable. The snapshot precedes the simulated allocations. A question mark indicates missing information. Before generation, `resources` can show cluster capacity without manifest commitments.

| Partition | Pipeline CPUs / GPUs / jobs | Minimum free CPUs / GPUs / MiB | New workers per pass |
| --- | --- | --- | --- |
| main | 160 / 0 / 6 | 160 / 0 / 0 | 3 |
| gpu | 64 / 3 / 3 | 64 / 8 / 0 | 2 |
| reserved-q1wang | 72 / 3 / 3 | 64 / 3 / 204800 | 1 |

The global limit is five new workers per pass. Physical headroom starts with eligible operational nodes and subtracts pending commitments, prospective jobs, competing demand and floors. Running allocations are already reflected in the live inventory. Each worker must fit one node. Pipeline ceilings and live partition, account, association and QoS restrictions apply independently. Configured fallback limits include 768 CPUs and 14 GPUs for normal and 196 CPUs and seven GPUs for q1wang. Prefer the stricter limit where both exist.

On the shared node, seven free GPUs allow up to three new GPU workers over successive passes, four allow one and three allow none, assuming CPU, memory and other limits permit. A competing feasible GPU job waiting for Resources or Priority defers new reserved GPU workers. Held, dependency-blocked and impossible requests do not reserve hardware. Pending jobs can still count against submission limits. Other partitions remain candidates. Change `competition`, `pending_reasons`, ceilings, floors or throttles before generation. Slurm can change allocations after a snapshot. The controller refreshes after submissions, leaves healthy jobs alone and defers further work when needed.

Small, medium and large training profiles use 12/24/40 CPUs, 8/16/32 collectors, 2/4/4 evaluation workers and at least 48/72/96 GiB. GPU profiles add one GPU. Requests increase to cover measured peaks plus a 20% margin. Cold starts favor small CPU profiles when feasible. Measured placement considers queue delay, effective throughput including evaluation stalls and failure history, then prefers lower costs within 15% of the fastest adjusted prediction. Static placement uses `scheduler.dynamic: false` and per-partition `static` settings. CPU-only controller, pin, bank, evaluation and analysis profiles request 1/2/2/5/4 CPUs and 1/8/12/24/32 GiB on main.

## Launch the bank after reviewing the dry run

Choose one mode. Both include P0, pinning, L1–L5 and bank verification. In manual mode, run the first command once, then repeat reconciliation as work finishes.

```bash
unified_v2 start --select bank
unified_v2 reconcile
```

Automatic mode requires Wahab to permit a short main job to submit workers and a delayed successor. The controller has a five-minute wall limit. Its successor uses a five-minute start delay and an afterany dependency on the current controller.

```bash
unified_v2 start --automatic --select bank
```

Monitor the last persisted state and compare it with the live queue. The local JSONL log records changes in scheduling decisions. It contains no W&B events.

```bash
unified_v2 status
unified_v2 inspect --select P0 L1 L2 L3 L4 L5 bank
squeue --array -u "$USER"
tail -n 5 "$V2_ROOT/scheduler.jsonl"
unified_v2 resources
```

Pause prevents new submissions and allows running workers to finish. Reconciliation while paused updates state. Resume reconciles immediately.

```bash
unified_v2 pause
unified_v2 reconcile
unified_v2 resume
```

Review P0 and all five specialist validation summaries, especially L3. Expand the scope only after bank review. Start retains completed work and running attempts. Omit `--automatic` for manual scheduling.

```bash
unified_v2 dry-run --automatic --select '*'
unified_v2 start --automatic --select '*'
unified_v2 status
```

If a snapshot is missing, stale (over 60 seconds by default) or unsafe, the affected workers wait. Historical throughput is optional. Automatic reconciliation retries failed controller discovery twice at 15-second intervals, checks for an existing successor and records submission intent under the manifest lock. If the outage persists, main has insufficient capacity or the controller times out, inspect the controller log and queue, then run `unified_v2 reconcile` after recovery. An interrupted controller submission may need the full start delay and a healthy queue and accounting read before it can be resolved.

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
