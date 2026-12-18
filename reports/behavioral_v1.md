# Behavioral PPO on Wahab — v2 runs

Run from the repository root in Bash with the existing Wahab runtime and W&B environment. Use a shared filesystem for the entire experiment. Keep the checkout fixed through recovery. Training and the optional aggregate upload use project `marl-behavioral-v2` and group `ppo-behavioral-v2`. Use a fresh output directory and freeze the protocol at the training revision.

## Shared 10 m preview

P0, P1 and L1–L5 use `configs/preview/behavioral.yaml`. The 158 inputs include 20 curvature and 20 width values at 0.5, 1.0, …, 10.0 m from the continuous vehicle projection. The cached centerline, curvature and width retain the 0.3 m grid used for rolling initialization. The environment interpolates the two signals at observation time.

On the 24 frozen P1 selection maps, the cached curvature arrays matched the original 0.3 m preprocessing exactly. For comparison, rebuilding the grid at 0.5 m changed the sampled curvature by a mean absolute 0.00355 m⁻¹. To measure sensitivity to grid choice, we sampled the same 20 forward offsets from every tenth original grid point and weighted each map equally.

The checkpoint field `metadata.contracts.observations.car_0.contract.track_preview` stores `points=20`, `spacing=0.5` and `geometry_spacing=0.3` in metres for both spacings. Start a fresh P0 and P1 for this protocol. Keep earlier 6 m runs and pins in separate roots.

## Wahab runbook

Use Bash from the clean repository root. Keep the same absolute checkout and commit on shared storage. The optional Parquet export needs PyArrow. JSONL and static analysis work without it. Use the existing training W&B environment. Direct Slurm logs into the ignored output directory to keep Git provenance clean.

### Preflight and seed selection

```bash
git status --short
git rev-parse HEAD
sinfo -p reserved-q1wang -o '%P %G %c %m %l'
sacctmgr -n show assoc where user="$USER" format=account,partition,qos
export MARL_RUNTIME=crun VENV="$HOME/envs/marl-race" WEIGHT_SYNC_TIMEOUT=900
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset RESUME SOURCE_CHECKPOINT SEED WORKERS ENVS_PER_WORKER RESERVED_CPUS EVALUATION_WORKERS PREFLIGHT_ONLY
base="$PWD/outputs/ppo-behavioral-v2"
mkdir -p "$base/logs"
df -h "$base"
quota -s
seed=42
root="$base/seed-$seed"
pin="$root/P0.pt"
rt=(bash scripts/hpc/runtime.sh python)
stage=(scripts/behavioral.py --base "$base" --seed "$seed")
site=(--partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1)
gpu=("${site[@]}" --time="${WALLTIME:-48:00:00}" --cpus-per-task=30 --gpus-per-task=1 --output="$base/logs/%x-%j.out" --error="$base/logs/%x-%j.err")
cpu=(srun "${site[@]}" --cpus-per-task=2 --mem=12G --time=02:00:00)
batch=scripts/hpc/experiment.sbatch
p0=configs/scenarios/ppo_behavioral_p0.yaml
p1=configs/scenarios/ppo_behavioral_p1.yaml
section=configs/scenarios/ppo_behavioral_section.yaml
h1=configs/scenarios/ppo_behavioral_h1.yaml
skills=(A B S T R)
"${rt[@]}" -c 'import sys,torch,torchrl,scipy,matplotlib; print(sys.version,torch.__version__,torchrl.__version__)'
for file in "$p0" "$p1" "$section"; do
  "${rt[@]}" run.py --scenario "$file" --resolve-config
done
for id in P0 P1; do
  "${rt[@]}" scripts/launch_experiment.py --scenario "configs/scenarios/ppo_behavioral_${id,,}.yaml" --seed "$seed" --root "$root/$id" --plan --plan-cpus 30
done
```

Check that the partition and QOS permit the requested walltime. The behavioral GPU jobs default to 48 hours. Set WALLTIME before defining the arrays to override it. Use the same Python environment and compute node type for preview, freeze and evaluation. Complete the multiprocessing smoke test first. It runs in a temporary directory with tracking disabled.

```bash
"${cpu[@]}" bash scripts/hpc/runtime.sh bash scripts/smoke_behavioral.sh
"${cpu[@]}" "${rt[@]}" "${stage[@]}" diagnose > "$base/diagnostic.json"
"${cpu[@]}" "${rt[@]}" "${stage[@]}" preview | tee "$base/preview.json"
```

Diagnose uses 24 training maps. Preview runs all resets without publishing a protocol. Review the design and exact hashes below. Stop on unexpected differences and compare the receipts from both runtimes. After review, supply the exact digest from that preview. Freeze regenerates all resets and refuses mismatches before writing. Verify independently regenerates them and reports the first changed reset. Run verify again on a second evaluation node if node types differ. Keep one read-only protocol for all seeds.

```bash
read -r -p 'Reviewed preview digest (64 hex digits) ' digest
"${cpu[@]}" "${rt[@]}" "${stage[@]}" freeze --expected-digest "$digest" &&
  "${cpu[@]}" "${rt[@]}" "${stage[@]}" verify
```

Only proceed after successful verification. Validate scheduling without submitting a job.

```bash
SEED="$seed" SCENARIO="$p0" RUN_ROOT="$root/P0" sbatch --test-only "${gpu[@]}" -J "P0-s$seed" "$batch"
```

Repeat the setup block with seed 43 or 44 for replications. Reuse the common protocol. Keep each training run independent.

### Backbone and randomized PPO

```bash
SEED="$seed" SCENARIO="$p0" RUN_ROOT="$root/P0" sbatch "${gpu[@]}" -J "P0-s$seed" "$batch"
SEED="$seed" SCENARIO="$p1" RUN_ROOT="$root/P1" sbatch "${gpu[@]}" -J "P1-s$seed" "$batch"
```

After P0 completes, pin its selected checkpoint and run the five validation controls. P1 may continue independently. The pin is a hard link and a JSON receipt.

```bash
"${rt[@]}" -m application.behavioral "$root/P0/train" "$pin"
for skill in "${skills[@]}"; do
  "${cpu[@]}" "${rt[@]}" run.py --scenario "$section" --eval --eval-protocol selection --checkpoint "$pin" \
    --set paths.pretrained_checkpoint="$pin" --set experiment.seed="$seed" --set environment.section.skill="$skill" \
    --set evaluation.episodes=100 --set execution.params.device=cpu --output-dir "$root/calibration/$skill"
done
```

### Specialists and bank

```bash
for i in "${!skills[@]}"; do
  id=L$((i+1))
  args=(--set environment.section.skill="${skills[i]}")
  "${rt[@]}" scripts/launch_experiment.py --scenario "$section" --root "$root/$id" --seed "$seed" --source "$pin" --plan --plan-cpus 30 "${args[@]}" &&
  SEED="$seed" SCENARIO="$section" SOURCE_CHECKPOINT="$pin" RUN_ROOT="$root/$id" sbatch "${gpu[@]}" -J "$id-s$seed" "$batch" "${args[@]}"
done
```

Optional example for a completed L1 requiring another ten updates. Choose extensions on validation data before freezing the bank. This forks optimizer and worker state into a new directory and selects among additional validations only. Include `--extended L1` on both assemble and validate if used. The cost summary counts the full cumulative step budget.

```bash
pt="$root/L1/train/latest.pt"
SEED="$seed" SCENARIO="$section" SOURCE_CHECKPOINT="$pin" RUN_ROOT="$root/L1-extended" sbatch "${gpu[@]}" -J "L1-more-s$seed" "$batch" \
  --set environment.section.skill=A --set experiment.extend_from="$pt" --set experiment.extend_sha256="$(sha256sum "$pt" | cut -d' ' -f1)" --set experiment.total_steps=1843200
```

After the five specialists finish, assemble once. The behavioral-bank.v1 manifest stores ordered checkpoint references, SHA-256 values, configuration fingerprints, selected and consumed steps, revision, training seed, inventory and backbone identity. Keep all referenced files in place.

```bash
"${cpu[@]}" "${rt[@]}" "${stage[@]}" assemble
"${rt[@]}" "${stage[@]}" inspect
"${cpu[@]}" "${rt[@]}" "${stage[@]}" validate
"${rt[@]}" run.py --scenario "$h1" --set experiment.seed="$seed" --resolve-config
"${rt[@]}" scripts/launch_experiment.py --scenario "$h1" --seed "$seed" --root "$root/H1" --plan --plan-cpus 30
SEED="$seed" SCENARIO="$h1" RUN_ROOT="$root/H1" sbatch "${gpu[@]}" -J "H1-s$seed" "$batch"
```

### Status and recovery

Choose the interrupted ID. Submit the last line only after the previous allocation ends. Recovery uses the original launch manifest.

```bash
id=H1
squeue -u "$USER"
"${rt[@]}" "${stage[@]}" status
"${rt[@]}" scripts/launch_experiment.py --root "$root/$id" --status
RESUME=1 RUN_ROOT="$root/$id" sbatch "${gpu[@]}" -J "$id-s$seed" "$batch"
```

### Final evaluation and analysis

After training and validation choices are closed, submit four independent CPU jobs. A covers sections, B covers continuations, C covers flat laps and D covers hierarchical laps. To resume, rerun just the affected group with identical flags. Each journal has a single writer, checksums and a frozen identity. A torn last line is discarded on recovery. Use `--traces` on C and D for three nominated starts or omit it on both. Extra G0 realizations use `--group D --routing-rep 1` and stay outside the primary analysis.

```bash
for group in A B C D; do
  sbatch "${site[@]}" --cpus-per-task=2 --mem=12G --time=1-00:00:00 -J "eval-$group-s$seed" \
    --output="$base/logs/%x-%j.out" --error="$base/logs/%x-%j.err" \
    --wrap="bash scripts/hpc/runtime.sh python scripts/behavioral.py evaluate --seed $seed --group $group --traces"
done
```

After all four finish, check completeness, create static results and archive summaries. Optional `--wandb` on aggregate logs one summary. Keep original checkpoints and the seed roots for recovery.

```bash
"${rt[@]}" "${stage[@]}" status
"${cpu[@]}" "${rt[@]}" "${stage[@]}" aggregate
(cd "$base" && tar -czf "results-s$seed.tgz" protocol.json diagnostic.json "seed-$seed"/{P0.json,bank,evaluation,analysis} "seed-$seed"/*/train/{run_summary.json,evaluation_history.jsonl,update_metrics.csv})
```

For portable shell glob expansion, package from inside the experiment directory. After all replications, combine only completed seeds.

```bash
"${cpu[@]}" "${rt[@]}" "${stage[@]}" aggregate --seeds 42 43 44
(cd "$base" && tar -czf results-all.tgz protocol.json diagnostic.json analysis-42-43-44 seed-*/{P0.json,bank,evaluation,analysis} seed-*/*/train/{run_summary.json,evaluation_history.jsonl,update_metrics.csv})
```

## Interpretation and checks

Run `bash scripts/smoke_behavioral.sh` from the repository in a local Python 3.12 environment. It creates a new temporary directory, hides CUDA and disables training dashboards. The miniature budgets (16, 32 and 80) and single-map selection fixture are only for integration. The test reopens H1 from a worker checkpoint, revalidates the frozen bank and reruns D to check idempotence. The full protocol runs only resets during freeze.

### Routing and learning

The ordered action IDs 0–5 are P0, acceleration, braking, sustained, tight and reversal. G0 draws with replacement from an episode-specific NumPy stream seeded from the first 64 bits of SHA-256 over the training seed, trial ID and replicate index (default 0). It shares no generator with the simulator.

G1 reads only the 158-vector. Forward and lateral velocity scales are 20 m/s, heading π rad, displacement 5 m, yaw rate 10 rad/s and steering 0.5 rad. Preview curvature and width are in physical units. The following rules run in order every 0.25 s.

1. Across all 20 samples, cap curve speed at 9.28 m/s using 8 m/s² lateral acceleration. Brake at 5 m/s² assumed deceleration when a restrictive speed is over 0.5 m/s below current speed and the remaining margin is at most one decision's travel plus 0.3 m. Retain braking down to a 0.2 m/s difference while the constraint is urgent.
2. Within 6 m, detect opposing bends with at least two contiguous samples of magnitude 0.06 m⁻¹ or more, at least 0.12 rad each and at most 3 m separation.
3. Within 6 m, choose tight for two same-sign samples at 0.20 m⁻¹ or a broad turn accumulating 0.9 rad across at least three coherent samples above the sustained threshold.
4. Within 6 m, choose sustained for at least three same-sign samples at 0.04 m⁻¹ accumulating 0.12 rad.
5. Require at least 0.5 m/s predicted gain at 4 m/s². Check braking feasibility after the next interval using predicted speed and trapezoidal travel. Require absolute heading ≤0.20 rad, slip ≤0.12 rad, offset ≤25% of the narrowest width within 3 m, steering ≤0.15 rad and yaw rate ≤1 rad/s.
6. Fall back to P0. These assumptions are heuristic. Neither braking feasibility nor recovery is guaranteed.

H1 uses the same 158 inputs, then six previous active-skill indicators, tanh of dwell seconds and two previous controls. All nine extensions start at zero. The 128 × 128 LeakyReLU heads have 38,790 actor and 38,145 critic parameters. Only those 76,935 parameters enter Adam. The task owns 660,592 frozen bank parameters. Every macro earns the discounted low-level reward sum. DurationGAE bootstraps with 0.999^k unless terminated and propagates the trace by (0.999 × 0.95)^k unless done. Truncation bootstraps but stops the trace.

One training job uses 24 CPU collectors × 8 slots, six reserved CPUs and one L40S learner. H1 collects blocks of 384 macros (two per slot) until at least 61,440 executed controls per update or the global budget. With K=5 throughout, 32 blocks yield 12,288 samples and 12 minibatches of 1,024 per epoch. Early endings change sample counts. The trainer balances 12 partitions, including a smaller last update. Evaluation is due on crossing each 614,400 controls and at completion. The endpoint is the first whole collection boundary reaching 12,288,000 controls, with at most 1,919 extra controls. A control is one 0.05 s environment tick with 20 integration substeps. Use actual steps from the summaries, including extensions. The nominal hierarchy consumes 18,432,000 + 5 × 1,228,800 + 12,288,000 = 36,864,000 controls. The cost table uses trainer elapsed time reported by each run, which may omit earlier allocations after recovery.

### Evaluation conventions

- A matches 10 low, 10 medium and 10 high sections per family. Directional families split each stratum evenly. Assignment maximizes distinct maps within each family. The local panel covers 30, 30, 29, 30 and 30 distinct maps respectively. The section defines the success threshold. Completion measures reaching the core exit. Success additionally requires passing the target handoff test.
- B uses the first eligible later onset in unwrapped distance. The connector is at most 10 m. The second core must extend past the first exit by at least 3.32 m (2.32 m at maximum speed plus 1 m) and at least half its own length. Reserve 6 m for maximum approach and exit inside one lap. Ties use section ID. Prefer fresh maps, directions, severity bins and 2 m connector bins. There are 188 AB, 58 BS, 91 BT, 150 BR, 16 SA, 40 SB, 74 TA, 113 RA and 38 RB candidates. Select up to 20 per pair. The nominal boundary is the first core exit. Switch at the first operational multiple of five controls at or beyond it. Positions are metres from first entry. Both actors and P0 use the same rolling reset and boundaries. Stage one allows the standard timeout through the core plus one decision interval. Stage two starts its reference-based deadline at the switch. Failed intermediate checks do not stop the car. Joint success requires reaching the switch and passing the second exit criteria. Conditional success and the four contingency cells include only operational handoffs.
- C and D use 327 matched starts. Include all 89 balanced test maps, 12 generated Single test maps (including the closed line2_01) and Budapest, Hockenheim, Melbourne, Montreal, Shanghai, Silverstone, Spa and Spielberg. Exclude the original open line2 and all blends. P1 uses step_18432000.pt and final.pt. Group receipts separately identify validation winners. For representative plots use the middle-third start on balanced map indices 0, 30 and 60.
- Routing counts use the pre-action position and actual executed controls. Each distinct overlapping family receives one exposure. The global row counts each control once. Unannotated tracks are separate from unlabeled portions of annotated maps. Switches exclude initial selection and repeated choices.
- Compare H1 with P1-37M and G1 on balanced maps. Completion differences are percentage points. Average matched starts per map and seed. Report sample SD across seed means separately from 95% percentile intervals from 10,000 whole-map bootstrap draws (RNG seed 42), retaining all seeds. Relative time is 100 × (time A / time B − 1) only on paired successes. Empty cells mean no qualifying observations or insufficient seeds. No hypothesis tests are applied.

### Freeze receipt

The design hash covers the ordered trial definitions, including reset options, seeds, lap thirds, inventory and G1 settings. It excludes measured spawn distances, physical hashes and derived trial IDs. The production preview enforces the design. Exact verification still includes all three fields. The Git revision is checked separately.

The original receipt and an independent CPU reproduction agree on A, B, inventory and G1. The original raw trial list was unavailable for comparison. The two full-lap hashes below remain distinct observations. Never mix protocols between runs. A different trial ID also changes the G0 random stream.

| Object | SHA-256 |
|---|---|
| Design, independent CPU reproduction | `764378e9b56fbcaee00db3a023b15f1e8cc453beb51cadbe76139da537f7c0b0` |
| Inventory | `aee4f8837a0bc7e5aab6799f7d04d16e1b96bb2cb6c6e5d80823efa0c1736987` |
| G1 | `ba26506a2c5ff790233fb9e28b83297084c67a22d5f2d339c5a065b1394d3a3d` |
| A, 150 starts and 900 episodes | `fd03bc9a3027e7cb795d3d50819567668d1e07f90f35ba5fc164d91063f73b81` |
| B, 176 starts and 352 episodes | `f9b04398a14a5a303fb91dcadb01b47c35ea94e01375031b1d984da69b6e0b0a` |
| Original C and D, 327 starts and 1,962 episodes | `12b7dd406152ed75d70fa94cf6ffbf7a382edede4d87f4eeb8d3964197ffa92f` |
| Original complete protocol | `3aa8a6e33134b0a5111f27c4184a4c704a130d95d77dece99b35355252fe1455` |
| Independent CPU C and D | `caf99557f443f2486afcdebaceb182025adf4014699f17b570c1a23799e1665c` |
| Independent CPU complete protocol | `4f01c6a09e79d9ff22ddb2d4e50c18263a26e7e15ef24289708656539cb0e851` |
| Independent CPU lap spawns | `42649f4ba64ee9ea9c2f2f40326839cebb536872f3ba8e4b58c4ca6b5d4850f8` |
| Independent CPU lap states | `aa26c9a121fd37bb26272d8c6a5fafd4e812c42159a8a1cfd8909e0dea41f49f` |

Plan for eight GPU training jobs and four CPU evaluation jobs per seed, plus the short interactive CPU steps above. A first storage allowance of 2 GiB per seed excludes Slurm output, tracking caches and optional extensions. Check with `du -sh "$root"` after the first run. Wahab quotas and runtimes need site verification.
