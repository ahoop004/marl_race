# Behavioral PPO v1 on Wahab

Run from the repository root in Bash with the existing Wahab runtime and W&B environment. Use a shared filesystem for the entire experiment. Keep the checkout fixed through recovery. The commands assume the reservation advertises GPU type `l40s` and grants the `q1wang` QOS. Check these site settings first.

## Shared 10 m preview

P0, P1 and L1–L5 use `configs/preview/behavioral.yaml`. The 158 inputs include 20 curvature and 20 width values at 0.5, 1.0, …, 10.0 m from the continuous vehicle projection. The cached centerline, curvature and width retain the 0.3 m grid used for rolling initialization. The environment interpolates the two signals at observation time.

On the 24 frozen P1 selection maps, the cached curvature arrays matched the original 0.3 m preprocessing exactly. For comparison, rebuilding the grid at 0.5 m changed the sampled curvature by a mean absolute 0.00355 m⁻¹. To measure sensitivity to grid choice, we sampled the same 20 forward offsets from every tenth original grid point and weighted each map equally.

The checkpoint field `metadata.contracts.observations.car_0.contract.track_preview` stores `points=20`, `spacing=0.5` and `geometry_spacing=0.3` in metres for both spacings. Start a fresh P0 and P1 for this protocol. Keep earlier 6 m runs and pins in separate roots.

For future G1 and H1 configurations, include `- /preview: behavioral` after the hierarchical defaults, or compose the existing hierarchical scenario with `+preview=behavioral`. This sets the geometric selector to the same 10 m horizon with zero speed anticipation and disables the extra high-level preview. Supply a bank trained with this observation contract. The historical default bank uses the old contract.

## Configuration and submission preview

```bash
sinfo -p reserved-q1wang -o '%P %G %c %m %l'
sacctmgr -n show assoc where user="$USER" format=account,partition,qos
rt=(bash scripts/hpc/runtime.sh python)
root="$PWD/outputs/ppo-behavioral-v1"
gpu=(--partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1 --cpus-per-task=30 --gpus-per-task=l40s:1)
batch=scripts/hpc/experiment.sbatch
p0=configs/scenarios/ppo_behavioral_p0.yaml
p1=configs/scenarios/ppo_behavioral_p1.yaml
section=configs/scenarios/ppo_behavioral_section.yaml
skills=(A B S T R)
unset RESUME SOURCE_CHECKPOINT SEED WORKERS ENVS_PER_WORKER RESERVED_CPUS EVALUATION_WORKERS PREFLIGHT_ONLY
for id in P0 P1; do
  file=configs/scenarios/ppo_behavioral_${id,,}.yaml
  "${rt[@]}" run.py --scenario "$file" --resolve-config
  "${rt[@]}" scripts/launch_experiment.py --scenario "$file" --root "$root/$id-s42" --plan --plan-cpus 30
  SCENARIO="$file" RUN_ROOT="$root/$id-s42" sbatch --test-only "${gpu[@]}" "$batch"
done
for skill in "${skills[@]}"; do
  "${rt[@]}" run.py --scenario "$section" --resolve-config --set environment.section.skill="$skill"
done
```

P1 uses the ordered subset in `configs/evaluation/behavioral_selection.yaml`. The selection spans difficulty and width extremes, both windings, opposing turns and linked maneuvers. Map index i uses seed 10042 + i. Selection uses nominal friction. Reserve the 89 × 3 final cases until after selection. The historical `ppo_section_lora.yaml` remains the legacy smoke fixture. Use the behavioral wrapper for every specialist.

## Independent submissions

```bash
SCENARIO="$p0" RUN_ROOT="$root/P0-s42" sbatch "${gpu[@]}" --job-name=P0-s42 "$batch"
SCENARIO="$p1" RUN_ROOT="$root/P1-s42" sbatch "${gpu[@]}" --job-name=P1-s42 "$batch"
```

## Status and recovery

Set `id` to any of P0, P1 or L1 through L5. Status is available after the manifest is written. Use the last command only after the previous allocation ends with unfinished work.

```bash
id=P1
squeue -u "$USER"
"${rt[@]}" scripts/launch_experiment.py --root "$root/$id-s42" --status
RUN_ROOT="$root/$id-s42" RESUME=1 sbatch "${gpu[@]}" --job-name="$id-s42" "$batch"
```

## Pin and calibrate

After P0 finishes, pin once. The hard link and JSON record are shared across all five runs. P1 may still be running. Run evaluation on a compute allocation.

```bash
PYTHONPATH=src "${rt[@]}" -m application.behavioral "$root/P0-s42/train" "$root/P0.pt"
for skill in "${skills[@]}"; do
  "${rt[@]}" run.py --scenario "$section" --eval --eval-protocol selection --checkpoint "$root/P0.pt" \
    --set environment.section.skill="$skill" --set evaluation.episodes=100 --set execution.params.device=cpu \
    --output-dir "$root/calibration/P0-s42/$skill"
done
```

## Throughput check

Inside a one-GPU, 30-CPU allocation, run P0 and P1 independently as needed. The section benchmark uses acceleration and requires the pin. Each layout runs two updates with evaluation disabled. Append `--dry-run` to preview commands. For detailed timing use `--profile` with a fresh output root. Compare steady decisions/s, worker startup and peak RSS, collection and optimizer times, and profiled reset time including map loads and cache misses. GPU samples are device-wide where available.

```bash
export WEIGHT_SYNC_TIMEOUT=900
for work in p0 p1 section; do
  "${rt[@]}" scripts/benchmark_collection.py --config configs/behavioral_collection.json \
    --algorithm "$work" --matrix layouts --output-root "$root/bench-$SLURM_JOB_ID"
done
```

## Specialist previews, submissions and comparison

```bash
for i in "${!skills[@]}"; do
  run="$root/L$((i+1))-s42"
  skill="${skills[i]}"
  "${rt[@]}" scripts/launch_experiment.py --scenario "$section" --root "$run" --plan --plan-cpus 30 --set environment.section.skill="$skill"
  SCENARIO="$section" RUN_ROOT="$run" sbatch --test-only "${gpu[@]}" "$batch" --set environment.section.skill="$skill"
done
```

After reviewing the plans, submit independently.

```bash
for i in "${!skills[@]}"; do
  id=L$((i+1))-s42
  SCENARIO="$section" RUN_ROOT="$root/$id" sbatch "${gpu[@]}" --job-name="$id" "$batch" --set environment.section.skill="${skills[i]}"
done
```

After training, compare each selected specialist against its matched P0 report. Check that the corresponding protocol and source digests match.

```bash
for i in "${!skills[@]}"; do
  id=L$((i+1))-s42
  "${rt[@]}" run.py --scenario "$section" --eval --eval-protocol selection --checkpoint "$root/$id/train/best.pt" \
    --set environment.section.skill="${skills[i]}" --set evaluation.episodes=100 --set execution.params.device=cpu \
    --output-dir "$root/calibration/$id"
done
```

## Optional longer P1

The original midpoint remains at `P1-s42/train/step_18432000.pt`. To extend a completed P1 by an example 20 updates, fork from the verified latest state into a fresh root. The fork continues optimizer, counters and worker streams. Its best checkpoint covers the additional updates only. Compare with the original best using the same selection protocol.

```bash
source_pt="$root/P1-s42/train/latest.pt"
digest=$(sha256sum "$source_pt" | cut -d' ' -f1)
SCENARIO="$p1" RUN_ROOT="$root/P1-extended-s42" sbatch "${gpu[@]}" "$batch" \
  --set experiment.extend_from="$source_pt" --set experiment.extend_sha256="$digest" --set experiment.total_steps=38092800
```
