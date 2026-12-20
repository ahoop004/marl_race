# Simulation and experiments

## Scenario settings

Set `trainable: true` for each learner and `trainable: false` for each fixed
controller, including replacement opponents. Use `network.actor_hidden_dims`
and `network.critic_hidden_dims` for separate layer widths.

Keep starting conditions under `environment.spawn`. For example, this team
configuration samples named points without assigning the same point twice.

```yaml
environment:
  spawn:
    enabled: true
    allow_reuse: false
```

For centerline starts, see [the solo preset](../configs/scenario/solo_lap_completion.yaml).
Use `spawn.points` for named positions or `spawn.start_poses` for coordinates.
A final evaluation runs the configured episode count across all maps by
default. Set `evaluation.final_test.per_map=true` to run that count on each map.

## Observation, state and action ablations

Use one Hydra override per variable. This example removes neighbor observations
from the MAPPO actors, removes centerline features from the critic and commands
wheel speed directly. Drop any override to retain that scenario default.

```bash
python3 run.py --scenario configs/scenarios/mappo_2v2_completion_scratch.yaml \
  --set observation=solo --set state=no_centerline --set action=wheel_speed \
  --resolve-config
```

- **Actor observations** — `lidar` has 108 inputs, `vehicle_track` has 50,
  `solo` combines both (158) and `team` adds neighbors for 2v2 (192).
  To isolate the two parts of `vehicle_track`, use `lidar_ego` (118) or
  `lidar_preview` (148). Ego includes heading error and lateral offset along
  with vehicle and control state. Preview contains upcoming curvature and
  width. To keep neighbors, select `observation=team` and add
  `--set ++observation.observation.frenet_vehicle_track.features=ego` or
  change `ego` to `preview`. The CNN needs LiDAR and at least one Frenet
  block. For LoRA transfer, match the source actor's driving inputs and actions.
- **MAPPO critic state** — `full` includes physical, lifecycle and centerline
  features (68 values for four cars). Use `no_lifecycle` or `no_centerline`
  for 48 values, or `physical` for 28. These settings leave rewards, masks,
  actor observations and simulation unchanged. PPO uses a local critic.
- **Actions** — Steering remains an angle. With `vehicle=combined_slip`,
  use `action=wheel_acceleration` to change the wheel speed target at up to
  100 rad/s² or `action=wheel_speed` to set it directly in rad/s.
  With `vehicle=default` (legacy single-track), use `action=direct` for a
  speed target in m/s or `action=acceleration` to change it at up to 9.51 m/s².
  Set `environment.friction=null` for this model and use `observation=lidar`
  or set `observation.observation.frenet_vehicle_track.wheel_speed_source=rolling_estimate`
  for observations with vehicle features.

### Compare dynamics on the same chassis

| Chassis | Mass | Length × width | Default for |
|---|---|---|---|
| `f1tenth` | 3.47 kg | 0.50 × 0.27 m | `vehicle=combined_slip` |
| `compact` | 3.74 kg | 0.32 × 0.225 m | `vehicle=default` |

Both chassis also specify yaw inertia, axle distances and center-of-mass
height. Pin `chassis` when switching dynamics. For example, resolve both
models with the same footprint, LiDAR inputs, nominal grip and seed.

```bash
python3 run.py --scenario configs/scenarios/ppo_serial_profile.yaml --resolve-config \
  --set chassis=f1tenth --set observation=lidar --set environment.friction=null \
  --set experiment.seed=42 --set vehicle=combined_slip --set action=wheel_speed
python3 run.py --scenario configs/scenarios/ppo_serial_profile.yaml --resolve-config \
  --set chassis=f1tenth --set observation=lidar --set environment.friction=null \
  --set experiment.seed=42 --set vehicle=default --set action=direct
```

Steering limits, actuators and tire forces still depend on the dynamics.
For a matched open-loop comparison, send the same steering angle within
both limits and convert the target speed in m/s to wheel rad/s by dividing
by `wheel_actuators.wheel_radius`. Identical normalized actions can produce
different targets. Older legacy checkpoints may lack required physics metadata.

Use `compose_vehicle("combined_slip", chassis="compact")` from
`core.configuration` for standalone simulation. Vehicle YAML files now
require Hydra composition. Ray grids can also vary `chassis` as a choice
alongside `observation`, `state` and `action`.

With Ray installed, validate the [eight-trial CPU grid](../configs/sweeps/mappo_ablations_cpu.yaml)
before training. Its eight steps per trial and single seed only check execution.

```bash
python3 scripts/ray_tune_trials.py --sweep-spec configs/sweeps/mappo_ablations_cpu.yaml --preflight-only
```


## Maps, specialists and selectors

For a new map, start with [the circle map list](../configs/maps/solo_pretrain.yaml).
Set the root and the available, training, selection and final bundles. Use
separate selection and test maps for generalization studies. The circle
example uses one map with separate evaluation seeds. The generated-map
preset `maps=manifest` reads the dataset inventory in order and accepts
`maps.family=hairpin` or another family.

```bash
python3 run.py --scenario configs/scenarios/ppo_generated_lora.yaml \
  --checkpoint pretrained_models/circle_ppo_seed42_20k/best.pt \
  --set maps.family=hairpin --set execution.params.device=cpu --no-wandb \
  --output-dir outputs/hairpin
```

Use [the hierarchical scenario](../configs/scenarios/ppo_hierarchical.yaml)
for discrete skill selection or [the composition scenario](../configs/scenarios/ppo_hierarchical_composition.yaml)
for continuous combinations. The [skill list](../configs/hierarchical/bank.yaml)
assigns contiguous IDs starting with the PPO base at zero. Keep skill names
and order consistent with the selector. The bank compares frozen tensors,
model layouts, observations and actions. File digests are optional for a
custom list. The supplied bank includes them for the bundled weights.

## Research workflows

- [Recoverable PPO](../configs/training/recoverable_ppo.yaml) saves worker
  streams. [Multitask](../configs/scenarios/ppo_multitask.yaml) and
  [curriculum](../configs/scenarios/ppo_curriculum.yaml) presets use the
  generated dataset. Preserve task order when resuming a curriculum.
- [Behavioral experiments](../scripts/behavioral.py) handle section panels,
  specialist assembly, matched evaluation and aggregation. [V4](hpc.md#behavioral-v4-on-wahab) uses
  the P0 and P1 milestones and generates trial panels on demand. Existing
  `protocol.json` panels remain readable. Use `evaluate --group A B C D`
  to share one panel across groups. Run `bash scripts/smoke_behavioral.sh`
  for a CPU integration check in a temporary directory.
- Historical [behavioral](../reports/behavioral_v1.md) and
  [hierarchical](../reports/hierarchical_learning.md) reports describe the
  original studies. Their commands can depend on an earlier checkout.
- Use the [controller benchmark](../src/application/benchmark_controllers.py)
  to compare hybrid PP/FTG and racing MPC. The [physics](../reports/physics_p1.md)
  and [collection](../reports/physics_p2.md) reports record earlier measurements.
