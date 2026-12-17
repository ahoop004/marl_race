# Installed skills

There are 839 circuits. Use `maps=skill_balanced` for the non-F110 collection, or
`maps=skill_round3` and `maps=skill_round4` for the two additions. The existing groups retain their splits.
The gallery and curriculum cover all groups. Coverage statistics exclude F110-derived circuits.
The former `maps_skills` path points to `maps/skills`.

## Original release notes

# Driving specialties

The ten map groups contain 734 unique, closed circuits. Seven specialize in single-driver abilities. Composites combine multiple skills. The two F110 groups separate single-reference circuits from blends. Each bundle belongs to one primary group. Its measured characteristics remain available in the accompanying JSON, CSV and annotated PNG.

## Selecting a group

Open index.html locally to browse the annotation plots and filter by group, focus, difficulty, split and new additions. Select a track for its map and report links.

From the marl_race repository, preview a configuration without training.

```sh
python3 run.py --scenario scenarios/ppo_lap_completion_pretrain.yaml --set maps=skill_speed --resolve-config
```

Replace skill_speed with a selector from groups.csv. Examples include skill_precision, skill_composite, skill_f110_single, skill_f110_blend, f110/Shanghai and f110/Melbourne_Montreal. Each F110 family selector uses the same files and splits as its parent group. The reference names identify geometry profiles. The original tracks in maps and the existing 60-track benchmark in maps_generated remain separate. Use these profiles with the ordinary solo scenario. The fixed-membership unified benchmark protocols keep their own map lists.

| Selector | Focus | Maps |
|---|---|---:|
| skill_speed | Straight-line speed, acceleration, exits and recovery | 50 |
| skill_braking | Deceleration, high-speed approaches and transitions into slow corners | 50 |
| skill_sweeper | Sustained curves and changing radii | 45 |
| skill_hairpin | Tight turns, low speeds and large steering inputs | 45 |
| skill_chicane | Direction changes, including S-curves, steering reversals and chicanes | 55 |
| skill_precision | Width changes, clearance and apex placement | 80 |
| skill_sequence | Linked bends, rhythm changes and multi-apex turns | 65 |
| skill_composite | Mixed skill circuits | 50 |
| skill_f110_single | Layouts based on one of eleven references | 56 |
| skill_f110_blend | Layouts combining two references across all 55 pairs | 238 |

The focus field in curriculum.csv retains the original design objective. Older passing-related width exercises are grouped under Precision for their static clearance demands. The groups require no opposing cars. Overlapping maneuver labels remain in the reports.

## Ordering and splits

The group and per-group curriculum.csv files list each layout once. Map paths are relative to maps_skills. Rank 1 is the lowest mean modeled difficulty within that group. The p95 column describes more demanding parts of each lap. See driving-demand.md for model assumptions and rounds_2.md for advanced annotation definitions. Scores are estimates of control demands, not measurements of an agent's performance. The 156 additions have origin skills_new. Practice file numbers identify layouts. Use rank for the order.

The Hydra map presets use round robin per episode. Within each design focus, selection and final test each hold out approximately 15% of layouts, with at least one per split. This gives a four-map reference family two training maps, one selection map and one test map. The holdout positions vary deterministically across focuses. The splits test different layouts within the same geometry families. They do not measure transfer to entirely unseen families. The original collections were previously available, so these splits cannot guarantee that an existing policy has never seen a particular map.

Each group's available, train, selection and final_test lists use increasing difficulty. See validation.json for simulator smoke checks, including closure, spawns, gate direction and collision and lidar coordinates. No training, timed laps or policy evaluations are included.

## Rebuild from map-edit

With the three original curriculum trees present, run the following from map-edit. The installer creates new paths only and stops if any destination already exists. Omit --install to produce only the staged directory.

```sh
python3 scripts/generate_skill_maps.py
python3 scripts/skill_collection.py --install
python3 scripts/check_skill_install.py
```
