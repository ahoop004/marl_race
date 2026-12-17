# Driving demand annotations

Install the development requirements and run the following command from the project root.

```sh
python3 scripts/characterize_tracks.py --refresh --difficulty -r generated_maps/profile_round
```

The path can also be a single YAML file. Use the same command after editing the geometry. The difficulty option always rebuilds the three derived files. It skips immutable datasets. The source geometry hash identifies the centerline, map frame and walls used for the calculations.

* `*_annotations.png` shows the turn classification, a local difficulty map, estimated speed and a row per annotation. Blank bands indicate that no interval qualified. Triangles show the start and travel direction. The simulator continues to use the original occupancy image.
* `*_difficulty.json` stores model parameters, scores, effective weights and overlapping intervals. Each interval lists all intersected turn segment IDs, entry and exit speed, and the maximum local score divided by 100 as severity. Intervals follow the same half-open and wrap conventions as the geometry report.
* `*_difficulty.csv` uses uniform source distance steps of at most 0.1 m by default. Columns include position, signed curvature, estimated width, model speed, signed acceleration and steering, normalized brake and steering demand, local difficulty and twelve binary flags. Closed paths omit the duplicate finish sample. Open straights include their endpoint.

## Model and limits

The default vehicle uses the combined-slip configuration's 0.27 m width, 0.3302 m wheelbase, 0.523599 rad steering limit and a 9.28 m/s wheel speed ceiling. The assumed limits are 8 m/s² lateral acceleration, 4 m/s² forward acceleration and 6 m/s² braking. The centerline speed estimate caps speed by lateral acceleration, then propagates acceleration and braking bounds in squared speed through the lap seam. An open straight begins at cruising speed. Steering is the arctangent of wheelbase times signed curvature.

These are provisional indicators for comparing circuits. The model treats acceleration limits independently and omits tire coupling, steering rate, racing lines, other vehicles and policy behavior. A high score does not establish that an agent will crash or take longer to train.

## Interval rules for driving_demand.v1

A bend has at least 1 m of continuous same-sign curvature of magnitude at least 0.04 m⁻¹, peak at least 0.08 m⁻¹ and integrated magnitude at least 0.25 rad. This independent detector can group several turn labels.

| Flag | Rule |
|---|---|
| decreasing_radius, increasing_radius | Keep samples at or above 30% of peak magnitude. With at least 2 m retained, compare first and last thirds. A rise or fall exceeding both 0.04 m⁻¹ and 20% of peak qualifies. |
| double_apex | Two peaks in one bend, separated by at least 2 m with prominence at least 0.05 m⁻¹ and 25% of peak. |
| rapid_reversal | Opposite bends separated by at most 3 m. |
| technical_sequence | At least three bends with gaps of at most 6 m. |
| recovery_zone | At least 5 m below 0.025 m⁻¹ curvature magnitude and 1 m/s² acceleration magnitude. |
| heavy_braking_zone | At least 75% of braking capacity for 1 m. |
| acceleration_zone | At least 50% of forward capacity for 1 m. |
| high_speed_section | At least 85% of speed ceiling for 3 m. |
| high_speed_entry | First 2 m or less of a bend approached at 85% or more of the ceiling 5 m upstream and dropping below 80% within it. |
| low_speed_section | At most 50% of the ceiling for 1 m. |
| high_steering_demand | At least 25% of steering lock for 0.5 m. |

## Scoring

Each sample uses a centered window of approximately 20 m, capped at one lap. Components are clipped to 0–1 and combined on a 0–100 scale. Overall difficulty is the mean local score. The 95th percentile describes demanding sections.

| Component | Weight | Window measurement |
|---|---:|---|
| Corner severity | 25% | RMS curvature divided by 0.25 m⁻¹ |
| Direction changes | 15% | Twice rapid reversal coverage |
| Braking demand | 20% | Four times mean fraction of braking capacity |
| Width difficulty | 15% | Mean of (12 − corridor width in vehicle widths) / 10 |
| Technical complexity | 15% | Technical sequence coverage |
| Recovery difficulty | 10% | Fraction outside recovery zones |

Width estimates use normal rays at 0.5 m spacing by default and periodic linear interpolation. Missing measurements appear as NaN. If coverage is incomplete or the path is open, JSON reports null for width difficulty and renormalizes the other weights. Compare scores with the same vehicle and available components.
