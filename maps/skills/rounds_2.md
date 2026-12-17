# F110 practice rounds 2A–2F

Open atlas.pdf for the layouts and curriculum.csv for the ordered map paths. Read the map column relative to the extracted rounds_2 folder. Each series starts at level 01 and increases by mean local difficulty. Levels across different series have different difficulty ranges. The p95, target count, lap length and minimum width can vary independently of level. The 59 columns after the map path count overlapping annotation intervals.

| Round | Practice | Series | Levels per series |
|---|---|---:|---:|
| 2A | Corner transitions and combined control | 14 | 5 |
| 2B | Corner shape and curvature peaks | 11 | 5 |
| 2C | Width changes and potential passing opportunities | 12 | 5 |
| 2D | Ordered maneuver pairs | 10 | 5 |
| 2E | Advanced composites | 1 | 20 |
| 2F | F110 circuits using Shanghai and blended Melbourne–Montreal profiles | 1 | 20 |

Specialists repeat a target at least twice per lap. They often repeat the same sector to provide consistent practice. Multiple features may occur together. Composites mix linked turns with changing lane widths. F110 circuits use new layouts and the two target geometry distributions. Their profile names identify the source of the design parameters.

## Using the bundles

Load the map YAML with track_inverted=false. Each bundle has a plain occupancy PNG and PGM, two wall contours, a centerline, a finish gate and ten named grid positions. The annotated PNG shows the turn classification, difficulty heatmap, speed profile, original twelve bands and detected advanced bands. The difficulty JSON links the intervals to geometry segment IDs. The difficulty CSV includes binary flags at approximately 0.1 m intervals. Each round's validation.json records the simulator checks. These checks cover loading, centerline closure, spawn handling, finish crossings, collision and LiDAR coordinates. They do not measure policy performance.

## How to interpret the new measurements

The v2 reports retain the six-component v1 score and add independent labels. See driving-demand.md for vehicle assumptions and scoring. Calculations use the periodic centerline and predicted speed. The score is a model estimate. Small score differences may have little practical effect.

* A bend for the new labels requires signed curvature magnitude over 0.04 m⁻¹, peak at least 0.06 m⁻¹, length at least 0.8 m and accumulated angle at least 0.12 rad. The separate geometry classifier supplies named maneuvers.
* Linked corners have less than 5 m between bends. Compound turns have the same direction with a gap below 4 m. Steering reversals have opposite signs within 6 m. Limited recovery flags peaks over 0.15 m⁻¹ separated by less than 3 m. Tightening and opening require three successive peak magnitudes changing by a factor above 1.14 with gaps below 10 m. Rhythm changes mark a gap under 5 m followed by one over 11 m.
* Fast and slow transitions cross 7.6 and 5.5 m/s in a continuous acceleration or braking interval. Combined control requires lateral acceleration over 3 m/s² and either braking above 2 m/s² or acceleration above 1.5 m/s². Interrupted acceleration lasts under 7 m with braking within the next 3 m. High steering rate exceeds 0.85 rad/s. Sustained cornering spans at least 10 m with mean absolute lateral acceleration at least 5 m/s².
* Early and late apex refer to the location of a single centerline curvature peak before 37% or after 63% of the bend. Triple apex requires three prominent peaks at least 1.6 m apart. Constant and variable radius use variation in the core above 60% of peak curvature. Abrupt entry or exit flags curvature rate above 0.27 m⁻² in the first or last portion. Extended hairpins turn at least 188° with effective radius below 6.5 m. Low-speed hairpins turn at least 145° and reach below 4.65 m/s. Shallow bends turn less than 30°. High-speed sweepers average at least 7.35 m/s.
* Narrow and wide sections use widths under 1.65 m and at least 2.65 m. Constrictions and expansions exceed 0.09 m of width change per metre. A bottleneck is a short narrow section with over 2 m of width on both approaches. Passing zones need 7 m of relatively straight road at least 2.4 m wide. Passing into braking marks an overlapping or immediately following heavy braking zone. Limited passing indicates narrow or tight stretches. Side-by-side clearance requires two vehicle widths plus 0.9 m and low curvature over 4 m. These are geometric opportunities. No overtaking outcomes were simulated.
* Maneuver transitions join adjacent classified segments and also record pairs separated by a straight up to 15 m. Entry and exit speeds refer to the start of the first and end of the second segment. The connector length counts only an intervening straight. Direction changes compare final and initial turn signs. Pair flags cover both maneuvers and any connector.
* Spatial derivatives use centered differences. Steering rate and jerk multiply those derivatives by speed. Longitudinal acceleration is acceleration_mps2. Friction utilization is the Euclidean norm of lateral and longitudinal demand normalized by their model limits. It can exceed 1 because the speed model bounds each axis independently. Required speed reduction measures remaining loss to the end of a braking interval. Available recovery measures remaining uninterrupted recovery distance. Distance to next corner measures forward distance to the next detected corner onset. Undefined distances or missing widths use NaN.

## Reproduction in map-edit

Install requirements-dev.txt. The audit uses the adjacent marl_race checkout by default and accepts --reference for another checkout.

```sh
python3 scripts/generate_rounds.py
python3 scripts/audit_rounds.py
python3 scripts/plot_curriculum.py generated_maps/rounds_2
```

To regenerate annotations on an existing closed bundle, run `python3 scripts/characterize_tracks.py --advanced --refresh PATH`.
